/* probe22.c ... gate G2.2 probe driver. See probe22.h. The
 * collection and fitting machinery mirrors probe21.c function
 * for function; the additions are the per-scene dump and the
 * common-reference readout described in the header. */
#define _POSIX_C_SOURCE 200809L /* truncate(), for the row cache */
#include "probe22.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "encoder.h"
#include "jsonw.h"
#include "predictor.h"
#include "probe21.h"
#include "retina.h"
#include "teacher.h"

/* ---------------- rows (probe21 rows + scene index) ---------------- */

typedef struct {
    float *X, *yd, *yi;
    unsigned char *okd, *oki;
    int *scene;
    long n, cap;
    int d;
} rows22;

static int rows22_push(rows22 *r, const float *feat, float yd, int okd,
                       float yi, int oki, int scene) {
    if (r->n >= r->cap) {
        long ncap = r->cap ? r->cap * 2 : 8192;
        float *nx = realloc(r->X, sizeof(float) * (size_t)ncap * r->d);
        if (!nx) return -1;
        r->X = nx;
        float *nyd = realloc(r->yd, sizeof(float) * (size_t)ncap);
        if (!nyd) return -1;
        r->yd = nyd;
        float *nyi = realloc(r->yi, sizeof(float) * (size_t)ncap);
        if (!nyi) return -1;
        r->yi = nyi;
        unsigned char *nod = realloc(r->okd, (size_t)ncap);
        if (!nod) return -1;
        r->okd = nod;
        unsigned char *noi = realloc(r->oki, (size_t)ncap);
        if (!noi) return -1;
        r->oki = noi;
        int *nsc = realloc(r->scene, sizeof(int) * (size_t)ncap);
        if (!nsc) return -1;
        r->scene = nsc;
        r->cap = ncap;
    }
    memcpy(r->X + (size_t)r->n * r->d, feat, sizeof(float) * (size_t)r->d);
    r->yd[r->n] = yd;
    r->yi[r->n] = yi;
    r->okd[r->n] = okd ? 1 : 0;
    r->oki[r->n] = oki ? 1 : 0;
    r->scene[r->n] = scene;
    r->n++;
    return 0;
}

static void rows22_free(rows22 *r) {
    free(r->X); free(r->yd); free(r->yi); free(r->okd); free(r->oki);
    free(r->scene);
    memset(r, 0, sizeof *r);
}

/* Reference targets, one entry per pushed row (all sources push
 * rows in the same (pair, cell) order, so a single shared array
 * serves every latent source). */
typedef struct {
    float *Y;              /* [n][D] */
    unsigned char *ok;     /* [n] reference target cell valid */
    long n, cap;
    int D;
} refrows;

static int refrows_push(refrows *r, const float *vec, int ok) {
    if (r->n >= r->cap) {
        long ncap = r->cap ? r->cap * 2 : 8192;
        float *ny = realloc(r->Y, sizeof(float) * (size_t)ncap * r->D);
        if (!ny) return -1;
        r->Y = ny;
        unsigned char *no = realloc(r->ok, (size_t)ncap);
        if (!no) return -1;
        r->ok = no;
        r->cap = ncap;
    }
    memcpy(r->Y + (size_t)r->n * r->D, vec, sizeof(float) * (size_t)r->D);
    r->ok[r->n] = ok ? 1 : 0;
    r->n++;
    return 0;
}

static void refrows_free(refrows *r) {
    free(r->Y); free(r->ok);
    memset(r, 0, sizeof *r);
}

/* ---------------- sources (same enum as probe21) ---------------- */

enum {
    SRC_PRED = 0, SRC_CTX, SRC_TGT,
    SRC_RPRED, SRC_RCTX, SRC_RTGT,
    SRC_META, SRC_COLOR, NSRC
};
static const char *const SRC_NAMES[NSRC] = {
    "pred", "ctx", "tgt", "rand_pred", "rand_ctx", "rand_tgt",
    "meta", "color"
};
static const int SRC_JSON_ORDER[NSRC] = {
    SRC_COLOR, SRC_CTX, SRC_META, SRC_PRED,
    SRC_RCTX, SRC_RPRED, SRC_RTGT, SRC_TGT
};
/* Latent sources aligned to the reference, JSON order. */
static const int ALIGN_ORDER[6] = {
    SRC_CTX, SRC_PRED, SRC_RCTX, SRC_RPRED, SRC_RTGT, SRC_TGT
};

typedef struct {
    double depth_mae, id_acc, id_bal, id_majority, id_r0, id_r1;
    long fit_d, fit_i, ev_d, ev_i, ev_i_n1;
} src_result;

typedef struct {
    double mse, mse_norm;
    long fit_rows, eval_rows;
    int ran;
} align_result;

/* Per-cell mean RGB of one frame's valid tokens (probe21's
 * color control, duplicated because the original is static). */
static int cell_color(const jp_split_data *sd, int s, int t, int q,
                      const jp_query_grid *grid, float rgb_out[3]) {
    int g = grid->g;
    int cx = q % g, cy = q / g;
    float cw = (float)sd->W / (float)g, ch = (float)sd->H / (float)g;
    const float *rgb = jp_split_rgb(sd, s, t);
    const float *xy = jp_split_xy(sd, s, t);
    const unsigned char *valid = jp_split_valid(sd, s, t);
    double sum[3] = { 0.0, 0.0, 0.0 };
    long cnt = 0;
    for (int i = 0; i < sd->N; i++) {
        if (!valid[i]) continue;
        int tx = (int)(xy[(size_t)i * 2 + 0] / cw);
        int ty = (int)(xy[(size_t)i * 2 + 1] / ch);
        if (tx < 0) tx = 0;
        if (ty < 0) ty = 0;
        if (tx >= g) tx = g - 1;
        if (ty >= g) ty = g - 1;
        if (tx != cx || ty != cy) continue;
        sum[0] += rgb[(size_t)i * 3 + 0];
        sum[1] += rgb[(size_t)i * 3 + 1];
        sum[2] += rgb[(size_t)i * 3 + 2];
        cnt++;
    }
    if (cnt == 0) return 0;
    rgb_out[0] = (float)(sum[0] / (double)cnt);
    rgb_out[1] = (float)(sum[1] / (double)cnt);
    rgb_out[2] = (float)(sum[2] / (double)cnt);
    return 1;
}

/* Multi-output ridge with jp_probe's conventions: features
 * standardized with the fitted rows' statistics, targets
 * centered per dimension, normal equations in double precision,
 * diagonal penalty lambda * m (m = fitted rows), Gaussian
 * elimination with partial pivoting, multiple right-hand sides.
 * X is [n][d], Y is [n][D], ok selects fitted rows. On success
 * W [d][D], fmean/fscale [d] and ymean [D] are filled. */
int jp_ridge_multi_fit(const float *X, const float *Y,
                           const unsigned char *ok, long n, int d, int D,
                           double lambda, double *W, double *fmean,
                           double *fscale, double *ymean) {
    long m = 0;
    for (long i = 0; i < n; i++) if (!ok || ok[i]) m++;
    if (m <= 0) return -1;
    double *A = calloc((size_t)d * d, sizeof(double));
    double *B = calloc((size_t)d * D, sizeof(double));
    double *var = calloc((size_t)d, sizeof(double));
    if (!A || !B || !var) { free(A); free(B); free(var); return -1; }
    for (int a = 0; a < d; a++) { fmean[a] = 0.0; }
    for (int k = 0; k < D; k++) ymean[k] = 0.0;
    for (long i = 0; i < n; i++) {
        if (ok && !ok[i]) continue;
        for (int a = 0; a < d; a++) fmean[a] += X[(size_t)i * d + a];
        for (int k = 0; k < D; k++) ymean[k] += Y[(size_t)i * D + k];
    }
    for (int a = 0; a < d; a++) fmean[a] /= (double)m;
    for (int k = 0; k < D; k++) ymean[k] /= (double)m;
    for (long i = 0; i < n; i++) {
        if (ok && !ok[i]) continue;
        for (int a = 0; a < d; a++) {
            double e = X[(size_t)i * d + a] - fmean[a];
            var[a] += e * e;
        }
    }
    for (int a = 0; a < d; a++) {
        var[a] = sqrt(var[a] / (double)m);
        if (var[a] < 1e-8) var[a] = 1.0;
        fscale[a] = var[a];
    }
    for (long i = 0; i < n; i++) {
        if (ok && !ok[i]) continue;
        for (int a = 0; a < d; a++) {
            double xa = (X[(size_t)i * d + a] - fmean[a]) / fscale[a];
            for (int c = 0; c < d; c++)
                A[(size_t)a * d + c] += xa * (X[(size_t)i * d + c] - fmean[c]) / fscale[c];
            for (int k = 0; k < D; k++)
                B[(size_t)a * D + k] += xa * (Y[(size_t)i * D + k] - ymean[k]);
        }
    }
    for (int a = 0; a < d; a++) A[(size_t)a * d + a] += lambda * (double)m;
    /* Gaussian elimination with partial pivoting, D RHS. */
    for (int col = 0; col < d; col++) {
        int piv = col;
        double best = fabs(A[(size_t)col * d + col]);
        for (int r = col + 1; r < d; r++) {
            double v = fabs(A[(size_t)r * d + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) { A[(size_t)col * d + col] = 1e-12; piv = col; }
        if (piv != col) {
            for (int c = 0; c < d; c++) {
                double tmp = A[(size_t)col * d + c];
                A[(size_t)col * d + c] = A[(size_t)piv * d + c];
                A[(size_t)piv * d + c] = tmp;
            }
            for (int k = 0; k < D; k++) {
                double tmp = B[(size_t)col * D + k];
                B[(size_t)col * D + k] = B[(size_t)piv * D + k];
                B[(size_t)piv * D + k] = tmp;
            }
        }
        double diag = A[(size_t)col * d + col];
        for (int r = col + 1; r < d; r++) {
            double f = A[(size_t)r * d + col] / diag;
            if (f == 0.0) continue;
            for (int c = col; c < d; c++) A[(size_t)r * d + c] -= f * A[(size_t)col * d + c];
            for (int k = 0; k < D; k++) B[(size_t)r * D + k] -= f * B[(size_t)col * D + k];
        }
    }
    for (int r = d - 1; r >= 0; r--) {
        for (int k = 0; k < D; k++) {
            double s = B[(size_t)r * D + k];
            for (int c = r + 1; c < d; c++) s -= A[(size_t)r * d + c] * W[(size_t)c * D + k];
            W[(size_t)r * D + k] = s / A[(size_t)r * d + r];
        }
    }
    free(A); free(B); free(var);
    return 0;
}

/* Predict all D outputs for one feature row into out[D]. */
void jp_ridge_multi_predict(const double *W, const double *fmean,
                                const double *fscale, const double *ymean,
                                const float *x, int d, int D, double *out) {
    for (int k = 0; k < D; k++) out[k] = ymean[k];
    for (int a = 0; a < d; a++) {
        double xa = ((double)x[a] - fmean[a]) / fscale[a];
        if (xa == 0.0) continue;
        for (int k = 0; k < D; k++) out[k] += W[(size_t)a * D + k] * xa;
    }
}

/* ---------------- resumable collection cache ----------------
 * The bench kills long jobs. Collection is the expensive part
 * of probe22 and it is a pure function of (checkpoint, split,
 * reference), so collected rows are cached per scene under
 * <run_dir>/probe22_cache_<split>/ and a restarted run resumes
 * at the first uncollected scene. Cached rows are appended in
 * exactly the order fresh collection produces them; fitting and
 * evaluation downstream are untouched, and the cache validates
 * itself: a state header must match this run's seed, step, D
 * and reference step, and every source in a pass must preload
 * the same row count, else the cache is discarded whole. */

static void rows22_reset(rows22 *r) {
    int d = r->d;
    rows22_free(r);
    r->d = d;
}

static int rows22_append(rows22 *dst, const rows22 *src) {
    for (long i = 0; i < src->n; i++)
        if (rows22_push(dst, src->X + (size_t)i * src->d, src->yd[i],
                        src->okd[i], src->yi[i], src->oki[i],
                        src->scene[i]) != 0)
            return -1;
    return 0;
}

static int refrows_append(refrows *dst, const refrows *src) {
    for (long i = 0; i < src->n; i++)
        if (refrows_push(dst, src->Y + (size_t)i * src->D, src->ok[i]) != 0)
            return -1;
    return 0;
}

static int cache_write_rows(const char *path, const rows22 *r) {
    FILE *f = fopen(path, "ab");
    if (!f) return -1;
    for (long i = 0; i < r->n; i++) {
        int sc = r->scene[i];
        if (fwrite(r->X + (size_t)i * r->d, sizeof(float), (size_t)r->d, f) != (size_t)r->d ||
            fwrite(&r->yd[i], sizeof(float), 1, f) != 1 ||
            fwrite(&r->yi[i], sizeof(float), 1, f) != 1 ||
            fwrite(&r->okd[i], 1, 1, f) != 1 ||
            fwrite(&r->oki[i], 1, 1, f) != 1 ||
            fwrite(&sc, sizeof(int), 1, f) != 1) {
            fclose(f);
            return -1;
        }
    }
    return fclose(f) == 0 ? 0 : -1;
}

/* Load cached rows for scenes [0, max_scene). Rows are stored
 * in scene order; reading stops at the first row of a later
 * scene, so a file that holds one scene more than the state
 * file (killed between the row flush and the state write) is
 * still consistent. */
static int cache_load_rows(const char *path, rows22 *r, int max_scene) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    float *x = malloc(sizeof(float) * (size_t)r->d);
    if (!x) { fclose(f); return -1; }
    int rc = 0;
    for (;;) {
        float yd, yi;
        unsigned char okd, oki;
        int sc;
        size_t got = fread(x, sizeof(float), (size_t)r->d, f);
        if (got == 0) break;
        if (got != (size_t)r->d ||
            fread(&yd, sizeof(float), 1, f) != 1 ||
            fread(&yi, sizeof(float), 1, f) != 1 ||
            fread(&okd, 1, 1, f) != 1 ||
            fread(&oki, 1, 1, f) != 1 ||
            fread(&sc, sizeof(int), 1, f) != 1) {
            rc = -1;
            break;
        }
        if (sc >= max_scene) break;
        if (rows22_push(r, x, yd, okd, yi, oki, sc) != 0) {
            rc = -1;
            break;
        }
    }
    free(x);
    fclose(f);
    return rc;
}

static int cache_write_ref(const char *path, const refrows *r) {
    FILE *f = fopen(path, "ab");
    if (!f) return -1;
    for (long i = 0; i < r->n; i++) {
        if (fwrite(r->Y + (size_t)i * r->D, sizeof(float), (size_t)r->D, f) != (size_t)r->D ||
            fwrite(&r->ok[i], 1, 1, f) != 1) {
            fclose(f);
            return -1;
        }
    }
    return fclose(f) == 0 ? 0 : -1;
}

/* Load at most `limit` cached reference rows (the row count of
 * the pass's source rows); extra records are ignored for the
 * same kill-window reason as in cache_load_rows. */
static int cache_load_ref(const char *path, refrows *r, long limit) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    float *y = malloc(sizeof(float) * (size_t)r->D);
    if (!y) { fclose(f); return -1; }
    int rc = 0;
    while (r->n < limit) {
        unsigned char ok;
        size_t got = fread(y, sizeof(float), (size_t)r->D, f);
        if (got == 0) break;
        if (got != (size_t)r->D || fread(&ok, 1, 1, f) != 1 ||
            refrows_push(r, y, ok) != 0) {
            rc = -1;
            break;
        }
    }
    free(y);
    fclose(f);
    return rc;
}

typedef struct {
    int scenes_done[2];
    long fit_pairs, eval_pairs;
    double depth_min, depth_max;
} cache_state;

static void cache_state_path(const char *cdir, char *out, size_t n) {
    snprintf(out, n, "%s/state.txt", cdir);
}

static int cache_state_write(const char *cdir, const cache_state *st,
                             long long seed, long step, int D,
                             long ref_step) {
    char path[1300], tmp[1400];
    cache_state_path(cdir, path, sizeof path);
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    fprintf(f, "v1\nseed %lld\nstep %ld\nD %d\nref_step %ld\n"
               "fit_scenes %d\neval_scenes %d\nfit_pairs %ld\n"
               "eval_pairs %ld\ndepth_min %.17g\ndepth_max %.17g\n",
            seed, step, D, ref_step, st->scenes_done[0],
            st->scenes_done[1], st->fit_pairs, st->eval_pairs,
            st->depth_min, st->depth_max);
    if (fclose(f) != 0) return -1;
    return rename(tmp, path);
}

static int cache_state_read(const char *cdir, cache_state *st,
                            long long seed, long step, int D,
                            long ref_step) {
    char path[1400];
    cache_state_path(cdir, path, sizeof path);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    long long s_seed = 0;
    long s_step = -1, s_ref = -2;
    int s_D = 0, ok = 1;
    char key[64];
    st->scenes_done[0] = st->scenes_done[1] = 0;
    st->fit_pairs = st->eval_pairs = 0;
    st->depth_min = 1e30;
    st->depth_max = -1e30;
    char line[256];
    if (!fgets(line, sizeof line, f) || strcmp(line, "v1\n") != 0) ok = 0;
    while (ok && fgets(line, sizeof line, f)) {
        double dv;
        long lv;
        long long llv;
        if (sscanf(line, "%63s", key) != 1) { ok = 0; break; }
        if (strcmp(key, "seed") == 0) {
            if (sscanf(line, "%*s %lld", &llv) != 1) ok = 0;
            else s_seed = llv;
        } else if (strcmp(key, "depth_min") == 0) {
            if (sscanf(line, "%*s %lf", &dv) != 1) ok = 0;
            else st->depth_min = dv;
        } else if (strcmp(key, "depth_max") == 0) {
            if (sscanf(line, "%*s %lf", &dv) != 1) ok = 0;
            else st->depth_max = dv;
        } else if (sscanf(line, "%*s %ld", &lv) == 1) {
            if (strcmp(key, "step") == 0) s_step = lv;
            else if (strcmp(key, "ref_step") == 0) s_ref = lv;
            else if (strcmp(key, "D") == 0) s_D = (int)lv;
            else if (strcmp(key, "fit_scenes") == 0) st->scenes_done[0] = (int)lv;
            else if (strcmp(key, "eval_scenes") == 0) st->scenes_done[1] = (int)lv;
            else if (strcmp(key, "fit_pairs") == 0) st->fit_pairs = lv;
            else if (strcmp(key, "eval_pairs") == 0) st->eval_pairs = lv;
            else ok = 0;
        } else {
            ok = 0;
        }
    }
    fclose(f);
    if (!ok || s_seed != seed || s_step != step || s_D != D || s_ref != ref_step)
        return -1;
    return 0;
}

/* ---------------- driver ---------------- */

int jp_probe22_run(const char *run_dir, const char *split,
                   const char *ref_dir) {
    int split_id;
    if (strcmp(split, "train") == 0) split_id = JP_SPLIT_TRAIN;
    else if (strcmp(split, "val") == 0 || strcmp(split, "validation") == 0) split_id = JP_SPLIT_VAL;
    else if (strcmp(split, "test") == 0) split_id = JP_SPLIT_TEST;
    else {
        fprintf(stderr, "probe22: unknown split '%s'\n", split);
        return 2;
    }
    char manifest_path[1200], ckpt_path[1200], snap_path[1200];
    snprintf(manifest_path, sizeof manifest_path, "%s/manifest.json", run_dir);
    snprintf(ckpt_path, sizeof ckpt_path, "%s/checkpoint.bin", run_dir);
    snprintf(snap_path, sizeof snap_path, "%s/config_snapshot.conf", run_dir);

    char arm[16] = "", teacher_sha_manifest[65] = "", dataset_dir[1024] = "";
    long long training_seed_ll = 0;
    if (jp_manifest_get_str(manifest_path, "arm", arm, sizeof arm) != 0 ||
        jp_manifest_get_str(manifest_path, "teacher_sha256", teacher_sha_manifest,
                            sizeof teacher_sha_manifest) != 0 ||
        jp_manifest_get_str(manifest_path, "dataset_dir", dataset_dir,
                            sizeof dataset_dir) != 0 ||
        jp_manifest_get_ll(manifest_path, "training_seed", &training_seed_ll) != 0) {
        fprintf(stderr, "probe22: cannot read run manifest %s\n", manifest_path);
        return 2;
    }
    if (strcmp(arm, "B1") != 0) {
        fprintf(stderr, "probe22: arm '%s' not supported (B1 only)\n", arm);
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, snap_path) != 0) {
        fprintf(stderr, "probe22: cannot read config snapshot %s\n", snap_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    if (jp_run_ensure_dataset(&cfg, snap_path, dataset_dir) != 0) return 1;

    jp_checkpoint ck;
    if (jp_checkpoint_load(ckpt_path, &ck) != 0) {
        fprintf(stderr, "probe22: cannot load checkpoint %s\n", ckpt_path);
        return 2;
    }
    int D = ck.d_model, Q = ck.n_queries;

    /* Optional common-reference teacher (frozen step-1000
     * snapshot of the same seed and tier, per the freeze). */
    jp_checkpoint refck;
    int have_ref = 0;
    long ref_step = -1;
    char ref_teacher_sha[65] = "";
    if (ref_dir) {
        char rpath[1200];
        snprintf(rpath, sizeof rpath, "%s/checkpoint.bin", ref_dir);
        if (jp_checkpoint_load(rpath, &refck) != 0) {
            fprintf(stderr, "probe22: cannot load reference checkpoint %s\n",
                    rpath);
            return 2;
        }
        if (refck.d_model != D || refck.enc_n != ck.enc_n ||
            refck.training_seed != ck.training_seed) {
            fprintf(stderr, "probe22: reference checkpoint does not match "
                            "this run (seed, D or encoder size)\n");
            return 2;
        }
        have_ref = 1;
        ref_step = refck.step;
        jp_teacher_config rtcfg = { 0.99f, 0 };
        jp_teacher *rt = jp_teacher_create(&rtcfg);
        if (!rt || jp_teacher_init_from(rt, refck.teacher_w, refck.enc_n) != 0)
            return 1;
        jp_teacher_hash(rt, ref_teacher_sha);
        jp_teacher_destroy(rt);
    }

    jp_split_data eval_sd, train_sd;
    jp_truth_data eval_td, train_td;
    if (jp_run_load_split(&cfg, &dp, dataset_dir, split_id,
                          JP_RETINA_UNIFORM, &eval_sd) != 0 ||
        jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                          JP_RETINA_UNIFORM, &train_sd) != 0 ||
        jp_run_load_truth(&dp, dataset_dir, split_id, &eval_td) != 0 ||
        jp_run_load_truth(&dp, dataset_dir, JP_SPLIT_TRAIN, &train_td) != 0) {
        fprintf(stderr, "probe22: split loading failed\n");
        return 1;
    }
    int N = eval_sd.N;

    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    jp_encoder_config ecfg = { D, enc_layers, n_heads, N, (uint64_t)training_seed_ll };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    jp_encoder *teacher_enc = jp_encoder_create(&ecfg);
    jp_predictor_config pcfg = { D, pred_layers, n_heads, Q, N,
                                 (uint64_t)training_seed_ll + 7919u };
    jp_predictor *pred = jp_predictor_create(&pcfg);
    jp_encoder_config rcfg = { D, enc_layers, n_heads, N,
                               (uint64_t)training_seed_ll + 1000003u };
    jp_encoder *enc_r = jp_encoder_create(&rcfg);
    jp_predictor_config rpcfg = { D, pred_layers, n_heads, Q, N,
                                  (uint64_t)training_seed_ll + 1000003u + 7919u };
    jp_predictor *pred_r = jp_predictor_create(&rpcfg);
    jp_encoder *ref_enc = NULL;
    if (have_ref) {
        ref_enc = jp_encoder_create(&ecfg);
        if (!ref_enc || jp_encoder_set_weights(ref_enc, refck.teacher_w,
                                               refck.enc_n) != 0) {
            fprintf(stderr, "probe22: reference teacher shape mismatch\n");
            return 1;
        }
    }

    jp_query_grid grid;
    int grid_ok = jp_query_grid_build(&grid, Q) == 0;
    float *xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    float *ctx_lat = malloc(sizeof(float) * (size_t)N * D);
    float *rctx_lat = malloc(sizeof(float) * (size_t)N * D);
    float *rtgt_lat = malloc(sizeof(float) * (size_t)N * D);
    float *reft_lat = malloc(sizeof(float) * (size_t)N * D);
    float *pred_out = malloc(sizeof(float) * (size_t)Q * D);
    float *tgt_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *ctx_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *rpred = malloc(sizeof(float) * (size_t)Q * D);
    float *rctx_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *rtgt_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *ref_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    unsigned char *pmask = malloc((size_t)Q);
    unsigned char *ref_mask = malloc((size_t)Q);
    if (!enc || !teacher_enc || !pred || !enc_r || !pred_r || !grid_ok ||
        !xy_norm || !ctx_lat || !rctx_lat || !rtgt_lat || !reft_lat ||
        !pred_out || !tgt_pool || !ctx_pool || !rpred || !rctx_pool ||
        !rtgt_pool || !ref_pool || !meta || !pmask || !ref_mask) {
        fprintf(stderr, "probe22: allocation failure\n");
        return 1;
    }
    if (jp_encoder_set_weights(enc, ck.enc_w, ck.enc_n) != 0 ||
        jp_encoder_set_weights(teacher_enc, ck.teacher_w, ck.enc_n) != 0 ||
        jp_predictor_set_weights(pred, ck.pred_w, ck.pred_n) != 0) {
        fprintf(stderr, "probe22: checkpoint shape mismatch\n");
        return 1;
    }

    jp_teacher_config tcfg = { 0.99f, 0 };
    jp_teacher *teacher = jp_teacher_create(&tcfg);
    if (!teacher || jp_teacher_init_from(teacher, ck.teacher_w, ck.enc_n) != 0)
        return 1;
    char teacher_sha_before[65] = "";
    jp_teacher_hash(teacher, teacher_sha_before);

    rows22 fit[NSRC], ev[NSRC];
    memset(fit, 0, sizeof fit);
    memset(ev, 0, sizeof ev);
    for (int i = 0; i < NSRC; i++) {
        fit[i].d = ev[i].d = (i == SRC_META) ? JP_QUERY_META
                          : (i == SRC_COLOR) ? 3 : D + 2;
    }
    refrows rfit, rev;
    memset(&rfit, 0, sizeof rfit);
    memset(&rev, 0, sizeof rev);
    rfit.D = rev.D = D;
    int feat_dim = D + 2 > JP_QUERY_META ? D + 2 : JP_QUERY_META;
    float *feat = malloc(sizeof(float) * (size_t)feat_dim);
    if (!feat) return 1;

    double depth_min = 1e30, depth_max = -1e30;
    long fit_pairs = 0, eval_pairs = 0;
    int rc = 0;

    /* Resumable collection cache: preload any scenes a killed
     * earlier attempt already collected (see the cache section). */
    char cdir[1200];
    snprintf(cdir, sizeof cdir, "%s/probe22_cache_%s", run_dir,
             JP_SPLIT_NAMES[split_id]);
    cache_state cst;
    memset(&cst, 0, sizeof cst);
    cst.depth_min = 1e30;
    cst.depth_max = -1e30;
    int cache_ok = 0;
    if (cache_state_read(cdir, &cst, training_seed_ll, ck.step, D,
                         have_ref ? ref_step : -1) == 0 &&
        (cst.scenes_done[0] > 0 || cst.scenes_done[1] > 0)) {
        cache_ok = 1;
        for (int p = 0; p < 2 && cache_ok; p++) {
            rows22 *rows = p == 0 ? fit : ev;
            refrows *rrows = p == 0 ? &rfit : &rev;
            if (cst.scenes_done[p] <= 0) continue;
            for (int src = 0; src < NSRC && cache_ok; src++) {
                char rp[1400];
                snprintf(rp, sizeof rp, "%s/%s_%s.bin", cdir,
                         p == 0 ? "fit" : "eval", SRC_NAMES[src]);
                if (cache_load_rows(rp, &rows[src],
                                    cst.scenes_done[p]) != 0)
                    cache_ok = 0;
            }
            if (cache_ok && have_ref) {
                char rp[1400];
                snprintf(rp, sizeof rp, "%s/%s_ref.bin", cdir,
                         p == 0 ? "fit" : "eval");
                if (cache_load_ref(rp, rrows, rows[0].n) != 0)
                    cache_ok = 0;
            }
            if (cache_ok) {
                for (int src = 1; src < NSRC; src++)
                    if (rows[src].n != rows[0].n) cache_ok = 0;
                if (have_ref && rrows->n != rows[0].n) cache_ok = 0;
            }
            if (cache_ok) {
                /* Truncate each file to exactly the loaded rows:
                 * a kill between a scene's row flush and its
                 * state write can leave one extra scene in the
                 * file, and appends must not duplicate it. */
                for (int src = 0; src < NSRC; src++) {
                    char rp[1400];
                    snprintf(rp, sizeof rp, "%s/%s_%s.bin", cdir,
                             p == 0 ? "fit" : "eval", SRC_NAMES[src]);
                    long rec = (long)rows[src].d * 4 + 14;
                    if (truncate(rp, rows[src].n * rec) != 0)
                        fprintf(stderr, "probe22: cache truncate "
                                        "failed for %s\n", rp);
                }
                if (have_ref) {
                    char rp[1400];
                    snprintf(rp, sizeof rp, "%s/%s_ref.bin", cdir,
                             p == 0 ? "fit" : "eval");
                    long rec = (long)D * 4 + 1;
                    if (truncate(rp, rrows->n * rec) != 0)
                        fprintf(stderr, "probe22: cache truncate "
                                        "failed for %s\n", rp);
                }
            }
        }
        if (cache_ok) {
            depth_min = cst.depth_min;
            depth_max = cst.depth_max;
            fit_pairs = cst.fit_pairs;
            eval_pairs = cst.eval_pairs;
            fprintf(stderr, "probe22: cache resume (fit scenes %d, "
                            "eval scenes %d)\n",
                    cst.scenes_done[0], cst.scenes_done[1]);
            fflush(stderr);
        }
    }
    if (!cache_ok) {
        memset(&cst, 0, sizeof cst);
        cst.depth_min = 1e30;
        cst.depth_max = -1e30;
        for (int i = 0; i < NSRC; i++) {
            rows22_reset(&fit[i]);
            rows22_reset(&ev[i]);
        }
        refrows_free(&rfit);
        refrows_free(&rev);
        rfit.D = rev.D = D;
        depth_min = 1e30;
        depth_max = -1e30;
        fit_pairs = eval_pairs = 0;
        /* A discarded cache must not be appended to: remove any
         * stale files so fresh collection starts from empty. */
        for (int p = 0; p < 2; p++) {
            for (int src = 0; src < NSRC; src++) {
                char rp[1400];
                snprintf(rp, sizeof rp, "%s/%s_%s.bin", cdir,
                         p == 0 ? "fit" : "eval", SRC_NAMES[src]);
                remove(rp);
            }
            char rp[1400];
            snprintf(rp, sizeof rp, "%s/%s_ref.bin", cdir,
                     p == 0 ? "fit" : "eval");
            remove(rp);
        }
        char sp[1400];
        cache_state_path(cdir, sp, sizeof sp);
        remove(sp);
    }
    if (jp_run_mkdir_p(cdir) != 0) return 1;

    for (int pass = 0; pass < 2 && rc == 0; pass++) {
        const jp_split_data *sd = pass == 0 ? &train_sd : &eval_sd;
        const jp_truth_data *td = pass == 0 ? &train_td : &eval_td;
        int sd_split = pass == 0 ? JP_SPLIT_TRAIN : split_id;
        rows22 *rows = pass == 0 ? fit : ev;
        refrows *rrows = pass == 0 ? &rfit : &rev;
        for (int s = 0; s < sd->n_scenes && rc == 0; s++) {
            if (s < cst.scenes_done[pass]) continue;
            rows22 tmp[NSRC];
            refrows tref;
            memset(tmp, 0, sizeof tmp);
            memset(&tref, 0, sizeof tref);
            tref.D = D;
            for (int i = 0; i < NSRC; i++) tmp[i].d = rows[i].d;
            jp_scene sc;
            jp_scene_generate(&sc, jp_dataset_scene_seed(&dp, sd_split, s));
            for (int t = 0; t + 1 < sd->T && rc == 0; t++) {
                if (jp_run_pair_predict(enc, pred, teacher_enc, sd, s, t, t + 1,
                                        &grid, &cfg, &dp, D, ctx_lat, pred_out,
                                        tgt_pool, pmask) != 0) { rc = 1; break; }
                jp_pool_targets(ctx_lat, jp_split_xy(sd, s, t),
                                jp_split_valid(sd, s, t), N, D, &grid,
                                sd->W, sd->H, ctx_pool, pmask);
                jp_run_xy_normalized(sd, s, t, xy_norm);
                if (jp_encoder_forward(enc_r, jp_split_rgb(sd, s, t), xy_norm,
                                       jp_split_ray(sd, s, t),
                                       jp_split_valid(sd, s, t), N,
                                       rctx_lat) != 0) { rc = 1; break; }
                jp_pool_targets(rctx_lat, jp_split_xy(sd, s, t),
                                jp_split_valid(sd, s, t), N, D, &grid,
                                sd->W, sd->H, rctx_pool, pmask);
                jp_query_grid_meta(&grid, &cfg, &dp, t + 1, meta);
                if (jp_predictor_forward(pred_r, rctx_lat,
                                         jp_split_valid(sd, s, t), N, meta, Q,
                                         rpred) != 0) { rc = 1; break; }
                jp_run_xy_normalized(sd, s, t + 1, xy_norm);
                if (jp_encoder_forward(enc_r, jp_split_rgb(sd, s, t + 1),
                                       xy_norm, jp_split_ray(sd, s, t + 1),
                                       jp_split_valid(sd, s, t + 1), N,
                                       rtgt_lat) != 0) { rc = 1; break; }
                jp_pool_targets(rtgt_lat, jp_split_xy(sd, s, t + 1),
                                jp_split_valid(sd, s, t + 1), N, D, &grid,
                                sd->W, sd->H, rtgt_pool, pmask);
                if (have_ref) {
                    if (jp_encoder_forward(ref_enc, jp_split_rgb(sd, s, t + 1),
                                           xy_norm, jp_split_ray(sd, s, t + 1),
                                           jp_split_valid(sd, s, t + 1), N,
                                           reft_lat) != 0) { rc = 1; break; }
                    jp_pool_targets(reft_lat, jp_split_xy(sd, s, t + 1),
                                    jp_split_valid(sd, s, t + 1), N, D, &grid,
                                    sd->W, sd->H, ref_pool, ref_mask);
                }
                const float *lat[NSRC];
                lat[SRC_PRED] = pred_out;
                lat[SRC_CTX] = ctx_pool;
                lat[SRC_TGT] = tgt_pool;
                lat[SRC_RPRED] = rpred;
                lat[SRC_RCTX] = rctx_pool;
                lat[SRC_RTGT] = rtgt_pool;
                lat[SRC_META] = meta;
                for (int q = 0; q < Q; q++) {
                    float dlabel = 0.0f, ilabel = 0.0f;
                    int okd = jp_probe21_cell_depth(td, s, t + 1, q, grid.g,
                                                    &dlabel);
                    int itype = 0;
                    int oki = jp_probe21_cell_identity(td, &sc, s, t + 1, q,
                                                       grid.g, &itype, NULL,
                                                       NULL);
                    if (oki) ilabel = (float)itype;
                    if (okd && pass == 0) {
                        if (dlabel < depth_min) depth_min = dlabel;
                        if (dlabel > depth_max) depth_max = dlabel;
                    }
                    for (int src = 0; src < NSRC; src++) {
                        if (src == SRC_COLOR) continue;
                        if (src == SRC_META) {
                            if (rows22_push(&tmp[src],
                                            meta + (size_t)q * JP_QUERY_META,
                                            dlabel, okd, ilabel, oki, s) != 0)
                                rc = 1;
                        } else {
                            const float *vec = lat[src] + (size_t)q * D;
                            for (int d = 0; d < D; d++) feat[d] = vec[d];
                            feat[D] = grid.center_norm[(size_t)q * 2 + 0];
                            feat[D + 1] = grid.center_norm[(size_t)q * 2 + 1];
                            if (rows22_push(&tmp[src], feat, dlabel, okd,
                                            ilabel, oki, s) != 0)
                                rc = 1;
                        }
                    }
                    float crgb[3];
                    int cok = cell_color(sd, s, t + 1, q, &grid, crgb);
                    if (rows22_push(&tmp[SRC_COLOR], crgb, dlabel, okd && cok,
                                    ilabel, oki && cok, s) != 0)
                        rc = 1;
                    if (have_ref) {
                        if (refrows_push(&tref, ref_pool + (size_t)q * D,
                                         ref_mask[q]) != 0)
                            rc = 1;
                    }
                }
            }
            /* Merge the scene into the run's rows and flush it
             * to the cache before moving on. */
            if (rc == 0) {
                for (int src = 0; src < NSRC && rc == 0; src++) {
                    char rp[1400];
                    snprintf(rp, sizeof rp, "%s/%s_%s.bin", cdir,
                             pass == 0 ? "fit" : "eval", SRC_NAMES[src]);
                    if (rows22_append(&rows[src], &tmp[src]) != 0 ||
                        cache_write_rows(rp, &tmp[src]) != 0)
                        rc = 1;
                }
                if (rc == 0 && have_ref) {
                    char rp[1400];
                    snprintf(rp, sizeof rp, "%s/%s_ref.bin", cdir,
                             pass == 0 ? "fit" : "eval");
                    if (refrows_append(rrows, &tref) != 0 ||
                        cache_write_ref(rp, &tref) != 0)
                        rc = 1;
                }
                if (rc == 0) {
                    if (pass == 0) fit_pairs += sd->T - 1;
                    else eval_pairs += sd->T - 1;
                    cst.scenes_done[pass] = s + 1;
                    cst.fit_pairs = fit_pairs;
                    cst.eval_pairs = eval_pairs;
                    cst.depth_min = depth_min;
                    cst.depth_max = depth_max;
                    if (cache_state_write(cdir, &cst, training_seed_ll,
                                          ck.step, D,
                                          have_ref ? ref_step : -1) != 0)
                        rc = 1;
                }
            }
            for (int i = 0; i < NSRC; i++) rows22_free(&tmp[i]);
            refrows_free(&tref);
            fprintf(stderr, "probe22: pass %d scene %d/%d done\n",
                    pass, s + 1, sd->n_scenes);
            fflush(stderr);
        }
    }
    if (rc != 0) {
        fprintf(stderr, "probe22: collection failed\n");
        return 1;
    }
    double depth_range = depth_max > depth_min ? depth_max - depth_min : 1.0;
    if (have_ref && (rfit.n != fit[SRC_CTX].n || rev.n != ev[SRC_CTX].n)) {
        fprintf(stderr, "probe22: reference row misalignment\n");
        return 1;
    }

    /* Fit and evaluate the probes, source by source (probe21's
     * protocol, unchanged), collecting per-scene statistics on
     * the evaluation pass for the bootstrap. */
    src_result res[NSRC];
    memset(res, 0, sizeof res);
    const double lambda = 1e-3;
    int n_ev_scenes = eval_sd.n_scenes;
    double *sc_dsum = calloc((size_t)NSRC * n_ev_scenes, sizeof(double));
    long *sc_dn = calloc((size_t)NSRC * n_ev_scenes, sizeof(long));
    long *sc_ic = calloc((size_t)NSRC * n_ev_scenes, sizeof(long));
    long *sc_in = calloc((size_t)NSRC * n_ev_scenes, sizeof(long));
    if (!sc_dsum || !sc_dn || !sc_ic || !sc_in) return 1;
    for (int src = 0; src < NSRC; src++) {
        jp_probe_config pc = { fit[src].d, 0, 0, 0 };
        jp_probe *pd = jp_probe_create(&pc);
        jp_probe *pi = jp_probe_create(&pc);
        if (!pd || !pi ||
            jp_probe_fit(pd, fit[src].X, fit[src].yd, fit[src].okd,
                         fit[src].n, lambda) != 0 ||
            jp_probe_fit(pi, fit[src].X, fit[src].yi, fit[src].oki,
                         fit[src].n, lambda) != 0) {
            fprintf(stderr, "probe22: probe fit failed for %s\n",
                    SRC_NAMES[src]);
            return 1;
        }
        double tot = 0.0;
        long cnt = 0;
        for (long i = 0; i < ev[src].n; i++) {
            if (!ev[src].okd[i]) continue;
            double e = fabs((double)jp_probe_predict(pd, ev[src].X +
                                                     (size_t)i * ev[src].d)
                            - ev[src].yd[i]);
            tot += e;
            cnt++;
            int s = ev[src].scene[i];
            sc_dsum[(size_t)src * n_ev_scenes + s] += e;
            sc_dn[(size_t)src * n_ev_scenes + s]++;
        }
        res[src].depth_mae = cnt ? tot / (double)cnt : 0.0;
        long n_i = 0, n1 = 0;
        jp_probe21_class_metrics(pi, ev[src].X, ev[src].yi, ev[src].oki,
                                 ev[src].n, ev[src].d, &res[src].id_acc,
                                 &res[src].id_bal, &res[src].id_r0,
                                 &res[src].id_r1, &n_i, &n1);
        res[src].ev_i = n_i;
        res[src].ev_i_n1 = n1;
        res[src].id_majority = n_i ? (double)(n1 > n_i - n1 ? n1 : n_i - n1)
                                     / (double)n_i : 0.0;
        for (long i = 0; i < ev[src].n; i++) {
            if (!ev[src].oki[i]) continue;
            int truth = ev[src].yi[i] > 0.5f ? 1 : 0;
            int guess = jp_probe_predict(pi, ev[src].X +
                                         (size_t)i * ev[src].d) >= 0.5f ? 1 : 0;
            int s = ev[src].scene[i];
            sc_in[(size_t)src * n_ev_scenes + s]++;
            if (guess == truth) sc_ic[(size_t)src * n_ev_scenes + s]++;
        }
        long fd = 0, fi = 0, ed = 0;
        for (long i = 0; i < fit[src].n; i++) {
            if (fit[src].okd[i]) fd++;
            if (fit[src].oki[i]) fi++;
        }
        for (long i = 0; i < ev[src].n; i++)
            if (ev[src].okd[i]) ed++;
        res[src].fit_d = fd;
        res[src].fit_i = fi;
        res[src].ev_d = ed;
        jp_probe_destroy(pd);
        jp_probe_destroy(pi);
    }

    /* Per-scene CSV (the bootstrap's input). */
    {
        char csv_path[1200];
        snprintf(csv_path, sizeof csv_path, "%s/probe22_scenes_%s.csv",
                 run_dir, split);
        FILE *f = fopen(csv_path, "wb");
        if (!f) return 1;
        fprintf(f, "source,scene,depth_abserr_sum,depth_n,id_correct,id_n\n");
        for (int src = 0; src < NSRC; src++)
            for (int s = 0; s < n_ev_scenes; s++)
                fprintf(f, "%s,%d,%.9g,%ld,%ld,%ld\n", SRC_NAMES[src], s,
                        sc_dsum[(size_t)src * n_ev_scenes + s],
                        sc_dn[(size_t)src * n_ev_scenes + s],
                        sc_ic[(size_t)src * n_ev_scenes + s],
                        sc_in[(size_t)src * n_ev_scenes + s]);
        fclose(f);
    }

    /* Common-reference readout (frozen settings; see header). */
    align_result ares[NSRC];
    memset(ares, 0, sizeof ares);
    if (have_ref) {
        int d = D + 2;
        double *W = malloc(sizeof(double) * (size_t)d * D);
        double *fmean = malloc(sizeof(double) * (size_t)d);
        double *fscale = malloc(sizeof(double) * (size_t)d);
        double *ymean = malloc(sizeof(double) * (size_t)D);
        double *out = malloc(sizeof(double) * (size_t)D);
        if (!W || !fmean || !fscale || !ymean || !out) return 1;
        /* Reference target variance on fitted rows (normalizer). */
        double var_sum = 0.0;
        {
            double *yv = calloc((size_t)D, sizeof(double));
            if (!yv) return 1;
            for (int k = 0; k < D; k++) {
                double mu = 0.0;
                long m = 0;
                for (long i = 0; i < rfit.n; i++) {
                    if (!rfit.ok[i]) continue;
                    mu += rfit.Y[(size_t)i * D + k];
                    m++;
                }
                mu = m ? mu / (double)m : 0.0;
                double v = 0.0;
                for (long i = 0; i < rfit.n; i++) {
                    if (!rfit.ok[i]) continue;
                    double e = rfit.Y[(size_t)i * D + k] - mu;
                    v += e * e;
                }
                yv[k] = m ? v / (double)m : 0.0;
                var_sum += yv[k];
            }
            free(yv);
        }
        double ref_var = var_sum / (double)D;
        static const int LAT_SRC[6] = { SRC_PRED, SRC_CTX, SRC_TGT,
                                        SRC_RPRED, SRC_RCTX, SRC_RTGT };
        for (int li = 0; li < 6; li++) {
            int src = LAT_SRC[li];
            if (jp_ridge_multi_fit(fit[src].X, rfit.Y, rfit.ok, rfit.n,
                                d, D, lambda, W, fmean, fscale, ymean) != 0) {
                fprintf(stderr, "probe22: alignment fit failed for %s\n",
                        SRC_NAMES[src]);
                return 1;
            }
            double tot = 0.0;
            long cnt = 0, fcnt = 0;
            for (long i = 0; i < rfit.n; i++) if (rfit.ok[i]) fcnt++;
            for (long i = 0; i < rev.n; i++) {
                if (!rev.ok[i]) continue;
                jp_ridge_multi_predict(W, fmean, fscale, ymean,
                                    ev[src].X + (size_t)i * d, d, D, out);
                double e2 = 0.0;
                for (int k = 0; k < D; k++) {
                    double e = out[k] - rev.Y[(size_t)i * D + k];
                    e2 += e * e;
                }
                tot += e2 / (double)D;
                cnt++;
            }
            ares[src].mse = cnt ? tot / (double)cnt : 0.0;
            ares[src].mse_norm = ref_var > 0 ? ares[src].mse / ref_var : 0.0;
            ares[src].fit_rows = fcnt;
            ares[src].eval_rows = cnt;
            ares[src].ran = 1;
        }
        free(W); free(fmean); free(fscale); free(ymean); free(out);
    }

    char teacher_sha_after[65] = "";
    jp_teacher_hash(teacher, teacher_sha_after);
    int hash_match = strcmp(teacher_sha_before, teacher_sha_manifest) == 0 &&
                     strcmp(teacher_sha_after, teacher_sha_manifest) == 0;

    /* JSON artifact (sorted keys, per the house writer). */
    {
        char out_path[1200];
        snprintf(out_path, sizeof out_path, "%s/probe22_%s.json", run_dir, split);
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        if (have_ref) {
            jp_jw_key_obj_begin(&w, "alignment");
            jp_jw_key_int(&w, "eval_rows", ares[SRC_CTX].eval_rows);
            jp_jw_key_int(&w, "fit_rows", ares[SRC_CTX].fit_rows);
            jp_jw_key_int(&w, "ref_step", ref_step);
            jp_jw_key_str(&w, "ref_teacher_sha256", ref_teacher_sha);
            jp_jw_key_obj_begin(&w, "sources");
            for (int oi = 0; oi < 6; oi++) {
                int src = ALIGN_ORDER[oi];
                jp_jw_key_obj_begin(&w, SRC_NAMES[src]);
                jp_jw_key_double(&w, "mse", ares[src].mse);
                jp_jw_key_double(&w, "mse_norm", ares[src].mse_norm);
                jp_jw_obj_end(&w);
            }
            jp_jw_obj_end(&w);
            jp_jw_obj_end(&w);
        } else {
            jp_jw_key_null(&w, "alignment");
        }
        jp_jw_key_str(&w, "arm", arm);
        jp_jw_key_double(&w, "depth_range", depth_range);
        jp_jw_key_int(&w, "eval_pairs", eval_pairs);
        jp_jw_key_str(&w, "eval_split", JP_SPLIT_NAMES[split_id]);
        jp_jw_key_int(&w, "fit_pairs", fit_pairs);
        jp_jw_key_obj_begin(&w, "sources");
        for (int oi = 0; oi < NSRC; oi++) {
            int src = SRC_JSON_ORDER[oi];
            jp_jw_key_obj_begin(&w, SRC_NAMES[src]);
            jp_jw_key_double(&w, "depth_mae", res[src].depth_mae);
            jp_jw_key_double(&w, "depth_mae_norm",
                             res[src].depth_mae / depth_range);
            jp_jw_key_int(&w, "eval_rows_depth", res[src].ev_d);
            jp_jw_key_int(&w, "eval_rows_identity", res[src].ev_i);
            jp_jw_key_int(&w, "fit_rows_depth", res[src].fit_d);
            jp_jw_key_int(&w, "fit_rows_identity", res[src].fit_i);
            jp_jw_key_double(&w, "id_accuracy", res[src].id_acc);
            jp_jw_key_double(&w, "id_balanced_accuracy", res[src].id_bal);
            jp_jw_key_double(&w, "id_majority_rate", res[src].id_majority);
            jp_jw_key_double(&w, "id_recall_box", res[src].id_r1);
            jp_jw_key_double(&w, "id_recall_sphere", res[src].id_r0);
            jp_jw_obj_end(&w);
        }
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "teacher_hash_after", teacher_sha_after);
        jp_jw_key_str(&w, "teacher_hash_before", teacher_sha_before);
        jp_jw_key_str(&w, "teacher_hash_manifest", teacher_sha_manifest);
        jp_jw_key_bool(&w, "teacher_hash_match", hash_match);
        jp_jw_key_int(&w, "training_seed", training_seed_ll);
        jp_jw_obj_end(&w);
        if (w.error) { jp_jw_free(&w); return 1; }
        if (jp_run_write_file(out_path, w.buf, w.len) != 0) {
            jp_jw_free(&w);
            return 1;
        }
        jp_jw_free(&w);
    }

    printf("probe22 %s on %s (seed %lld, step %ld): depth range %.2f, "
           "teacher hash match: %s\n", arm, JP_SPLIT_NAMES[split_id],
           training_seed_ll, ck.step, depth_range,
           hash_match ? "yes" : "NO");
    printf("  source      depth MAE (norm)   id acc   id bal-acc  (majority %.4f)\n",
           res[SRC_PRED].id_majority);
    for (int src = 0; src < NSRC; src++)
        printf("  %-10s  %.4f (%.4f)      %.4f   %.4f\n", SRC_NAMES[src],
               res[src].depth_mae, res[src].depth_mae / depth_range,
               res[src].id_acc, res[src].id_bal);
    if (have_ref) {
        printf("  alignment to step-%ld teacher (norm MSE; 1.0 = constant):\n",
               ref_step);
        for (int li = 0; li < 6; li++) {
            static const int LO[6] = { SRC_PRED, SRC_CTX, SRC_TGT,
                                       SRC_RPRED, SRC_RCTX, SRC_RTGT };
            int src = LO[li];
            printf("    %-10s  %.6f\n", SRC_NAMES[src], ares[src].mse_norm);
        }
    }

    for (int i = 0; i < NSRC; i++) {
        rows22_free(&fit[i]);
        rows22_free(&ev[i]);
    }
    refrows_free(&rfit);
    refrows_free(&rev);
    free(sc_dsum); free(sc_dn); free(sc_ic); free(sc_in);
    free(feat);
    free(xy_norm); free(ctx_lat); free(rctx_lat); free(rtgt_lat);
    free(reft_lat); free(pred_out); free(tgt_pool); free(ctx_pool);
    free(rpred); free(rctx_pool); free(rtgt_pool); free(ref_pool);
    free(meta); free(pmask); free(ref_mask);
    jp_query_grid_free(&grid);
    jp_teacher_destroy(teacher);
    if (ref_enc) jp_encoder_destroy(ref_enc);
    jp_predictor_destroy(pred_r);
    jp_encoder_destroy(enc_r);
    jp_predictor_destroy(pred);
    jp_encoder_destroy(teacher_enc);
    jp_encoder_destroy(enc);
    jp_checkpoint_free(&ck);
    if (have_ref) jp_checkpoint_free(&refck);
    jp_run_truth_free(&train_td);
    jp_run_truth_free(&eval_td);
    jp_run_split_free(&train_sd);
    jp_run_split_free(&eval_sd);
    return hash_match ? 0 : 1;
}
