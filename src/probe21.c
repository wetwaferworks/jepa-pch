/* probe21.c ... gate G2.1 diagnostic driver. See probe21.h for
 * the design. Modeled on evaluate.c's probe stage; the latent
 * losses and diagnostics of a run remain evaluate's job. This
 * driver only measures frozen representations, and it opens
 * ground truth (eval/truth.bin, regenerated scene state) solely
 * to build probe labels. */
#include "probe21.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "jsonw.h"
#include "predictor.h"
#include "render.h"   /* JP_FAR_PLANE */
#include "retina.h"
#include "teacher.h"

/* ---------------- labels (evaluation side only) ---------------- */

int jp_probe21_cell_depth(const jp_truth_data *td, int s, int t, int q,
                          int g, float *label) {
    int W = td->W, H = td->H;
    int cx = q % g, cy = q / g;
    int x0 = cx * W / g, x1 = (cx + 1) * W / g;
    int y0 = cy * H / g, y1 = (cy + 1) * H / g;
    const float *depth = td->depth + ((size_t)s * td->T + t) * (size_t)H * W;
    const unsigned char *ids = td->ids + ((size_t)s * td->T + t) * (size_t)H * W;
    double sum = 0.0;
    long cnt = 0;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            size_t i = (size_t)y * W + x;
            if (ids[i] != 0 && depth[i] < JP_FAR_PLANE - 1.0f) {
                sum += depth[i];
                cnt++;
            }
        }
    if (cnt == 0) return 0;
    *label = (float)(sum / (double)cnt);
    return 1;
}

int jp_probe21_cell_identity(const jp_truth_data *td, const jp_scene *sc,
                             int s, int t, int q, int g,
                             int *type_out, int *id_out, float *share_out) {
    int W = td->W, H = td->H;
    int cx = q % g, cy = q / g;
    int x0 = cx * W / g, x1 = (cx + 1) * W / g;
    int y0 = cy * H / g, y1 = (cy + 1) * H / g;
    const unsigned char *ids = td->ids + ((size_t)s * td->T + t) * (size_t)H * W;
    long counts[JP_SCENE_MAX_OBJECTS + 1];
    memset(counts, 0, sizeof counts);
    long fg = 0;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            unsigned char id = ids[(size_t)y * W + x];
            if (id >= 1 && id <= JP_SCENE_MAX_OBJECTS &&
                id <= sc->n_objects) {
                counts[id]++;
                fg++;
            }
        }
    if (fg == 0) return 0;
    int best = 1;
    for (int id = 2; id <= sc->n_objects; id++)
        if (counts[id] > counts[best]) best = id;   /* ties: lowest id */
    *type_out = sc->objects[best - 1].type;
    if (id_out) *id_out = best;
    if (share_out) *share_out = (float)((double)counts[best] / (double)fg);
    return 1;
}

void jp_probe21_class_metrics(const jp_probe *p, const float *X,
                              const float *y, const unsigned char *ok,
                              long n, int stride,
                              double *acc_out, double *bal_out,
                              double *recall0_out, double *recall1_out,
                              long *n_out, long *n1_out) {
    long cnt = 0, cnt1 = 0, correct = 0, tp = 0, tn = 0;
    for (long i = 0; i < n; i++) {
        if (ok && !ok[i]) continue;
        int truth = y[i] > 0.5f ? 1 : 0;
        int guess = jp_probe_predict(p, X + (size_t)i * stride) >= 0.5f ? 1 : 0;
        cnt++;
        if (truth) cnt1++;
        if (guess == truth) correct++;
        if (truth && guess) tp++;
        if (!truth && !guess) tn++;
    }
    long cnt0 = cnt - cnt1;
    double r1 = cnt1 ? (double)tp / (double)cnt1 : 0.0;
    double r0 = cnt0 ? (double)tn / (double)cnt0 : 0.0;
    if (acc_out) *acc_out = cnt ? (double)correct / (double)cnt : 0.0;
    if (bal_out) *bal_out = 0.5 * (r0 + r1);
    if (recall0_out) *recall0_out = r0;
    if (recall1_out) *recall1_out = r1;
    if (n_out) *n_out = cnt;
    if (n1_out) *n1_out = cnt1;
}

/* ---------------- probe row sets ---------------- */

typedef struct {
    float *X, *yd, *yi;
    unsigned char *okd, *oki;
    long n, cap;
    int d;
} rows21;

static int rows21_push(rows21 *r, const float *feat, float yd, int okd,
                       float yi, int oki) {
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
        r->cap = ncap;
    }
    memcpy(r->X + (size_t)r->n * r->d, feat, sizeof(float) * (size_t)r->d);
    r->yd[r->n] = yd;
    r->yi[r->n] = yi;
    r->okd[r->n] = okd ? 1 : 0;
    r->oki[r->n] = oki ? 1 : 0;
    r->n++;
    return 0;
}

static void rows21_free(rows21 *r) {
    free(r->X); free(r->yd); free(r->yi); free(r->okd); free(r->oki);
    memset(r, 0, sizeof *r);
}

/* ---------------- sources ---------------- */

enum {
    SRC_PRED = 0, SRC_CTX, SRC_TGT,
    SRC_RPRED, SRC_RCTX, SRC_RTGT,
    SRC_META, SRC_COLOR, NSRC
};
static const char *const SRC_NAMES[NSRC] = {
    "pred", "ctx", "tgt", "rand_pred", "rand_ctx", "rand_tgt",
    "meta", "color"
};
/* JSON emission order (the house writer enforces sorted keys). */
static const int SRC_JSON_ORDER[NSRC] = {
    SRC_COLOR, SRC_CTX, SRC_META, SRC_PRED,
    SRC_RCTX, SRC_RPRED, SRC_RTGT, SRC_TGT
};

typedef struct {
    double depth_mae, id_acc, id_bal, id_majority, id_r0, id_r1;
    long fit_d, fit_i, ev_d, ev_i, ev_i_n1;
} src_result;

/* Per-cell mean RGB of one frame's valid tokens (the color
 * control). Returns 1 if at least one valid token fell in cell q. */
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

int jp_probe21_run(const char *run_dir, const char *split) {
    int split_id;
    if (strcmp(split, "train") == 0) split_id = JP_SPLIT_TRAIN;
    else if (strcmp(split, "val") == 0 || strcmp(split, "validation") == 0) split_id = JP_SPLIT_VAL;
    else if (strcmp(split, "test") == 0) split_id = JP_SPLIT_TEST;
    else {
        fprintf(stderr, "probe21: unknown split '%s'\n", split);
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
        fprintf(stderr, "probe21: cannot read run manifest %s\n", manifest_path);
        return 2;
    }
    if (strcmp(arm, "B1") != 0) {
        fprintf(stderr, "probe21: arm '%s' not supported (B1 only; a B0 "
                        "run's pooled targets are this diagnostic's "
                        "rand_tgt construction)\n", arm);
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, snap_path) != 0) {
        fprintf(stderr, "probe21: cannot read config snapshot %s\n", snap_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    if (jp_run_ensure_dataset(&cfg, snap_path, dataset_dir) != 0) return 1;

    jp_checkpoint ck;
    if (jp_checkpoint_load(ckpt_path, &ck) != 0) {
        fprintf(stderr, "probe21: cannot load checkpoint %s\n", ckpt_path);
        return 2;
    }
    int D = ck.d_model, Q = ck.n_queries;

    jp_split_data eval_sd, train_sd;
    jp_truth_data eval_td, train_td;
    if (jp_run_load_split(&cfg, &dp, dataset_dir, split_id,
                          JP_RETINA_UNIFORM, &eval_sd) != 0 ||
        jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                          JP_RETINA_UNIFORM, &train_sd) != 0 ||
        jp_run_load_truth(&dp, dataset_dir, split_id, &eval_td) != 0 ||
        jp_run_load_truth(&dp, dataset_dir, JP_SPLIT_TRAIN, &train_td) != 0) {
        fprintf(stderr, "probe21: split loading failed\n");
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
    /* Matched untrained control: G2's exact seed offsets. */
    jp_encoder_config rcfg = { D, enc_layers, n_heads, N,
                               (uint64_t)training_seed_ll + 1000003u };
    jp_encoder *enc_r = jp_encoder_create(&rcfg);
    jp_predictor_config rpcfg = { D, pred_layers, n_heads, Q, N,
                                  (uint64_t)training_seed_ll + 1000003u + 7919u };
    jp_predictor *pred_r = jp_predictor_create(&rpcfg);

    jp_query_grid grid;
    int grid_ok = jp_query_grid_build(&grid, Q) == 0;
    float *xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    float *ctx_lat = malloc(sizeof(float) * (size_t)N * D);
    float *rctx_lat = malloc(sizeof(float) * (size_t)N * D);
    float *rtgt_lat = malloc(sizeof(float) * (size_t)N * D);
    float *pred_out = malloc(sizeof(float) * (size_t)Q * D);
    float *tgt_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *ctx_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *rpred = malloc(sizeof(float) * (size_t)Q * D);
    float *rctx_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *rtgt_pool = malloc(sizeof(float) * (size_t)Q * D);
    float *meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    unsigned char *pmask = malloc((size_t)Q);
    if (!enc || !teacher_enc || !pred || !enc_r || !pred_r || !grid_ok ||
        !xy_norm || !ctx_lat || !rctx_lat || !rtgt_lat || !pred_out ||
        !tgt_pool || !ctx_pool || !rpred || !rctx_pool || !rtgt_pool ||
        !meta || !pmask) {
        fprintf(stderr, "probe21: allocation failure\n");
        return 1;
    }
    if (jp_encoder_set_weights(enc, ck.enc_w, ck.enc_n) != 0 ||
        jp_encoder_set_weights(teacher_enc, ck.teacher_w, ck.enc_n) != 0 ||
        jp_predictor_set_weights(pred, ck.pred_w, ck.pred_n) != 0) {
        fprintf(stderr, "probe21: checkpoint shape mismatch\n");
        return 1;
    }

    /* Teacher freeze verification, before (evaluate's discipline). */
    jp_teacher_config tcfg = { 0.99f, 0 };
    jp_teacher *teacher = jp_teacher_create(&tcfg);
    if (!teacher || jp_teacher_init_from(teacher, ck.teacher_w, ck.enc_n) != 0)
        return 1;
    char teacher_sha_before[65] = "";
    jp_teacher_hash(teacher, teacher_sha_before);

    rows21 fit[NSRC], ev[NSRC];
    memset(fit, 0, sizeof fit);
    memset(ev, 0, sizeof ev);
    for (int i = 0; i < NSRC; i++) {
        fit[i].d = ev[i].d = (i == SRC_META) ? JP_QUERY_META
                          : (i == SRC_COLOR) ? 3 : D + 2;
    }
    int feat_dim = D + 2 > JP_QUERY_META ? D + 2 : JP_QUERY_META;
    float *feat = malloc(sizeof(float) * (size_t)feat_dim);
    if (!feat) return 1;

    double depth_min = 1e30, depth_max = -1e30;
    long fit_pairs = 0, eval_pairs = 0;
    int rc = 0;
    /* Two passes: fit rows from TRAIN, eval rows from the
     * requested split; the depth range is fixed from the train
     * labels during pass 0 (G2's protocol, unchanged). */
    for (int pass = 0; pass < 2 && rc == 0; pass++) {
        const jp_split_data *sd = pass == 0 ? &train_sd : &eval_sd;
        const jp_truth_data *td = pass == 0 ? &train_td : &eval_td;
        int sd_split = pass == 0 ? JP_SPLIT_TRAIN : split_id;
        rows21 *rows = pass == 0 ? fit : ev;
        for (int s = 0; s < sd->n_scenes && rc == 0; s++) {
            jp_scene sc;
            jp_scene_generate(&sc, jp_dataset_scene_seed(&dp, sd_split, s));
            for (int t = 0; t + 1 < sd->T && rc == 0; t++) {
                /* Trained: one shared forward triple. */
                if (jp_run_pair_predict(enc, pred, teacher_enc, sd, s, t, t + 1,
                                        &grid, &cfg, &dp, D, ctx_lat, pred_out,
                                        tgt_pool, pmask) != 0) { rc = 1; break; }
                jp_pool_targets(ctx_lat, jp_split_xy(sd, s, t),
                                jp_split_valid(sd, s, t), N, D, &grid,
                                sd->W, sd->H, ctx_pool, pmask);
                /* Matched untrained model, same constructions. */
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
                            if (rows21_push(&rows[src],
                                            meta + (size_t)q * JP_QUERY_META,
                                            dlabel, okd, ilabel, oki) != 0)
                                rc = 1;
                        } else {
                            const float *vec = lat[src] + (size_t)q * D;
                            for (int d = 0; d < D; d++) feat[d] = vec[d];
                            feat[D] = grid.center_norm[(size_t)q * 2 + 0];
                            feat[D + 1] = grid.center_norm[(size_t)q * 2 + 1];
                            if (rows21_push(&rows[src], feat, dlabel, okd,
                                            ilabel, oki) != 0)
                                rc = 1;
                        }
                    }
                    float crgb[3];
                    int cok = cell_color(sd, s, t + 1, q, &grid, crgb);
                    if (rows21_push(&rows[SRC_COLOR], crgb, dlabel, okd && cok,
                                    ilabel, oki && cok) != 0)
                        rc = 1;
                }
                if (pass == 0) fit_pairs++;
                else eval_pairs++;
            }
        }
    }
    if (rc != 0) {
        fprintf(stderr, "probe21: collection failed\n");
        return 1;
    }
    double depth_range = depth_max > depth_min ? depth_max - depth_min : 1.0;

    /* Fit and evaluate the probes, source by source. */
    src_result res[NSRC];
    memset(res, 0, sizeof res);
    const double lambda = 1e-3;   /* G2's ridge penalty, unchanged */
    for (int src = 0; src < NSRC; src++) {
        jp_probe_config pc = { fit[src].d, 0, 0, 0 };
        jp_probe *pd = jp_probe_create(&pc);
        jp_probe *pi = jp_probe_create(&pc);
        if (!pd || !pi ||
            jp_probe_fit(pd, fit[src].X, fit[src].yd, fit[src].okd,
                         fit[src].n, lambda) != 0 ||
            jp_probe_fit(pi, fit[src].X, fit[src].yi, fit[src].oki,
                         fit[src].n, lambda) != 0) {
            fprintf(stderr, "probe21: probe fit failed for %s\n",
                    SRC_NAMES[src]);
            return 1;
        }
        double tot = 0.0;
        long cnt = 0;
        for (long i = 0; i < ev[src].n; i++) {
            if (!ev[src].okd[i]) continue;
            tot += fabs((double)jp_probe_predict(pd, ev[src].X +
                                                 (size_t)i * ev[src].d)
                        - ev[src].yd[i]);
            cnt++;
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

    /* Teacher freeze verification, after. */
    char teacher_sha_after[65] = "";
    jp_teacher_hash(teacher, teacher_sha_after);
    int hash_match = strcmp(teacher_sha_before, teacher_sha_manifest) == 0 &&
                     strcmp(teacher_sha_after, teacher_sha_manifest) == 0;

    /* JSON artifact (sorted keys, per the house writer). */
    {
        char out_path[1200];
        snprintf(out_path, sizeof out_path, "%s/probe21_%s.json", run_dir, split);
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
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

    printf("probe21 %s on %s (seed %lld): depth range %.2f, teacher hash "
           "match: %s\n", arm, JP_SPLIT_NAMES[split_id], training_seed_ll,
           depth_range, hash_match ? "yes" : "NO");
    printf("  source      depth MAE (norm)   id acc   id bal-acc  (majority %.4f)\n",
           res[SRC_PRED].id_majority);
    for (int src = 0; src < NSRC; src++)
        printf("  %-10s  %.4f (%.4f)      %.4f   %.4f\n", SRC_NAMES[src],
               res[src].depth_mae, res[src].depth_mae / depth_range,
               res[src].id_acc, res[src].id_bal);

    for (int i = 0; i < NSRC; i++) {
        rows21_free(&fit[i]);
        rows21_free(&ev[i]);
    }
    free(feat);
    free(xy_norm); free(ctx_lat); free(rctx_lat); free(rtgt_lat);
    free(pred_out); free(tgt_pool); free(ctx_pool);
    free(rpred); free(rctx_pool); free(rtgt_pool);
    free(meta); free(pmask);
    jp_query_grid_free(&grid);
    jp_teacher_destroy(teacher);
    jp_predictor_destroy(pred_r);
    jp_encoder_destroy(enc_r);
    jp_predictor_destroy(pred);
    jp_encoder_destroy(teacher_enc);
    jp_encoder_destroy(enc);
    jp_checkpoint_free(&ck);
    jp_run_truth_free(&train_td);
    jp_run_truth_free(&eval_td);
    jp_run_split_free(&train_sd);
    jp_run_split_free(&eval_sd);
    return hash_match ? 0 : 1;
}
