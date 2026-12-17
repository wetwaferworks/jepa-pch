/* evaluate_g2d.c ... see evaluate_g2d.h and the protocol freeze
 * (docs/G2D-PROTOCOL-FREEZE-2026-12-16.md) for the endpoint
 * definitions. Probe protocol is the G2 instrument exactly:
 * ridge lambda 1e-3 on [representation, query center coords],
 * fit on train, evaluated on the requested split, depth
 * normalized by the train label range. Ground truth is loaded
 * only in this file's label stage. */
#include "evaluate_g2d.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "g2d.h"
#include "g2d_arm.h"
#include "jsonw.h"
#include "losses.h"
#include "probes.h"
#include "render.h"   /* JP_FAR_PLANE */
#include "rng.h"
#include "scene.h"

/* ---- probe row store (mirrors evaluate.c) ---- */
typedef struct {
    float *X, *y;
    unsigned char *ok;
    long n, cap;
    int d;
} rows_t;

static int rows_push(rows_t *r, const float *feat, float label, int valid) {
    if (r->n >= r->cap) {
        long ncap = r->cap ? r->cap * 2 : 4096;
        float *nx = realloc(r->X, sizeof(float) * (size_t)ncap * r->d);
        if (!nx) return -1;
        r->X = nx;
        float *ny = realloc(r->y, sizeof(float) * (size_t)ncap);
        if (!ny) return -1;
        r->y = ny;
        unsigned char *no = realloc(r->ok, (size_t)ncap);
        if (!no) return -1;
        r->ok = no;
        r->cap = ncap;
    }
    memcpy(r->X + (size_t)r->n * r->d, feat, sizeof(float) * (size_t)r->d);
    r->y[r->n] = label;
    r->ok[r->n] = valid ? 1 : 0;
    r->n++;
    return 0;
}

static void rows_free(rows_t *r) {
    free(r->X); free(r->y); free(r->ok);
    memset(r, 0, sizeof *r);
}

/* ---- labels ---------------------------------------------------- */

typedef struct {
    int n_scenes, T, Q, g, W, H;
    float *depth;          /* [s][tau][q], tau = target frame 1..T-1
                              stored at index tau */
    unsigned char *has;    /* [s][tau][q] */
    int *dom_id;           /* [s][t][q] dominant object id, 0 = none */
    int *dom_type;         /* [s][t][q] JP_OBJ_* or -1 */
    uint32_t *ids_present; /* [s][t] bitmask of visible object ids */
} labels_t;

static int labels_build(const jp_truth_data *td, const jp_dataset_params *dp,
                        int split, int Q, labels_t *lb) {
    memset(lb, 0, sizeof *lb);
    int g = (int)lrint(sqrt((double)Q));
    if (g * g != Q) return -1;
    lb->n_scenes = td->n_scenes;
    lb->T = td->T;
    lb->Q = Q;
    lb->g = g;
    lb->W = td->W;
    lb->H = td->H;
    size_t nst = (size_t)td->n_scenes * td->T;
    lb->depth = calloc(nst * Q, sizeof(float));
    lb->has = calloc(nst * Q, 1);
    lb->dom_id = calloc(nst * Q, sizeof(int));
    lb->dom_type = malloc(sizeof(int) * nst * Q);
    lb->ids_present = calloc(nst, sizeof(uint32_t));
    if (!lb->depth || !lb->has || !lb->dom_id || !lb->dom_type ||
        !lb->ids_present)
        return -1;
    for (size_t i = 0; i < nst * Q; i++) lb->dom_type[i] = -1;
    int W = td->W, H = td->H;
    for (int s = 0; s < td->n_scenes; s++) {
        jp_scene sc;
        jp_scene_generate(&sc, jp_dataset_scene_seed(dp, split, s));
        for (int t = 0; t < td->T; t++) {
            const float *depth =
                td->depth + ((size_t)s * td->T + t) * (size_t)H * W;
            const unsigned char *ids =
                td->ids + ((size_t)s * td->T + t) * (size_t)H * W;
            uint32_t present = 0;
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    size_t i = (size_t)y * W + x;
                    if (ids[i] != 0 && depth[i] < JP_FAR_PLANE - 1.0f)
                        present |= 1u << ids[i];
                }
            lb->ids_present[(size_t)s * td->T + t] = present;
            for (int q = 0; q < Q; q++) {
                int cx = q % g, cy = q / g;
                int x0 = cx * W / g, x1 = (cx + 1) * W / g;
                int y0 = cy * H / g, y1 = (cy + 1) * H / g;
                double sum = 0.0;
                long cnt = 0;
                long counts[JP_SCENE_MAX_OBJECTS + 1] = { 0 };
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++) {
                        size_t i = (size_t)y * W + x;
                        if (ids[i] != 0 && depth[i] < JP_FAR_PLANE - 1.0f) {
                            sum += depth[i];
                            cnt++;
                            if (ids[i] <= JP_SCENE_MAX_OBJECTS)
                                counts[ids[i]]++;
                        }
                    }
                size_t o = ((size_t)s * td->T + t) * Q + q;
                if (cnt > 0) {
                    lb->depth[o] = (float)(sum / (double)cnt);
                    lb->has[o] = 1;
                    int best = 0;
                    for (int id = 1; id <= JP_SCENE_MAX_OBJECTS; id++)
                        if (counts[id] > counts[best]) best = id;
                    lb->dom_id[o] = best;
                    if (best >= 1 && best <= sc.n_objects)
                        lb->dom_type[o] = sc.objects[best - 1].type;
                }
            }
        }
    }
    return 0;
}

static void labels_free(labels_t *lb) {
    free(lb->depth); free(lb->has); free(lb->dom_id);
    free(lb->dom_type); free(lb->ids_present);
    memset(lb, 0, sizeof *lb);
}

/* ---- representation extraction ---------------------------------- */

typedef struct {
    float *reps;          /* [s][tau-1][q][D] */
    double branch_loss[2];
    jp_collapse_stats tgt_stats[2], pred_stats[2];
} extract_t;

/* Extract representations for one split. datas/models are the
 * arm's branches (datas[1] unused for singles). wrong split data
 * is the same split (wrongscene reads scene s+1 of it). */
static int extract_reps(const jp_config *cfg, const jp_dataset_params *dp,
                        const jp_g2d_arm_def *def,
                        jp_g2d_branch_model *models[2],
                        jp_g2d_branch_data *datas[2],
                        jp_fusion *fus, jp_g2d_control ctrl, int split,
                        int D, int Q, extract_t *ex) {
    int T = datas[0]->sd.T;
    int n_scenes = datas[0]->sd.n_scenes;
    int nb = def->is_single ? 1 : 2;
    memset(ex, 0, sizeof *ex);
    ex->reps = malloc(sizeof(float) * (size_t)n_scenes * (T - 1) * Q * D);
    if (!ex->reps) return -1;
    jp_query_grid grid;
    if (jp_query_grid_build(&grid, Q) != 0) return -1;
    /* diagnostics accumulators (eval-side rows, masked queries) */
    float *trows[2] = { NULL, NULL }, *prows[2] = { NULL, NULL };
    long nrows[2] = { 0, 0 };
    size_t caprows = (size_t)n_scenes * (T - 1) * Q;
    for (int b = 0; b < nb; b++) {
        trows[b] = malloc(sizeof(float) * caprows * D);
        prows[b] = malloc(sizeof(float) * caprows * D);
        if (!trows[b] || !prows[b]) return -1;
    }
    double loss_sum[2] = { 0.0, 0.0 };
    long loss_pairs[2] = { 0, 0 };
    float *fused = malloc(sizeof(float) * (size_t)Q * D);
    float *prop = malloc(sizeof(float) * (size_t)2 * def->K * Q * D);
    float *meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    unsigned char *valid = malloc((size_t)2 * def->K);
    if (!fused || !prop || !meta || !valid) return -1;
    for (int s = 0; s < n_scenes; s++) {
        jp_g2d_scene_cache caches_s[2];
        jp_g2d_scene_cache *caches[2] = { &caches_s[0], &caches_s[1] };
        const jp_g2d_branch_data *dd[2] = { datas[0], datas[1] };
        for (int b = 0; b < nb; b++)
            if (jp_g2d_scene_cache_build(models[b], &datas[b]->sd, s, &grid,
                                         cfg, dp, caches[b]) != 0)
                return -1;
        /* wrongscene partner caches */
        jp_g2d_scene_cache wcaches_s[2];
        jp_g2d_scene_cache *wcaches[2] = { NULL, NULL };
        const jp_g2d_branch_data *wdd[2] = { NULL, NULL };
        int s_wrong = (s + 1) % n_scenes;
        if (ctrl == JP_G2D_CTRL_WRONGSCENE && !def->is_single) {
            for (int b = 0; b < 2; b++) {
                wcaches[b] = &wcaches_s[b];
                wdd[b] = datas[b];
                if (jp_g2d_scene_cache_build(models[b], &datas[b]->sd,
                                             s_wrong, &grid, cfg, dp,
                                             wcaches[b]) != 0)
                    return -1;
            }
        }
        for (int tau = 1; tau < T; tau++) {
            float *rep = ex->reps + ((size_t)s * (T - 1) + (tau - 1)) * Q * D;
            if (def->is_single) {
                memcpy(rep,
                       caches[0]->prop + ((size_t)(tau - 1) * T + tau) * Q * D,
                       sizeof(float) * (size_t)Q * D);
            } else {
                if (jp_g2d_assemble(def, models, caches, wcaches, dd, wdd, dp,
                                    split, s, s_wrong, tau, ctrl, &grid, cfg,
                                    prop, valid, meta) != 0)
                    return -1;
                if (jp_fusion_forward(fus, prop, valid, def->K, meta, rep,
                                      NULL, NULL) != 0)
                    return -1;
            }
            /* branch latent diagnostics (control-independent) */
            for (int b = 0; b < nb; b++) {
                const float *pr =
                    caches[b]->prop + ((size_t)(tau - 1) * T + tau) * Q * D;
                const float *tg = caches[b]->tgt + (size_t)tau * Q * D;
                const unsigned char *mk =
                    caches[b]->tgt_mask + (size_t)tau * Q;
                loss_sum[b] += jp_loss_latent_mse(pr, tg, mk, Q, D);
                loss_pairs[b]++;
                for (int q = 0; q < Q; q++) {
                    if (!mk[q]) continue;
                    memcpy(trows[b] + (size_t)nrows[b] * D,
                           tg + (size_t)q * D, sizeof(float) * (size_t)D);
                    memcpy(prows[b] + (size_t)nrows[b] * D,
                           pr + (size_t)q * D, sizeof(float) * (size_t)D);
                    nrows[b]++;
                }
            }
        }
        for (int b = 0; b < nb; b++) jp_g2d_scene_cache_free(caches[b]);
        if (wcaches[0]) {
            for (int b = 0; b < 2; b++) jp_g2d_scene_cache_free(wcaches[b]);
        }
    }
    for (int b = 0; b < nb; b++) {
        ex->branch_loss[b] = loss_pairs[b]
            ? loss_sum[b] / (double)loss_pairs[b] : 0.0;
        jp_collapse_diagnostics(trows[b], (int)nrows[b], D, NULL,
                                &ex->tgt_stats[b]);
        jp_collapse_diagnostics(prows[b], (int)nrows[b], D, NULL,
                                &ex->pred_stats[b]);
        free(trows[b]);
        free(prows[b]);
    }
    free(fused); free(prop); free(meta); free(valid);
    jp_query_grid_free(&grid);
    return 0;
}

/* ---- observed mask ---------------------------------------------- */

static void observed_mask(const jp_g2d_arm_def *def,
                          jp_g2d_branch_data *datas[2],
                          const jp_query_grid *grid, int s, int tau,
                          unsigned char *obs /* [Q] */) {
    int Q = grid->Q, g = grid->g;
    memset(obs, 0, (size_t)Q);
    int nb = def->is_single ? 1 : 2;
    int t0 = tau - def->K;
    if (t0 < 0) t0 = 0;
    for (int b = 0; b < nb; b++) {
        const jp_split_data *sd = &datas[b]->sd;
        for (int t = t0; t < tau; t++) {
            const float *xy = jp_split_xy(sd, s, t);
            const unsigned char *valid = jp_split_valid(sd, s, t);
            for (int n = 0; n < sd->N; n++) {
                if (!valid[n]) continue;
                int cx = (int)(xy[(size_t)n * 2 + 0] * g / sd->W);
                int cy = (int)(xy[(size_t)n * 2 + 1] * g / sd->H);
                if (cx < 0) cx = 0;
                if (cy < 0) cy = 0;
                if (cx >= g) cx = g - 1;
                if (cy >= g) cy = g - 1;
                obs[cy * g + cx] = 1;
            }
        }
    }
}

/* ---- main evaluation --------------------------------------------- */

int jp_g2d_evaluate_arm(const char *config_path, const char *arm_id,
                        const char *kind_name, const char *control_name,
                        unsigned long seed,
                        const char *bl_dir, const char *br_dir,
                        const char *fusion_dir,
                        const char *split_name, const char *out_dir) {
    jp_g2d_arm_def def;
    if (jp_g2d_arm_lookup(arm_id, &def) != 0) {
        fprintf(stderr, "evaluate-g2d: unknown arm '%s'\n", arm_id);
        return 2;
    }
    jp_g2d_control ctrl;
    if (jp_g2d_control_parse(control_name, &ctrl) != 0) {
        fprintf(stderr, "evaluate-g2d: unknown control '%s'\n", control_name);
        return 2;
    }
    if (def.is_single && ctrl != JP_G2D_CTRL_CORRECT) {
        fprintf(stderr, "evaluate-g2d: controls apply to dual arms only\n");
        return 2;
    }
    int split_id;
    if (strcmp(split_name, "train") == 0) split_id = JP_SPLIT_TRAIN;
    else if (strcmp(split_name, "val") == 0) split_id = JP_SPLIT_VAL;
    else if (strcmp(split_name, "test") == 0) split_id = JP_SPLIT_TEST;
    else {
        fprintf(stderr, "evaluate-g2d: unknown split '%s'\n", split_name);
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, config_path) != 0) {
        fprintf(stderr, "evaluate-g2d: cannot read config %s\n", config_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    char dataset_dir[1024];
    if (jp_run_dataset_dir(config_path, dataset_dir, sizeof dataset_dir) != 0)
        return 2;
    if (jp_run_ensure_dataset(&cfg, config_path, dataset_dir) != 0) return 1;
    if (jp_run_mkdir_p(out_dir) != 0) return 1;
    char eval_json[1200], rows_path[1200];
    snprintf(eval_json, sizeof eval_json, "%s/eval_%s.json", out_dir,
             split_name);
    snprintf(rows_path, sizeof rows_path, "%s/eval_%s_rows.jsonl", out_dir,
             split_name);
    {
        struct stat st;
        if (stat(eval_json, &st) == 0) {
            fprintf(stderr, "evaluate-g2d: %s exists; refusing to "
                            "overwrite\n", eval_json);
            return 1;
        }
    }
    char git_commit[65];
    jp_run_git_commit(git_commit);
    int D = jp_config_get_int(&cfg, "d_model", 64);
    int Q = jp_config_get_int(&cfg, "n_queries", 64);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    if (Q > 64) {
        fprintf(stderr, "evaluate-g2d: n_queries %d exceeds the frozen "
                        "64-cell instrument\n", Q);
        return 2;
    }

    /* data: train (probe fit) and the eval split */
    jp_g2d_branch_data tr_l, tr_r, ev_l, ev_r;
    jp_g2d_branch_data *tr_datas[2] = { &tr_l, &tr_r };
    jp_g2d_branch_data *ev_datas[2] = { &ev_l, &ev_r };
    int nb = def.is_single ? 1 : 2;
    if (def.is_single) {
        if (jp_g2d_load_branch(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                               &def.spec_l, &tr_l) != 0 ||
            jp_g2d_load_branch(&cfg, &dp, dataset_dir, split_id,
                               &def.spec_l, &ev_l) != 0)
            return 1;
    } else {
        if (jp_g2d_load_pair(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                             &def.spec_l, &def.spec_r, &tr_l, &tr_r) != 0 ||
            jp_g2d_load_pair(&cfg, &dp, dataset_dir, split_id,
                             &def.spec_l, &def.spec_r, &ev_l, &ev_r) != 0)
            return 1;
    }
    jp_g2d_branch_model bm_l, bm_r;
    jp_g2d_branch_model *models[2] = { &bm_l, &bm_r };
    if (jp_g2d_branch_model_load(bl_dir, &cfg, tr_l.sd.N, &bm_l) != 0)
        return 1;
    if (nb == 2 && jp_g2d_branch_model_load(br_dir, &cfg, tr_r.sd.N,
                                            &bm_r) != 0)
        return 1;

    /* fusion */
    jp_fusion *fus = NULL;
    jp_fusion_checkpoint fck;
    memset(&fck, 0, sizeof fck);
    long fusion_params = 0;
    if (nb == 2) {
        char fpath[1200];
        snprintf(fpath, sizeof fpath, "%s/fusion.bin", fusion_dir);
        if (jp_fusion_checkpoint_load(fpath, &fck) != 0) {
            fprintf(stderr, "evaluate-g2d: cannot load fusion %s\n", fpath);
            return 1;
        }
        const char *want = fck.cfg.kind == JP_FUSION_ATTN ? "attn" : "concat";
        if (strcmp(kind_name, want) != 0) {
            fprintf(stderr, "evaluate-g2d: --kind %s but checkpoint is %s\n",
                    kind_name, want);
            return 2;
        }
        if (fck.cfg.k_max != def.K || fck.cfg.d_model != D ||
            fck.cfg.n_queries != Q) {
            fprintf(stderr, "evaluate-g2d: fusion shape mismatch\n");
            return 2;
        }
        fus = jp_fusion_create(&fck.cfg);
        if (!fus || jp_fusion_set_weights(fus, fck.w,
                                          jp_fusion_param_count(fus)) != 0)
            return 1;
        fusion_params = jp_fusion_param_count(fus);
        (void)n_heads;
    }

    /* representations */
    extract_t ex_tr, ex_ev;
    if (extract_reps(&cfg, &dp, &def, models, tr_datas, fus,
                     JP_G2D_CTRL_CORRECT, JP_SPLIT_TRAIN, D, Q, &ex_tr) != 0 ||
        extract_reps(&cfg, &dp, &def, models, ev_datas, fus, ctrl, split_id,
                     D, Q, &ex_ev) != 0) {
        fprintf(stderr, "evaluate-g2d: representation extraction failed\n");
        return 1;
    }

    /* labels */
    jp_truth_data tr_td, ev_td;
    labels_t tr_lb, ev_lb;
    if (jp_run_load_truth(&dp, dataset_dir, JP_SPLIT_TRAIN, &tr_td) != 0 ||
        jp_run_load_truth(&dp, dataset_dir, split_id, &ev_td) != 0 ||
        labels_build(&tr_td, &dp, JP_SPLIT_TRAIN, Q, &tr_lb) != 0 ||
        labels_build(&ev_td, &dp, split_id, Q, &ev_lb) != 0) {
        fprintf(stderr, "evaluate-g2d: label loading failed\n");
        return 1;
    }
    double depth_min = 1e30, depth_max = -1e30;
    {
        int T = tr_td.T;
        for (int s = 0; s < tr_td.n_scenes; s++)
            for (int tau = 1; tau < T; tau++)
                for (int q = 0; q < Q; q++) {
                    size_t o = ((size_t)s * T + tau) * Q + q;
                    if (!tr_lb.has[o]) continue;
                    if (tr_lb.depth[o] < depth_min) depth_min = tr_lb.depth[o];
                    if (tr_lb.depth[o] > depth_max) depth_max = tr_lb.depth[o];
                }
    }
    double depth_range = depth_max > depth_min ? depth_max - depth_min : 1.0;

    jp_query_grid grid;
    if (jp_query_grid_build(&grid, Q) != 0) return 1;

    /* ---- probe fitting on train ---- */
    const double lambda = 1e-3;
    jp_probe *probe_depth = NULL, *probe_occ = NULL, *probe_meta = NULL,
             *probe_raw = NULL, *probe_type_s = NULL, *probe_type_b = NULL;
    double const_mean = 0.0;
    {
        rows_t rd = { 0 }, ro = { 0 }, rm = { 0 }, rr = { 0 },
               rts = { 0 }, rtb = { 0 };
        rd.d = D + 2; ro.d = D + 2; rm.d = JP_QUERY_META; rr.d = 5;
        rts.d = D + 2; rtb.d = D + 2;
        float *feat = malloc(sizeof(float) * (size_t)(D + 2));
        float *meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
        double lsum = 0.0;
        long lcnt = 0;
        int T = tr_td.T;
        for (int s = 0; s < tr_td.n_scenes; s++)
            for (int tau = 1; tau < T; tau++) {
                jp_query_grid_meta(&grid, &cfg, &dp, tau, meta);
                const float *reps =
                    ex_tr.reps + ((size_t)s * (T - 1) + (tau - 1)) * Q * D;
                /* raw RGB pooled per cell from context frame tau-1 */
                double cell_rgb[64][3] = { { 0 } };
                long cell_cnt[64] = { 0 };
                for (int b = 0; b < nb; b++) {
                    const jp_split_data *sd = &tr_datas[b]->sd;
                    const float *rgb = jp_split_rgb(sd, s, tau - 1);
                    const float *xy = jp_split_xy(sd, s, tau - 1);
                    const unsigned char *vv = jp_split_valid(sd, s, tau - 1);
                    for (int n = 0; n < sd->N; n++) {
                        if (!vv[n]) continue;
                        int cx = (int)(xy[(size_t)n * 2] * grid.g / sd->W);
                        int cy = (int)(xy[(size_t)n * 2 + 1] * grid.g / sd->H);
                        if (cx < 0) cx = 0;
                        if (cy < 0) cy = 0;
                        if (cx >= grid.g) cx = grid.g - 1;
                        if (cy >= grid.g) cy = grid.g - 1;
                        int q = cy * grid.g + cx;
                        cell_rgb[q][0] += rgb[(size_t)n * 3 + 0];
                        cell_rgb[q][1] += rgb[(size_t)n * 3 + 1];
                        cell_rgb[q][2] += rgb[(size_t)n * 3 + 2];
                        cell_cnt[q]++;
                    }
                }
                for (int q = 0; q < Q; q++) {
                    size_t o = ((size_t)s * T + tau) * Q + q;
                    int has = tr_lb.has[o];
                    for (int d = 0; d < D; d++)
                        feat[d] = reps[(size_t)q * D + d];
                    feat[D] = grid.center_norm[(size_t)q * 2 + 0];
                    feat[D + 1] = grid.center_norm[(size_t)q * 2 + 1];
                    if (rows_push(&rd, feat, has ? tr_lb.depth[o] : 0.0f,
                                  has) != 0)
                        return 1;
                    if (rows_push(&ro, feat, tr_lb.dom_id[o] ? 1.0f : 0.0f,
                                  1) != 0)
                        return 1;
                    if (rows_push(&rm, meta + (size_t)q * JP_QUERY_META,
                                  has ? tr_lb.depth[o] : 0.0f, has) != 0)
                        return 1;
                    float rf[5];
                    rf[0] = cell_cnt[q]
                        ? (float)(cell_rgb[q][0] / cell_cnt[q]) : 0.0f;
                    rf[1] = cell_cnt[q]
                        ? (float)(cell_rgb[q][1] / cell_cnt[q]) : 0.0f;
                    rf[2] = cell_cnt[q]
                        ? (float)(cell_rgb[q][2] / cell_cnt[q]) : 0.0f;
                    rf[3] = feat[D];
                    rf[4] = feat[D + 1];
                    if (rows_push(&rr, rf, has ? tr_lb.depth[o] : 0.0f,
                                  has) != 0)
                        return 1;
                    if (rows_push(&rts, feat,
                                  tr_lb.dom_type[o] == JP_OBJ_SPHERE
                                      ? 1.0f : 0.0f, has) != 0)
                        return 1;
                    if (rows_push(&rtb, feat,
                                  tr_lb.dom_type[o] == JP_OBJ_BOX
                                      ? 1.0f : 0.0f, has) != 0)
                        return 1;
                    if (has) { lsum += tr_lb.depth[o]; lcnt++; }
                }
            }
        const_mean = lcnt ? lsum / (double)lcnt : 0.0;
        jp_probe_config pc = { D + 2, 0, 0, 0 };
        probe_depth = jp_probe_create(&pc);
        probe_occ = jp_probe_create(&pc);
        probe_type_s = jp_probe_create(&pc);
        probe_type_b = jp_probe_create(&pc);
        jp_probe_config pm = { JP_QUERY_META, 0, 0, 0 };
        probe_meta = jp_probe_create(&pm);
        jp_probe_config pr = { 5, 0, 0, 0 };
        probe_raw = jp_probe_create(&pr);
        if (!probe_depth || !probe_occ || !probe_meta || !probe_raw ||
            !probe_type_s || !probe_type_b ||
            jp_probe_fit(probe_depth, rd.X, rd.y, rd.ok, rd.n, lambda) != 0 ||
            jp_probe_fit(probe_occ, ro.X, ro.y, ro.ok, ro.n, lambda) != 0 ||
            jp_probe_fit(probe_meta, rm.X, rm.y, rm.ok, rm.n, lambda) != 0 ||
            jp_probe_fit(probe_raw, rr.X, rr.y, rr.ok, rr.n, lambda) != 0 ||
            jp_probe_fit(probe_type_s, rts.X, rts.y, rts.ok, rts.n,
                         lambda) != 0 ||
            jp_probe_fit(probe_type_b, rtb.X, rtb.y, rtb.ok, rtb.n,
                         lambda) != 0)
            return 1;
        rows_free(&rd); rows_free(&ro); rows_free(&rm); rows_free(&rr);
        rows_free(&rts); rows_free(&rtb);
        free(feat); free(meta);
    }

    /* ---- scoring on the eval split ---- */
    int T = ev_td.T;
    int n_scenes = ev_td.n_scenes;
    float *pred = malloc(sizeof(float) * (size_t)n_scenes * (T - 1) * Q);
    float *feat = malloc(sizeof(float) * (size_t)(D + 2));
    float *meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    if (!pred || !feat || !meta) return 1;
    double mae_sum = 0.0, mae_obs_sum = 0.0, mae_unobs_sum = 0.0,
           mae_occ_sum = 0.0, mae_meta_sum = 0.0, mae_raw_sum = 0.0,
           mae_const_sum = 0.0, pers_sum = 0.0;
    long mae_cnt = 0, mae_obs_cnt = 0, mae_unobs_cnt = 0, mae_occ_cnt = 0,
         pers_cnt = 0;
    long occ_tp = 0, occ_fp = 0, occ_fn = 0, occ_tn = 0;
    long ord_ok = 0, ord_tot = 0, type_ok = 0, type_tot = 0;
    /* per-scene accumulators */
    double *sc_mae = calloc((size_t)n_scenes, sizeof(double));
    long *sc_cnt = calloc((size_t)n_scenes, sizeof(long));
    long *sc_tp = calloc((size_t)n_scenes, sizeof(long));
    long *sc_fp = calloc((size_t)n_scenes, sizeof(long));
    long *sc_fn = calloc((size_t)n_scenes, sizeof(long));
    long *sc_tn = calloc((size_t)n_scenes, sizeof(long));
    double *sc_obs = calloc((size_t)n_scenes, sizeof(double));
    long *sc_obs_cnt = calloc((size_t)n_scenes, sizeof(long));
    double *sc_unobs = calloc((size_t)n_scenes, sizeof(double));
    long *sc_unobs_cnt = calloc((size_t)n_scenes, sizeof(long));
    unsigned char *obs = malloc((size_t)Q);
    for (int s = 0; s < n_scenes; s++)
        for (int tau = 1; tau < T; tau++) {
            const float *reps =
                ex_ev.reps + ((size_t)s * (T - 1) + (tau - 1)) * Q * D;
            jp_query_grid_meta(&grid, &cfg, &dp, tau, meta);
            observed_mask(&def, ev_datas, &grid, s, tau, obs);
            /* raw features for this sample */
            double cell_rgb[64][3] = { { 0 } };
            long cell_cnt[64] = { 0 };
            for (int b = 0; b < nb; b++) {
                const jp_split_data *sd = &ev_datas[b]->sd;
                const float *rgb = jp_split_rgb(sd, s, tau - 1);
                const float *xy = jp_split_xy(sd, s, tau - 1);
                const unsigned char *vv = jp_split_valid(sd, s, tau - 1);
                for (int n = 0; n < sd->N; n++) {
                    if (!vv[n]) continue;
                    int cx = (int)(xy[(size_t)n * 2] * grid.g / sd->W);
                    int cy = (int)(xy[(size_t)n * 2 + 1] * grid.g / sd->H);
                    if (cx < 0) cx = 0;
                    if (cy < 0) cy = 0;
                    if (cx >= grid.g) cx = grid.g - 1;
                    if (cy >= grid.g) cy = grid.g - 1;
                    int q = cy * grid.g + cx;
                    cell_rgb[q][0] += rgb[(size_t)n * 3 + 0];
                    cell_rgb[q][1] += rgb[(size_t)n * 3 + 1];
                    cell_rgb[q][2] += rgb[(size_t)n * 3 + 2];
                    cell_cnt[q]++;
                }
            }
            for (int q = 0; q < Q; q++) {
                size_t o = ((size_t)s * T + tau) * Q + q;
                for (int d = 0; d < D; d++)
                    feat[d] = reps[(size_t)q * D + d];
                feat[D] = grid.center_norm[(size_t)q * 2 + 0];
                feat[D + 1] = grid.center_norm[(size_t)q * 2 + 1];
                float p = jp_probe_predict(probe_depth, feat);
                pred[((size_t)s * (T - 1) + (tau - 1)) * Q + q] = p;
                float po = jp_probe_predict(probe_occ, feat);
                int occ_pred = po > 0.5f;
                int occ_true = ev_lb.dom_id[o] != 0;
                if (occ_pred && occ_true) { occ_tp++; sc_tp[s]++; }
                else if (occ_pred && !occ_true) { occ_fp++; sc_fp[s]++; }
                else if (!occ_pred && occ_true) { occ_fn++; sc_fn[s]++; }
                else { occ_tn++; sc_tn[s]++; }
                if (!ev_lb.has[o]) continue;
                double e = fabs((double)p - ev_lb.depth[o]);
                mae_sum += e;
                mae_cnt++;
                sc_mae[s] += e;
                sc_cnt[s]++;
                if (obs[q]) {
                    mae_obs_sum += e; mae_obs_cnt++;
                    sc_obs[s] += e; sc_obs_cnt[s]++;
                } else {
                    mae_unobs_sum += e; mae_unobs_cnt++;
                    sc_unobs[s] += e; sc_unobs_cnt[s]++;
                }
                /* occluded stratum */
                size_t oprev = ((size_t)s * T + (tau - 1)) * Q + q;
                int dom_prev = ev_lb.dom_id[oprev];
                int dom_now = ev_lb.dom_id[o];
                if (dom_prev != 0 && dom_prev != dom_now &&
                    (ev_lb.ids_present[(size_t)s * T + tau] >>
                     dom_prev) & 1u) {
                    mae_occ_sum += e;
                    mae_occ_cnt++;
                }
                /* baselines */
                float pm = jp_probe_predict(probe_meta,
                                            meta + (size_t)q * JP_QUERY_META);
                mae_meta_sum += fabs((double)pm - ev_lb.depth[o]);
                float rf[5];
                rf[0] = cell_cnt[q] ? (float)(cell_rgb[q][0] / cell_cnt[q])
                                    : 0.0f;
                rf[1] = cell_cnt[q] ? (float)(cell_rgb[q][1] / cell_cnt[q])
                                    : 0.0f;
                rf[2] = cell_cnt[q] ? (float)(cell_rgb[q][2] / cell_cnt[q])
                                    : 0.0f;
                rf[3] = feat[D];
                rf[4] = feat[D + 1];
                float praw = jp_probe_predict(probe_raw, rf);
                mae_raw_sum += fabs((double)praw - ev_lb.depth[o]);
                mae_const_sum += fabs(const_mean - ev_lb.depth[o]);
                /* type */
                float ps = jp_probe_predict(probe_type_s, feat);
                float pb = jp_probe_predict(probe_type_b, feat);
                int type_pred = ps >= pb ? JP_OBJ_SPHERE : JP_OBJ_BOX;
                if (ev_lb.dom_type[o] >= 0) {
                    type_tot++;
                    if (type_pred == ev_lb.dom_type[o]) type_ok++;
                }
            }
            /* relative depth ordering within the sample */
            for (int i = 0; i < Q; i++) {
                size_t oi = ((size_t)s * T + tau) * Q + i;
                if (!ev_lb.has[oi]) continue;
                for (int j = i + 1; j < Q; j++) {
                    size_t oj = ((size_t)s * T + tau) * Q + j;
                    if (!ev_lb.has[oj]) continue;
                    double dl = (double)ev_lb.depth[oi] - ev_lb.depth[oj];
                    if (fabs(dl) <= 0.05 * depth_range) continue;
                    double dpred = (double)pred[((size_t)s * (T - 1) +
                                                 (tau - 1)) * Q + i] -
                                   pred[((size_t)s * (T - 1) + (tau - 1)) * Q + j];
                    ord_tot++;
                    if (dpred * dl > 0) ord_ok++;
                }
            }
            /* persistence: previous target frame's prediction */
            if (tau >= 2) {
                for (int q = 0; q < Q; q++) {
                    size_t o = ((size_t)s * T + tau) * Q + q;
                    size_t oprev = ((size_t)s * T + (tau - 1)) * Q + q;
                    if (!ev_lb.has[o] || !ev_lb.has[oprev]) continue;
                    float pp = pred[((size_t)s * (T - 1) + (tau - 2)) * Q + q];
                    pers_sum += fabs((double)pp - ev_lb.depth[o]);
                    pers_cnt++;
                }
            }
        }
    double mae = mae_cnt ? mae_sum / mae_cnt : 0.0;
    double occ_iou = (occ_tp + occ_fp + occ_fn)
        ? (double)occ_tp / (double)(occ_tp + occ_fp + occ_fn) : 0.0;

    /* rows */
    {
        FILE *rf = fopen(rows_path, "wb");
        if (!rf) return 1;
        for (int s = 0; s < n_scenes; s++) {
            uint64_t seedv = jp_dataset_scene_seed(&dp, split_id, s);
            double sm = sc_cnt[s] ? sc_mae[s] / sc_cnt[s] : 0.0;
            long denom = sc_tp[s] + sc_fp[s] + sc_fn[s];
            fprintf(rf, "{\"mae\":%.8g,\"mae_obs\":%.8g,\"mae_unobs\":%.8g,"
                        "\"n_cells\":%ld,\"occ_fn\":%ld,\"occ_fp\":%ld,"
                        "\"occ_iou\":%.8g,\"occ_tn\":%ld,\"occ_tp\":%ld,"
                        "\"scene\":%d,\"seed\":%llu}\n",
                    sm,
                    sc_obs_cnt[s] ? sc_obs[s] / sc_obs_cnt[s] : 0.0,
                    sc_unobs_cnt[s] ? sc_unobs[s] / sc_unobs_cnt[s] : 0.0,
                    sc_cnt[s], sc_fn[s], sc_fp[s],
                    denom ? (double)sc_tp[s] / (double)denom : 0.0,
                    sc_tn[s], sc_tp[s], s, (unsigned long long)seedv);
        }
        fclose(rf);
    }

    /* aggregate JSON */
    {
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        jp_jw_key_str(&w, "arm", arm_id);
        jp_jw_key_obj_begin(&w, "branch_latent");
        jp_jw_key_double(&w, "loss_left", ex_ev.branch_loss[0]);
        if (nb == 2) jp_jw_key_double(&w, "loss_right", ex_ev.branch_loss[1]);
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "budget_left");
        jp_jw_key_double(&w, "footprint_area_mean", ev_l.budget.footprint_area);
        jp_jw_key_double(&w, "nominal_tokens", ev_l.budget.nominal_tokens);
        jp_jw_key_double(&w, "overlap_unique_mean", ev_l.budget.overlap_unique);
        jp_jw_key_double(&w, "repeated_refs_mean", ev_l.budget.repeated_refs);
        jp_jw_key_double(&w, "source_refs_mean", ev_l.budget.source_refs);
        jp_jw_key_double(&w, "taps_mean", ev_l.budget.taps);
        jp_jw_key_double(&w, "unique_pixels_mean", ev_l.budget.unique_pixels);
        jp_jw_key_double(&w, "valid_tokens_mean", ev_l.budget.valid_tokens);
        jp_jw_obj_end(&w);
        if (nb == 2) {
            jp_jw_key_obj_begin(&w, "budget_right");
            jp_jw_key_double(&w, "footprint_area_mean",
                             ev_r.budget.footprint_area);
            jp_jw_key_double(&w, "nominal_tokens", ev_r.budget.nominal_tokens);
            jp_jw_key_double(&w, "overlap_unique_mean",
                             ev_r.budget.overlap_unique);
            jp_jw_key_double(&w, "repeated_refs_mean",
                             ev_r.budget.repeated_refs);
            jp_jw_key_double(&w, "source_refs_mean", ev_r.budget.source_refs);
            jp_jw_key_double(&w, "taps_mean", ev_r.budget.taps);
            jp_jw_key_double(&w, "unique_pixels_mean",
                             ev_r.budget.unique_pixels);
            jp_jw_key_double(&w, "valid_tokens_mean",
                             ev_r.budget.valid_tokens);
            jp_jw_obj_end(&w);
        }
        jp_jw_key_str(&w, "control", control_name);
        jp_jw_key_double(&w, "depth_range", depth_range);
        jp_jw_key_str(&w, "fusion", nb == 2 ? kind_name : "none");
        jp_jw_key_str(&w, "git_commit", git_commit);
        jp_jw_key_int(&w, "history_k", def.K);
        jp_jw_key_obj_begin(&w, "params");
        jp_jw_key_int(&w, "branch_left",
                      (long long)(bm_l.ck.enc_n + bm_l.ck.pred_n));
        if (nb == 2)
            jp_jw_key_int(&w, "branch_right",
                          (long long)(bm_r.ck.enc_n + bm_r.ck.pred_n));
        jp_jw_key_int(&w, "fusion", fusion_params);
        jp_jw_key_int(&w, "total",
                      (long long)(bm_l.ck.enc_n + bm_l.ck.pred_n +
                                  (nb == 2
                                       ? bm_r.ck.enc_n + bm_r.ck.pred_n
                                       : 0) +
                                  fusion_params));
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "probe");
        jp_jw_key_double(&w, "depth_mae", mae);
        jp_jw_key_double(&w, "depth_mae_const",
                         mae_cnt ? mae_const_sum / mae_cnt : 0.0);
        jp_jw_key_double(&w, "depth_mae_metadata",
                         mae_cnt ? mae_meta_sum / mae_cnt : 0.0);
        jp_jw_key_double(&w, "depth_mae_norm", mae / depth_range);
        jp_jw_key_double(&w, "depth_mae_norm_const",
                         mae_cnt ? mae_const_sum / mae_cnt / depth_range : 0.0);
        jp_jw_key_double(&w, "depth_mae_norm_metadata",
                         mae_cnt ? mae_meta_sum / mae_cnt / depth_range : 0.0);
        /* jp_jw enforces ascending keys: "observed" sorts before
         * "occluded" (b < c) in both the normalized and raw groups */
        jp_jw_key_double(&w, "depth_mae_norm_observed",
                         mae_obs_cnt ? mae_obs_sum / mae_obs_cnt / depth_range
                                     : 0.0);
        jp_jw_key_double(&w, "depth_mae_norm_occluded",
                         mae_occ_cnt ? mae_occ_sum / mae_occ_cnt / depth_range
                                     : 0.0);
        jp_jw_key_double(&w, "depth_mae_norm_raw",
                         mae_cnt ? mae_raw_sum / mae_cnt / depth_range : 0.0);
        jp_jw_key_double(&w, "depth_mae_norm_unobserved",
                         mae_unobs_cnt
                             ? mae_unobs_sum / mae_unobs_cnt / depth_range
                             : 0.0);
        jp_jw_key_double(&w, "depth_mae_observed",
                         mae_obs_cnt ? mae_obs_sum / mae_obs_cnt : 0.0);
        jp_jw_key_double(&w, "depth_mae_occluded",
                         mae_occ_cnt ? mae_occ_sum / mae_occ_cnt : 0.0);
        jp_jw_key_double(&w, "depth_mae_persistence",
                         pers_cnt ? pers_sum / pers_cnt : 0.0);
        jp_jw_key_double(&w, "depth_mae_raw",
                         mae_cnt ? mae_raw_sum / mae_cnt : 0.0);
        jp_jw_key_double(&w, "depth_mae_unobserved",
                         mae_unobs_cnt ? mae_unobs_sum / mae_unobs_cnt : 0.0);
        jp_jw_key_str(&w, "fit_split", "train");
        jp_jw_key_double(&w, "lambda", lambda);
        jp_jw_key_int(&w, "n_cells", mae_cnt);
        jp_jw_key_int(&w, "n_cells_observed", mae_obs_cnt);
        jp_jw_key_int(&w, "n_cells_occluded", mae_occ_cnt);
        jp_jw_key_int(&w, "n_cells_unobserved", mae_unobs_cnt);
        jp_jw_key_double(&w, "occupancy_iou", occ_iou);
        jp_jw_key_double(&w, "order_accuracy",
                         ord_tot ? (double)ord_ok / (double)ord_tot : 0.0);
        jp_jw_key_int(&w, "order_pairs", ord_tot);
        jp_jw_key_double(&w, "type_accuracy",
                         type_tot ? (double)type_ok / (double)type_tot : 0.0);
        jp_jw_key_int(&w, "type_cells", type_tot);
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "split", split_name);
        jp_jw_key_obj_begin(&w, "teacher_sha256");
        jp_jw_key_str(&w, "left", bm_l.teacher_sha);
        if (nb == 2) jp_jw_key_str(&w, "right", bm_r.teacher_sha);
        jp_jw_obj_end(&w);
        jp_jw_key_int(&w, "training_seed", (long long)seed);
        jp_jw_obj_end(&w);
        if (w.error || jp_run_write_file(eval_json, w.buf, w.len) != 0) {
            jp_jw_free(&w);
            return 1;
        }
        jp_jw_free(&w);
    }
    printf("evaluate-g2d %s/%s control=%s on %s: depth MAE %.4f "
           "(norm %.4f), metadata %.4f, raw %.4f, const %.4f, "
           "occ IoU %.4f, order %.4f, type %.4f\n",
           arm_id, kind_name, control_name, split_name, mae,
           mae / depth_range,
           mae_cnt ? mae_meta_sum / mae_cnt / depth_range : 0.0,
           mae_cnt ? mae_raw_sum / mae_cnt / depth_range : 0.0,
           mae_cnt ? mae_const_sum / mae_cnt / depth_range : 0.0,
           occ_iou, ord_tot ? (double)ord_ok / ord_tot : 0.0,
           type_tot ? (double)type_ok / (double)type_tot : 0.0);

    free(pred); free(feat); free(meta); free(obs);
    free(sc_mae); free(sc_cnt); free(sc_tp); free(sc_fp); free(sc_fn);
    free(sc_tn); free(sc_obs); free(sc_obs_cnt); free(sc_unobs);
    free(sc_unobs_cnt);
    jp_probe_destroy(probe_depth); jp_probe_destroy(probe_occ);
    jp_probe_destroy(probe_meta); jp_probe_destroy(probe_raw);
    jp_probe_destroy(probe_type_s); jp_probe_destroy(probe_type_b);
    jp_query_grid_free(&grid);
    labels_free(&tr_lb); labels_free(&ev_lb);
    jp_run_truth_free(&tr_td); jp_run_truth_free(&ev_td);
    free(ex_tr.reps); free(ex_ev.reps);
    if (fus) jp_fusion_destroy(fus);
    jp_fusion_checkpoint_free(&fck);
    jp_g2d_branch_model_free(&bm_l);
    if (nb == 2) jp_g2d_branch_model_free(&bm_r);
    jp_g2d_branch_data_free(&tr_l); jp_g2d_branch_data_free(&ev_l);
    if (nb == 2) {
        jp_g2d_branch_data_free(&tr_r);
        jp_g2d_branch_data_free(&ev_r);
    }
    return 0;
}

/* ---- bootstrap ---------------------------------------------------- */

typedef struct {
    double *mae;      /* per scene index */
    int *scene;
    int n, cap;
} scene_mae_t;

static int scene_mae_load(const char *dir, scene_mae_t *sm) {
    char path[1200];
    snprintf(path, sizeof path, "%s/eval_val_rows.jsonl", dir);
    char *buf;
    if (jp_run_read_file(path, &buf, NULL) != 0) return -1;
    memset(sm, 0, sizeof *sm);
    const char *p = buf;
    while (*p) {
        const char *eol = strchr(p, '\n');
        if (!eol) eol = p + strlen(p);
        const char *km = strstr(p, "\"mae\":");
        const char *ks = strstr(p, "\"scene\":");
        if (km && ks && km < eol && ks < eol) {
            if (sm->n >= sm->cap) {
                sm->cap = sm->cap ? sm->cap * 2 : 128;
                sm->mae = realloc(sm->mae, sizeof(double) * (size_t)sm->cap);
                sm->scene = realloc(sm->scene, sizeof(int) * (size_t)sm->cap);
                if (!sm->mae || !sm->scene) { free(buf); return -1; }
            }
            sm->mae[sm->n] = strtod(km + 6, NULL);
            sm->scene[sm->n] = (int)strtol(ks + 8, NULL, 10);
            sm->n++;
        }
        p = *eol ? eol + 1 : eol;
    }
    free(buf);
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double percentile(double *sorted, int n, double p) {
    if (n <= 0) return 0.0;
    double idx = p * (double)(n - 1);
    int lo = (int)idx;
    int hi = lo + 1 < n ? lo + 1 : lo;
    double frac = idx - lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

/* Split a comma list into malloc'd strings. */
static int split_list(const char *list, char ***out, int *n_out) {
    int n = 1;
    for (const char *p = list; *p; p++) if (*p == ',') n++;
    char **arr = malloc(sizeof(char *) * (size_t)n);
    if (!arr) return -1;
    int i = 0;
    const char *start = list;
    for (const char *p = list;; p++) {
        if (*p == ',' || *p == '\0') {
            size_t len = (size_t)(p - start);
            arr[i] = malloc(len + 1);
            if (!arr[i]) return -1;
            memcpy(arr[i], start, len);
            arr[i][len] = '\0';
            i++;
            start = p + 1;
            if (*p == '\0') break;
        }
    }
    *out = arr;
    *n_out = n;
    return 0;
}

int jp_g2d_bootstrap(const char *d6_list, const char *d7_list,
                     const char *d8_list, const char *out_path) {
    char **d6 = NULL, **d7 = NULL, **d8 = NULL;
    int n6 = 0, n7 = 0, n8 = 0;
    if (split_list(d6_list, &d6, &n6) != 0 ||
        split_list(d7_list, &d7, &n7) != 0 ||
        split_list(d8_list, &d8, &n8) != 0 || n6 != n7 || n6 != n8 ||
        n6 == 0) {
        fprintf(stderr, "g2d-bootstrap: seed lists must be non-empty and "
                        "equal length\n");
        return 2;
    }
    int nseeds = n6;
    const int draws = 2000;
    jp_rng rng;
    jp_rng_seed(&rng, 20261216ull);
    double *pool6 = malloc(sizeof(double) * (size_t)draws);
    double *pool7 = malloc(sizeof(double) * (size_t)draws);
    double *pt6_seed = malloc(sizeof(double) * (size_t)nseeds);
    double *pt7_seed = malloc(sizeof(double) * (size_t)nseeds);
    double **ci6_seed = malloc(sizeof(double *) * (size_t)nseeds);
    double **ci7_seed = malloc(sizeof(double *) * (size_t)nseeds);
    if (!pool6 || !pool7 || !pt6_seed || !pt7_seed || !ci6_seed || !ci7_seed)
        return 1;
    for (int i = 0; i < draws; i++) { pool6[i] = 0.0; pool7[i] = 0.0; }
    int total_scenes = 0;
    for (int si = 0; si < nseeds; si++) {
        scene_mae_t m6, m7, m8;
        if (scene_mae_load(d6[si], &m6) != 0 ||
            scene_mae_load(d7[si], &m7) != 0 ||
            scene_mae_load(d8[si], &m8) != 0) {
            fprintf(stderr, "g2d-bootstrap: cannot read rows for seed "
                            "index %d\n", si);
            return 1;
        }
        /* pair by scene index (rows are written in scene order);
         * verify the pairing explicitly, never assume it */
        int n = m6.n < m7.n ? m6.n : m7.n;
        n = n < m8.n ? n : m8.n;
        if (n == 0) return 1;
        for (int i = 0; i < n; i++)
            if (m6.scene[i] != m7.scene[i] || m6.scene[i] != m8.scene[i]) {
                fprintf(stderr, "g2d-bootstrap: scene pairing mismatch at "
                                "seed index %d row %d\n", si, i);
                return 1;
            }
        total_scenes += n;
        double s6 = 0.0, s7 = 0.0, s8 = 0.0;
        for (int i = 0; i < n; i++) {
            s6 += m6.mae[i]; s7 += m7.mae[i]; s8 += m8.mae[i];
        }
        double mean6 = s6 / n, mean7 = s7 / n, mean8 = s8 / n;
        pt6_seed[si] = mean6 > 0 ? (mean6 - mean8) / mean6 : 0.0;
        pt7_seed[si] = mean7 > 0 ? (mean7 - mean8) / mean7 : 0.0;
        double *b6 = malloc(sizeof(double) * (size_t)draws);
        double *b7 = malloc(sizeof(double) * (size_t)draws);
        if (!b6 || !b7) return 1;
        for (int dr = 0; dr < draws; dr++) {
            double a6 = 0.0, a7 = 0.0, a8 = 0.0;
            for (int i = 0; i < n; i++) {
                int idx = jp_rng_int(&rng, n);
                a6 += m6.mae[idx];
                a7 += m7.mae[idx];
                a8 += m8.mae[idx];
            }
            double mm6 = a6 / n, mm7 = a7 / n, mm8 = a8 / n;
            b6[dr] = mm6 > 0 ? (mm6 - mm8) / mm6 : 0.0;
            b7[dr] = mm7 > 0 ? (mm7 - mm8) / mm7 : 0.0;
            pool6[dr] += b6[dr] / nseeds;
            pool7[dr] += b7[dr] / nseeds;
        }
        qsort(b6, (size_t)draws, sizeof(double), cmp_double);
        qsort(b7, (size_t)draws, sizeof(double), cmp_double);
        ci6_seed[si] = malloc(sizeof(double) * 2);
        ci7_seed[si] = malloc(sizeof(double) * 2);
        ci6_seed[si][0] = percentile(b6, draws, 0.0125);
        ci6_seed[si][1] = percentile(b6, draws, 0.9875);
        ci7_seed[si][0] = percentile(b7, draws, 0.0125);
        ci7_seed[si][1] = percentile(b7, draws, 0.9875);
        free(b6); free(b7);
        free(m6.mae); free(m6.scene);
        free(m7.mae); free(m7.scene);
        free(m8.mae); free(m8.scene);
    }
    double pt6 = 0.0, pt7 = 0.0;
    for (int si = 0; si < nseeds; si++) { pt6 += pt6_seed[si]; pt7 += pt7_seed[si]; }
    pt6 /= nseeds;
    pt7 /= nseeds;
    qsort(pool6, (size_t)draws, sizeof(double), cmp_double);
    qsort(pool7, (size_t)draws, sizeof(double), cmp_double);
    double lo6 = percentile(pool6, draws, 0.0125);
    double hi6 = percentile(pool6, draws, 0.9875);
    double lo7 = percentile(pool7, draws, 0.0125);
    double hi7 = percentile(pool7, draws, 0.9875);
    /* MAE-component disposition per the frozen rule */
    const char *disp;
    if (hi6 < 0.0 || hi7 < 0.0) disp = "FAIL";
    else if (pt6 >= 0.05 && pt7 >= 0.05 && lo6 > 0.0 && lo7 > 0.0)
        disp = "PASS";
    else disp = "INCONCLUSIVE";
    {
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        jp_jw_key_int(&w, "bootstrap_draws", draws);
        jp_jw_key_obj_begin(&w, "d8_vs_d6");
        jp_jw_key_double(&w, "ci_hi", hi6);
        jp_jw_key_double(&w, "ci_lo", lo6);
        jp_jw_key_double(&w, "relative_reduction", pt6);
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "d8_vs_d7");
        jp_jw_key_double(&w, "ci_hi", hi7);
        jp_jw_key_double(&w, "ci_lo", lo7);
        jp_jw_key_double(&w, "relative_reduction", pt7);
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "mae_component_disposition", disp);
        jp_jw_key_double(&w, "margin_required", 0.05);
        jp_jw_key_int(&w, "n_scenes_total", total_scenes);
        jp_jw_key_int(&w, "n_seeds", nseeds);
        jp_jw_key_arr_begin(&w, "per_seed");
        for (int si = 0; si < nseeds; si++) {
            jp_jw_obj_begin(&w);
            jp_jw_key_obj_begin(&w, "d8_vs_d6");
            jp_jw_key_double(&w, "ci_hi", ci6_seed[si][1]);
            jp_jw_key_double(&w, "ci_lo", ci6_seed[si][0]);
            jp_jw_key_double(&w, "relative_reduction", pt6_seed[si]);
            jp_jw_obj_end(&w);
            jp_jw_key_obj_begin(&w, "d8_vs_d7");
            jp_jw_key_double(&w, "ci_hi", ci7_seed[si][1]);
            jp_jw_key_double(&w, "ci_lo", ci7_seed[si][0]);
            jp_jw_key_double(&w, "relative_reduction", pt7_seed[si]);
            jp_jw_obj_end(&w);
            jp_jw_key_int(&w, "seed_index", si);
            jp_jw_obj_end(&w);
        }
        jp_jw_arr_end(&w);
        jp_jw_obj_end(&w);
        if (w.error || jp_run_write_file(out_path, w.buf, w.len) != 0) {
            jp_jw_free(&w);
            return 1;
        }
        jp_jw_free(&w);
    }
    printf("g2d-bootstrap: D8 vs D6 relative reduction %.4f "
           "[%.4f, %.4f]; D8 vs D7 %.4f [%.4f, %.4f]; MAE component: %s\n",
           pt6, lo6, hi6, pt7, lo7, hi7, disp);
    return 0;
}
