/* evaluate.c ... metrics and controls for a finished run
 * (brief sections 8 and 9, gate G2). Everything here is computed
 * against the frozen checkpoint: the teacher hash is verified
 * against the run manifest before and after evaluation, and the
 * evaluator never writes to the checkpoint.
 *
 * Reported per split:
 *   loss_true            masked latent MSE on true (t -> t+1)
 *                        pairs, the run's own target space.
 *   constant_loss        the B0 yardstick in the same space: a
 *                        constant predictor FITTED on the training
 *                        split's targets, evaluated here. (Gizmo
 *                        qualification 2: never quote a constant
 *                        baseline from training statistics alone.)
 *   loss_mismatch_scene  context from scene s, target from scene
 *                        s+1: the scene-mismatch control.
 *   loss_mismatch_time   context frame t, target frame (t+3) mod
 *                        T of the SAME scene: the temporal
 *                        mismatch control. The two controls are
 *                        reported separately, never blended
 *                        (Gizmo qualification 1).
 *   diagnostics          non-collapse statistics of targets and
 *                        predictions (losses.h).
 *   probe                frozen linear probes of per-query depth:
 *                        trained features vs an untrained
 *                        (random) model vs metadata-only features.
 *                        Labels come from eval/truth.bin only and
 *                        never touch the model.
 *
 * Per-scene rows go to eval_<split>_rows.jsonl; the aggregate to
 * eval_<split>.json, both inside the run directory. */
#include "evaluate.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "jsonw.h"
#include "losses.h"
#include "predictor.h"
#include "probes.h"
#include "render.h"   /* JP_FAR_PLANE */
#include "retina.h"
#include "run_common.h"
#include "teacher.h"

typedef struct {
    const jp_config *cfg;
    const jp_dataset_params *dp;
    int D, Q, N;
    jp_query_grid grid;
    float *xy_norm, *ctx_lat, *tgt_lat, *target, *pred, *meta;
    unsigned char *mask;
} eval_ws;

static int ws_init(eval_ws *ws, const jp_config *cfg, const jp_dataset_params *dp,
                   int D, int Q, int N) {
    ws->cfg = cfg; ws->dp = dp; ws->D = D; ws->Q = Q; ws->N = N;
    if (jp_query_grid_build(&ws->grid, Q) != 0) return -1;
    ws->xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    ws->ctx_lat = malloc(sizeof(float) * (size_t)N * D);
    ws->tgt_lat = malloc(sizeof(float) * (size_t)N * D);
    ws->target = malloc(sizeof(float) * (size_t)Q * D);
    ws->pred = malloc(sizeof(float) * (size_t)Q * D);
    ws->meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    ws->mask = malloc((size_t)Q);
    if (!ws->xy_norm || !ws->ctx_lat || !ws->tgt_lat || !ws->target ||
        !ws->pred || !ws->meta || !ws->mask)
        return -1;
    return 0;
}

static void ws_free(eval_ws *ws) {
    jp_query_grid_free(&ws->grid);
    free(ws->xy_norm); free(ws->ctx_lat); free(ws->tgt_lat);
    free(ws->target); free(ws->pred); free(ws->meta); free(ws->mask);
}

/* One pair, context and target possibly from different scenes /
 * frames. Fills ws->pred (or the constant) and ws->target/mask.
 * Returns the masked MSE, or -1 on error. */
static double pair_loss(eval_ws *ws, jp_encoder *enc, jp_predictor *pred,
                        jp_encoder *teacher_enc, int is_b0, const float *constant,
                        const jp_split_data *sd_ctx, int s_ctx, int t_ctx,
                        const jp_split_data *sd_tgt, int s_tgt, int t_tgt,
                        int want_pred) {
    /* target side */
    jp_run_xy_normalized(sd_tgt, s_tgt, t_tgt, ws->xy_norm);
    if (jp_encoder_forward(teacher_enc, jp_split_rgb(sd_tgt, s_tgt, t_tgt),
                           ws->xy_norm, jp_split_ray(sd_tgt, s_tgt, t_tgt),
                           jp_split_valid(sd_tgt, s_tgt, t_tgt), ws->N,
                           ws->tgt_lat) != 0)
        return -1.0;
    jp_pool_targets(ws->tgt_lat, jp_split_xy(sd_tgt, s_tgt, t_tgt),
                    jp_split_valid(sd_tgt, s_tgt, t_tgt), ws->N, ws->D,
                    &ws->grid, sd_tgt->W, sd_tgt->H, ws->target, ws->mask);
    /* prediction side */
    if (is_b0) {
        for (int q = 0; q < ws->Q; q++)
            memcpy(ws->pred + (size_t)q * ws->D, constant,
                   sizeof(float) * (size_t)ws->D);
    } else {
        jp_run_xy_normalized(sd_ctx, s_ctx, t_ctx, ws->xy_norm);
        if (jp_encoder_forward(enc, jp_split_rgb(sd_ctx, s_ctx, t_ctx),
                               ws->xy_norm, jp_split_ray(sd_ctx, s_ctx, t_ctx),
                               jp_split_valid(sd_ctx, s_ctx, t_ctx), ws->N,
                               ws->ctx_lat) != 0)
            return -1.0;
        jp_query_grid_meta(&ws->grid, ws->cfg, ws->dp, t_tgt, ws->meta);
        if (jp_predictor_forward(pred, ws->ctx_lat,
                                 jp_split_valid(sd_ctx, s_ctx, t_ctx), ws->N,
                                 ws->meta, ws->Q, ws->pred) != 0)
            return -1.0;
    }
    (void)want_pred;
    return jp_loss_latent_mse(ws->pred, ws->target, ws->mask, ws->Q, ws->D);
}

/* mode: 0 true pairs, 1 scene mismatch, 2 time mismatch. */
static int loss_pass(eval_ws *ws, jp_encoder *enc, jp_predictor *pred,
                     jp_encoder *teacher_enc, int is_b0, const float *constant,
                     const jp_split_data *sd, int mode,
                     double *global_out, double *per_scene) {
    double total = 0.0;
    long pairs = 0;
    for (int s = 0; s < sd->n_scenes; s++) {
        double ssum = 0.0;
        long sp = 0;
        for (int t = 0; t + 1 < sd->T; t++) {
            int s_tgt = s, t_tgt = t + 1;
            if (mode == 1) s_tgt = (s + 1) % sd->n_scenes;
            if (mode == 2) t_tgt = (t + 3) % sd->T;
            double l = pair_loss(ws, enc, pred, teacher_enc, is_b0, constant,
                                 sd, s, t, sd, s_tgt, t_tgt, 0);
            if (l < 0) return -1;
            ssum += l;
            sp++;
        }
        per_scene[s] = sp ? ssum / (double)sp : 0.0;
        total += ssum;
        pairs += sp;
    }
    *global_out = pairs ? total / (double)pairs : 0.0;
    return 0;
}

/* ---- probe row collection ---- */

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

/* Mean depth of non-background pixels inside query cell q of one
 * truth frame. Returns 1 and sets *label if any such pixel. */
static int cell_depth_label(const jp_truth_data *td, int s, int t, int q,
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

static double probe_mae(jp_probe *probe, const rows_t *rows) {
    double total = 0.0;
    long cnt = 0;
    for (long i = 0; i < rows->n; i++) {
        if (!rows->ok[i]) continue;
        double e = fabs((double)jp_probe_predict(probe, rows->X + (size_t)i * rows->d)
                        - rows->y[i]);
        total += e;
        cnt++;
    }
    return cnt ? total / (double)cnt : 0.0;
}

int jp_evaluate_run(const char *run_dir, const char *split) {
    int split_id;
    if (strcmp(split, "train") == 0) split_id = JP_SPLIT_TRAIN;
    else if (strcmp(split, "val") == 0 || strcmp(split, "validation") == 0) split_id = JP_SPLIT_VAL;
    else if (strcmp(split, "test") == 0) split_id = JP_SPLIT_TEST;
    else {
        fprintf(stderr, "evaluate: unknown split '%s'\n", split);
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
        fprintf(stderr, "evaluate: cannot read run manifest %s\n", manifest_path);
        return 2;
    }
    int is_b0 = strcmp(arm, "B0") == 0;
    jp_config cfg;
    if (jp_config_load(&cfg, snap_path) != 0) {
        fprintf(stderr, "evaluate: cannot read config snapshot %s\n", snap_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    if (jp_run_ensure_dataset(&cfg, snap_path, dataset_dir) != 0) return 1;

    jp_checkpoint ck;
    if (jp_checkpoint_load(ckpt_path, &ck) != 0) {
        fprintf(stderr, "evaluate: cannot load checkpoint %s\n", ckpt_path);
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
        fprintf(stderr, "evaluate: split loading failed\n");
        return 1;
    }
    int N = eval_sd.N;

    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    jp_encoder_config ecfg = { D, enc_layers, n_heads, N, (uint64_t)training_seed_ll };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    jp_encoder *teacher_enc = jp_encoder_create(&ecfg);
    jp_predictor *pred = NULL;
    if (!is_b0) {
        jp_predictor_config pcfg = { D, pred_layers, n_heads, Q, N,
                                     (uint64_t)training_seed_ll + 7919u };
        pred = jp_predictor_create(&pcfg);
    }
    eval_ws ws;
    if (!enc || !teacher_enc || (!is_b0 && !pred) ||
        ws_init(&ws, &cfg, &dp, D, Q, N) != 0) {
        fprintf(stderr, "evaluate: allocation failure\n");
        return 1;
    }
    if (jp_encoder_set_weights(enc, ck.enc_w, ck.enc_n) != 0 ||
        jp_encoder_set_weights(teacher_enc, ck.teacher_w, ck.enc_n) != 0 ||
        (!is_b0 && jp_predictor_set_weights(pred, ck.pred_w, ck.pred_n) != 0)) {
        fprintf(stderr, "evaluate: checkpoint shape mismatch\n");
        return 1;
    }

    /* Teacher freeze verification, before. */
    jp_teacher_config tcfg = { 0.99f, 0 };
    jp_teacher *teacher = jp_teacher_create(&tcfg);
    if (jp_teacher_init_from(teacher, ck.teacher_w, ck.enc_n) != 0) return 1;
    char teacher_sha_before[65] = "";
    jp_teacher_hash(teacher, teacher_sha_before);

    /* Constant baseline fitted on TRAIN targets (qualification
     * 2). For B0 the run's own constant is exactly that fit. */
    float *constant = malloc(sizeof(float) * (size_t)D);
    if (is_b0) {
        memcpy(constant, ck.constant, sizeof(float) * (size_t)D);
    } else {
        double *sum = calloc((size_t)D, sizeof(double));
        long counted = 0;
        for (int s = 0; s < train_sd.n_scenes; s++)
            for (int t = 0; t + 1 < train_sd.T; t++) {
                /* targets only: reuse pair_loss machinery via a
                 * direct teacher forward + pool */
                jp_run_xy_normalized(&train_sd, s, t + 1, ws.xy_norm);
                if (jp_encoder_forward(teacher_enc,
                                       jp_split_rgb(&train_sd, s, t + 1),
                                       ws.xy_norm,
                                       jp_split_ray(&train_sd, s, t + 1),
                                       jp_split_valid(&train_sd, s, t + 1),
                                       N, ws.tgt_lat) != 0)
                    return 1;
                jp_pool_targets(ws.tgt_lat, jp_split_xy(&train_sd, s, t + 1),
                                jp_split_valid(&train_sd, s, t + 1), N, D,
                                &ws.grid, train_sd.W, train_sd.H,
                                ws.target, ws.mask);
                for (int q = 0; q < Q; q++) {
                    if (!ws.mask[q]) continue;
                    for (int d = 0; d < D; d++)
                        sum[d] += ws.target[(size_t)q * D + d];
                    counted++;
                }
            }
        for (int d = 0; d < D; d++) constant[d] = (float)(sum[d] / (double)counted);
        free(sum);
    }

    /* Latent losses: true pairs and the two separate controls. */
    double *per_true = malloc(sizeof(double) * (size_t)eval_sd.n_scenes);
    double *per_ms = malloc(sizeof(double) * (size_t)eval_sd.n_scenes);
    double *per_mt = malloc(sizeof(double) * (size_t)eval_sd.n_scenes);
    double loss_true = 0.0, loss_ms = 0.0, loss_mt = 0.0, constant_loss = 0.0;
    if (loss_pass(&ws, enc, pred, teacher_enc, is_b0, constant, &eval_sd, 0,
                  &loss_true, per_true) != 0 ||
        loss_pass(&ws, enc, pred, teacher_enc, is_b0, constant, &eval_sd, 1,
                  &loss_ms, per_ms) != 0 ||
        loss_pass(&ws, enc, pred, teacher_enc, is_b0, constant, &eval_sd, 2,
                  &loss_mt, per_mt) != 0)
        return 1;
    {
        /* Constant predictor evaluated on this split's targets. */
        double total = 0.0;
        long pairs = 0;
        for (int s = 0; s < eval_sd.n_scenes; s++)
            for (int t = 0; t + 1 < eval_sd.T; t++) {
                jp_run_xy_normalized(&eval_sd, s, t + 1, ws.xy_norm);
                if (jp_encoder_forward(teacher_enc,
                                       jp_split_rgb(&eval_sd, s, t + 1),
                                       ws.xy_norm,
                                       jp_split_ray(&eval_sd, s, t + 1),
                                       jp_split_valid(&eval_sd, s, t + 1),
                                       N, ws.tgt_lat) != 0)
                    return 1;
                jp_pool_targets(ws.tgt_lat, jp_split_xy(&eval_sd, s, t + 1),
                                jp_split_valid(&eval_sd, s, t + 1), N, D,
                                &ws.grid, eval_sd.W, eval_sd.H,
                                ws.target, ws.mask);
                double acc = 0.0;
                long mc = 0;
                for (int q = 0; q < Q; q++) {
                    if (!ws.mask[q]) continue;
                    double e2 = 0.0;
                    for (int d = 0; d < D; d++) {
                        double e = (double)constant[d] - ws.target[(size_t)q * D + d];
                        e2 += e * e;
                    }
                    acc += e2;
                    mc++;
                }
                total += mc ? acc / (double)mc : 0.0;
                pairs++;
            }
        constant_loss = pairs ? total / (double)pairs : 0.0;
    }
    double explained = constant_loss > 0 ? 1.0 - loss_true / constant_loss : 0.0;

    /* Non-collapse diagnostics over this split's target and
     * prediction rows (masked queries only). */
    jp_collapse_stats tgt_stats, pred_stats;
    {
        long cap_rows = (long)eval_sd.n_scenes * (eval_sd.T - 1) * Q;
        float *trows = malloc(sizeof(float) * (size_t)cap_rows * D);
        float *prows = malloc(sizeof(float) * (size_t)cap_rows * D);
        long nr = 0;
        for (int s = 0; s < eval_sd.n_scenes; s++)
            for (int t = 0; t + 1 < eval_sd.T; t++) {
                if (pair_loss(&ws, enc, pred, teacher_enc, is_b0, constant,
                              &eval_sd, s, t, &eval_sd, s, t + 1, 1) < 0)
                    return 1;
                for (int q = 0; q < Q; q++) {
                    if (!ws.mask[q]) continue;
                    memcpy(trows + (size_t)nr * D, ws.target + (size_t)q * D,
                           sizeof(float) * (size_t)D);
                    memcpy(prows + (size_t)nr * D, ws.pred + (size_t)q * D,
                           sizeof(float) * (size_t)D);
                    nr++;
                }
            }
        jp_collapse_diagnostics(trows, (int)nr, D, constant, &tgt_stats);
        jp_collapse_diagnostics(prows, (int)nr, D, NULL, &pred_stats);
        free(trows);
        free(prows);
    }

    /* Frozen depth probes: trained vs random vs metadata. */
    jp_encoder *enc_r = NULL;
    jp_predictor *pred_r = NULL;
    {
        jp_encoder_config rcfg = { D, enc_layers, n_heads, N,
                                   (uint64_t)training_seed_ll + 1000003u };
        enc_r = jp_encoder_create(&rcfg);
        if (!is_b0) {
            jp_predictor_config rpcfg = { D, pred_layers, n_heads, Q, N,
                                          (uint64_t)training_seed_ll + 1000003u + 7919u };
            pred_r = jp_predictor_create(&rpcfg);
        }
    }
    if (!enc_r || (!is_b0 && !pred_r)) return 1;

    double depth_range = 1.0;
    double mae_trained = 0.0, mae_random = 0.0, mae_meta = 0.0;
    {
        rows_t fit_tr = { 0 }, fit_rd = { 0 }, fit_me = { 0 };
        rows_t ev_tr = { 0 }, ev_rd = { 0 }, ev_me = { 0 };
        fit_tr.d = D + 2; fit_rd.d = D + 2; fit_me.d = JP_QUERY_META;
        ev_tr.d = D + 2; ev_rd.d = D + 2; ev_me.d = JP_QUERY_META;
        int feat_dim = D + 2 > JP_QUERY_META ? D + 2 : JP_QUERY_META;
        float *feat = malloc(sizeof(float) * (size_t)feat_dim);
        float *pred_copy = malloc(sizeof(float) * (size_t)Q * D);
        float *tgt_copy = malloc(sizeof(float) * (size_t)Q * D);
        float *rand_copy = malloc(sizeof(float) * (size_t)Q * D);
        if (!feat || !pred_copy || !tgt_copy || !rand_copy) return 1;
        double depth_min = 1e30, depth_max = -1e30;
        /* Two passes: fit rows from the TRAIN split, eval rows
         * from the requested split (identical when split==train).
         * The depth range is fixed from the train labels in
         * pass 0, before any probe is fitted. */
        for (int pass = 0; pass < 2; pass++) {
            const jp_split_data *sd = pass == 0 ? &train_sd : &eval_sd;
            const jp_truth_data *td = pass == 0 ? &train_td : &eval_td;
            rows_t *rtr = pass == 0 ? &fit_tr : &ev_tr;
            rows_t *rrd = pass == 0 ? &fit_rd : &ev_rd;
            rows_t *rme = pass == 0 ? &fit_me : &ev_me;
            for (int s = 0; s < sd->n_scenes; s++)
                for (int t = 0; t + 1 < sd->T; t++) {
                    /* trained features (ws.pred / ws.target) */
                    if (pair_loss(&ws, enc, pred, teacher_enc, is_b0, constant,
                                  sd, s, t, sd, s, t + 1, 1) < 0)
                        return 1;
                    memcpy(pred_copy, ws.pred, sizeof(float) * (size_t)Q * D);
                    memcpy(tgt_copy, ws.target, sizeof(float) * (size_t)Q * D);
                    /* random-model features, same construction */
                    if (is_b0) {
                        jp_run_xy_normalized(sd, s, t + 1, ws.xy_norm);
                        if (jp_encoder_forward(enc_r, jp_split_rgb(sd, s, t + 1),
                                               ws.xy_norm,
                                               jp_split_ray(sd, s, t + 1),
                                               jp_split_valid(sd, s, t + 1),
                                               N, ws.tgt_lat) != 0)
                            return 1;
                        jp_pool_targets(ws.tgt_lat, jp_split_xy(sd, s, t + 1),
                                        jp_split_valid(sd, s, t + 1), N, D,
                                        &ws.grid, sd->W, sd->H, ws.pred, ws.mask);
                        memcpy(rand_copy, ws.pred, sizeof(float) * (size_t)Q * D);
                    } else {
                        jp_run_xy_normalized(sd, s, t, ws.xy_norm);
                        if (jp_encoder_forward(enc_r, jp_split_rgb(sd, s, t),
                                               ws.xy_norm,
                                               jp_split_ray(sd, s, t),
                                               jp_split_valid(sd, s, t), N,
                                               ws.ctx_lat) != 0)
                            return 1;
                        jp_query_grid_meta(&ws.grid, &cfg, &dp, t + 1, ws.meta);
                        if (jp_predictor_forward(pred_r, ws.ctx_lat,
                                                 jp_split_valid(sd, s, t), N,
                                                 ws.meta, Q, ws.pred) != 0)
                            return 1;
                        memcpy(rand_copy, ws.pred, sizeof(float) * (size_t)Q * D);
                    }
                    jp_query_grid_meta(&ws.grid, &cfg, &dp, t + 1, ws.meta);
                    for (int q = 0; q < Q; q++) {
                        float label;
                        int ok = cell_depth_label(td, s, t + 1, q, ws.grid.g, &label);
                        if (ok && pass == 0) {
                            if (label < depth_min) depth_min = label;
                            if (label > depth_max) depth_max = label;
                        }
                        const float *src_tr = is_b0 ? tgt_copy : pred_copy;
                        for (int d = 0; d < D; d++)
                            feat[d] = src_tr[(size_t)q * D + d];
                        feat[D] = ws.grid.center_norm[(size_t)q * 2 + 0];
                        feat[D + 1] = ws.grid.center_norm[(size_t)q * 2 + 1];
                        if (rows_push(rtr, feat, ok ? label : 0.0f, ok) != 0) return 1;
                        for (int d = 0; d < D; d++)
                            feat[d] = rand_copy[(size_t)q * D + d];
                        if (rows_push(rrd, feat, ok ? label : 0.0f, ok) != 0) return 1;
                        if (rows_push(rme, ws.meta + (size_t)q * JP_QUERY_META,
                                      ok ? label : 0.0f, ok) != 0)
                            return 1;
                    }
                }
        }
        if (depth_max > depth_min) depth_range = depth_max - depth_min;
        jp_probe_config pqc = { D + 2, 0, 0, 0 };
        jp_probe *probe_tr = jp_probe_create(&pqc);
        jp_probe *probe_rd = jp_probe_create(&pqc);
        jp_probe_config mqc = { JP_QUERY_META, 0, 0, 0 };
        jp_probe *probe_me = jp_probe_create(&mqc);
        const double lambda = 1e-3;
        if (!probe_tr || !probe_rd || !probe_me ||
            jp_probe_fit(probe_tr, fit_tr.X, fit_tr.y, fit_tr.ok, fit_tr.n, lambda) != 0 ||
            jp_probe_fit(probe_rd, fit_rd.X, fit_rd.y, fit_rd.ok, fit_rd.n, lambda) != 0 ||
            jp_probe_fit(probe_me, fit_me.X, fit_me.y, fit_me.ok, fit_me.n, lambda) != 0)
            return 1;
        mae_trained = probe_mae(probe_tr, &ev_tr);
        mae_random = probe_mae(probe_rd, &ev_rd);
        mae_meta = probe_mae(probe_me, &ev_me);
        jp_probe_destroy(probe_tr);
        jp_probe_destroy(probe_rd);
        jp_probe_destroy(probe_me);
        rows_free(&fit_tr); rows_free(&fit_rd); rows_free(&fit_me);
        rows_free(&ev_tr); rows_free(&ev_rd); rows_free(&ev_me);
        free(feat); free(pred_copy); free(tgt_copy); free(rand_copy);
    }

    /* Teacher freeze verification, after. */
    char teacher_sha_after[65] = "";
    jp_teacher_hash(teacher, teacher_sha_after);
    int hash_match = strcmp(teacher_sha_before, teacher_sha_manifest) == 0 &&
                     strcmp(teacher_sha_after, teacher_sha_manifest) == 0;

    /* Per-scene rows. */
    {
        char rows_path[1200];
        snprintf(rows_path, sizeof rows_path, "%s/eval_%s_rows.jsonl", run_dir, split);
        FILE *rf = fopen(rows_path, "wb");
        if (!rf) return 1;
        jp_dataset_params dp2 = dp;
        for (int s = 0; s < eval_sd.n_scenes; s++) {
            uint64_t seedv = jp_dataset_scene_seed(&dp2, split_id, s);
            fprintf(rf, "{\"loss_mismatch_scene\":%.8g,\"loss_mismatch_time\":%.8g,"
                        "\"loss_true\":%.8g,\"scene\":%d,\"seed\":%llu}\n",
                    per_ms[s], per_mt[s], per_true[s], s,
                    (unsigned long long)seedv);
        }
        fclose(rf);
    }

    /* Aggregate metrics JSON (sorted keys, per the house writer). */
    {
        char out_path[1200];
        snprintf(out_path, sizeof out_path, "%s/eval_%s.json", run_dir, split);
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        jp_jw_key_str(&w, "arm", arm);
        jp_jw_key_int(&w, "checkpoint_step", (long long)ck.step);
        jp_jw_key_double(&w, "constant_loss", constant_loss);
        jp_jw_key_double(&w, "depth_range", depth_range);
        jp_jw_key_double(&w, "explained_variance", explained);
        jp_jw_key_double(&w, "loss_mismatch_scene", loss_ms);
        jp_jw_key_double(&w, "loss_mismatch_time", loss_mt);
        jp_jw_key_double(&w, "loss_true", loss_true);
        jp_jw_key_int(&w, "pairs", (long long)eval_sd.n_scenes * (eval_sd.T - 1));
        jp_jw_key_obj_begin(&w, "predictions_diag");
        jp_jw_key_double(&w, "effective_rank", pred_stats.effective_rank);
        jp_jw_key_double(&w, "mean_channel_std", pred_stats.mean_channel_std);
        jp_jw_key_double(&w, "mean_pairwise_dist", pred_stats.mean_pairwise_dist);
        jp_jw_key_double(&w, "mean_predictor_mse", pred_stats.mean_predictor_mse);
        jp_jw_key_double(&w, "min_channel_std", pred_stats.min_channel_std);
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "probe");
        jp_jw_key_double(&w, "depth_mae_metadata", mae_meta);
        jp_jw_key_double(&w, "depth_mae_norm_metadata", mae_meta / depth_range);
        jp_jw_key_double(&w, "depth_mae_norm_random", mae_random / depth_range);
        jp_jw_key_double(&w, "depth_mae_norm_trained", mae_trained / depth_range);
        jp_jw_key_double(&w, "depth_mae_random", mae_random);
        jp_jw_key_double(&w, "depth_mae_trained", mae_trained);
        jp_jw_key_str(&w, "fit_split", "train");
        jp_jw_key_double(&w, "lambda", 1e-3);
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "split", JP_SPLIT_NAMES[split_id]);
        jp_jw_key_obj_begin(&w, "targets_diag");
        jp_jw_key_double(&w, "effective_rank", tgt_stats.effective_rank);
        jp_jw_key_double(&w, "mean_channel_std", tgt_stats.mean_channel_std);
        jp_jw_key_double(&w, "mean_pairwise_dist", tgt_stats.mean_pairwise_dist);
        jp_jw_key_double(&w, "mean_predictor_mse", tgt_stats.mean_predictor_mse);
        jp_jw_key_double(&w, "min_channel_std", tgt_stats.min_channel_std);
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "teacher_hash_after", teacher_sha_after);
        jp_jw_key_str(&w, "teacher_hash_before", teacher_sha_before);
        jp_jw_key_str(&w, "teacher_hash_manifest", teacher_sha_manifest);
        jp_jw_key_bool(&w, "teacher_hash_match", hash_match);
        jp_jw_obj_end(&w);
        if (w.error) { jp_jw_free(&w); return 1; }
        if (jp_run_write_file(out_path, w.buf, w.len) != 0) { jp_jw_free(&w); return 1; }
        jp_jw_free(&w);
    }

    printf("evaluate %s on %s: loss_true %.6f, constant %.6f (explained %.3f), "
           "mismatch scene %.6f, mismatch time %.6f\n",
           arm, JP_SPLIT_NAMES[split_id], loss_true, constant_loss, explained,
           loss_ms, loss_mt);
    printf("probe depth MAE (normalized): trained %.4f, random %.4f, "
           "metadata %.4f; teacher hash match: %s\n",
           mae_trained / depth_range, mae_random / depth_range,
           mae_meta / depth_range, hash_match ? "yes" : "NO");

    free(per_true); free(per_ms); free(per_mt);
    free(constant);
    jp_teacher_destroy(teacher);
    if (pred_r) jp_predictor_destroy(pred_r);
    jp_encoder_destroy(enc_r);
    ws_free(&ws);
    if (pred) jp_predictor_destroy(pred);
    jp_encoder_destroy(teacher_enc);
    jp_encoder_destroy(enc);
    jp_checkpoint_free(&ck);
    jp_run_truth_free(&train_td);
    jp_run_truth_free(&eval_td);
    jp_run_split_free(&train_sd);
    jp_run_split_free(&eval_sd);
    return hash_match ? 0 : 1;
}
