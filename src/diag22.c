/* diag22.c ... gate G2.2 Work Order C driver. See diag22.h. */
#include "diag22.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "dataset.h"
#include "encoder.h"
#include "jsonw.h"
#include "losses.h"
#include "predictor.h"
#include "retina.h"
#include "rng.h"
#include "run_common.h"
#include "teacher.h"

typedef struct {
    const jp_config *cfg;
    const jp_dataset_params *dp;
    int D, Q, N;
    jp_query_grid grid;
    float *xy_norm, *ctx_lat, *tgt_lat, *target, *pred, *meta;
    unsigned char *mask;
} dws;

static int dws_init(dws *ws, const jp_config *cfg, const jp_dataset_params *dp,
                    int D, int Q, int N) {
    ws->cfg = cfg;
    ws->dp = dp;
    ws->D = D; ws->Q = Q; ws->N = N;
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

static void dws_free(dws *ws) {
    jp_query_grid_free(&ws->grid);
    free(ws->xy_norm); free(ws->ctx_lat); free(ws->tgt_lat);
    free(ws->target); free(ws->pred); free(ws->meta); free(ws->mask);
}

/* evaluate's pair_loss, mirrored step for step (see evaluate.c):
 * context (s_ctx, t_ctx), target (s_tgt, t_tgt) of one split. */
static double d22_pair_loss(dws *ws, jp_encoder *enc, jp_predictor *pred,
                            jp_encoder *teacher_enc,
                            const jp_split_data *sd, int s_ctx, int t_ctx,
                            int s_tgt, int t_tgt) {
    jp_run_xy_normalized(sd, s_tgt, t_tgt, ws->xy_norm);
    if (jp_encoder_forward(teacher_enc, jp_split_rgb(sd, s_tgt, t_tgt),
                           ws->xy_norm, jp_split_ray(sd, s_tgt, t_tgt),
                           jp_split_valid(sd, s_tgt, t_tgt), ws->N,
                           ws->tgt_lat) != 0)
        return -1.0;
    jp_pool_targets(ws->tgt_lat, jp_split_xy(sd, s_tgt, t_tgt),
                    jp_split_valid(sd, s_tgt, t_tgt), ws->N, ws->D,
                    &ws->grid, sd->W, sd->H, ws->target, ws->mask);
    jp_run_xy_normalized(sd, s_ctx, t_ctx, ws->xy_norm);
    if (jp_encoder_forward(enc, jp_split_rgb(sd, s_ctx, t_ctx),
                           ws->xy_norm, jp_split_ray(sd, s_ctx, t_ctx),
                           jp_split_valid(sd, s_ctx, t_ctx), ws->N,
                           ws->ctx_lat) != 0)
        return -1.0;
    jp_query_grid_meta(&ws->grid, ws->cfg, ws->dp, t_tgt, ws->meta);
    if (jp_predictor_forward(pred, ws->ctx_lat,
                             jp_split_valid(sd, s_ctx, t_ctx), ws->N,
                             ws->meta, ws->Q, ws->pred) != 0)
        return -1.0;
    return jp_loss_latent_mse(ws->pred, ws->target, ws->mask, ws->Q, ws->D);
}

/* Pooled teacher targets of one frame into out [Q][D] + mask. */
static int d22_pool_frame(dws *ws, jp_encoder *teacher_enc,
                          const jp_split_data *sd, int s, int t,
                          float *out, unsigned char *mask_out) {
    jp_run_xy_normalized(sd, s, t, ws->xy_norm);
    if (jp_encoder_forward(teacher_enc, jp_split_rgb(sd, s, t),
                           ws->xy_norm, jp_split_ray(sd, s, t),
                           jp_split_valid(sd, s, t), ws->N,
                           ws->tgt_lat) != 0)
        return -1;
    jp_pool_targets(ws->tgt_lat, jp_split_xy(sd, s, t),
                    jp_split_valid(sd, s, t), ws->N, ws->D, &ws->grid,
                    sd->W, sd->H, out, mask_out);
    return 0;
}

static double absmean(const float *x, long n) {
    if (!x || n <= 0) return 0.0;
    double s = 0.0;
    for (long i = 0; i < n; i++) s += fabs((double)x[i]);
    return s / (double)n;
}

int jp_diag22_run(const char *run_dir, const char *drift_dir,
                  const char *out_name) {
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
        fprintf(stderr, "diag22: cannot read run manifest %s\n", manifest_path);
        return 2;
    }
    if (strcmp(arm, "B1") != 0) {
        fprintf(stderr, "diag22: arm '%s' not supported (B1 only)\n", arm);
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, snap_path) != 0) return 2;
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    if (jp_run_ensure_dataset(&cfg, snap_path, dataset_dir) != 0) return 1;
    jp_checkpoint ck;
    if (jp_checkpoint_load(ckpt_path, &ck) != 0) return 2;
    int D = ck.d_model, Q = ck.n_queries;
    float tau = (float)jp_config_get_double(&cfg, "ema_tau", 0.99);

    jp_split_data train_sd, val_sd;
    if (jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                          JP_RETINA_UNIFORM, &train_sd) != 0 ||
        jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_VAL,
                          JP_RETINA_UNIFORM, &val_sd) != 0) {
        fprintf(stderr, "diag22: split loading failed\n");
        return 1;
    }
    int N = val_sd.N;
    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    jp_encoder_config ecfg = { D, enc_layers, n_heads, N, (uint64_t)training_seed_ll };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    jp_encoder *teacher_enc = jp_encoder_create(&ecfg);
    jp_predictor_config pcfg = { D, pred_layers, n_heads, Q, N,
                                 (uint64_t)training_seed_ll + 7919u };
    jp_predictor *pred = jp_predictor_create(&pcfg);
    dws ws;
    if (!enc || !teacher_enc || !pred || dws_init(&ws, &cfg, &dp, D, Q, N) != 0)
        return 1;
    if (jp_encoder_set_weights(enc, ck.enc_w, ck.enc_n) != 0 ||
        jp_encoder_set_weights(teacher_enc, ck.teacher_w, ck.enc_n) != 0 ||
        jp_predictor_set_weights(pred, ck.pred_w, ck.pred_n) != 0)
        return 1;
    jp_teacher_config tcfg = { tau, 0 };
    jp_teacher *teacher = jp_teacher_create(&tcfg);
    if (!teacher || jp_teacher_init_from(teacher, ck.teacher_w, ck.enc_n) != 0)
        return 1;
    char teacher_sha[65] = "";
    jp_teacher_hash(teacher, teacher_sha);
    int hash_match = strcmp(teacher_sha, teacher_sha_manifest) == 0;

    /* ---- train pass: own-teacher loss + constant fit ---- */
    double *csum = calloc((size_t)D, sizeof(double));
    long ccount = 0;
    double train_loss_sum = 0.0;
    long train_pairs = 0;
    float *target_buf = malloc(sizeof(float) * (size_t)Q * D);
    unsigned char *mask_buf = malloc((size_t)Q);
    if (!csum || !target_buf || !mask_buf) return 1;
    for (int s = 0; s < train_sd.n_scenes; s++) {
        for (int t = 0; t + 1 < train_sd.T; t++) {
            if (jp_run_pair_predict(enc, pred, teacher_enc, &train_sd, s, t,
                                    t + 1, &ws.grid, &cfg, &dp, D, NULL,
                                    ws.pred, target_buf, mask_buf) != 0)
                return 1;
            train_loss_sum += jp_loss_latent_mse(ws.pred, target_buf,
                                                 mask_buf, Q, D);
            train_pairs++;
            for (int q = 0; q < Q; q++) {
                if (!mask_buf[q]) continue;
                for (int d = 0; d < D; d++)
                    csum[d] += target_buf[(size_t)q * D + d];
                ccount++;
            }
        }
    }
    fprintf(stderr, "diag22: train pass done (%ld pairs)\n", train_pairs);
    fflush(stderr);
    double loss_train = train_pairs ? train_loss_sum / (double)train_pairs : 0.0;
    float *constant = malloc(sizeof(float) * (size_t)D);
    if (!constant) return 1;
    for (int d = 0; d < D; d++)
        constant[d] = ccount ? (float)(csum[d] / (double)ccount) : 0.0f;

    /* ---- validation pass ---- */
    long val_cap = (long)val_sd.n_scenes * (val_sd.T - 1) * Q;
    float *val_targets = malloc(sizeof(float) * (size_t)val_cap * D);
    long val_rows = 0;
    if (!val_targets) return 1;
    double val_loss_sum = 0.0, const_loss_sum = 0.0;
    long val_pairs = 0;
    double ctx_norm_sum = 0.0;
    long ctx_norm_n = 0;
    double pred_norm_sum = 0.0;
    long pred_norm_n = 0;
    double tgt_norm_sum = 0.0;
    float *ctx_buf = malloc(sizeof(float) * (size_t)N * D);
    if (!ctx_buf) return 1;
    for (int s = 0; s < val_sd.n_scenes; s++) {
        for (int t = 0; t + 1 < val_sd.T; t++) {
            if (jp_run_pair_predict(enc, pred, teacher_enc, &val_sd, s, t,
                                    t + 1, &ws.grid, &cfg, &dp, D, ctx_buf,
                                    ws.pred, target_buf, mask_buf) != 0)
                return 1;
            val_loss_sum += jp_loss_latent_mse(ws.pred, target_buf,
                                               mask_buf, Q, D);
            double cerr = 0.0;
            long mc = 0;
            for (int q = 0; q < Q; q++) {
                if (!mask_buf[q]) continue;
                double e2 = 0.0;
                for (int d = 0; d < D; d++) {
                    double e = (double)constant[d] - target_buf[(size_t)q * D + d];
                    e2 += e * e;
                }
                cerr += e2;
                mc++;
                memcpy(val_targets + (size_t)val_rows * D,
                       target_buf + (size_t)q * D, sizeof(float) * (size_t)D);
                val_rows++;
                double n2 = 0.0;
                for (int d = 0; d < D; d++) {
                    double v = target_buf[(size_t)q * D + d];
                    n2 += v * v;
                }
                tgt_norm_sum += sqrt(n2);
                double p2 = 0.0;
                for (int d = 0; d < D; d++) {
                    double v = ws.pred[(size_t)q * D + d];
                    p2 += v * v;
                }
                pred_norm_sum += sqrt(p2);
                pred_norm_n++;
            }
            const_loss_sum += mc ? cerr / (double)mc : 0.0;
            val_pairs++;
            const unsigned char *valid = jp_split_valid(&val_sd, s, t);
            for (int i = 0; i < N; i++) {
                if (!valid[i]) continue;
                double n2 = 0.0;
                for (int d = 0; d < D; d++) {
                    double v = ctx_buf[(size_t)i * D + d];
                    n2 += v * v;
                }
                ctx_norm_sum += sqrt(n2);
                ctx_norm_n++;
            }
        }
    }
    fprintf(stderr, "diag22: val pass done (%ld pairs)\n", val_pairs);
    fflush(stderr);
    double loss_val = val_pairs ? val_loss_sum / (double)val_pairs : 0.0;
    double const_val = val_pairs ? const_loss_sum / (double)val_pairs : 0.0;
    /* Constant loss on train, same per-pair convention. */
    double const_train_sum = 0.0;
    long ctr_pairs = 0;
    for (int s = 0; s < train_sd.n_scenes; s++) {
        for (int t = 0; t + 1 < train_sd.T; t++) {
            if (d22_pool_frame(&ws, teacher_enc, &train_sd, s, t + 1,
                               target_buf, mask_buf) != 0)
                return 1;
            double cerr = 0.0;
            long mc = 0;
            for (int q = 0; q < Q; q++) {
                if (!mask_buf[q]) continue;
                double e2 = 0.0;
                for (int d = 0; d < D; d++) {
                    double e = (double)constant[d] - target_buf[(size_t)q * D + d];
                    e2 += e * e;
                }
                cerr += e2;
                mc++;
            }
            const_train_sum += mc ? cerr / (double)mc : 0.0;
            ctr_pairs++;
        }
    }
    fprintf(stderr, "diag22: constant train pass done\n");
    fflush(stderr);
    double const_train = ctr_pairs ? const_train_sum / (double)ctr_pairs : 0.0;

    /* ---- target statistics (existing diagnostics, unchanged) ---- */
    jp_collapse_stats cstats;
    jp_collapse_diagnostics(val_targets, (int)val_rows, D, constant, &cstats);
    double *vmean = calloc((size_t)D, sizeof(double));
    double *vvar = calloc((size_t)D, sizeof(double));
    if (!vmean || !vvar) return 1;
    for (long i = 0; i < val_rows; i++)
        for (int d = 0; d < D; d++) vmean[d] += val_targets[(size_t)i * D + d];
    for (int d = 0; d < D; d++) vmean[d] /= (double)val_rows;
    for (long i = 0; i < val_rows; i++)
        for (int d = 0; d < D; d++) {
            double e = val_targets[(size_t)i * D + d] - vmean[d];
            vvar[d] += e * e;
        }
    double var_mean = 0.0, var_min = 1e30, var_max = 0.0, mean_norm2 = 0.0;
    long active_dims = 0;
    double mean_std = 0.0;
    for (int d = 0; d < D; d++) {
        vvar[d] /= (double)val_rows;
        var_mean += vvar[d];
        if (vvar[d] < var_min) var_min = vvar[d];
        if (vvar[d] > var_max) var_max = vvar[d];
        mean_norm2 += vmean[d] * vmean[d];
        mean_std += sqrt(vvar[d]);
    }
    var_mean /= (double)D;
    mean_std /= (double)D;
    for (int d = 0; d < D; d++)
        if (sqrt(vvar[d]) >= 0.01 * mean_std) active_dims++;

    /* ---- temporal specificity controls (validation) ---- */
    double ms_sum = 0.0, mt_sum = 0.0, mp_sum = 0.0;
    long ctrl_pairs = 0;
    float *alt_target = malloc(sizeof(float) * (size_t)Q * D);
    unsigned char *alt_mask = malloc((size_t)Q);
    if (!alt_target || !alt_mask) return 1;
    for (int s = 0; s < val_sd.n_scenes; s++) {
        for (int t = 0; t + 1 < val_sd.T; t++) {
            double l;
            l = d22_pair_loss(&ws, enc, pred, teacher_enc, &val_sd,
                              s, t, (s + 1) % val_sd.n_scenes, t + 1);
            if (l < 0) return 1;
            ms_sum += l;
            l = d22_pair_loss(&ws, enc, pred, teacher_enc, &val_sd,
                              s, t, s, (t + 3) % val_sd.T);
            if (l < 0) return 1;
            mt_sum += l;
            /* Persistence: pooled teacher targets of frame t as
             * the prediction for t+1, scored on the true mask. */
            if (d22_pool_frame(&ws, teacher_enc, &val_sd, s, t + 1,
                               target_buf, mask_buf) != 0)
                return 1;
            if (d22_pool_frame(&ws, teacher_enc, &val_sd, s, t,
                               alt_target, alt_mask) != 0)
                return 1;
            mp_sum += jp_loss_latent_mse(alt_target, target_buf,
                                         mask_buf, Q, D);
            ctrl_pairs++;
        }
    }
    fprintf(stderr, "diag22: controls pass done\n");
    fflush(stderr);
    double loss_ms = ctrl_pairs ? ms_sum / (double)ctrl_pairs : 0.0;
    double loss_mt = ctrl_pairs ? mt_sum / (double)ctrl_pairs : 0.0;
    double loss_mp = ctrl_pairs ? mp_sum / (double)ctrl_pairs : 0.0;

    /* ---- optional teacher drift ---- */
    int have_drift = 0;
    long drift_vs_step = -1;
    double drift_l2 = 0.0, drift_cos = 0.0, drift_tnorm = 0.0;
    long drift_pairs = 0;
    if (drift_dir) {
        char dpath[1200];
        snprintf(dpath, sizeof dpath, "%s/checkpoint.bin", drift_dir);
        jp_checkpoint dck;
        if (jp_checkpoint_load(dpath, &dck) != 0) return 2;
        if (dck.d_model != D || dck.enc_n != ck.enc_n ||
            dck.training_seed != ck.training_seed)
            return 2;
        jp_encoder *d_enc = jp_encoder_create(&ecfg);
        if (!d_enc || jp_encoder_set_weights(d_enc, dck.teacher_w,
                                             dck.enc_n) != 0)
            return 1;
        double l2_sum = 0.0, cos_sum = 0.0, tn_sum = 0.0;
        long cells = 0;
        for (int s = 0; s < val_sd.n_scenes; s++) {
            for (int t = 0; t + 1 < val_sd.T; t++) {
                if (d22_pool_frame(&ws, teacher_enc, &val_sd, s, t + 1,
                                   target_buf, mask_buf) != 0)
                    return 1;
                if (d22_pool_frame(&ws, d_enc, &val_sd, s, t + 1,
                                   alt_target, alt_mask) != 0)
                    return 1;
                for (int q = 0; q < Q; q++) {
                    if (!mask_buf[q] || !alt_mask[q]) continue;
                    double d2 = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                    for (int d = 0; d < D; d++) {
                        double a = target_buf[(size_t)q * D + d];
                        double b = alt_target[(size_t)q * D + d];
                        d2 += (a - b) * (a - b);
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                    }
                    l2_sum += sqrt(d2);
                    cos_sum += (na > 0 && nb > 0)
                        ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
                    tn_sum += sqrt(na);
                    cells++;
                }
                drift_pairs++;
            }
        }
        drift_l2 = cells ? l2_sum / (double)cells : 0.0;
        drift_cos = cells ? cos_sum / (double)cells : 0.0;
        drift_tnorm = cells ? tn_sum / (double)cells : 0.0;
        drift_vs_step = dck.step;
        have_drift = 1;
        jp_encoder_destroy(d_enc);
        jp_checkpoint_free(&dck);
    }

    /* ---- JSON artifact (sorted keys) ---- */
    {
        char out_path[1200];
        snprintf(out_path, sizeof out_path, "%s/%s", run_dir,
                 out_name ? out_name : "diag22.json");
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        jp_jw_key_str(&w, "arm", arm);
        jp_jw_key_int(&w, "checkpoint_step", ck.step);
        jp_jw_key_double(&w, "constant_loss_train", const_train);
        jp_jw_key_double(&w, "constant_loss_val", const_val);
        jp_jw_key_double(&w, "constant_mse_val_rows",
                         cstats.mean_predictor_mse);
        jp_jw_key_double(&w, "ctx_token_norm_mean",
                         ctx_norm_n ? ctx_norm_sum / (double)ctx_norm_n : 0.0);
        if (have_drift) {
            jp_jw_key_obj_begin(&w, "drift");
            jp_jw_key_double(&w, "mean_cosine", drift_cos);
            jp_jw_key_double(&w, "mean_l2", drift_l2);
            jp_jw_key_double(&w, "mean_target_norm", drift_tnorm);
            jp_jw_key_int(&w, "pairs", drift_pairs);
            jp_jw_key_int(&w, "vs_step", drift_vs_step);
            jp_jw_obj_end(&w);
        } else {
            jp_jw_key_null(&w, "drift");
        }
        jp_jw_key_double(&w, "loss_mismatch_persistence", loss_mp);
        jp_jw_key_double(&w, "loss_mismatch_scene", loss_ms);
        jp_jw_key_double(&w, "loss_mismatch_time", loss_mt);
        jp_jw_key_double(&w, "loss_train", loss_train);
        jp_jw_key_double(&w, "loss_val", loss_val);
        jp_jw_key_obj_begin(&w, "optim");
        jp_jw_key_double(&w, "ema_tau", tau);
        jp_jw_key_int(&w, "ema_updates", ck.step);
        jp_jw_key_double(&w, "enc_m_absmean", absmean(ck.enc_m, ck.enc_n));
        jp_jw_key_double(&w, "enc_v_absmean", absmean(ck.enc_v, ck.enc_n));
        jp_jw_key_bool(&w, "has_optim", ck.has_optim);
        jp_jw_key_double(&w, "pred_m_absmean", absmean(ck.pred_m, ck.pred_n));
        jp_jw_key_double(&w, "pred_v_absmean", absmean(ck.pred_v, ck.pred_n));
        jp_jw_key_int(&w, "sampler_offset", ck.sampler_offset);
        jp_jw_obj_end(&w);
        jp_jw_key_double(&w, "pred_row_norm_mean",
                         pred_norm_n ? pred_norm_sum / (double)pred_norm_n : 0.0);
        jp_jw_key_obj_begin(&w, "teacher");
        jp_jw_key_int(&w, "active_dims", active_dims);
        jp_jw_key_double(&w, "channel_std_mean", cstats.mean_channel_std);
        jp_jw_key_double(&w, "channel_std_min", cstats.min_channel_std);
        jp_jw_key_double(&w, "effective_rank", cstats.effective_rank);
        jp_jw_key_double(&w, "mean_norm", sqrt(mean_norm2));
        jp_jw_key_double(&w, "mean_pairwise_dist", cstats.mean_pairwise_dist);
        jp_jw_key_int(&w, "rows", val_rows);
        jp_jw_key_str(&w, "sha256", teacher_sha);
        jp_jw_key_double(&w, "target_row_norm_mean",
                         val_rows ? tgt_norm_sum / (double)val_rows : 0.0);
        jp_jw_key_double(&w, "var_max", var_max);
        jp_jw_key_double(&w, "var_mean", var_mean);
        jp_jw_key_double(&w, "var_min", var_min);
        jp_jw_obj_end(&w);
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

    printf("diag22 %s step %ld (seed %lld): train %.6f val %.6f "
           "const(tr %.6f, val %.6f) mismatch scene %.6f time %.6f "
           "persist %.6f rank %.1f/%d hash %s\n",
           arm, ck.step, training_seed_ll, loss_train, loss_val,
           const_train, const_val, loss_ms, loss_mt, loss_mp,
           cstats.effective_rank, D, hash_match ? "match" : "MISMATCH");
    if (have_drift)
        printf("  drift vs step %ld: mean L2 %.6f, mean cosine %.6f "
               "(target norm %.6f)\n",
               drift_vs_step, drift_l2, drift_cos, drift_tnorm);

    free(csum); free(constant); free(val_targets); free(vmean); free(vvar);
    free(target_buf); free(mask_buf); free(ctx_buf);
    free(alt_target); free(alt_mask);
    dws_free(&ws);
    jp_teacher_destroy(teacher);
    jp_predictor_destroy(pred);
    jp_encoder_destroy(teacher_enc);
    jp_encoder_destroy(enc);
    jp_checkpoint_free(&ck);
    jp_run_split_free(&train_sd);
    jp_run_split_free(&val_sd);
    return hash_match ? 0 : 1;
}
