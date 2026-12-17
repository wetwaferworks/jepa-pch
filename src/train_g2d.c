/* train_g2d.c ... see train_g2d.h. The branch trainer mirrors
 * train.c's B1 protocol exactly (same loss, gradient scaling,
 * optimizer defaults, sampler construction) with the uniform
 * split replaced by the branch's own samples, so a branch is a
 * G2 JEPA in every respect except its sensor. */
#include "train_g2d.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "encoder.h"
#include "g2d.h"
#include "g2d_arm.h"
#include "jsonw.h"
#include "losses.h"
#include "nn.h"
#include "predictor.h"
#include "rng.h"
#include "run_common.h"
#include "sha256.h"
#include "teacher.h"

static int run_dir_fresh(const char *out_dir) {
    char mp[1200];
    snprintf(mp, sizeof mp, "%s/manifest.json", out_dir);
    struct stat st;
    return stat(mp, &st) != 0;
}

static void dataset_manifest_sha(const char *dataset_dir, char out[65]) {
    char mp[1200];
    snprintf(mp, sizeof mp, "%s/manifest.json", dataset_dir);
    if (jp_sha256_file_hex(mp, out) != 0) strcpy(out, "");
}

/* ================= branch trainer ================= */

typedef struct {
    const jp_config *cfg;
    const jp_dataset_params *dp;
    int D, Q, N;
    jp_query_grid grid;
    float *xy_norm, *ctx_lat, *tgt_lat, *target, *pred, *d_pred, *d_ctx, *meta;
    unsigned char *mask;
} bws;

static int bws_init(bws *ws, const jp_config *cfg, const jp_dataset_params *dp,
                    int D, int Q, int N) {
    ws->cfg = cfg; ws->dp = dp; ws->D = D; ws->Q = Q; ws->N = N;
    if (jp_query_grid_build(&ws->grid, Q) != 0) return -1;
    ws->xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    ws->ctx_lat = malloc(sizeof(float) * (size_t)N * D);
    ws->tgt_lat = malloc(sizeof(float) * (size_t)N * D);
    ws->target = malloc(sizeof(float) * (size_t)Q * D);
    ws->pred = malloc(sizeof(float) * (size_t)Q * D);
    ws->d_pred = malloc(sizeof(float) * (size_t)Q * D);
    ws->d_ctx = malloc(sizeof(float) * (size_t)N * D);
    ws->meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    ws->mask = malloc((size_t)Q);
    if (!ws->xy_norm || !ws->ctx_lat || !ws->tgt_lat || !ws->target ||
        !ws->pred || !ws->d_pred || !ws->d_ctx || !ws->meta || !ws->mask)
        return -1;
    return 0;
}

static void bws_free(bws *ws) {
    jp_query_grid_free(&ws->grid);
    free(ws->xy_norm); free(ws->ctx_lat); free(ws->tgt_lat);
    free(ws->target); free(ws->pred); free(ws->d_pred); free(ws->d_ctx);
    free(ws->meta); free(ws->mask);
}

static int bws_targets(bws *ws, jp_encoder *teacher_enc,
                       const jp_split_data *sd, int s, int t) {
    jp_run_xy_normalized(sd, s, t + 1, ws->xy_norm);
    if (jp_encoder_forward(teacher_enc, jp_split_rgb(sd, s, t + 1),
                           ws->xy_norm, jp_split_ray(sd, s, t + 1),
                           jp_split_valid(sd, s, t + 1), ws->N,
                           ws->tgt_lat) != 0)
        return -1;
    jp_pool_targets(ws->tgt_lat, jp_split_xy(sd, s, t + 1),
                    jp_split_valid(sd, s, t + 1), ws->N, ws->D, &ws->grid,
                    sd->W, sd->H, ws->target, ws->mask);
    return 0;
}

/* ---- periodic resume state --------------------------------------
 * Campaign robustness: the bench host restarts without warning and
 * a branch run is tens of minutes, so every JP_G2D_SAVE_EVERY steps
 * the FULL training state is serialized to <out>/resume_state.bin
 * (written to a .tmp sibling, then renamed into place). Relaunching
 * the same command into the same directory resumes from the last
 * saved state, bit-identical to an uninterrupted run: the sampler
 * is exactly the (rng, order, in_epoch) triple, and every other
 * stateful object (weights, Adam moments, EMA teacher) is in the
 * file. A completed run keeps its resume_state.bin as provenance;
 * it is never read once manifest.json exists. */
#define JP_G2D_SAVE_EVERY 250
#define JP_G2D_RESUME_MAGIC 0x4A325253u /* "J2RS" */

static int branch_resume_save(const char *out_dir, uint64_t eff_seed,
                              long step, long steps_target,
                              const jp_rng *rng, const int *order,
                              int in_epoch, int pairs_per_epoch,
                              jp_encoder *enc, jp_predictor *pred,
                              jp_teacher *teacher, long enc_n, long pred_n) {
    char tmp[1200], dst[1200];
    snprintf(tmp, sizeof tmp, "%s/resume_state.bin.tmp", out_dir);
    snprintf(dst, sizeof dst, "%s/resume_state.bin", out_dir);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int rc = 0;
    uint32_t magic = JP_G2D_RESUME_MAGIC;
    int64_t st = step, tg = steps_target;
    int32_t ie = in_epoch, ppe = pairs_per_epoch;
    rc |= fwrite(&magic, 4, 1, f) != 1;
    rc |= fwrite(&eff_seed, 8, 1, f) != 1;
    rc |= fwrite(&st, 8, 1, f) != 1;
    rc |= fwrite(&tg, 8, 1, f) != 1;
    rc |= fwrite(&ie, 4, 1, f) != 1;
    rc |= fwrite(&ppe, 4, 1, f) != 1;
    rc |= fwrite(rng->s, 8, 4, f) != 4;
    rc |= fwrite(order, sizeof(int), (size_t)pairs_per_epoch, f) !=
          (size_t)pairs_per_epoch;
    float *em, *ev, *pm, *pv;
    jp_encoder_optim_state(enc, &em, &ev);
    jp_predictor_optim_state(pred, &pm, &pv);
    const float *tw = jp_teacher_weights(teacher, NULL);
    rc |= fwrite(jp_encoder_weights(enc), sizeof(float), (size_t)enc_n, f) != (size_t)enc_n;
    rc |= fwrite(jp_predictor_weights(pred), sizeof(float), (size_t)pred_n, f) != (size_t)pred_n;
    rc |= fwrite(tw, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n;
    rc |= fwrite(em, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n;
    rc |= fwrite(ev, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n;
    rc |= fwrite(pm, sizeof(float), (size_t)pred_n, f) != (size_t)pred_n;
    rc |= fwrite(pv, sizeof(float), (size_t)pred_n, f) != (size_t)pred_n;
    if (fclose(f) != 0) rc = 1;
    if (rc) return -1;
    return rename(tmp, dst);
}

/* Returns 1 when a matching resume state was loaded (and *step_out
 * set), 0 when there is nothing to resume, -1 on a corrupt file. */
static int branch_resume_load(const char *out_dir, uint64_t eff_seed,
                              long steps_target, jp_rng *rng, int *order,
                              int *in_epoch, int pairs_per_epoch,
                              jp_encoder *enc, jp_predictor *pred,
                              jp_teacher *teacher, long enc_n, long pred_n,
                              long *step_out) {
    char path[1200];
    snprintf(path, sizeof path, "%s/resume_state.bin", out_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t magic = 0;
    uint64_t es = 0;
    int64_t st = 0, tg = 0;
    int32_t ie = 0, ppe = 0;
    int ok = fread(&magic, 4, 1, f) == 1 && magic == JP_G2D_RESUME_MAGIC &&
             fread(&es, 8, 1, f) == 1 && es == eff_seed &&
             fread(&st, 8, 1, f) == 1 &&
             fread(&tg, 8, 1, f) == 1 && tg == steps_target &&
             fread(&ie, 4, 1, f) == 1 &&
             fread(&ppe, 4, 1, f) == 1 && ppe == pairs_per_epoch &&
             st >= 0 && st < steps_target;
    if (!ok) { fclose(f); return -1; }
    if (fread(rng->s, 8, 4, f) != 4 ||
        fread(order, sizeof(int), (size_t)pairs_per_epoch, f) !=
            (size_t)pairs_per_epoch) {
        fclose(f);
        return -1;
    }
    float *buf = malloc(sizeof(float) * (size_t)(enc_n > pred_n ? enc_n : pred_n));
    float *em, *ev, *pm, *pv;
    jp_encoder_optim_state(enc, &em, &ev);
    jp_predictor_optim_state(pred, &pm, &pv);
    int rc = 0;
    if (!buf) rc = 1;
    if (!rc && (fread(buf, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n ||
                jp_encoder_set_weights(enc, buf, enc_n) != 0)) rc = 1;
    if (!rc && (fread(buf, sizeof(float), (size_t)pred_n, f) != (size_t)pred_n ||
                jp_predictor_set_weights(pred, buf, pred_n) != 0)) rc = 1;
    if (!rc && (fread(buf, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n ||
                jp_teacher_init_from(teacher, buf, enc_n) != 0)) rc = 1;
    if (!rc && fread(em, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n) rc = 1;
    if (!rc && fread(ev, sizeof(float), (size_t)enc_n, f) != (size_t)enc_n) rc = 1;
    if (!rc && fread(pm, sizeof(float), (size_t)pred_n, f) != (size_t)pred_n) rc = 1;
    if (!rc && fread(pv, sizeof(float), (size_t)pred_n, f) != (size_t)pred_n) rc = 1;
    free(buf);
    fclose(f);
    if (rc) return -1;
    *in_epoch = ie;
    *step_out = (long)st;
    return 1;
}

#define JP_G2D_FRESUME_MAGIC 0x4A324653u /* "J2FS" */

static int fusion_resume_save(const char *out_dir, uint64_t fseed,
                              long step, long steps_target,
                              const jp_rng *rng, const int *scene_order,
                              const int *tau_order, int n_scenes,
                              int taus_per_scene, int si, int ti,
                              jp_fusion *fus) {
    char tmp[1200], dst[1200];
    snprintf(tmp, sizeof tmp, "%s/resume_state.bin.tmp", out_dir);
    snprintf(dst, sizeof dst, "%s/resume_state.bin", out_dir);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    long np = jp_fusion_param_count(fus);
    float *m, *v;
    jp_fusion_optim_state(fus, &m, &v);
    uint32_t magic = JP_G2D_FRESUME_MAGIC;
    int64_t st = step, tg = steps_target;
    int32_t ns = n_scenes, tp = taus_per_scene, s32 = si, t32 = ti;
    int rc = 0;
    rc |= fwrite(&magic, 4, 1, f) != 1;
    rc |= fwrite(&fseed, 8, 1, f) != 1;
    rc |= fwrite(&st, 8, 1, f) != 1;
    rc |= fwrite(&tg, 8, 1, f) != 1;
    rc |= fwrite(&ns, 4, 1, f) != 1;
    rc |= fwrite(&tp, 4, 1, f) != 1;
    rc |= fwrite(&s32, 4, 1, f) != 1;
    rc |= fwrite(&t32, 4, 1, f) != 1;
    rc |= fwrite(rng->s, 8, 4, f) != 4;
    rc |= fwrite(scene_order, sizeof(int), (size_t)n_scenes, f) != (size_t)n_scenes;
    rc |= fwrite(tau_order, sizeof(int), (size_t)taus_per_scene, f) != (size_t)taus_per_scene;
    rc |= fwrite(jp_fusion_weights(fus), sizeof(float), (size_t)np, f) != (size_t)np;
    rc |= fwrite(m, sizeof(float), (size_t)np, f) != (size_t)np;
    rc |= fwrite(v, sizeof(float), (size_t)np, f) != (size_t)np;
    if (fclose(f) != 0) rc = 1;
    if (rc) return -1;
    return rename(tmp, dst);
}

static int fusion_resume_load(const char *out_dir, uint64_t fseed,
                              long steps_target, jp_rng *rng,
                              int *scene_order, int *tau_order,
                              int n_scenes, int taus_per_scene,
                              jp_fusion *fus, long *step_out,
                              int *si_out, int *ti_out) {
    char path[1200];
    snprintf(path, sizeof path, "%s/resume_state.bin", out_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t magic = 0;
    uint64_t fs = 0;
    int64_t st = 0, tg = 0;
    int32_t ns = 0, tp = 0, s32 = 0, t32 = 0;
    int ok = fread(&magic, 4, 1, f) == 1 && magic == JP_G2D_FRESUME_MAGIC &&
             fread(&fs, 8, 1, f) == 1 && fs == fseed &&
             fread(&st, 8, 1, f) == 1 &&
             fread(&tg, 8, 1, f) == 1 && tg == steps_target &&
             fread(&ns, 4, 1, f) == 1 && ns == n_scenes &&
             fread(&tp, 4, 1, f) == 1 && tp == taus_per_scene &&
             fread(&s32, 4, 1, f) == 1 && fread(&t32, 4, 1, f) == 1 &&
             st >= 0 && st < steps_target;
    if (!ok) { fclose(f); return -1; }
    long np = jp_fusion_param_count(fus);
    float *m, *v;
    jp_fusion_optim_state(fus, &m, &v);
    int rc = 0;
    if (fread(rng->s, 8, 4, f) != 4) rc = 1;
    if (!rc && fread(scene_order, sizeof(int), (size_t)n_scenes, f) != (size_t)n_scenes) rc = 1;
    if (!rc && fread(tau_order, sizeof(int), (size_t)taus_per_scene, f) != (size_t)taus_per_scene) rc = 1;
    float *buf = malloc(sizeof(float) * (size_t)np);
    if (!buf) rc = 1;
    if (!rc && (fread(buf, sizeof(float), (size_t)np, f) != (size_t)np ||
                jp_fusion_set_weights(fus, buf, np) != 0)) rc = 1;
    if (!rc && fread(m, sizeof(float), (size_t)np, f) != (size_t)np) rc = 1;
    if (!rc && fread(v, sizeof(float), (size_t)np, f) != (size_t)np) rc = 1;
    free(buf);
    fclose(f);
    if (rc) return -1;
    *step_out = (long)st;
    *si_out = s32;
    *ti_out = t32;
    return 1;
}

static double bws_eval_loss(bws *ws, jp_encoder *enc, jp_predictor *pred,
                            jp_encoder *teacher_enc, const jp_split_data *sd) {
    double total = 0.0;
    long pairs = 0;
    for (int s = 0; s < sd->n_scenes; s++)
        for (int t = 0; t + 1 < sd->T; t++) {
            if (jp_run_pair_predict(enc, pred, teacher_enc, sd, s, t, t + 1,
                                    &ws->grid, ws->cfg, ws->dp, ws->D,
                                    NULL, ws->pred, ws->target, ws->mask) != 0)
                return -1.0;
            total += jp_loss_latent_mse(ws->pred, ws->target, ws->mask,
                                        ws->Q, ws->D);
            pairs++;
        }
    return pairs ? total / (double)pairs : 0.0;
}

int jp_g2d_train_branch(const char *config_path, const char *branch_id,
                        unsigned long seed, long steps_override,
                        const char *out_dir) {
    jp_g2d_branch_spec spec;
    if (jp_g2d_branch_parse(branch_id, &spec) != 0) {
        fprintf(stderr, "train-branch: unknown branch id '%s'\n", branch_id);
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, config_path) != 0) {
        fprintf(stderr, "train-branch: cannot read config %s\n", config_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    char dataset_dir[1024];
    if (jp_run_dataset_dir(config_path, dataset_dir, sizeof dataset_dir) != 0)
        return 2;
    if (jp_run_ensure_dataset(&cfg, config_path, dataset_dir) != 0) {
        fprintf(stderr, "train-branch: dataset generation failed\n");
        return 1;
    }
    if (!run_dir_fresh(out_dir)) {
        fprintf(stderr, "train-branch: %s already contains a run manifest; "
                        "refusing to overwrite\n", out_dir);
        return 1;
    }
    if (jp_run_mkdir_p(out_dir) != 0) return 1;
    char snap_path[1200];
    snprintf(snap_path, sizeof snap_path, "%s/config_snapshot.conf", out_dir);
    if (jp_run_copy_file(config_path, snap_path) != 0) return 1;
    char config_sha[65] = "";
    jp_sha256_file_hex(snap_path, config_sha);
    char dm_sha[65];
    dataset_manifest_sha(dataset_dir, dm_sha);
    char git_commit[65];
    jp_run_git_commit(git_commit);
    const char *run_id = strrchr(out_dir, '/');
    run_id = run_id ? run_id + 1 : out_dir;

    int D = jp_config_get_int(&cfg, "d_model", 64);
    int Q = jp_config_get_int(&cfg, "n_queries", 64);
    float tau = (float)jp_config_get_double(&cfg, "ema_tau", 0.99);
    float lr = (float)jp_config_get_double(&cfg, "lr", 3e-4);
    float wd = (float)jp_config_get_double(&cfg, "weight_decay", 0.05);
    float clip = (float)jp_config_get_double(&cfg, "grad_clip", 1.0);
    long steps = steps_override >= 0 ? steps_override
                                     : jp_config_get_int(&cfg, "train_steps", 8000);
    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    int log_every = jp_config_get_int(&cfg, "log_every", 100);
    int val_every = jp_config_get_int(&cfg, "val_every", 500);
    uint64_t eff_seed = jp_g2d_branch_seed(&spec, seed);

    jp_g2d_branch_data train_bd, val_bd;
    if (jp_g2d_load_branch(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN, &spec,
                           &train_bd) != 0 ||
        jp_g2d_load_branch(&cfg, &dp, dataset_dir, JP_SPLIT_VAL, &spec,
                           &val_bd) != 0) {
        fprintf(stderr, "train-branch: split loading failed\n");
        return 1;
    }
    const jp_split_data *train_sd = &train_bd.sd;
    const jp_split_data *val_sd = &val_bd.sd;
    int N = train_sd->N;

    jp_encoder_config ecfg = { D, enc_layers, n_heads, N, eff_seed };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    jp_encoder *teacher_enc = jp_encoder_create(&ecfg);
    jp_teacher_config tcfg = { tau, eff_seed };
    jp_teacher *teacher = jp_teacher_create(&tcfg);
    jp_predictor_config pcfg = { D, pred_layers, n_heads, Q, N,
                                 eff_seed + 7919u };
    jp_predictor *pred = jp_predictor_create(&pcfg);
    bws ws;
    if (!enc || !teacher_enc || !teacher || !pred ||
        bws_init(&ws, &cfg, &dp, D, Q, N) != 0) {
        fprintf(stderr, "train-branch: allocation failure\n");
        return 1;
    }
    long enc_n = jp_encoder_param_count(enc);
    long pred_n = jp_predictor_param_count(pred);
    if (jp_teacher_init_from(teacher, jp_encoder_weights(enc), enc_n) != 0)
        return 1;

    char metrics_path[1200], ckpt_path[1200], manifest_path[1200];
    snprintf(metrics_path, sizeof metrics_path, "%s/metrics.jsonl", out_dir);
    snprintf(ckpt_path, sizeof ckpt_path, "%s/checkpoint.bin", out_dir);
    snprintf(manifest_path, sizeof manifest_path, "%s/manifest.json", out_dir);

    /* resume state (see branch_resume_save): restored before the
     * metrics file is opened so a resumed run appends */
    long resume_step = 0;
    int resumed = 0;
    int pairs_per_epoch = steps > 0
        ? train_sd->n_scenes * (train_sd->T - 1) : 0;
    int *order = NULL;
    jp_rng rng;
    int in_epoch = 0;
    if (steps > 0) {
        order = malloc(sizeof(int) * (size_t)pairs_per_epoch);
        if (!order) return 1;
        for (int i = 0; i < pairs_per_epoch; i++) order[i] = i;
        jp_rng_seed(&rng, eff_seed * 1000003ull + 17ull);
        in_epoch = pairs_per_epoch;
        int rl = branch_resume_load(out_dir, eff_seed, steps, &rng, order,
                                    &in_epoch, pairs_per_epoch, enc, pred,
                                    teacher, enc_n, pred_n, &resume_step);
        if (rl < 0) {
            fprintf(stderr, "train-branch: corrupt resume state in %s; "
                            "refusing to continue\n", out_dir);
            return 1;
        }
        resumed = rl == 1;
        if (resumed)
            printf("%s: resuming at step %ld of %ld\n", branch_id,
                   resume_step, steps);
    }
    FILE *metrics = fopen(metrics_path, resumed ? "ab" : "wb");
    if (!metrics) return 1;

    if (steps > 0) {
        long sampler_offset = 0;
        const float *tw;
        long tw_n;
        if (!resumed) {
            double loss0 = bws_eval_loss(&ws, enc, pred, teacher_enc,
                                         train_sd);
            fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"init\",\"step\":0,"
                             "\"train_loss\":%.8g}\n", branch_id, loss0);
            printf("%s: initial train loss %.6f (D %d, Q %d, N %d, "
                   "steps %ld, eff seed %llu)\n", branch_id, loss0, D, Q,
                   N, steps, (unsigned long long)eff_seed);
        }
        for (long step = resume_step + 1; step <= steps; step++) {
            if (in_epoch >= pairs_per_epoch) {
                for (int i = pairs_per_epoch - 1; i > 0; i--) {
                    int j = jp_rng_int(&rng, i + 1);
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
                in_epoch = 0;
            }
            int pair_idx = order[in_epoch++];
            sampler_offset++;
            int s = pair_idx / (train_sd->T - 1);
            int t = pair_idx % (train_sd->T - 1);
            tw = jp_teacher_weights(teacher, &tw_n);
            if (jp_encoder_set_weights(teacher_enc, tw, tw_n) != 0) return 1;
            if (bws_targets(&ws, teacher_enc, train_sd, s, t) != 0) return 1;
            jp_query_grid_meta(&ws.grid, &cfg, &dp, t + 1, ws.meta);
            jp_run_xy_normalized(train_sd, s, t, ws.xy_norm);
            if (jp_encoder_forward(enc, jp_split_rgb(train_sd, s, t),
                                   ws.xy_norm, jp_split_ray(train_sd, s, t),
                                   jp_split_valid(train_sd, s, t), N,
                                   ws.ctx_lat) != 0)
                return 1;
            if (jp_predictor_forward(pred, ws.ctx_lat,
                                     jp_split_valid(train_sd, s, t), N,
                                     ws.meta, Q, ws.pred) != 0)
                return 1;
            float loss = jp_loss_latent_mse(ws.pred, ws.target, ws.mask, Q, D);
            long mc = 0;
            for (int q = 0; q < Q; q++) if (ws.mask[q]) mc++;
            if (mc == 0) continue;
            for (int q = 0; q < Q; q++)
                for (int d = 0; d < D; d++) {
                    size_t i = (size_t)q * D + d;
                    ws.d_pred[i] = ws.mask[q]
                        ? 2.0f * (ws.pred[i] - ws.target[i]) / (float)mc
                        : 0.0f;
                }
            jp_encoder_zero_grads(enc);
            jp_predictor_zero_grads(pred);
            if (jp_predictor_forward_backward(pred, ws.ctx_lat,
                                              jp_split_valid(train_sd, s, t),
                                              N, ws.meta, Q, ws.d_pred,
                                              ws.d_ctx, NULL) != 0)
                return 1;
            if (jp_encoder_forward_backward(enc, jp_split_rgb(train_sd, s, t),
                                            ws.xy_norm,
                                            jp_split_ray(train_sd, s, t),
                                            jp_split_valid(train_sd, s, t), N,
                                            ws.d_ctx, NULL) != 0)
                return 1;
            const float *garr[2] = { jp_encoder_grads(enc),
                                     jp_predictor_grads(pred) };
            long gsz[2] = { enc_n, pred_n };
            double gn = jp_nn_grad_norm(garr, gsz, 2);
            if (gn > clip) {
                float *marr[2] = { jp_encoder_grads(enc),
                                   jp_predictor_grads(pred) };
                jp_nn_scale(marr, gsz, 2, (float)(clip / gn));
            }
            jp_encoder_adamw_step(enc, step, lr, wd);
            jp_predictor_adamw_step(pred, step, lr, wd);
            if (jp_teacher_ema_update(teacher, jp_encoder_weights(enc),
                                      enc_n) != 0)
                return 1;
            if (step % log_every == 0) {
                fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"log\","
                                 "\"grad_norm\":%.8g,\"step\":%ld,"
                                 "\"train_loss\":%.8g}\n",
                        branch_id, gn, step, loss);
                fflush(metrics);
            }
            if (step % val_every == 0 || step == steps) {
                tw = jp_teacher_weights(teacher, &tw_n);
                if (jp_encoder_set_weights(teacher_enc, tw, tw_n) != 0)
                    return 1;
                double vloss = bws_eval_loss(&ws, enc, pred, teacher_enc,
                                             val_sd);
                fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"val\","
                                 "\"step\":%ld,\"val_loss\":%.8g}\n",
                        branch_id, step, vloss);
                fflush(metrics);
                printf("%s step %ld: train pair loss %.6f, val loss %.6f\n",
                       branch_id, step, loss, vloss);
            }
            if (step % JP_G2D_SAVE_EVERY == 0 && step < steps)
                branch_resume_save(out_dir, eff_seed, step, steps, &rng,
                                   order, in_epoch, pairs_per_epoch,
                                   enc, pred, teacher, enc_n, pred_n);
        }
        free(order);
        (void)sampler_offset;
    } else {
        printf("%s: untrained branch (random control), checkpoint at init\n",
               branch_id);
        fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"init\",\"step\":0}\n",
                branch_id);
    }
    fclose(metrics);

    char teacher_sha[65] = "";
    jp_teacher_hash(teacher, teacher_sha);
    jp_checkpoint ck;
    memset(&ck, 0, sizeof ck);
    snprintf(ck.arm, sizeof ck.arm, "%s", branch_id);
    ck.training_seed = eff_seed;
    ck.step = steps;
    ck.d_model = D;
    ck.n_queries = Q;
    ck.enc_n = enc_n;
    ck.pred_n = pred_n;
    ck.enc_w = jp_encoder_weights(enc);
    ck.pred_w = jp_predictor_weights(pred);
    ck.teacher_w = (float *)jp_teacher_weights(teacher, NULL);
    ck.has_optim = steps > 0 ? 1 : 0;
    if (steps > 0) {
        float *em, *ev, *pm, *pv;
        jp_encoder_optim_state(enc, &em, &ev);
        jp_predictor_optim_state(pred, &pm, &pv);
        ck.enc_m = em; ck.enc_v = ev; ck.pred_m = pm; ck.pred_v = pv;
    }
    if (jp_checkpoint_save(ckpt_path, &ck) != 0) return 1;

    /* manifest */
    {
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        jp_jw_key_str(&w, "arm", branch_id);
        /* jp_jw enforces ascending keys per object: "branch"
         * sorts before "budget" */
        jp_jw_key_obj_begin(&w, "branch");
        jp_jw_key_int(&w, "kind", (long long)spec.kind);
        jp_jw_key_int(&w, "order", (long long)spec.order);
        jp_jw_key_int(&w, "part", (long long)spec.part);
        jp_jw_key_int(&w, "slot", (long long)jp_g2d_branch_slot(&spec));
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "budget");
        jp_jw_key_double(&w, "footprint_area_mean",
                         train_bd.budget.footprint_area);
        jp_jw_key_double(&w, "nominal_tokens", train_bd.budget.nominal_tokens);
        jp_jw_key_double(&w, "repeated_refs_mean",
                         train_bd.budget.repeated_refs);
        jp_jw_key_double(&w, "source_refs_mean", train_bd.budget.source_refs);
        jp_jw_key_double(&w, "taps_mean", train_bd.budget.taps);
        jp_jw_key_double(&w, "unique_pixels_mean",
                         train_bd.budget.unique_pixels);
        jp_jw_key_double(&w, "valid_tokens_mean", train_bd.budget.valid_tokens);
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "config_sha256", config_sha);
        jp_jw_key_str(&w, "dataset_dir", dataset_dir);
        jp_jw_key_str(&w, "dataset_manifest_sha256", dm_sha);
        jp_jw_key_str(&w, "git_commit", git_commit);
        jp_jw_key_obj_begin(&w, "hardware");
        jp_jw_key_str(&w, "compiler", __VERSION__);
        jp_jw_key_str(&w, "device", "CPU");
        jp_jw_key_str(&w, "precision", "fp32");
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "project", "JEPA-PCH");
        jp_jw_key_int(&w, "requested_tokens", N);
        jp_jw_key_str(&w, "run_id", run_id);
        jp_jw_key_int(&w, "scene_split_seed", (long long)dp.scene_split_seed);
        jp_jw_key_int(&w, "schema_version", 1);
        jp_jw_key_str(&w, "sensor_mode", "g2d-branch");
        jp_jw_key_str(&w, "status", "COMPLETE");
        jp_jw_key_str(&w, "teacher_sha256", teacher_sha);
        jp_jw_key_obj_begin(&w, "training");
        jp_jw_key_int(&w, "d_model", D);
        jp_jw_key_double(&w, "ema_tau", tau);
        jp_jw_key_int(&w, "encoder_layers", enc_layers);
        jp_jw_key_int(&w, "encoder_params", enc_n);
        jp_jw_key_double(&w, "grad_clip", clip);
        jp_jw_key_double(&w, "lr", lr);
        jp_jw_key_int(&w, "predictor_layers", pred_layers);
        jp_jw_key_int(&w, "predictor_params", pred_n);
        jp_jw_key_int(&w, "steps", steps);
        jp_jw_key_int(&w, "total_params", enc_n + pred_n);
        jp_jw_key_double(&w, "weight_decay", wd);
        jp_jw_obj_end(&w);
        jp_jw_key_int(&w, "training_seed", (long long)eff_seed);
        jp_jw_key_int(&w, "user_seed", (long long)seed);
        jp_jw_obj_end(&w);
        if (w.error || jp_run_write_file(manifest_path, w.buf, w.len) != 0) {
            jp_jw_free(&w);
            return 1;
        }
        jp_jw_free(&w);
    }
    printf("%s run complete: %s (teacher sha256 %s)\n", branch_id, out_dir,
           teacher_sha);
    bws_free(&ws);
    jp_predictor_destroy(pred);
    jp_teacher_destroy(teacher);
    jp_encoder_destroy(teacher_enc);
    jp_encoder_destroy(enc);
    jp_g2d_branch_data_free(&train_bd);
    jp_g2d_branch_data_free(&val_bd);
    return 0;
}

/* ================= fusion trainer ================= */

/* Multi-task latent loss of one assembled sample. When grad is
 * set, also fills d_pred_l / d_pred_r (gradient of the mean of
 * the two head losses). Returns the mean head loss, or -1. */
static double fusion_sample_loss(jp_fusion *fus, const float *prop,
                                 const unsigned char *valid, int K,
                                 const float *meta,
                                 const float *tgt_l, const unsigned char *mask_l,
                                 const float *tgt_r, const unsigned char *mask_r,
                                 int Q, int D,
                                 float *d_pred_l, float *d_pred_r,
                                 float *fused_out) {
    float *pl = malloc(sizeof(float) * (size_t)Q * D);
    float *pr = malloc(sizeof(float) * (size_t)Q * D);
    if (!pl || !pr) { free(pl); free(pr); return -1.0; }
    if (jp_fusion_forward(fus, prop, valid, K, meta, fused_out, pl, pr) != 0) {
        free(pl); free(pr);
        return -1.0;
    }
    double losses[2];
    const float *preds[2] = { pl, pr };
    const float *tgts[2] = { tgt_l, tgt_r };
    const unsigned char *masks[2] = { mask_l, mask_r };
    float *dps[2] = { d_pred_l, d_pred_r };
    for (int h = 0; h < 2; h++) {
        long mc = 0;
        for (int q = 0; q < Q; q++) if (masks[h][q]) mc++;
        double acc = 0.0;
        for (int q = 0; q < Q; q++) {
            if (!masks[h][q]) continue;
            for (int d = 0; d < D; d++) {
                double e = (double)preds[h][(size_t)q * D + d] -
                           tgts[h][(size_t)q * D + d];
                acc += e * e;
            }
        }
        losses[h] = mc ? acc / (double)mc : 0.0;
        if (dps[h]) {
            for (int q = 0; q < Q; q++)
                for (int d = 0; d < D; d++) {
                    size_t i = (size_t)q * D + d;
                    dps[h][i] = (masks[h][q] && mc)
                        ? (float)(0.5 * 2.0 * (preds[h][i] - tgts[h][i]) /
                                  (double)mc)
                        : 0.0f;
                }
        }
    }
    free(pl); free(pr);
    return 0.5 * (losses[0] + losses[1]);
}

typedef struct {
    const jp_config *cfg;
    const jp_dataset_params *dp;
    jp_query_grid grid;
    jp_g2d_arm_def def;
    jp_g2d_branch_model *models[2];
    jp_g2d_branch_data *datas[2];
    int split;
    int D, Q, K;
    float *prop, *meta, *d_prop;
    unsigned char *valid;
} fws;

static int fws_init(fws *ws, const jp_config *cfg, const jp_dataset_params *dp,
                    int D, int Q, int K) {
    ws->cfg = cfg; ws->dp = dp; ws->D = D; ws->Q = Q; ws->K = K;
    if (jp_query_grid_build(&ws->grid, Q) != 0) return -1;
    ws->prop = malloc(sizeof(float) * (size_t)2 * K * Q * D);
    ws->meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    ws->d_prop = malloc(sizeof(float) * (size_t)2 * K * Q * D);
    ws->valid = malloc((size_t)2 * K);
    if (!ws->prop || !ws->meta || !ws->d_prop || !ws->valid) return -1;
    return 0;
}

static void fws_free(fws *ws) {
    jp_query_grid_free(&ws->grid);
    free(ws->prop); free(ws->meta); free(ws->d_prop); free(ws->valid);
}

/* Forward-only mean fusion loss over a whole split (scene-blocked
 * full pass, correct control). */
static double fws_eval_split(fws *ws, jp_fusion *fus,
                             jp_g2d_branch_data *datas[2], int split) {
    double total = 0.0;
    long pairs = 0;
    int T = datas[0]->sd.T;
    for (int s = 0; s < datas[0]->sd.n_scenes; s++) {
        jp_g2d_scene_cache caches_s[2];
        jp_g2d_scene_cache *caches[2] = { &caches_s[0], &caches_s[1] };
        const jp_g2d_branch_data *dd[2] = { datas[0], datas[1] };
        int ok = 1;
        for (int b = 0; b < 2; b++)
            if (jp_g2d_scene_cache_build(ws->models[b], &datas[b]->sd, s,
                                         &ws->grid, ws->cfg, ws->dp,
                                         caches[b]) != 0)
                ok = 0;
        if (!ok) return -1.0;
        for (int tau = 1; tau < T; tau++) {
            if (jp_g2d_assemble(&ws->def, ws->models, caches, NULL, dd, NULL,
                                ws->dp, split, s, -1, tau, JP_G2D_CTRL_CORRECT,
                                &ws->grid, ws->cfg, ws->prop, ws->valid,
                                ws->meta) != 0)
                return -1.0;
            double l = fusion_sample_loss(
                fus, ws->prop, ws->valid, ws->K, ws->meta,
                caches[0]->tgt + (size_t)tau * ws->Q * ws->D,
                caches[0]->tgt_mask + (size_t)tau * ws->Q,
                caches[1]->tgt + (size_t)tau * ws->Q * ws->D,
                caches[1]->tgt_mask + (size_t)tau * ws->Q,
                ws->Q, ws->D, NULL, NULL, NULL);
            if (l < 0) return -1.0;
            total += l;
            pairs++;
        }
        for (int b = 0; b < 2; b++) jp_g2d_scene_cache_free(caches[b]);
    }
    return pairs ? total / (double)pairs : 0.0;
}

int jp_g2d_train_fusion(const char *config_path, const char *arm_id,
                        const char *kind_name, unsigned long seed,
                        long steps, double dropout_p,
                        const char *bl_dir, const char *br_dir,
                        const char *out_dir) {
    jp_g2d_arm_def def;
    if (jp_g2d_arm_lookup(arm_id, &def) != 0 || def.is_single) {
        fprintf(stderr, "train-fusion: '%s' is not a dual arm\n", arm_id);
        return 2;
    }
    jp_fusion_kind kind;
    if (strcmp(kind_name, "attn") == 0) kind = JP_FUSION_ATTN;
    else if (strcmp(kind_name, "concat") == 0) kind = JP_FUSION_CONCAT;
    else {
        fprintf(stderr, "train-fusion: kind must be attn or concat\n");
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, config_path) != 0) {
        fprintf(stderr, "train-fusion: cannot read config %s\n", config_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    char dataset_dir[1024];
    if (jp_run_dataset_dir(config_path, dataset_dir, sizeof dataset_dir) != 0)
        return 2;
    if (jp_run_ensure_dataset(&cfg, config_path, dataset_dir) != 0) return 1;
    if (!run_dir_fresh(out_dir)) {
        fprintf(stderr, "train-fusion: %s already contains a run manifest; "
                        "refusing to overwrite\n", out_dir);
        return 1;
    }
    if (jp_run_mkdir_p(out_dir) != 0) return 1;
    char snap_path[1200];
    snprintf(snap_path, sizeof snap_path, "%s/config_snapshot.conf", out_dir);
    if (jp_run_copy_file(config_path, snap_path) != 0) return 1;
    char config_sha[65] = "";
    jp_sha256_file_hex(snap_path, config_sha);
    char dm_sha[65];
    dataset_manifest_sha(dataset_dir, dm_sha);
    char git_commit[65];
    jp_run_git_commit(git_commit);
    const char *run_id = strrchr(out_dir, '/');
    run_id = run_id ? run_id + 1 : out_dir;

    int D = jp_config_get_int(&cfg, "d_model", 64);
    int Q = jp_config_get_int(&cfg, "n_queries", 64);
    int K = def.K;
    float lr = (float)jp_config_get_double(&cfg, "lr", 3e-4);
    float wd = (float)jp_config_get_double(&cfg, "weight_decay", 0.05);
    float clip = (float)jp_config_get_double(&cfg, "grad_clip", 1.0);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    int log_every = jp_config_get_int(&cfg, "log_every", 100);
    int val_every = jp_config_get_int(&cfg, "val_every", 250);
    if (steps <= 0) steps = 2000;   /* frozen fusion budget */

    jp_g2d_branch_data train_l, train_r, val_l, val_r;
    if (jp_g2d_load_pair(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                         &def.spec_l, &def.spec_r, &train_l, &train_r) != 0 ||
        jp_g2d_load_pair(&cfg, &dp, dataset_dir, JP_SPLIT_VAL,
                         &def.spec_l, &def.spec_r, &val_l, &val_r) != 0) {
        fprintf(stderr, "train-fusion: split loading failed\n");
        return 1;
    }
    jp_g2d_branch_model bm_l, bm_r;
    if (jp_g2d_branch_model_load(bl_dir, &cfg, train_l.sd.N, &bm_l) != 0 ||
        jp_g2d_branch_model_load(br_dir, &cfg, train_r.sd.N, &bm_r) != 0) {
        fprintf(stderr, "train-fusion: branch model loading failed\n");
        return 1;
    }
    uint64_t fseed = (uint64_t)seed * 1000003ull + 424243ull +
                     (kind == JP_FUSION_CONCAT ? 17ull : 0ull) +
                     (uint64_t)K * 131ull;
    jp_fusion_config fcfg = { D, Q, K, n_heads, kind, fseed };
    jp_fusion *fus = jp_fusion_create(&fcfg);
    fws ws;
    jp_g2d_branch_model *models[2] = { &bm_l, &bm_r };
    jp_g2d_branch_data *train_datas[2] = { &train_l, &train_r };
    jp_g2d_branch_data *val_datas[2] = { &val_l, &val_r };
    if (!fus || fws_init(&ws, &cfg, &dp, D, Q, K) != 0) {
        fprintf(stderr, "train-fusion: allocation failure\n");
        return 1;
    }
    ws.def = def;
    ws.models[0] = &bm_l;
    ws.models[1] = &bm_r;
    ws.split = JP_SPLIT_TRAIN;

    char metrics_path[1200], ckpt_path[1200], manifest_path[1200];
    snprintf(metrics_path, sizeof metrics_path, "%s/metrics.jsonl", out_dir);
    snprintf(ckpt_path, sizeof ckpt_path, "%s/fusion.bin", out_dir);
    snprintf(manifest_path, sizeof manifest_path, "%s/manifest.json", out_dir);
    FILE *metrics = NULL; /* opened after the resume attempt below */

    int T = train_l.sd.T;
    int n_scenes = train_l.sd.n_scenes;
    int taus_per_scene = T - 1;
    int *scene_order = malloc(sizeof(int) * (size_t)n_scenes);
    int *tau_order = malloc(sizeof(int) * (size_t)taus_per_scene);
    float *d_pred_l = malloc(sizeof(float) * (size_t)Q * D);
    float *d_pred_r = malloc(sizeof(float) * (size_t)Q * D);
    float *pred_l = malloc(sizeof(float) * (size_t)Q * D);
    float *pred_r = malloc(sizeof(float) * (size_t)Q * D);
    float *fused = malloc(sizeof(float) * (size_t)Q * D);
    if (!scene_order || !tau_order || !d_pred_l || !d_pred_r || !pred_l ||
        !pred_r || !fused)
        return 1;
    jp_rng rng;
    jp_rng_seed(&rng, (uint64_t)seed * 1000003ull + 999983ull);

    /* resume state (see fusion_resume_save): the sampler state is
     * (rng, scene_order, tau_order, si, ti); caches are rebuilt
     * deterministically for the resumed scene */
    long step = 0;
    int resume_si = -1, resume_ti = -1, resumed = 0;
    {
        int rl = fusion_resume_load(out_dir, fseed, steps, &rng,
                                    scene_order, tau_order, n_scenes,
                                    taus_per_scene, fus, &step,
                                    &resume_si, &resume_ti);
        if (rl < 0) {
            fprintf(stderr, "train-fusion: corrupt resume state in %s; "
                            "refusing to continue\n", out_dir);
            return 1;
        }
        resumed = rl == 1;
        if (resumed)
            printf("%s/%s: resuming at step %ld of %ld\n", arm_id,
                   kind_name, step, steps);
    }
    metrics = fopen(metrics_path, resumed ? "ab" : "wb");
    if (!metrics) return 1;
    if (!resumed) {
        double loss0 = fws_eval_split(&ws, fus, val_datas, JP_SPLIT_VAL);
        fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"init\",\"fusion\":\"%s\","
                         "\"step\":0,\"val_loss\":%.8g}\n",
                arm_id, kind_name, loss0);
        printf("%s/%s: initial val fusion loss %.6f (K %d, steps %ld, "
               "dropout %.2f)\n", arm_id, kind_name, loss0, K, steps,
               dropout_p);
    }

    int done = 0;
    int first_epoch = resumed;
    jp_g2d_scene_cache caches_s[2];
    jp_g2d_scene_cache *caches[2] = { &caches_s[0], &caches_s[1] };
    const jp_g2d_branch_data *dd[2] = { &train_l, &train_r };
    while (!done) {
        int si_start = 0;
        if (first_epoch) {
            /* orders restored from the resume state; do not reshuffle */
            si_start = resume_si;
            first_epoch = 0;
        } else {
            for (int i = 0; i < n_scenes; i++) scene_order[i] = i;
            for (int i = n_scenes - 1; i > 0; i--) {
                int j = jp_rng_int(&rng, i + 1);
                int tmp = scene_order[i]; scene_order[i] = scene_order[j];
                scene_order[j] = tmp;
            }
        }
        for (int si = si_start; si < n_scenes && !done; si++) {
            int s = scene_order[si];
            for (int b = 0; b < 2; b++)
                if (jp_g2d_scene_cache_build(models[b], &train_datas[b]->sd, s,
                                             &ws.grid, &cfg, &dp,
                                             caches[b]) != 0)
                    return 1;
            int ti_start = 0;
            if (resume_si == si && resume_ti >= 0) {
                /* tau_order restored for this scene; skip its shuffle
                 * and the samples already processed */
                ti_start = resume_ti + 1;
                resume_si = -1;
                resume_ti = -1;
            } else {
                for (int i = 0; i < taus_per_scene; i++) tau_order[i] = i + 1;
                for (int i = taus_per_scene - 1; i > 0; i--) {
                    int j = jp_rng_int(&rng, i + 1);
                    int tmp = tau_order[i]; tau_order[i] = tau_order[j];
                    tau_order[j] = tmp;
                }
            }
            for (int ti = ti_start; ti < taus_per_scene && !done; ti++) {
                int tau = tau_order[ti];
                if (jp_g2d_assemble(&def, models, caches, NULL, dd, NULL,
                                    &dp, JP_SPLIT_TRAIN, s, -1, tau,
                                    JP_G2D_CTRL_CORRECT, &ws.grid, &cfg,
                                    ws.prop, ws.valid, ws.meta) != 0)
                    return 1;
                if (dropout_p > 0.0) {
                    double r1 = jp_rng_uniform(&rng);
                    double r2 = jp_rng_uniform(&rng);
                    int drop_l = r1 < dropout_p;
                    int drop_r = r2 < dropout_p;
                    if (drop_l && drop_r) drop_r = 0;
                    if (drop_l) {
                        memset(ws.prop, 0,
                               sizeof(float) * (size_t)K * Q * D);
                        memset(ws.valid, 0, (size_t)K);
                    }
                    if (drop_r) {
                        memset(ws.prop + (size_t)K * Q * D, 0,
                               sizeof(float) * (size_t)K * Q * D);
                        memset(ws.valid + K, 0, (size_t)K);
                    }
                }
                const float *tgt_l = caches[0]->tgt + (size_t)tau * Q * D;
                const unsigned char *mask_l =
                    caches[0]->tgt_mask + (size_t)tau * Q;
                const float *tgt_r = caches[1]->tgt + (size_t)tau * Q * D;
                const unsigned char *mask_r =
                    caches[1]->tgt_mask + (size_t)tau * Q;
                double loss = fusion_sample_loss(
                    fus, ws.prop, ws.valid, K, ws.meta, tgt_l, mask_l,
                    tgt_r, mask_r, Q, D, d_pred_l, d_pred_r, fused);
                if (loss < 0) return 1;
                jp_fusion_zero_grads(fus);
                if (jp_fusion_forward_backward(fus, ws.prop, ws.valid, K,
                                               ws.meta, d_pred_l, d_pred_r,
                                               ws.d_prop, NULL, pred_l,
                                               pred_r) != 0)
                    return 1;
                const float *garr[1] = { jp_fusion_grads(fus) };
                long gsz[1] = { jp_fusion_param_count(fus) };
                double gn = jp_nn_grad_norm(garr, gsz, 1);
                if (gn > clip) {
                    float *marr[1] = { jp_fusion_grads(fus) };
                    jp_nn_scale(marr, gsz, 1, (float)(clip / gn));
                }
                step++;
                jp_fusion_adamw_step(fus, step, lr, wd);
                if (step % log_every == 0) {
                    fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"log\","
                                     "\"fusion\":\"%s\",\"grad_norm\":%.8g,"
                                     "\"step\":%ld,\"train_loss\":%.8g}\n",
                            arm_id, kind_name, gn, step, loss);
                    fflush(metrics);
                }
                if (step % val_every == 0 || step == steps) {
                    double vloss = fws_eval_split(&ws, fus, val_datas,
                                                  JP_SPLIT_VAL);
                    fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"val\","
                                     "\"fusion\":\"%s\",\"step\":%ld,"
                                     "\"val_loss\":%.8g}\n",
                            arm_id, kind_name, step, vloss);
                    fflush(metrics);
                    printf("%s/%s step %ld: train loss %.6f, val loss %.6f\n",
                           arm_id, kind_name, step, loss, vloss);
                }
                if (step >= steps) done = 1;
                if (step % JP_G2D_SAVE_EVERY == 0 && step < steps)
                    fusion_resume_save(out_dir, fseed, step, steps, &rng,
                                       scene_order, tau_order, n_scenes,
                                       taus_per_scene, si, ti, fus);
            }
            for (int b = 0; b < 2; b++) jp_g2d_scene_cache_free(caches[b]);
        }
    }
    fclose(metrics);
    free(scene_order); free(tau_order);
    free(d_pred_l); free(d_pred_r); free(pred_l); free(pred_r); free(fused);

    /* fusion checkpoint */
    {
        jp_fusion_checkpoint fck;
        memset(&fck, 0, sizeof fck);
        fck.cfg = fcfg;
        snprintf(fck.arm, sizeof fck.arm, "%s", arm_id);
        snprintf(fck.fusion_name, sizeof fck.fusion_name, "%s", kind_name);
        snprintf(fck.branch_l, sizeof fck.branch_l, "%.63s", bm_l.run_id);
        snprintf(fck.branch_r, sizeof fck.branch_r, "%.63s", bm_r.run_id);
        snprintf(fck.teacher_l, sizeof fck.teacher_l, "%s", bm_l.teacher_sha);
        snprintf(fck.teacher_r, sizeof fck.teacher_r, "%s", bm_r.teacher_sha);
        fck.step = step;
        fck.w = jp_fusion_weights(fus);
        jp_fusion_optim_state(fus, &fck.m, &fck.v);
        if (jp_fusion_checkpoint_save(ckpt_path, &fck) != 0) return 1;
    }
    double final_val = fws_eval_split(&ws, fus, val_datas, JP_SPLIT_VAL);
    long fparams = jp_fusion_param_count(fus);
    long branch_params = bm_l.ck.enc_n + bm_l.ck.pred_n +
                         bm_r.ck.enc_n + bm_r.ck.pred_n;
    {
        jp_jw w;
        jp_jw_init(&w);
        jp_jw_obj_begin(&w);
        jp_jw_key_str(&w, "arm", arm_id);
        jp_jw_key_obj_begin(&w, "branches");
        jp_jw_key_str(&w, "left", bm_l.run_id);
        jp_jw_key_str(&w, "right", bm_r.run_id);
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "budget_left");
        jp_jw_key_double(&w, "footprint_area_mean", train_l.budget.footprint_area);
        jp_jw_key_double(&w, "nominal_tokens", train_l.budget.nominal_tokens);
        jp_jw_key_double(&w, "overlap_unique_mean", train_l.budget.overlap_unique);
        jp_jw_key_double(&w, "repeated_refs_mean", train_l.budget.repeated_refs);
        jp_jw_key_double(&w, "source_refs_mean", train_l.budget.source_refs);
        jp_jw_key_double(&w, "taps_mean", train_l.budget.taps);
        jp_jw_key_double(&w, "unique_pixels_mean", train_l.budget.unique_pixels);
        jp_jw_key_double(&w, "valid_tokens_mean", train_l.budget.valid_tokens);
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "budget_right");
        jp_jw_key_double(&w, "footprint_area_mean", train_r.budget.footprint_area);
        jp_jw_key_double(&w, "nominal_tokens", train_r.budget.nominal_tokens);
        jp_jw_key_double(&w, "overlap_unique_mean", train_r.budget.overlap_unique);
        jp_jw_key_double(&w, "repeated_refs_mean", train_r.budget.repeated_refs);
        jp_jw_key_double(&w, "source_refs_mean", train_r.budget.source_refs);
        jp_jw_key_double(&w, "taps_mean", train_r.budget.taps);
        jp_jw_key_double(&w, "unique_pixels_mean", train_r.budget.unique_pixels);
        jp_jw_key_double(&w, "valid_tokens_mean", train_r.budget.valid_tokens);
        jp_jw_obj_end(&w);
        jp_jw_key_str(&w, "config_sha256", config_sha);
        jp_jw_key_str(&w, "dataset_dir", dataset_dir);
        jp_jw_key_str(&w, "dataset_manifest_sha256", dm_sha);
        jp_jw_key_str(&w, "fusion", kind_name);
        jp_jw_key_str(&w, "git_commit", git_commit);
        jp_jw_key_obj_begin(&w, "hardware");
        jp_jw_key_str(&w, "compiler", __VERSION__);
        jp_jw_key_str(&w, "device", "CPU");
        jp_jw_key_str(&w, "precision", "fp32");
        jp_jw_obj_end(&w);
        jp_jw_key_int(&w, "history_k", K);
        jp_jw_key_str(&w, "project", "JEPA-PCH");
        jp_jw_key_str(&w, "run_id", run_id);
        jp_jw_key_int(&w, "scene_split_seed", (long long)dp.scene_split_seed);
        jp_jw_key_int(&w, "schema_version", 1);
        jp_jw_key_str(&w, "status", "COMPLETE");
        jp_jw_key_obj_begin(&w, "teacher_sha256");
        jp_jw_key_str(&w, "left", bm_l.teacher_sha);
        jp_jw_key_str(&w, "right", bm_r.teacher_sha);
        jp_jw_obj_end(&w);
        jp_jw_key_obj_begin(&w, "training");
        jp_jw_key_int(&w, "branch_params", branch_params);
        jp_jw_key_double(&w, "dropout_p", dropout_p);
        jp_jw_key_int(&w, "fusion_params", fparams);
        jp_jw_key_double(&w, "grad_clip", clip);
        jp_jw_key_double(&w, "lr", lr);
        jp_jw_key_int(&w, "steps", step);
        jp_jw_key_int(&w, "total_params", branch_params + fparams);
        jp_jw_key_double(&w, "val_loss_final", final_val);
        jp_jw_key_double(&w, "weight_decay", wd);
        jp_jw_obj_end(&w);
        jp_jw_key_int(&w, "training_seed", (long long)seed);
        jp_jw_obj_end(&w);
        if (w.error || jp_run_write_file(manifest_path, w.buf, w.len) != 0) {
            jp_jw_free(&w);
            return 1;
        }
        jp_jw_free(&w);
    }
    printf("%s/%s run complete: %s (final val loss %.6f, params %ld)\n",
           arm_id, kind_name, out_dir, final_val, fparams);
    fws_free(&ws);
    jp_fusion_destroy(fus);
    jp_g2d_branch_model_free(&bm_l);
    jp_g2d_branch_model_free(&bm_r);
    jp_g2d_branch_data_free(&train_l);
    jp_g2d_branch_data_free(&train_r);
    jp_g2d_branch_data_free(&val_l);
    jp_g2d_branch_data_free(&val_r);
    return 0;
}
