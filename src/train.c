/* train.c ... reproducible training driver (brief sections 6,
 * 8, 11). Implements arms B0 and B1 of the experimental matrix
 * on the uniform retina:
 *
 *   B0  frozen random encoder (seeded); the predictor is the
 *       per-dimension mean of the target latents, FITTED on the
 *       training split. Its loss is the target variance.
 *   B1  single JEPA: context encoder + canonical-query predictor
 *       trained against an EMA teacher (tau from config, pilot
 *       default 0.99, stop-gradient), AdamW lr 3e-4, weight
 *       decay 0.05 on matrices only, gradient clip 1.0. One
 *       optimizer step consumes one (scene, frame t -> t+1)
 *       pair; pair order is shuffled per epoch by the run's own
 *       RNG (seeded from the training seed, independent of the
 *       scene split seed).
 *
 * The run directory receives: config_snapshot.conf (the config
 * bytes the run actually used), metrics.jsonl, checkpoint.bin
 * (weights, optimizer state, RNG state, sampler offset, teacher
 * weights) and manifest.json (brief section 11 schema). A run
 * directory that already holds a manifest is never overwritten. */
#include "train.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "encoder.h"
#include "jsonw.h"
#include "losses.h"
#include "nn.h"
#include "predictor.h"
#include "retina.h"
#include "rng.h"
#include "run_common.h"
#include "sha256.h"
#include "teacher.h"

typedef struct {
    const jp_config *cfg;
    const jp_dataset_params *dp;
    int D, Q, N;
    jp_query_grid grid;
    /* scratch */
    float *xy_norm, *ctx_lat, *tgt_lat, *target, *pred, *d_pred, *d_ctx, *meta;
    unsigned char *mask;
} pair_ws;

static int ws_init(pair_ws *ws, const jp_config *cfg, const jp_dataset_params *dp,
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
    ws->d_pred = malloc(sizeof(float) * (size_t)Q * D);
    ws->d_ctx = malloc(sizeof(float) * (size_t)N * D);
    ws->meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    ws->mask = malloc((size_t)Q);
    if (!ws->xy_norm || !ws->ctx_lat || !ws->tgt_lat || !ws->target ||
        !ws->pred || !ws->d_pred || !ws->d_ctx || !ws->meta || !ws->mask)
        return -1;
    return 0;
}

static void ws_free(pair_ws *ws) {
    jp_query_grid_free(&ws->grid);
    free(ws->xy_norm); free(ws->ctx_lat); free(ws->tgt_lat);
    free(ws->target); free(ws->pred); free(ws->d_pred); free(ws->d_ctx);
    free(ws->meta); free(ws->mask);
}

/* Teacher targets for (s, t -> t+1): teacher_enc must already
 * carry the teacher weights. Fills ws->target / ws->mask. */
static int ws_targets(pair_ws *ws, jp_encoder *teacher_enc,
                      const jp_split_data *sd, int s, int t) {
    jp_run_xy_normalized(sd, s, t + 1, ws->xy_norm);
    if (jp_encoder_forward(teacher_enc, jp_split_rgb(sd, s, t + 1), ws->xy_norm,
                           jp_split_ray(sd, s, t + 1),
                           jp_split_valid(sd, s, t + 1), ws->N, ws->tgt_lat) != 0)
        return -1;
    jp_pool_targets(ws->tgt_lat, jp_split_xy(sd, s, t + 1),
                    jp_split_valid(sd, s, t + 1), ws->N, ws->D, &ws->grid,
                    sd->W, sd->H, ws->target, ws->mask);
    return 0;
}

/* Forward-only mean pair loss of the current model on a split. */
static double eval_split_loss(pair_ws *ws, jp_encoder *enc, jp_predictor *pred,
                              jp_encoder *teacher_enc, const jp_split_data *sd) {
    double total = 0.0;
    long pairs = 0;
    for (int s = 0; s < sd->n_scenes; s++) {
        for (int t = 0; t + 1 < sd->T; t++) {
            float loss;
            if (jp_run_pair_predict(enc, pred, teacher_enc, sd, s, t, t + 1,
                                    &ws->grid, ws->cfg, ws->dp, ws->D,
                                    NULL, ws->pred, ws->target, ws->mask) != 0)
                return -1.0;
            loss = jp_loss_latent_mse(ws->pred, ws->target, ws->mask, ws->Q, ws->D);
            total += loss;
            pairs++;
        }
    }
    return pairs ? total / (double)pairs : 0.0;
}

static int write_manifest(const char *path, const char *arm, const char *run_id,
                          const char *config_sha, const char *dataset_dir,
                          const char *dataset_manifest_sha, const char *git_commit,
                          const char *teacher_sha, unsigned long seed,
                          uint64_t scene_split_seed, const char *status,
                          int D, int Q, long enc_params, long pred_params,
                          float lr, float wd, float clip, float tau,
                          int enc_layers, int pred_layers, long steps,
                          int requested_tokens,
                          double valid_tokens_mean, double pixel_reads_mean,
                          int taps) {
    jp_jw w;
    jp_jw_init(&w);
    jp_jw_obj_begin(&w);
    jp_jw_key_obj_begin(&w, "actual_budget");
    jp_jw_key_double(&w, "pixel_reads_mean", pixel_reads_mean);
    jp_jw_key_int(&w, "quadrature_taps", taps);
    jp_jw_key_double(&w, "valid_tokens_mean", valid_tokens_mean);
    jp_jw_obj_end(&w);
    jp_jw_key_str(&w, "arm", arm);
    jp_jw_key_str(&w, "config_sha256", config_sha);
    jp_jw_key_str(&w, "dataset_dir", dataset_dir);
    jp_jw_key_str(&w, "dataset_manifest_sha256", dataset_manifest_sha);
    jp_jw_key_str(&w, "git_commit", git_commit);
    jp_jw_key_obj_begin(&w, "hardware");
    jp_jw_key_str(&w, "compiler", __VERSION__);
    jp_jw_key_str(&w, "device", "CPU");
    jp_jw_key_str(&w, "precision", "fp32");
    jp_jw_obj_end(&w);
    jp_jw_key_str(&w, "project", "JEPA-PCH");
    jp_jw_key_int(&w, "requested_tokens", requested_tokens);
    jp_jw_key_str(&w, "run_id", run_id);
    jp_jw_key_int(&w, "scene_split_seed", (long long)scene_split_seed);
    jp_jw_key_int(&w, "schema_version", 1);
    jp_jw_key_str(&w, "sensor_mode", "uniform");
    jp_jw_key_str(&w, "status", status);
    jp_jw_key_str(&w, "teacher_sha256", teacher_sha);
    jp_jw_key_obj_begin(&w, "training");
    jp_jw_key_int(&w, "d_model", D);
    jp_jw_key_double(&w, "ema_tau", tau);
    jp_jw_key_int(&w, "encoder_layers", enc_layers);
    jp_jw_key_int(&w, "encoder_params", enc_params);
    jp_jw_key_double(&w, "grad_clip", clip);
    jp_jw_key_double(&w, "lr", lr);
    jp_jw_key_int(&w, "predictor_layers", pred_layers);
    jp_jw_key_int(&w, "predictor_params", pred_params);
    jp_jw_key_int(&w, "steps", steps);
    jp_jw_key_int(&w, "total_params", enc_params + pred_params);
    jp_jw_key_double(&w, "weight_decay", wd);
    jp_jw_obj_end(&w);
    jp_jw_key_int(&w, "training_seed", (long long)seed);
    jp_jw_obj_end(&w);
    if (w.error) { jp_jw_free(&w); return -1; }
    (void)Q;
    int rc = jp_run_write_file(path, w.buf, w.len);
    jp_jw_free(&w);
    return rc;
}

/* ---- G2.2 snapshot capture (instrumentation only) ---- */

static long g_snap_steps[32];
static int g_snap_n = 0;
static char g_snap_root[1200] = "";

void jp_train_set_snapshot_plan(const long *steps, int n_steps,
                                const char *root_dir) {
    g_snap_n = 0;
    g_snap_root[0] = '\0';
    if (!steps || n_steps <= 0 || !root_dir) return;
    if (n_steps > 32) n_steps = 32;
    for (int i = 0; i < n_steps; i++) g_snap_steps[g_snap_n++] = steps[i];
    snprintf(g_snap_root, sizeof g_snap_root, "%s", root_dir);
}

static int snap_planned(long step) {
    for (int i = 0; i < g_snap_n; i++)
        if (g_snap_steps[i] == step) return 1;
    return 0;
}

static char g_resume_dir[1200] = "";

void jp_train_set_resume_dir(const char *snapshot_dir) {
    g_resume_dir[0] = '\0';
    if (snapshot_dir)
        snprintf(g_resume_dir, sizeof g_resume_dir, "%s", snapshot_dir);
}

typedef struct {
    const char *config_path, *arm, *config_sha, *dataset_dir;
    const char *dataset_manifest_sha, *git_commit;
    unsigned long seed;
    const jp_dataset_params *dp;
    int D, Q, enc_layers, pred_layers, taps, requested_tokens;
    float lr, wd, clip, tau;
    double valid_tokens_mean, pixel_reads_mean;
} snap_ctx;

/* Write one snapshot directory for the live training state.
 * Read-only with respect to the training state: weights,
 * optimizer buffers, teacher and RNG are only read. */
static int save_snapshot(const snap_ctx *sc, long step,
                         jp_encoder *enc, jp_predictor *pred,
                         jp_teacher *teacher, long enc_n, long pred_n,
                         const jp_rng *rng, long sampler_offset) {
    char dir[1400], path[1500];
    snprintf(dir, sizeof dir, "%s/step-%ld", g_snap_root, step);
    {
        struct stat st;
        snprintf(path, sizeof path, "%s/manifest.json", dir);
        if (stat(path, &st) == 0) {
            fprintf(stderr, "train: snapshot %s already exists; "
                            "refusing to overwrite\n", dir);
            return -1;
        }
    }
    if (jp_run_mkdir_p(dir) != 0) return -1;
    char teacher_sha[65] = "";
    jp_teacher_hash(teacher, teacher_sha);
    jp_checkpoint sck;
    memset(&sck, 0, sizeof sck);
    snprintf(sck.arm, sizeof sck.arm, "%s", sc->arm);
    sck.training_seed = (uint64_t)sc->seed;
    sck.step = step;
    sck.d_model = sc->D;
    sck.n_queries = sc->Q;
    sck.enc_n = enc_n;
    sck.pred_n = pred_n;
    sck.enc_w = jp_encoder_weights(enc);
    sck.pred_w = pred ? jp_predictor_weights(pred) : NULL;
    sck.teacher_w = (float *)jp_teacher_weights(teacher, NULL);
    sck.has_optim = pred ? 1 : 0;
    float *em = NULL, *ev = NULL, *pm = NULL, *pv = NULL;
    if (pred) {
        jp_encoder_optim_state(enc, &em, &ev);
        jp_predictor_optim_state(pred, &pm, &pv);
    }
    sck.enc_m = em; sck.enc_v = ev; sck.pred_m = pm; sck.pred_v = pv;
    if (rng) memcpy(sck.rng_state, rng->s, sizeof sck.rng_state);
    sck.sampler_offset = sampler_offset;
    snprintf(path, sizeof path, "%s/checkpoint.bin", dir);
    if (jp_checkpoint_save(path, &sck) != 0) return -1;
    snprintf(path, sizeof path, "%s/config_snapshot.conf", dir);
    if (jp_run_copy_file(sc->config_path, path) != 0) return -1;
    const char *run_id = strrchr(dir, '/');
    run_id = run_id ? run_id + 1 : dir;
    snprintf(path, sizeof path, "%s/manifest.json", dir);
    if (write_manifest(path, sc->arm, run_id, sc->config_sha,
                       sc->dataset_dir, sc->dataset_manifest_sha,
                       sc->git_commit, teacher_sha, sc->seed,
                       sc->dp->scene_split_seed, "SNAPSHOT", sc->D, sc->Q,
                       enc_n, pred_n, sc->lr, sc->wd, sc->clip, sc->tau,
                       sc->enc_layers, sc->pred_layers, step,
                       sc->requested_tokens, sc->valid_tokens_mean,
                       sc->pixel_reads_mean, sc->taps) != 0)
        return -1;
    printf("snapshot: step %ld written to %s (teacher sha256 %s)\n",
           step, dir, teacher_sha);
    return 0;
}

int jp_train_run(const char *config_path, const char *arm,
                 unsigned long seed, const char *out_dir) {
    int is_b0 = strcmp(arm, "B0") == 0;
    int is_b1 = strcmp(arm, "B1") == 0;
    if (!is_b0 && !is_b1) {
        fprintf(stderr, "train: arm '%s' is not implemented at gate G2 "
                        "(available: B0, B1)\n", arm);
        return 2;
    }
    jp_config cfg;
    if (jp_config_load(&cfg, config_path) != 0) {
        fprintf(stderr, "train: cannot read config %s\n", config_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);

    char dataset_dir[1024];
    if (jp_run_dataset_dir(config_path, dataset_dir, sizeof dataset_dir) != 0)
        return 2;
    if (jp_run_ensure_dataset(&cfg, config_path, dataset_dir) != 0) {
        fprintf(stderr, "train: dataset generation failed\n");
        return 1;
    }
    char dataset_manifest_sha[65] = "";
    {
        char mp[1200];
        snprintf(mp, sizeof mp, "%s/manifest.json", dataset_dir);
        jp_sha256_file_hex(mp, dataset_manifest_sha);
    }

    /* Run ID protection: never overwrite a completed run. */
    {
        char mp[1200];
        snprintf(mp, sizeof mp, "%s/manifest.json", out_dir);
        struct stat st;
        if (stat(mp, &st) == 0) {
            fprintf(stderr, "train: %s already contains a run manifest; "
                            "refusing to overwrite run directory\n", out_dir);
            return 1;
        }
    }
    if (jp_run_mkdir_p(out_dir) != 0) return 1;
    char snap_path[1200];
    snprintf(snap_path, sizeof snap_path, "%s/config_snapshot.conf", out_dir);
    if (jp_run_copy_file(config_path, snap_path) != 0) return 1;
    char config_sha[65] = "";
    jp_sha256_file_hex(snap_path, config_sha);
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
    long steps = jp_config_get_int(&cfg, "train_steps", 8000);
    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    int log_every = jp_config_get_int(&cfg, "log_every", 100);
    int val_every = jp_config_get_int(&cfg, "val_every", 500);
    if (is_b0) steps = 0;

    jp_split_data train_sd, val_sd;
    if (jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                          JP_RETINA_UNIFORM, &train_sd) != 0) {
        fprintf(stderr, "train: cannot load training split\n");
        return 1;
    }
    if (jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_VAL,
                          JP_RETINA_UNIFORM, &val_sd) != 0) {
        fprintf(stderr, "train: cannot load validation split\n");
        jp_run_split_free(&train_sd);
        return 1;
    }
    int N = train_sd.N;

    jp_encoder_config ecfg = { D, enc_layers, n_heads, N, (uint64_t)seed };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    jp_encoder *teacher_enc = jp_encoder_create(&ecfg);
    jp_teacher_config tcfg = { tau, (uint64_t)seed };
    jp_teacher *teacher = jp_teacher_create(&tcfg);
    pair_ws ws;
    int ws_ok = ws_init(&ws, &cfg, &dp, D, Q, N) == 0;
    if (!enc || !teacher_enc || !teacher || !ws_ok) {
        fprintf(stderr, "train: allocation failure\n");
        return 1;
    }
    long enc_n = jp_encoder_param_count(enc);
    if (jp_teacher_init_from(teacher, jp_encoder_weights(enc), enc_n) != 0)
        return 1;

    char metrics_path[1200], ckpt_path[1200], manifest_path[1200];
    snprintf(metrics_path, sizeof metrics_path, "%s/metrics.jsonl", out_dir);
    snprintf(ckpt_path, sizeof ckpt_path, "%s/checkpoint.bin", out_dir);
    snprintf(manifest_path, sizeof manifest_path, "%s/manifest.json", out_dir);
    FILE *metrics = fopen(metrics_path, "wb");
    if (!metrics) return 1;

    jp_predictor *pred = NULL;
    long pred_n = 0;
    char teacher_sha[65] = "";
    jp_checkpoint ck;
    memset(&ck, 0, sizeof ck);
    snprintf(ck.arm, sizeof ck.arm, "%s", arm);
    ck.training_seed = (uint64_t)seed;
    ck.d_model = D;
    ck.n_queries = Q;
    ck.enc_n = enc_n;

    if (is_b0) {
        /* Frozen encoder = teacher. Fit the constant predictor
         * (per-dimension mean of the targets) on TRAIN only. */
        if (jp_encoder_set_weights(teacher_enc, jp_encoder_weights(enc), enc_n) != 0)
            return 1;
        double *sum = calloc((size_t)D, sizeof(double));
        long counted = 0;
        for (int s = 0; s < train_sd.n_scenes; s++)
            for (int t = 0; t + 1 < train_sd.T; t++) {
                if (ws_targets(&ws, teacher_enc, &train_sd, s, t) != 0) return 1;
                for (int q = 0; q < Q; q++) {
                    if (!ws.mask[q]) continue;
                    for (int d = 0; d < D; d++)
                        sum[d] += ws.target[(size_t)q * D + d];
                    counted++;
                }
            }
        float *constant = malloc(sizeof(float) * (size_t)D);
        for (int d = 0; d < D; d++) constant[d] = (float)(sum[d] / (double)counted);
        free(sum);
        /* Losses of the fitted constant on train and val. */
        double tr_total = 0.0, va_total = 0.0;
        long tr_pairs = 0, va_pairs = 0;
        for (int rep = 0; rep < 2; rep++) {
            const jp_split_data *sd = rep == 0 ? &train_sd : &val_sd;
            double *tot = rep == 0 ? &tr_total : &va_total;
            long *np = rep == 0 ? &tr_pairs : &va_pairs;
            for (int s = 0; s < sd->n_scenes; s++)
                for (int t = 0; t + 1 < sd->T; t++) {
                    if (ws_targets(&ws, teacher_enc, sd, s, t) != 0) return 1;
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
                    *tot += mc ? acc / (double)mc : 0.0;
                    (*np)++;
                }
        }
        double b0_train = tr_pairs ? tr_total / (double)tr_pairs : 0.0;
        double b0_val = va_pairs ? va_total / (double)va_pairs : 0.0;
        fprintf(metrics, "{\"arm\":\"B0\",\"event\":\"b0_fit\",\"step\":0,"
                         "\"train_loss\":%.8g,\"val_loss\":%.8g}\n",
                b0_train, b0_val);
        printf("B0: fitted constant on train (%ld masked queries), "
               "train loss %.6f, val loss %.6f\n", counted, b0_train, b0_val);
        jp_teacher_hash(teacher, teacher_sha);
        ck.step = 0;
        ck.enc_w = jp_encoder_weights(enc);
        ck.pred_w = NULL;
        ck.pred_n = 0;
        ck.teacher_w = (float *)jp_teacher_weights(teacher, NULL);
        ck.constant = constant;
        ck.has_optim = 0;
        if (jp_checkpoint_save(ckpt_path, &ck) != 0) return 1;
        free(constant);
    } else {
        jp_predictor_config pcfg = { D, pred_layers, n_heads, Q, N,
                                     (uint64_t)seed + 7919u };
        pred = jp_predictor_create(&pcfg);
        if (!pred) return 1;
        pred_n = jp_predictor_param_count(pred);

        /* Sampler: shuffled pair order per epoch. */
        int pairs_per_epoch = train_sd.n_scenes * (train_sd.T - 1);
        int *order = malloc(sizeof(int) * (size_t)pairs_per_epoch);
        for (int i = 0; i < pairs_per_epoch; i++) order[i] = i;
        jp_rng rng;
        jp_rng_seed(&rng, (uint64_t)seed * 1000003ull + 17ull);
        long sampler_offset = 0;
        int in_epoch = pairs_per_epoch; /* forces a shuffle at step 1 */
        long start_step = 1;
        int resumed = 0;

        /* G2.2 replay resilience: restore the full training
         * state from a snapshot checkpoint and continue. See
         * jp_train_set_resume_dir in train.h. The sampler order
         * of the current epoch is reconstructed by replaying
         * the shuffles from the sampler seed; the replayed RNG
         * state must equal the checkpoint's saved state. */
        if (g_resume_dir[0]) {
            char rpath[1300];
            snprintf(rpath, sizeof rpath, "%s/checkpoint.bin", g_resume_dir);
            jp_checkpoint rck;
            if (jp_checkpoint_load(rpath, &rck) != 0) {
                fprintf(stderr, "train: cannot load resume checkpoint %s\n",
                        rpath);
                return 2;
            }
            if (rck.training_seed != (uint64_t)seed || rck.d_model != D ||
                rck.n_queries != Q || rck.enc_n != enc_n ||
                rck.pred_n != pred_n || !rck.has_optim || rck.step <= 0 ||
                rck.step >= steps || rck.sampler_offset != rck.step) {
                fprintf(stderr, "train: resume checkpoint does not match "
                                "this run (seed, shape, step or offset)\n");
                jp_checkpoint_free(&rck);
                return 2;
            }
            if (jp_encoder_set_weights(enc, rck.enc_w, rck.enc_n) != 0 ||
                jp_predictor_set_weights(pred, rck.pred_w, rck.pred_n) != 0 ||
                jp_teacher_init_from(teacher, rck.teacher_w, rck.enc_n) != 0) {
                jp_checkpoint_free(&rck);
                return 1;
            }
            float *em, *ev, *pm, *pv;
            jp_encoder_optim_state(enc, &em, &ev);
            jp_predictor_optim_state(pred, &pm, &pv);
            memcpy(em, rck.enc_m, sizeof(float) * (size_t)enc_n);
            memcpy(ev, rck.enc_v, sizeof(float) * (size_t)enc_n);
            memcpy(pm, rck.pred_m, sizeof(float) * (size_t)pred_n);
            memcpy(pv, rck.pred_v, sizeof(float) * (size_t)pred_n);
            memcpy(rng.s, rck.rng_state, sizeof rng.s);
            sampler_offset = rck.sampler_offset;
            /* Reconstruct the current epoch's pair order. */
            long epoch = (rck.step - 1) / pairs_per_epoch;
            jp_rng srng;
            jp_rng_seed(&srng, (uint64_t)seed * 1000003ull + 17ull);
            int *tmp_order = malloc(sizeof(int) * (size_t)pairs_per_epoch);
            if (!tmp_order) { jp_checkpoint_free(&rck); return 1; }
            for (long e = 0; e <= epoch; e++) {
                for (int i = 0; i < pairs_per_epoch; i++) tmp_order[i] = i;
                for (int i = pairs_per_epoch - 1; i > 0; i--) {
                    int j = jp_rng_int(&srng, i + 1);
                    int t2 = tmp_order[i]; tmp_order[i] = tmp_order[j];
                    tmp_order[j] = t2;
                }
            }
            if (memcmp(srng.s, rck.rng_state, sizeof srng.s) != 0) {
                fprintf(stderr, "train: sampler reconstruction does not "
                                "reproduce the checkpoint RNG state; "
                                "refusing to resume\n");
                free(tmp_order);
                jp_checkpoint_free(&rck);
                return 1;
            }
            memcpy(order, tmp_order, sizeof(int) * (size_t)pairs_per_epoch);
            free(tmp_order);
            in_epoch = (int)(rck.step - epoch * pairs_per_epoch);
            start_step = rck.step + 1;
            resumed = 1;
            printf("B1: resumed from %s at step %ld "
                   "(sampler reconstruction verified)\n",
                   g_resume_dir, rck.step);
            jp_checkpoint_free(&rck);
        }

        /* G2.2: snapshot context and the step-0 (initialization)
         * capture. The state here is the pristine init: encoder,
         * predictor and teacher as constructed, sampler RNG as
         * seeded, offset 0. Capture only reads that state. */
        snap_ctx sctx;
        memset(&sctx, 0, sizeof sctx);
        sctx.config_path = config_path;
        sctx.arm = arm;
        sctx.config_sha = config_sha;
        sctx.dataset_dir = dataset_dir;
        sctx.dataset_manifest_sha = dataset_manifest_sha;
        sctx.git_commit = git_commit;
        sctx.seed = seed;
        sctx.dp = &dp;
        sctx.D = D; sctx.Q = Q;
        sctx.enc_layers = enc_layers; sctx.pred_layers = pred_layers;
        sctx.taps = train_sd.taps; sctx.requested_tokens = N;
        sctx.lr = lr; sctx.wd = wd; sctx.clip = clip; sctx.tau = tau;
        sctx.valid_tokens_mean = train_sd.valid_tokens_mean;
        sctx.pixel_reads_mean = train_sd.pixel_reads_mean;
        if (!resumed && g_snap_n > 0 && snap_planned(0)) {
            if (save_snapshot(&sctx, 0, enc, pred, teacher, enc_n,
                              pred_n, &rng, sampler_offset) != 0)
                return 1;
        }

        if (!resumed) {
            double loss0 = eval_split_loss(&ws, enc, pred, teacher_enc, &train_sd);
            /* At init, teacher_enc (same seed) and the teacher buffer
             * both hold exactly the context encoder's initial weights,
             * so this first evaluation is consistent. Later evals sync
             * teacher_enc from the teacher buffer explicitly. */
            fprintf(metrics, "{\"arm\":\"B1\",\"event\":\"init\",\"step\":0,"
                             "\"train_loss\":%.8g}\n", loss0);
            printf("B1: initial train loss %.6f (D %d, Q %d, N %d, steps %ld)\n",
                   loss0, D, Q, N, steps);
        }

        const float *tw;
        long tw_n;
        for (long step = start_step; step <= steps; step++) {
            if (in_epoch >= pairs_per_epoch) {
                for (int i = pairs_per_epoch - 1; i > 0; i--) {
                    int j = jp_rng_int(&rng, i + 1);
                    int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
                }
                in_epoch = 0;
            }
            int pair_idx = order[in_epoch++];
            sampler_offset++;
            int s = pair_idx / (train_sd.T - 1);
            int t = pair_idx % (train_sd.T - 1);

            tw = jp_teacher_weights(teacher, &tw_n);
            if (jp_encoder_set_weights(teacher_enc, tw, tw_n) != 0) return 1;
            if (ws_targets(&ws, teacher_enc, &train_sd, s, t) != 0) return 1;
            jp_query_grid_meta(&ws.grid, &cfg, &dp, t + 1, ws.meta);

            jp_run_xy_normalized(&train_sd, s, t, ws.xy_norm);
            if (jp_encoder_forward(enc, jp_split_rgb(&train_sd, s, t), ws.xy_norm,
                                   jp_split_ray(&train_sd, s, t),
                                   jp_split_valid(&train_sd, s, t), N,
                                   ws.ctx_lat) != 0)
                return 1;
            if (jp_predictor_forward(pred, ws.ctx_lat,
                                     jp_split_valid(&train_sd, s, t), N,
                                     ws.meta, Q, ws.pred) != 0)
                return 1;
            float loss = jp_loss_latent_mse(ws.pred, ws.target, ws.mask, Q, D);
            long mc = 0;
            for (int q = 0; q < Q; q++) if (ws.mask[q]) mc++;
            if (mc == 0) continue;
            for (int q = 0; q < Q; q++) {
                for (int d = 0; d < D; d++) {
                    size_t i = (size_t)q * D + d;
                    ws.d_pred[i] = ws.mask[q]
                        ? 2.0f * (ws.pred[i] - ws.target[i]) / (float)mc : 0.0f;
                }
            }
            jp_encoder_zero_grads(enc);
            jp_predictor_zero_grads(pred);
            if (jp_predictor_forward_backward(pred, ws.ctx_lat,
                                              jp_split_valid(&train_sd, s, t), N,
                                              ws.meta, Q, ws.d_pred, ws.d_ctx,
                                              NULL) != 0)
                return 1;
            if (jp_encoder_forward_backward(enc, jp_split_rgb(&train_sd, s, t),
                                            ws.xy_norm,
                                            jp_split_ray(&train_sd, s, t),
                                            jp_split_valid(&train_sd, s, t), N,
                                            ws.d_ctx, NULL) != 0)
                return 1;
            const float *garr[2] = { jp_encoder_grads(enc), jp_predictor_grads(pred) };
            long gsz[2] = { enc_n, pred_n };
            double gn = jp_nn_grad_norm(garr, gsz, 2);
            if (gn > clip) {
                float *marr[2] = { jp_encoder_grads(enc), jp_predictor_grads(pred) };
                jp_nn_scale(marr, gsz, 2, (float)(clip / gn));
            }
            jp_encoder_adamw_step(enc, step, lr, wd);
            jp_predictor_adamw_step(pred, step, lr, wd);
            if (jp_teacher_ema_update(teacher, jp_encoder_weights(enc), enc_n) != 0)
                return 1;
            if (step % log_every == 0) {
                fprintf(metrics, "{\"arm\":\"B1\",\"event\":\"log\",\"step\":%ld,"
                                 "\"grad_norm\":%.8g,\"train_loss\":%.8g}\n",
                        step, gn, loss);
                fflush(metrics);
            }
            if (step % val_every == 0 || step == steps) {
                tw = jp_teacher_weights(teacher, &tw_n);
                if (jp_encoder_set_weights(teacher_enc, tw, tw_n) != 0) return 1;
                double vloss = eval_split_loss(&ws, enc, pred, teacher_enc, &val_sd);
                fprintf(metrics, "{\"arm\":\"B1\",\"event\":\"val\",\"step\":%ld,"
                                 "\"val_loss\":%.8g}\n", step, vloss);
                fflush(metrics);
                printf("B1 step %ld: train pair loss %.6f, val loss %.6f\n",
                       step, loss, vloss);
            }
            /* G2.2: post-update snapshot capture (after this
             * step's optimizer step and EMA update). Read-only. */
            if (g_snap_n > 0 && snap_planned(step)) {
                if (save_snapshot(&sctx, step, enc, pred, teacher,
                                  enc_n, pred_n, &rng,
                                  sampler_offset) != 0)
                    return 1;
            }
        }
        free(order);

        jp_teacher_hash(teacher, teacher_sha);
        ck.step = steps;
        ck.enc_w = jp_encoder_weights(enc);
        ck.pred_w = jp_predictor_weights(pred);
        ck.pred_n = pred_n;
        ck.teacher_w = (float *)jp_teacher_weights(teacher, NULL);
        ck.has_optim = 1;
        float *em, *ev, *pm, *pv;
        jp_encoder_optim_state(enc, &em, &ev);
        jp_predictor_optim_state(pred, &pm, &pv);
        ck.enc_m = em; ck.enc_v = ev; ck.pred_m = pm; ck.pred_v = pv;
        memcpy(ck.rng_state, rng.s, sizeof ck.rng_state);
        ck.sampler_offset = sampler_offset;
        if (jp_checkpoint_save(ckpt_path, &ck) != 0) return 1;
    }
    fclose(metrics);

    if (write_manifest(manifest_path, arm, run_id, config_sha, dataset_dir,
                       dataset_manifest_sha, git_commit, teacher_sha, seed,
                       dp.scene_split_seed, "COMPLETE", D, Q, enc_n, pred_n,
                       lr, wd, clip, tau, enc_layers, pred_layers,
                       is_b0 ? 0 : steps, N,
                       train_sd.valid_tokens_mean, train_sd.pixel_reads_mean,
                       train_sd.taps) != 0)
        return 1;
    printf("%s run complete: %s (teacher sha256 %s)\n", arm, out_dir, teacher_sha);

    ws_free(&ws);
    if (pred) jp_predictor_destroy(pred);
    jp_teacher_destroy(teacher);
    jp_encoder_destroy(teacher_enc);
    jp_encoder_destroy(enc);
    jp_run_split_free(&val_sd);
    jp_run_split_free(&train_sd);
    return 0;
}
