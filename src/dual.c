/* dual.c ... G3 dual-hemisphere JEPA: model core. See dual.h
 * for the arm definitions and the independence contract. The
 * per-hemisphere training step mirrors train.c's B1 step
 * exactly (same call sequence into the shared encoder /
 * predictor / teacher modules, same sampler construction, same
 * gradient scaling and clipping), so that SOLO with the
 * uniform retina and every G3 feature off reproduces arm B1
 * bit for bit; G3.0 verifies that against train.c's own
 * checkpoint file.
 */
#include "dual.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "encoder.h"
#include "fusion.h"
#include "jsonw.h"
#include "losses.h"
#include "nn.h"
#include "predictor.h"
#include "probe21.h"
#include "probes.h"
#include "rng.h"
#include "sha256.h"
#include "teacher.h"
#include "tsm.h"
#include "workspace.h"

#define JP_DUAL_MAX_EXTRA 3   /* TSM token + comm token + meta token */
#define JP_DUAL_MAX_D 128     /* fixed-size summary scratch bound */
#define JP_DUAL_R_SEED_OFFSET 500001UL

typedef struct {
    int side;
    unsigned long base_seed;
    jp_encoder *enc, *teacher_enc;
    jp_predictor *pred;
    jp_teacher *teacher;
    jp_tsm *tsm;              /* NULL when TSM disabled */
    long enc_n, pred_n;
    /* scratch */
    float *xy_norm, *ctx_lat, *tgt_lat, *target, *pred_out;
    float *d_pred, *d_ctx, *d_ctx_aug, *meta;
    float *ctx_aug;
    unsigned char *mask, *valid_aug;
    int N;                    /* token count of this hemisphere's data */
    int last_n_extra;         /* extra tokens of the last forward */
    /* telemetry */
    double loss_sum;
    long loss_n;
    float last_loss;
} jp_hemi;

struct jp_dual {
    jp_dual_config pub;       /* creation config (see dual.h) */
    int D, Q;
    jp_hemi h[2];
    const jp_split_data *data[2];   /* borrowed */
    jp_query_grid grid;
    /* shared pair schedule (one synchronous schedule for both
     * hemispheres; SOLO uses the same construction) */
    jp_rng sampler;
    int *order;
    int pairs_per_epoch;
    long in_epoch;
    long sampler_offset;
    long step;
    /* G3 channels */
    jp_workspace *ws;         /* NULL unless comm or meta */
    jp_fusion *meta;          /* NULL unless meta */
    long meta_step;
    float *extra;             /* [JP_DUAL_MAX_EXTRA][D] */
    float *fused;             /* [Q][D] H4 scratch */
    float *target_meta;       /* [Q][D] */
    unsigned char *mask_meta; /* [Q] */
};

/* ---------- hemisphere lifecycle ---------- */

static void hemi_free(jp_hemi *h) {
    if (h->enc) jp_encoder_destroy(h->enc);
    if (h->teacher_enc) jp_encoder_destroy(h->teacher_enc);
    if (h->pred) jp_predictor_destroy(h->pred);
    if (h->teacher) jp_teacher_destroy(h->teacher);
    if (h->tsm) jp_tsm_destroy(h->tsm);
    free(h->xy_norm); free(h->ctx_lat); free(h->tgt_lat);
    free(h->target); free(h->pred_out); free(h->d_pred);
    free(h->d_ctx); free(h->d_ctx_aug); free(h->meta);
    free(h->ctx_aug); free(h->mask); free(h->valid_aug);
    memset(h, 0, sizeof *h);
}

static int hemi_init(jp_dual *du, jp_hemi *h, int side, int N) {
    const jp_dual_config *c = &du->pub;
    int D = du->D, Q = du->Q;
    h->side = side;
    h->base_seed = c->seed + (side == 1 ? JP_DUAL_R_SEED_OFFSET : 0UL);
    h->N = N;
    jp_encoder_config ecfg = { D, c->enc_layers, c->n_heads, N,
                               (uint64_t)h->base_seed };
    h->enc = jp_encoder_create(&ecfg);
    h->teacher_enc = jp_encoder_create(&ecfg);
    jp_predictor_config pcfg = { D, c->pred_layers, c->n_heads, Q,
                                 N + JP_DUAL_MAX_EXTRA,
                                 (uint64_t)h->base_seed + 7919u };
    h->pred = jp_predictor_create(&pcfg);
    jp_teacher_config tcfg = { c->tau, (uint64_t)h->base_seed };
    h->teacher = jp_teacher_create(&tcfg);
    if (!h->enc || !h->teacher_enc || !h->pred || !h->teacher) return -1;
    h->enc_n = jp_encoder_param_count(h->enc);
    h->pred_n = jp_predictor_param_count(h->pred);
    if (jp_teacher_init_from(h->teacher, jp_encoder_weights(h->enc),
                             h->enc_n) != 0)
        return -1;
    if (c->use_tsm) {
        jp_tsm_config tc = { c->tsm_capacity, D };
        h->tsm = jp_tsm_create(&tc);
        if (!h->tsm) return -1;
    }
    int Naug = N + JP_DUAL_MAX_EXTRA;
    h->xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    h->ctx_lat = malloc(sizeof(float) * (size_t)N * D);
    h->tgt_lat = malloc(sizeof(float) * (size_t)N * D);
    h->target = malloc(sizeof(float) * (size_t)Q * D);
    h->pred_out = malloc(sizeof(float) * (size_t)Q * D);
    h->d_pred = malloc(sizeof(float) * (size_t)Q * D);
    h->d_ctx = malloc(sizeof(float) * (size_t)N * D);
    h->d_ctx_aug = malloc(sizeof(float) * (size_t)Naug * D);
    h->meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    h->ctx_aug = malloc(sizeof(float) * (size_t)Naug * D);
    h->mask = malloc((size_t)Q);
    h->valid_aug = malloc((size_t)Naug);
    if (!h->xy_norm || !h->ctx_lat || !h->tgt_lat || !h->target ||
        !h->pred_out || !h->d_pred || !h->d_ctx || !h->d_ctx_aug ||
        !h->meta || !h->ctx_aug || !h->mask || !h->valid_aug)
        return -1;
    return 0;
}

jp_dual *jp_dual_create(const jp_dual_config *cfg) {
    if (!cfg || !cfg->cfg || cfg->n_hemi < 1 || cfg->n_hemi > 2)
        return NULL;
    if (cfg->D < 1 || cfg->D > JP_DUAL_MAX_D) return NULL;
    jp_dual *du = calloc(1, sizeof *du);
    if (!du) return NULL;
    du->pub = *cfg;
    du->D = cfg->D;
    du->Q = cfg->Q;
    if (jp_query_grid_build(&du->grid, cfg->Q) != 0) {
        free(du);
        return NULL;
    }
    du->extra = malloc(sizeof(float) * JP_DUAL_MAX_EXTRA * (size_t)cfg->D);
    du->fused = malloc(sizeof(float) * (size_t)cfg->Q * (size_t)cfg->D);
    du->target_meta = malloc(sizeof(float) * (size_t)cfg->Q * (size_t)cfg->D);
    du->mask_meta = malloc((size_t)cfg->Q);
    if (!du->extra || !du->fused || !du->target_meta || !du->mask_meta) {
        jp_dual_destroy(du);
        return NULL;
    }
    if (cfg->use_comm || cfg->use_meta) {
        jp_ws_config wc = { cfg->D, 64 };
        du->ws = jp_ws_create(&wc);
        if (!du->ws) { jp_dual_destroy(du); return NULL; }
    }
    if (cfg->use_meta) {
        jp_fusion_config fc = { cfg->D, JP_FUSION_PROJ,
                                (uint64_t)cfg->seed + 31337u };
        du->meta = jp_fusion_create(&fc);
        if (!du->meta) { jp_dual_destroy(du); return NULL; }
    }
    return du;
}

/* Attach data and build the hemispheres (token counts come
 * from the data). Must be called before training/prediction.
 * For SOLO and H1 both sides share the caller's split data;
 * side 1 is ignored when n_hemi == 1. */
int jp_dual_attach(jp_dual *du, const jp_split_data *sdL,
                   const jp_split_data *sdR) {
    if (!du || !sdL) return -1;
    du->data[0] = sdL;
    du->data[1] = sdR;
    if (hemi_init(du, &du->h[0], 0, sdL->N) != 0) return -1;
    if (du->pub.n_hemi == 2) {
        if (!sdR) return -1;
        if (hemi_init(du, &du->h[1], 1, sdR->N) != 0) return -1;
    }
    /* Shared pair schedule over the training split. */
    du->pairs_per_epoch = sdL->n_scenes * (sdL->T - 1);
    du->order = malloc(sizeof(int) * (size_t)du->pairs_per_epoch);
    if (!du->order) return -1;
    for (int i = 0; i < du->pairs_per_epoch; i++) du->order[i] = i;
    jp_rng_seed(&du->sampler, (uint64_t)du->pub.seed * 1000003ull + 17ull);
    du->in_epoch = du->pairs_per_epoch;   /* shuffle at step 1 */
    du->sampler_offset = 0;
    du->step = 0;
    du->meta_step = 0;
    return 0;
}

int jp_dual_set_data(jp_dual *du, int side, const jp_split_data *sd) {
    if (!du || !sd || side < 0 || side >= du->pub.n_hemi) return -1;
    if (du->h[side].N != sd->N) return -1;
    du->data[side] = sd;
    return 0;
}

void jp_dual_destroy(jp_dual *du) {
    if (!du) return;
    hemi_free(&du->h[0]);
    hemi_free(&du->h[1]);
    jp_query_grid_free(&du->grid);
    if (du->ws) jp_ws_destroy(du->ws);
    if (du->meta) jp_fusion_destroy(du->meta);
    free(du->order);
    free(du->extra);
    free(du->fused);
    free(du->target_meta);
    free(du->mask_meta);
    free(du);
}

long jp_dual_step_count(const jp_dual *du) { return du->step; }

long jp_dual_param_count(const jp_dual *du, int side) {
    if (side < 0 || side >= du->pub.n_hemi) return -1;
    return du->h[side].enc_n + du->h[side].pred_n;
}

long jp_dual_meta_param_count(const jp_dual *du) {
    return du->meta ? jp_fusion_param_count(du->meta) : 0;
}

const float *jp_dual_enc_weights(jp_dual *du, int side, long *n_out) {
    if (!du || side < 0 || side >= du->pub.n_hemi) return NULL;
    if (n_out) *n_out = du->h[side].enc_n;
    return jp_encoder_weights(du->h[side].enc);
}

const float *jp_dual_pred_weights(jp_dual *du, int side, long *n_out) {
    if (!du || side < 0 || side >= du->pub.n_hemi) return NULL;
    if (n_out) *n_out = du->h[side].pred_n;
    return jp_predictor_weights(du->h[side].pred);
}

int jp_dual_set_enc_weights(jp_dual *du, int side, const float *w, long n) {
    if (!du || side < 0 || side >= du->pub.n_hemi) return -1;
    return jp_encoder_set_weights(du->h[side].enc, w, n);
}

int jp_dual_teacher_hash(jp_dual *du, int side, char hex[65]) {
    if (side < 0 || side >= du->pub.n_hemi) return -1;
    return jp_teacher_hash(du->h[side].teacher, hex);
}

long jp_dual_ws_audit_count(const jp_dual *du) {
    return du->ws ? jp_ws_audit_count(du->ws) : 0;
}

int jp_dual_n_hemi(const jp_dual *du) { return du->pub.n_hemi; }
int jp_dual_use_tsm(const jp_dual *du) { return du->pub.use_tsm; }

void jp_dual_reset_tsm(jp_dual *du) {
    for (int i = 0; i < du->pub.n_hemi; i++)
        if (du->h[i].tsm) jp_tsm_reset(du->h[i].tsm);
}

/* ---------- per-hemisphere forward (train.c B1 order) ---------- */

/* Teacher targets for (s, t -> t+1) into h->target / h->mask. */
static int hemi_targets(jp_dual *du, jp_hemi *h, const jp_split_data *sd,
                        int s, int t) {
    const float *tw;
    long tw_n;
    tw = jp_teacher_weights(h->teacher, &tw_n);
    if (jp_encoder_set_weights(h->teacher_enc, tw, tw_n) != 0) return -1;
    jp_run_xy_normalized(sd, s, t + 1, h->xy_norm);
    if (jp_encoder_forward(h->teacher_enc, jp_split_rgb(sd, s, t + 1),
                           h->xy_norm, jp_split_ray(sd, s, t + 1),
                           jp_split_valid(sd, s, t + 1), h->N,
                           h->tgt_lat) != 0)
        return -1;
    jp_pool_targets(h->tgt_lat, jp_split_xy(sd, s, t + 1),
                    jp_split_valid(sd, s, t + 1), h->N, du->D, &du->grid,
                    sd->W, sd->H, h->target, h->mask);
    return 0;
}

/* Forward pass for one pair: teacher targets, context latents,
 * predictor output, latent loss. Extra tokens (TSM / comm /
 * meta summaries, each [D]) are appended to the predictor
 * context as always-valid tokens; they are constants (no
 * gradient reaches them or the encoder through them).
 * Fills h->pred_out / h->target / h->mask; returns the loss,
 * or -1.0f on error. ctx_out (optional) receives the context
 * latents [N][D]. */
static float hemi_forward(jp_dual *du, jp_hemi *h, const jp_split_data *sd,
                          int s, int t, const float *extra, int n_extra,
                          float *ctx_out) {
    int D = du->D, Q = du->Q, N = h->N;
    if (hemi_targets(du, h, sd, s, t) != 0) return -1.0f;
    jp_query_grid_meta(&du->grid, du->pub.cfg, du->pub.dp, t + 1, h->meta);
    jp_run_xy_normalized(sd, s, t, h->xy_norm);
    if (jp_encoder_forward(h->enc, jp_split_rgb(sd, s, t), h->xy_norm,
                           jp_split_ray(sd, s, t),
                           jp_split_valid(sd, s, t), N, h->ctx_lat) != 0)
        return -1.0f;
    const float *ctx = h->ctx_lat;
    const unsigned char *valid = jp_split_valid(sd, s, t);
    int Naug = N;
    if (n_extra > 0) {
        memcpy(h->ctx_aug, h->ctx_lat, sizeof(float) * (size_t)N * D);
        memcpy(h->ctx_aug + (size_t)N * D, extra,
               sizeof(float) * (size_t)n_extra * D);
        memcpy(h->valid_aug, valid, (size_t)N);
        for (int i = 0; i < n_extra; i++) h->valid_aug[N + i] = 1;
        ctx = h->ctx_aug;
        valid = h->valid_aug;
        Naug = N + n_extra;
    }
    if (jp_predictor_forward(h->pred, ctx, valid, Naug, h->meta, Q,
                             h->pred_out) != 0)
        return -1.0f;
    if (ctx_out) memcpy(ctx_out, h->ctx_lat, sizeof(float) * (size_t)N * D);
    h->last_n_extra = n_extra;
    return jp_loss_latent_mse(h->pred_out, h->target, h->mask, Q, D);
}

/* Backward + optimizer + EMA for the pair whose forward just
 * ran (hemi_forward). Mirrors train.c: d_pred scaled by
 * 2/mc, clip over this hemisphere's own gradients, AdamW at
 * the global step, EMA after. Returns 1 when the pair had no
 * masked query (B1's skip: no update at all), 0 on update,
 * -1 on error. */
static int hemi_backward(jp_dual *du, jp_hemi *h, const jp_split_data *sd,
                         int s, int t, float lr, float wd, float clip,
                         long step) {
    int D = du->D, Q = du->Q, N = h->N;
    long mc = 0;
    for (int q = 0; q < Q; q++) if (h->mask[q]) mc++;
    if (mc == 0) return 1;
    for (int q = 0; q < Q; q++) {
        for (int d = 0; d < D; d++) {
            size_t i = (size_t)q * D + d;
            h->d_pred[i] = h->mask[q]
                ? 2.0f * (h->pred_out[i] - h->target[i]) / (float)mc
                : 0.0f;
        }
    }
    int n_extra = h->last_n_extra;
    const float *ctx = h->ctx_lat;
    const unsigned char *valid = jp_split_valid(sd, s, t);
    int Naug = N;
    if (n_extra > 0) {
        ctx = h->ctx_aug;         /* still holds the forward's copy */
        valid = h->valid_aug;
        Naug = N + n_extra;
    }
    jp_encoder_zero_grads(h->enc);
    jp_predictor_zero_grads(h->pred);
    if (jp_predictor_forward_backward(h->pred, ctx, valid, Naug, h->meta,
                                      Q, h->d_pred, h->d_ctx_aug,
                                      NULL) != 0)
        return -1;
    memcpy(h->d_ctx, h->d_ctx_aug, sizeof(float) * (size_t)N * D);
    jp_run_xy_normalized(sd, s, t, h->xy_norm);
    if (jp_encoder_forward_backward(h->enc, jp_split_rgb(sd, s, t),
                                    h->xy_norm, jp_split_ray(sd, s, t),
                                    jp_split_valid(sd, s, t), N,
                                    h->d_ctx, NULL) != 0)
        return -1;
    const float *garr[2] = { jp_encoder_grads(h->enc),
                             jp_predictor_grads(h->pred) };
    long gsz[2] = { h->enc_n, h->pred_n };
    double gn = jp_nn_grad_norm(garr, gsz, 2);
    if (gn > clip) {
        float *marr[2] = { jp_encoder_grads(h->enc),
                           jp_predictor_grads(h->pred) };
        jp_nn_scale(marr, gsz, 2, (float)(clip / gn));
    }
    jp_encoder_adamw_step(h->enc, step, lr, wd);
    jp_predictor_adamw_step(h->pred, step, lr, wd);
    if (jp_teacher_ema_update(h->teacher, jp_encoder_weights(h->enc),
                              h->enc_n) != 0)
        return -1;
    return 0;
}

/* Pooled mean of a [Q][D] map over masked queries. */
static void pool_masked_mean(const float *x, const unsigned char *mask,
                             int Q, int D, float *out) {
    memset(out, 0, sizeof(float) * (size_t)D);
    long mc = 0;
    for (int q = 0; q < Q; q++) {
        if (!mask[q]) continue;
        mc++;
        for (int d = 0; d < D; d++) out[d] += x[(size_t)q * D + d];
    }
    if (mc > 0) {
        float inv = 1.0f / (float)mc;
        for (int d = 0; d < D; d++) out[d] *= inv;
    }
}

/* ---------- the dual training step ---------- */

int jp_dual_train_step(jp_dual *du, float lr, float wd, float clip,
                       float *loss_out /* [n_hemi] or NULL */) {
    if (!du || !du->data[0]) return -1;
    const jp_split_data *sd0 = du->data[0];
    du->step++;
    long step = du->step;
    if (du->in_epoch >= du->pairs_per_epoch) {
        for (int i = du->pairs_per_epoch - 1; i > 0; i--) {
            int j = jp_rng_int(&du->sampler, i + 1);
            int tmp = du->order[i];
            du->order[i] = du->order[j];
            du->order[j] = tmp;
        }
        du->in_epoch = 0;
    }
    int pair_idx = du->order[du->in_epoch++];
    du->sampler_offset++;
    int s = pair_idx / (sd0->T - 1);
    int t = pair_idx % (sd0->T - 1);
    int D = du->D;

    /* Extra context tokens per hemisphere, read BEFORE this
     * step's publications exist (workspace reads only ever see
     * sealed steps < step: the one-step delay is structural). */
    float extras[2][JP_DUAL_MAX_EXTRA * JP_DUAL_MAX_D];
    int n_extra[2] = { 0, 0 };
    for (int side = 0; side < du->pub.n_hemi; side++) {
        jp_hemi *h = &du->h[side];
        float *ex = extras[side];
        int ne = 0;
        if (h->tsm && jp_tsm_count(h->tsm) > 0) {
            jp_tsm_read_mean(h->tsm, ex + (size_t)ne * D);
            ne++;
        }
        if (du->ws && du->pub.use_comm) {
            int other = side == 0 ? JP_WS_RIGHT : JP_WS_LEFT;
            if (jp_ws_read(du->ws, step, other, ex + (size_t)ne * D,
                           NULL, NULL, NULL) == 1)
                ne++;
        }
        if (du->ws && du->pub.use_meta) {
            if (jp_ws_read(du->ws, step, JP_WS_META, ex + (size_t)ne * D,
                           NULL, NULL, NULL) == 1)
                ne++;
        }
        n_extra[side] = ne;
    }

    /* Forwards (both hemispheres, before any backward). */
    float losses[2] = { 0.0f, 0.0f };
    for (int side = 0; side < du->pub.n_hemi; side++) {
        jp_hemi *h = &du->h[side];
        float l = hemi_forward(du, h, du->data[side], s, t,
                               extras[side], n_extra[side], NULL);
        if (l < 0.0f) return -1;
        losses[side] = l;
        h->loss_sum += l;
        h->loss_n++;
        h->last_loss = l;
        if (loss_out) loss_out[side] = l;
    }

    /* H4: the metacognate trains on the fused latent loss,
     * fusion parameters only (hemisphere outputs are constants
     * here: stop-gradient, disclosed in dual.h). */
    float fused_summary[JP_DUAL_MAX_D];
    int have_fused = 0;
    if (du->meta && du->pub.n_hemi == 2) {
        jp_hemi *hL = &du->h[0], *hR = &du->h[1];
        long mc = 0;
        for (int q = 0; q < du->Q; q++) {
            du->mask_meta[q] = (hL->mask[q] || hR->mask[q]) ? 1 : 0;
            if (du->mask_meta[q]) mc++;
            for (int d = 0; d < D; d++) {
                size_t i = (size_t)q * D + d;
                float sum = 0.0f;
                int cnt = 0;
                if (hL->mask[q]) { sum += hL->target[i]; cnt++; }
                if (hR->mask[q]) { sum += hR->target[i]; cnt++; }
                du->target_meta[i] = cnt ? sum / (float)cnt : 0.0f;
            }
        }
        if (mc > 0) {
            if (jp_fusion_forward(du->meta, hL->pred_out, hR->pred_out,
                                  du->Q, du->fused) != 0)
                return -1;
            float *d_fused = malloc(sizeof(float) * (size_t)du->Q * D);
            if (!d_fused) return -1;
            for (int q = 0; q < du->Q; q++)
                for (int d = 0; d < D; d++) {
                    size_t i = (size_t)q * D + d;
                    d_fused[i] = du->mask_meta[q]
                        ? 2.0f * (du->fused[i] - du->target_meta[i]) / (float)mc
                        : 0.0f;
                }
            jp_fusion_zero_grads(du->meta);
            int brc = jp_fusion_backward(du->meta, d_fused, NULL, NULL);
            free(d_fused);
            if (brc != 0) return -1;
            long fn = jp_fusion_param_count(du->meta);
            const float *fg[1] = { jp_fusion_grads(du->meta) };
            long fgs[1] = { fn };
            double gn = jp_nn_grad_norm(fg, fgs, 1);
            if (gn > clip) {
                float *fm[1] = { jp_fusion_grads(du->meta) };
                jp_nn_scale(fm, fgs, 1, (float)(clip / gn));
            }
            du->meta_step++;
            jp_fusion_adamw_step(du->meta, du->meta_step, lr, wd);
            pool_masked_mean(du->fused, du->mask_meta, du->Q, D,
                             fused_summary);
            have_fused = 1;
        }
    }

    /* Backwards + optimizer + EMA per hemisphere. */
    for (int side = 0; side < du->pub.n_hemi; side++) {
        jp_hemi *h = &du->h[side];
        int rc = hemi_backward(du, h, du->data[side], s, t, lr, wd, clip,
                               step);
        if (rc < 0) return -1;
        /* TSM push AFTER the update, with this pair's pooled
         * context latent and its loss as the residual. */
        if (h->tsm && rc == 0) {
            float pooled[JP_DUAL_MAX_D];
            long vc = 0;
            memset(pooled, 0, sizeof pooled);
            const unsigned char *valid = jp_split_valid(du->data[side], s, t);
            for (int n = 0; n < h->N; n++) {
                if (!valid[n]) continue;
                vc++;
                for (int d = 0; d < D; d++)
                    pooled[d] += h->ctx_lat[(size_t)n * D + d];
            }
            if (vc > 0) {
                float inv = 1.0f / (float)vc;
                for (int d = 0; d < D; d++) pooled[d] *= inv;
            }
            jp_tsm_push(h->tsm, pooled, t, step, losses[side]);
        }
    }

    /* Publications for this step, sealed at the boundary: they
     * become readable at step+1, never within this step. */
    if (du->ws) {
        if (jp_ws_begin_step(du->ws, step) != 0) return -1;
        for (int side = 0; side < du->pub.n_hemi; side++) {
            jp_hemi *h = &du->h[side];
            float summary[JP_DUAL_MAX_D];
            pool_masked_mean(h->pred_out, h->mask, du->Q, D, summary);
            int src = side == 0 ? JP_WS_LEFT : JP_WS_RIGHT;
            if (jp_ws_publish(du->ws, src, summary, losses[side], t) != 0)
                return -1;
        }
        if (du->meta && have_fused) {
            if (jp_ws_publish(du->ws, JP_WS_META, fused_summary, 0.0f,
                              t) != 0)
                return -1;
        }
        if (jp_ws_seal_step(du->ws) != 0) return -1;
    }
    return 0;
}

/* ---------- forward-only pair prediction (probe path) ---------- */

int jp_dual_predict_pair(jp_dual *du, int side, int s, int t,
                         float *pred_out, float *ctx_out,
                         float *target_out, unsigned char *mask_out) {
    if (!du || side < 0 || side >= du->pub.n_hemi || !du->data[side])
        return -1;
    jp_hemi *h = &du->h[side];
    const jp_split_data *sd = du->data[side];
    int D = du->D;
    float extra[JP_DUAL_MAX_EXTRA * JP_DUAL_MAX_D];
    int n_extra = 0;
    if (h->tsm && jp_tsm_count(h->tsm) > 0) {
        jp_tsm_read_mean(h->tsm, extra);
        n_extra = 1;
    }
    float *ctx_scratch = NULL;
    if (!ctx_out) {
        ctx_scratch = malloc(sizeof(float) * (size_t)h->N * D);
        if (!ctx_scratch) return -1;
    }
    float loss = hemi_forward(du, h, sd, s, t, extra, n_extra,
                              ctx_out ? ctx_out : ctx_scratch);
    if (loss < 0.0f) { free(ctx_scratch); return -1; }
    if (pred_out)
        memcpy(pred_out, h->pred_out, sizeof(float) * (size_t)du->Q * D);
    if (target_out)
        memcpy(target_out, h->target, sizeof(float) * (size_t)du->Q * D);
    if (mask_out) memcpy(mask_out, h->mask, (size_t)du->Q);
    /* Causal TSM discipline on the probe path: the push for
     * frame t happens only after frame t's prediction, so a
     * prediction for frame t can only read entries from frames
     * strictly before t within this sequence (probe3 resets
     * the TSM at each scene boundary). */
    if (h->tsm) {
        const float *ctx = ctx_out ? ctx_out : ctx_scratch;
        float pooled[JP_DUAL_MAX_D];
        long vc = 0;
        memset(pooled, 0, sizeof pooled);
        const unsigned char *valid = jp_split_valid(sd, s, t);
        for (int n = 0; n < h->N; n++) {
            if (!valid[n]) continue;
            vc++;
            for (int d = 0; d < D; d++)
                pooled[d] += ctx[(size_t)n * D + d];
        }
        if (vc > 0) {
            float inv = 1.0f / (float)vc;
            for (int d = 0; d < D; d++) pooled[d] *= inv;
        }
        jp_tsm_push(h->tsm, pooled, t, du->step, loss);
    }
    free(ctx_scratch);
    return 0;
}

/* Plain forward loss of one hemisphere on a split (telemetry;
 * no extra tokens, no state changes). */
double jp_dual_eval_loss(jp_dual *du, int side, const jp_split_data *sd) {
    if (!du || side < 0 || side >= du->pub.n_hemi) return -1.0;
    jp_hemi *h = &du->h[side];
    /* The eval split's token count equals the attached data's
     * (retina geometry is split-independent), so the
     * hemisphere's scratch is valid for sd. */
    double total = 0.0;
    long pairs = 0;
    for (int s = 0; s < sd->n_scenes; s++) {
        for (int t = 0; t + 1 < sd->T; t++) {
            float l = hemi_forward(du, h, sd, s, t, NULL, 0, NULL);
            if (l < 0.0f) return -1.0;
            total += l;
            pairs++;
        }
    }
    return pairs ? total / (double)pairs : 0.0;
}

/* ---------- JPD3 checkpoint ----------
 * Layout (native endian, toolchain-local like JCK1):
 *   char magic[4] "JPD3", u32 version, char arm[8], u64 seed,
 *   i64 step, i32 D, Q, n_hemi, use_tsm, use_comm, use_meta,
 *   tsm_capacity, i64 pairs_per_epoch, u64 rng[4],
 *   i64 sampler_offset, i64 in_epoch, i32 order[pairs],
 *   per hemisphere: i64 enc_n, pred_n, then FP32 arrays
 *   enc_w, pred_w, teacher_w, enc_m, enc_v, pred_m, pred_v,
 *   then (when use_tsm) i64 tsm_floats + tsm state floats,
 *   then (when use_meta) i64 fusion_n, fusion w/m/v, i64
 *   meta_step, and finally i64 ws_audit_count (provenance).
 * The workspace's stored publications are NOT checkpointed:
 * they are a transient per-step channel, and a snapshot's
 * purpose is probing. A training resume therefore restarts
 * with an empty workspace (the first post-resume step reads
 * nothing, exactly as step 1 does); this is disclosed here
 * and in the G3 report. All training state proper (weights,
 * optimizer, teacher, sampler, TSM) round-trips exactly.
 */

static int wr(FILE *f, const void *p, size_t n) {
    return fwrite(p, 1, n, f) == n ? 0 : -1;
}
static int rd(FILE *f, void *p, size_t n) {
    return fread(p, 1, n, f) == n ? 0 : -1;
}

int jp_dual_save_checkpoint(jp_dual *du, const char *path,
                            const char *arm, unsigned long seed) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int rc = -1;
    char magic[4] = { 'J', 'P', 'D', '3' };
    uint32_t version = 1;
    char armbuf[8] = { 0 };
    snprintf(armbuf, sizeof armbuf, "%s", arm);
    int64_t step = du->step;
    int32_t hdr_i[7] = { du->D, du->Q, du->pub.n_hemi, du->pub.use_tsm,
                         du->pub.use_comm, du->pub.use_meta,
                         du->pub.tsm_capacity };
    uint64_t useed = (uint64_t)seed;
    if (wr(f, magic, 4) || wr(f, &version, 4) || wr(f, armbuf, 8) ||
        wr(f, &useed, 8) || wr(f, &step, 8) || wr(f, hdr_i, sizeof hdr_i))
        goto done;
    {
        int64_t ppe = du->pairs_per_epoch;
        int64_t off = du->sampler_offset;
        int64_t ine = du->in_epoch;
        if (wr(f, &ppe, 8) || wr(f, du->sampler.s, sizeof du->sampler.s) ||
            wr(f, &off, 8) || wr(f, &ine, 8) ||
            wr(f, du->order, sizeof(int32_t) * (size_t)ppe))
            goto done;
    }
    for (int side = 0; side < du->pub.n_hemi; side++) {
        jp_hemi *h = &du->h[side];
        int64_t enc_n = h->enc_n, pred_n = h->pred_n;
        if (wr(f, &enc_n, 8) || wr(f, &pred_n, 8)) goto done;
        const float *tw = jp_teacher_weights(h->teacher, NULL);
        float *em, *ev, *pm, *pv;
        jp_encoder_optim_state(h->enc, &em, &ev);
        jp_predictor_optim_state(h->pred, &pm, &pv);
        if (wr(f, jp_encoder_weights(h->enc), sizeof(float) * (size_t)enc_n) ||
            wr(f, jp_predictor_weights(h->pred), sizeof(float) * (size_t)pred_n) ||
            wr(f, tw, sizeof(float) * (size_t)enc_n) ||
            wr(f, em, sizeof(float) * (size_t)enc_n) ||
            wr(f, ev, sizeof(float) * (size_t)enc_n) ||
            wr(f, pm, sizeof(float) * (size_t)pred_n) ||
            wr(f, pv, sizeof(float) * (size_t)pred_n))
            goto done;
        if (du->pub.use_tsm) {
            int64_t nf = jp_tsm_state_floats(h->tsm);
            float *buf = malloc(sizeof(float) * (size_t)nf);
            if (!buf) goto done;
            int ok = jp_tsm_write_state(h->tsm, buf, nf) == 0 &&
                     wr(f, &nf, 8) == 0 &&
                     wr(f, buf, sizeof(float) * (size_t)nf) == 0;
            free(buf);
            if (!ok) goto done;
        }
    }
    if (du->pub.use_meta) {
        int64_t fn = jp_fusion_param_count(du->meta);
        float *mm, *mv;
        jp_fusion_optim_state(du->meta, &mm, &mv);
        int64_t ms = du->meta_step;
        if (wr(f, &fn, 8) ||
            wr(f, jp_fusion_weights(du->meta), sizeof(float) * (size_t)fn) ||
            wr(f, mm, sizeof(float) * (size_t)fn) ||
            wr(f, mv, sizeof(float) * (size_t)fn) ||
            wr(f, &ms, 8))
            goto done;
    }
    {
        int64_t ac = jp_dual_ws_audit_count(du);
        if (wr(f, &ac, 8)) goto done;
    }
    rc = 0;
done:
    fclose(f);
    return rc;
}

int jp_dual_load_checkpoint(jp_dual *du, const char *path,
                            char *arm_out, size_t arm_sz,
                            unsigned long *seed_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int rc = -1;
    char magic[4];
    uint32_t version;
    char armbuf[8] = { 0 };
    uint64_t useed;
    int64_t step;
    int32_t hdr_i[7];
    if (rd(f, magic, 4) || rd(f, &version, 4) || rd(f, armbuf, 8) ||
        rd(f, &useed, 8) || rd(f, &step, 8) || rd(f, hdr_i, sizeof hdr_i))
        goto done;
    if (memcmp(magic, "JPD3", 4) != 0 || version != 1) goto done;
    if (hdr_i[0] != du->D || hdr_i[1] != du->Q ||
        hdr_i[2] != du->pub.n_hemi || hdr_i[3] != du->pub.use_tsm ||
        hdr_i[4] != du->pub.use_comm || hdr_i[5] != du->pub.use_meta ||
        hdr_i[6] != du->pub.tsm_capacity)
        goto done;
    {
        int64_t ppe, off, ine;
        if (rd(f, &ppe, 8) || ppe != du->pairs_per_epoch) goto done;
        if (rd(f, du->sampler.s, sizeof du->sampler.s) ||
            rd(f, &off, 8) || rd(f, &ine, 8) ||
            rd(f, du->order, sizeof(int32_t) * (size_t)ppe))
            goto done;
        du->sampler_offset = off;
        du->in_epoch = ine;
    }
    for (int side = 0; side < du->pub.n_hemi; side++) {
        jp_hemi *h = &du->h[side];
        int64_t enc_n, pred_n;
        if (rd(f, &enc_n, 8) || rd(f, &pred_n, 8)) goto done;
        if (enc_n != h->enc_n || pred_n != h->pred_n) goto done;
        float *buf = malloc(sizeof(float) * (size_t)(enc_n > pred_n ? enc_n : pred_n));
        if (!buf) goto done;
        int ok = 1;
        if (rd(f, buf, sizeof(float) * (size_t)enc_n) ||
            jp_encoder_set_weights(h->enc, buf, enc_n)) ok = 0;
        if (ok && (rd(f, buf, sizeof(float) * (size_t)pred_n) ||
                   jp_predictor_set_weights(h->pred, buf, pred_n))) ok = 0;
        if (ok && (rd(f, buf, sizeof(float) * (size_t)enc_n) ||
                   jp_teacher_init_from(h->teacher, buf, enc_n))) ok = 0;
        float *em, *ev, *pm, *pv;
        jp_encoder_optim_state(h->enc, &em, &ev);
        jp_predictor_optim_state(h->pred, &pm, &pv);
        if (ok && rd(f, em, sizeof(float) * (size_t)enc_n)) ok = 0;
        if (ok && rd(f, ev, sizeof(float) * (size_t)enc_n)) ok = 0;
        if (ok && rd(f, pm, sizeof(float) * (size_t)pred_n)) ok = 0;
        if (ok && rd(f, pv, sizeof(float) * (size_t)pred_n)) ok = 0;
        free(buf);
        if (!ok) goto done;
        if (du->pub.use_tsm) {
            int64_t nf;
            if (rd(f, &nf, 8)) goto done;
            if (nf != jp_tsm_state_floats(h->tsm)) goto done;
            float *tb = malloc(sizeof(float) * (size_t)nf);
            if (!tb) goto done;
            int tok = rd(f, tb, sizeof(float) * (size_t)nf) == 0 &&
                      jp_tsm_read_state(h->tsm, tb, nf) == 0;
            free(tb);
            if (!tok) goto done;
        }
    }
    if (du->pub.use_meta) {
        int64_t fn, ms;
        if (rd(f, &fn, 8)) goto done;
        if (fn != jp_fusion_param_count(du->meta)) goto done;
        float *buf = malloc(sizeof(float) * (size_t)fn);
        if (!buf) goto done;
        int ok = rd(f, buf, sizeof(float) * (size_t)fn) == 0 &&
                 jp_fusion_set_weights(du->meta, buf, fn) == 0;
        float *mm, *mv;
        jp_fusion_optim_state(du->meta, &mm, &mv);
        if (ok && rd(f, mm, sizeof(float) * (size_t)fn)) ok = 0;
        if (ok && rd(f, mv, sizeof(float) * (size_t)fn)) ok = 0;
        free(buf);
        if (!ok) goto done;
        if (rd(f, &ms, 8)) goto done;
        du->meta_step = ms;
    }
    du->step = step;
    if (arm_out && arm_sz) snprintf(arm_out, arm_sz, "%s", armbuf);
    if (seed_out) *seed_out = (unsigned long)useed;
    rc = 0;
done:
    fclose(f);
    return rc;
}

int jp_dual_save_b1_checkpoint(jp_dual *du, const char *path,
                               unsigned long seed) {
    if (!du || du->pub.n_hemi != 1) return -1;
    jp_hemi *h = &du->h[0];
    jp_checkpoint ck;
    memset(&ck, 0, sizeof ck);
    snprintf(ck.arm, sizeof ck.arm, "B1");
    ck.training_seed = (uint64_t)seed;
    ck.step = du->step;
    ck.d_model = du->D;
    ck.n_queries = du->Q;
    ck.enc_n = h->enc_n;
    ck.pred_n = h->pred_n;
    ck.has_optim = 1;
    ck.enc_w = jp_encoder_weights(h->enc);
    ck.pred_w = jp_predictor_weights(h->pred);
    ck.teacher_w = (float *)jp_teacher_weights(h->teacher, NULL);
    float *em, *ev, *pm, *pv;
    jp_encoder_optim_state(h->enc, &em, &ev);
    jp_predictor_optim_state(h->pred, &pm, &pv);
    ck.enc_m = em; ck.enc_v = ev; ck.pred_m = pm; ck.pred_v = pv;
    memcpy(ck.rng_state, du->sampler.s, sizeof ck.rng_state);
    ck.sampler_offset = du->sampler_offset;
    return jp_checkpoint_save(path, &ck);
}

/* ---------- train3 driver ---------- */

static long g_snap3_steps[32];
static int g_snap3_n = 0;
static char g_snap3_root[1200] = "";
static char g_retina_override[32] = "";

void jp_train3_set_snapshot_plan(const long *steps, int n_steps,
                                 const char *root_dir) {
    g_snap3_n = 0;
    g_snap3_root[0] = '\0';
    if (!steps || n_steps <= 0 || !root_dir) return;
    if (n_steps > 32) n_steps = 32;
    for (int i = 0; i < n_steps; i++) g_snap3_steps[g_snap3_n++] = steps[i];
    snprintf(g_snap3_root, sizeof g_snap3_root, "%s", root_dir);
}

void jp_train3_set_retina_override(const char *mode) {
    if (mode) snprintf(g_retina_override, sizeof g_retina_override, "%s", mode);
    else g_retina_override[0] = '\0';
}

static int snap3_planned(long step) {
    for (int i = 0; i < g_snap3_n; i++)
        if (g_snap3_steps[i] == step) return 1;
    return 0;
}

typedef struct {
    const char *arm;
    unsigned long seed;
    const char *config_path, *config_sha, *dataset_dir;
    const char *dataset_manifest_sha, *git_commit;
    const jp_dataset_params *dp;
    const char *sensor_mode;
    int D, Q, use_tsm, use_comm, use_meta;
    float lr, wd, clip, tau;
    long steps;
    double readsL, readsR;
} dual_manifest_ctx;

static int dual_write_manifest(const char *path, const dual_manifest_ctx *mc,
                               jp_dual *du, const char *status, long step) {
    char tshaL[65] = "", tshaR[65] = "";
    jp_dual_teacher_hash(du, 0, tshaL);
    if (du->pub.n_hemi == 2) jp_dual_teacher_hash(du, 1, tshaR);
    long pL = jp_dual_param_count(du, 0);
    long pR = du->pub.n_hemi == 2 ? jp_dual_param_count(du, 1) : 0;
    long pm = jp_dual_meta_param_count(du);
    jp_jw w;
    jp_jw_init(&w);
    jp_jw_obj_begin(&w);
    jp_jw_key_str(&w, "arm", mc->arm);
    jp_jw_key_str(&w, "config_sha256", mc->config_sha);
    jp_jw_key_str(&w, "dataset_dir", mc->dataset_dir);
    jp_jw_key_str(&w, "dataset_manifest_sha256", mc->dataset_manifest_sha);
    jp_jw_key_obj_begin(&w, "features");
    jp_jw_key_int(&w, "comm", mc->use_comm);
    jp_jw_key_int(&w, "meta", mc->use_meta);
    jp_jw_key_int(&w, "tsm", mc->use_tsm);
    jp_jw_obj_end(&w);
    jp_jw_key_str(&w, "git_commit", mc->git_commit);
    jp_jw_key_obj_begin(&w, "hardware");
    jp_jw_key_str(&w, "compiler", __VERSION__);
    jp_jw_key_str(&w, "device", "CPU");
    jp_jw_key_str(&w, "precision", "fp32");
    jp_jw_obj_end(&w);
    jp_jw_key_str(&w, "project", "JEPA-PCH");
    jp_jw_key_int(&w, "scene_split_seed", (long long)mc->dp->scene_split_seed);
    jp_jw_key_int(&w, "schema_version", 3);
    jp_jw_key_str(&w, "sensor_mode", mc->sensor_mode);
    jp_jw_key_str(&w, "status", status);
    jp_jw_key_str(&w, "teacher_sha256_left", tshaL);
    if (du->pub.n_hemi == 2) jp_jw_key_str(&w, "teacher_sha256_right", tshaR);
    jp_jw_key_obj_begin(&w, "training");
    jp_jw_key_int(&w, "d_model", mc->D);
    jp_jw_key_double(&w, "ema_tau", mc->tau);
    jp_jw_key_double(&w, "grad_clip", mc->clip);
    jp_jw_key_double(&w, "lr", mc->lr);
    jp_jw_key_int(&w, "meta_params", pm);
    jp_jw_key_int(&w, "n_queries", mc->Q);
    jp_jw_key_int(&w, "params_left", pL);
    jp_jw_key_int(&w, "params_right", pR);
    jp_jw_key_double(&w, "pixel_reads_mean_left", mc->readsL);
    jp_jw_key_double(&w, "pixel_reads_mean_right", mc->readsR);
    jp_jw_key_int(&w, "steps", step);
    jp_jw_key_int(&w, "total_params", pL + pR + pm);
    jp_jw_key_double(&w, "weight_decay", mc->wd);
    jp_jw_key_int(&w, "workspace_audit_count", jp_dual_ws_audit_count(du));
    jp_jw_obj_end(&w);
    jp_jw_key_int(&w, "training_seed", (long long)mc->seed);
    jp_jw_obj_end(&w);
    if (w.error) { jp_jw_free(&w); return -1; }
    int rc = jp_run_write_file(path, w.buf, w.len);
    jp_jw_free(&w);
    return rc;
}

static int dual_save_snapshot(const dual_manifest_ctx *mc, jp_dual *du,
                              long step) {
    char dir[1400], path[1500];
    snprintf(dir, sizeof dir, "%s/step-%ld", g_snap3_root, step);
    {
        struct stat st;
        snprintf(path, sizeof path, "%s/manifest.json", dir);
        if (stat(path, &st) == 0) {
            fprintf(stderr, "train3: snapshot %s already exists; "
                            "refusing to overwrite\n", dir);
            return -1;
        }
    }
    if (jp_run_mkdir_p(dir) != 0) return -1;
    snprintf(path, sizeof path, "%s/checkpoint3.bin", dir);
    if (jp_dual_save_checkpoint(du, path, mc->arm, mc->seed) != 0) return -1;
    snprintf(path, sizeof path, "%s/config_snapshot.conf", dir);
    if (jp_run_copy_file(mc->config_path, path) != 0) return -1;
    snprintf(path, sizeof path, "%s/manifest.json", dir);
    if (dual_write_manifest(path, mc, du, "SNAPSHOT", step) != 0) return -1;
    printf("snapshot: step %ld written to %s\n", step, dir);
    return 0;
}

int jp_train3_run(const char *config_path, const char *arm,
                  unsigned long seed, const char *out_dir) {
    int is_solo = strcmp(arm, "SOLO") == 0;
    int is_h1 = strcmp(arm, "H1") == 0;
    int is_h2 = strcmp(arm, "H2") == 0;
    int is_h3 = strcmp(arm, "H3") == 0;
    int is_h4 = strcmp(arm, "H4") == 0;
    if (!is_solo && !is_h1 && !is_h2 && !is_h3 && !is_h4) {
        fprintf(stderr, "train3: arm '%s' is not a G3 arm "
                        "(available: SOLO, H1, H2, H3, H4)\n", arm);
        return 2;
    }
    int split = is_h2 || is_h3 || is_h4;
    int n_hemi = is_solo ? 1 : 2;
    int use_comm = is_h3 || is_h4;
    int use_meta = is_h4;

    jp_config cfg;
    if (jp_config_load(&cfg, config_path) != 0) {
        fprintf(stderr, "train3: cannot read config %s\n", config_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    char dataset_dir[1024];
    if (jp_run_dataset_dir(config_path, dataset_dir, sizeof dataset_dir) != 0)
        return 2;
    if (jp_run_ensure_dataset(&cfg, config_path, dataset_dir) != 0) {
        fprintf(stderr, "train3: dataset generation failed\n");
        return 1;
    }
    char dataset_manifest_sha[65] = "";
    {
        char mp[1200];
        snprintf(mp, sizeof mp, "%s/manifest.json", dataset_dir);
        jp_sha256_file_hex(mp, dataset_manifest_sha);
    }
    {
        char mp[1200];
        snprintf(mp, sizeof mp, "%s/manifest.json", out_dir);
        struct stat st;
        if (stat(mp, &st) == 0) {
            fprintf(stderr, "train3: %s already contains a run manifest; "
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

    int D = jp_config_get_int(&cfg, "d_model", 64);
    int Q = jp_config_get_int(&cfg, "n_queries", 64);
    float tau = (float)jp_config_get_double(&cfg, "ema_tau", 0.99);
    float lr = (float)jp_config_get_double(&cfg, "lr", 3e-4);
    float wd = (float)jp_config_get_double(&cfg, "weight_decay", 0.05);
    float clip = (float)jp_config_get_double(&cfg, "grad_clip", 1.0);
    long steps = jp_config_get_int(&cfg, "train_steps", 2000);
    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    int log_every = jp_config_get_int(&cfg, "log_every", 100);
    int val_every = jp_config_get_int(&cfg, "val_every", 500);
    int use_tsm = jp_config_get_int(&cfg, "g3_tsm", 0);
    int tsm_capacity = jp_config_get_int(&cfg, "g3_tsm_capacity", 8);
    if (D > JP_DUAL_MAX_D) {
        fprintf(stderr, "train3: dual arms require d_model <= 128\n");
        return 2;
    }

    /* Data. */
    jp_split_data trL, trR, vaL, vaR;
    memset(&trL, 0, sizeof trL); memset(&trR, 0, sizeof trR);
    memset(&vaL, 0, sizeof vaL); memset(&vaR, 0, sizeof vaR);
    const char *sensor_mode = "radial";
    jp_retina_mode full_mode = JP_RETINA_RADIAL;
    if (is_solo && strcmp(g_retina_override, "uniform") == 0) {
        full_mode = JP_RETINA_UNIFORM;
        sensor_mode = "uniform";
    }
    if (split) sensor_mode = "complementary_split";
    int data_ok;
    if (split) {
        data_ok = jp_run_load_split_halves(&cfg, &dp, dataset_dir,
                                           JP_SPLIT_TRAIN, &trL, &trR) == 0 &&
                  jp_run_load_split_halves(&cfg, &dp, dataset_dir,
                                           JP_SPLIT_VAL, &vaL, &vaR) == 0;
    } else {
        data_ok = jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                                    full_mode, &trL) == 0 &&
                  jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_VAL,
                                    full_mode, &vaL) == 0;
        trR = trL;   /* shared block; freed once below */
        vaR = vaL;
    }
    if (!data_ok) {
        fprintf(stderr, "train3: cannot load splits\n");
        return 1;
    }

    jp_dual_config dc;
    memset(&dc, 0, sizeof dc);
    dc.cfg = &cfg;
    dc.dp = &dp;
    dc.n_hemi = n_hemi;
    dc.use_tsm = use_tsm;
    dc.tsm_capacity = tsm_capacity;
    dc.use_comm = use_comm;
    dc.use_meta = use_meta;
    dc.seed = seed;
    dc.D = D;
    dc.Q = Q;
    dc.enc_layers = enc_layers;
    dc.pred_layers = pred_layers;
    dc.n_heads = n_heads;
    dc.tau = tau;
    jp_dual *du = jp_dual_create(&dc);
    if (!du) { fprintf(stderr, "train3: dual create failed\n"); return 1; }
    if (jp_dual_attach(du, &trL, split ? &trR : &trL) != 0) {
        fprintf(stderr, "train3: dual attach failed\n");
        return 1;
    }

    dual_manifest_ctx mc;
    memset(&mc, 0, sizeof mc);
    mc.arm = arm;
    mc.seed = seed;
    mc.config_path = config_path;
    mc.config_sha = config_sha;
    mc.dataset_dir = dataset_dir;
    mc.dataset_manifest_sha = dataset_manifest_sha;
    mc.git_commit = git_commit;
    mc.dp = &dp;
    mc.sensor_mode = sensor_mode;
    mc.D = D; mc.Q = Q;
    mc.use_tsm = use_tsm; mc.use_comm = use_comm; mc.use_meta = use_meta;
    mc.lr = lr; mc.wd = wd; mc.clip = clip; mc.tau = tau;
    mc.steps = steps;
    mc.readsL = trL.pixel_reads_mean;
    mc.readsR = split ? trR.pixel_reads_mean : trL.pixel_reads_mean;

    if (g_snap3_n > 0 && snap3_planned(0)) {
        if (dual_save_snapshot(&mc, du, 0) != 0) return 1;
    }

    char metrics_path[1200], ckpt_path[1200], manifest_path[1200];
    snprintf(metrics_path, sizeof metrics_path, "%s/metrics.jsonl", out_dir);
    snprintf(ckpt_path, sizeof ckpt_path, "%s/checkpoint3.bin", out_dir);
    snprintf(manifest_path, sizeof manifest_path, "%s/manifest.json", out_dir);
    FILE *metrics = fopen(metrics_path, "wb");
    if (!metrics) return 1;

    int rc = 0;
    for (long step = 1; step <= steps; step++) {
        float losses[2] = { 0.0f, 0.0f };
        if (jp_dual_train_step(du, lr, wd, clip, losses) != 0) {
            fprintf(stderr, "train3: training step %ld failed\n", step);
            rc = 1;
            break;
        }
        if (step % log_every == 0) {
            if (n_hemi == 2)
                fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"log\",\"step\":%ld,"
                                 "\"loss_left\":%.8g,\"loss_right\":%.8g}\n",
                        arm, step, losses[0], losses[1]);
            else
                fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"log\",\"step\":%ld,"
                                 "\"loss_left\":%.8g}\n", arm, step, losses[0]);
            fflush(metrics);
        }
        if (step % val_every == 0 || step == steps) {
            double vL = jp_dual_eval_loss(du, 0, &vaL);
            double vR = n_hemi == 2
                ? jp_dual_eval_loss(du, 1, split ? &vaR : &vaL) : 0.0;
            if (n_hemi == 2)
                fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"val\",\"step\":%ld,"
                                 "\"val_loss_left\":%.8g,\"val_loss_right\":%.8g}\n",
                        arm, step, vL, vR);
            else
                fprintf(metrics, "{\"arm\":\"%s\",\"event\":\"val\",\"step\":%ld,"
                                 "\"val_loss_left\":%.8g}\n", arm, step, vL);
            fflush(metrics);
            printf("%s step %ld: pair losses %.6f%s%.6f, val %.6f%s%.6f\n",
                   arm, step, losses[0], n_hemi == 2 ? " / " : "",
                   losses[1], vL, n_hemi == 2 ? " / " : "", vR);
        }
        if (g_snap3_n > 0 && snap3_planned(step)) {
            if (dual_save_snapshot(&mc, du, step) != 0) { rc = 1; break; }
        }
    }
    fclose(metrics);
    if (rc == 0) {
        if (jp_dual_save_checkpoint(du, ckpt_path, arm, seed) != 0) rc = 1;
        if (rc == 0 && is_solo) {
            char b1p[1300];
            snprintf(b1p, sizeof b1p, "%s/checkpoint_b1.bin", out_dir);
            if (jp_dual_save_b1_checkpoint(du, b1p, seed) != 0) rc = 1;
        }
        if (rc == 0 &&
            dual_write_manifest(manifest_path, &mc, du, "COMPLETE",
                                steps) != 0)
            rc = 1;
    }
    if (rc == 0) printf("%s run complete: %s\n", arm, out_dir);

    jp_dual_destroy(du);
    jp_run_split_free(&trL);
    jp_run_split_free(&vaL);
    if (split) {
        jp_run_split_free(&trR);
        jp_run_split_free(&vaR);
    }
    return rc;
}
