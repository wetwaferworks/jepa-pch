/* fusion.c ... lightweight metacognate fusion. See fusion.h.
 * Flat weight layouts:
 *   PROJ: [ W (D x 2D) | b (D) ]
 *   ATTN: [ Wq (D x D) | bq | Wk | bk | Wv | bv | Wo | bo ]
 *         each matrix D x D followed by its D biases.
 * CONCAT and MEAN carry no parameters (param_count 0).
 */
#include "fusion.h"

#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "rng.h"

struct jp_fusion {
    int D;
    jp_fusion_mode mode;
    long n_params;
    float *w, *g, *m, *v;
    unsigned char *decay;
    /* forward caches (sized by the last forward's Q) */
    int cache_Q;
    float *cat;        /* PROJ: [Q][2D] concatenated input */
    float *X;          /* ATTN: [Q][2][D] tokens */
    float *Qp, *Kp, *Vp; /* ATTN: [Q][2][D] projections */
    float *P;          /* ATTN: [Q][1][2][2] attention probs */
    float *O;          /* ATTN: [Q][2][D] attention output */
    float *mean;       /* ATTN: [Q][D] mean of O rows */
};

static long proj_params(int D) { return (long)D * 2 * D + D; }
static long attn_params(int D) { return 4L * D * D + 4L * D; }

jp_fusion *jp_fusion_create(const jp_fusion_config *cfg) {
    if (!cfg || cfg->d_model < 1) return NULL;
    jp_fusion *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->D = cfg->d_model;
    f->mode = cfg->mode;
    switch (cfg->mode) {
        case JP_FUSION_PROJ: f->n_params = proj_params(cfg->d_model); break;
        case JP_FUSION_ATTN: f->n_params = attn_params(cfg->d_model); break;
        default: f->n_params = 0; break;
    }
    if (f->n_params > 0) {
        long n = f->n_params;
        f->w = malloc(sizeof(float) * (size_t)n);
        f->g = calloc((size_t)n, sizeof(float));
        f->m = calloc((size_t)n, sizeof(float));
        f->v = calloc((size_t)n, sizeof(float));
        f->decay = malloc((size_t)n);
        if (!f->w || !f->g || !f->m || !f->v || !f->decay) {
            jp_fusion_destroy(f);
            return NULL;
        }
        jp_rng rng;
        jp_rng_seed(&rng, cfg->seed);
        int D = cfg->d_model;
        if (cfg->mode == JP_FUSION_PROJ) {
            jp_nn_init_mat(&rng, f->w, D, 2 * D);
            memset(f->w + (size_t)D * 2 * D, 0, sizeof(float) * (size_t)D);
            memset(f->decay, 1, (size_t)D * 2 * D);
            memset(f->decay + (size_t)D * 2 * D, 0, (size_t)D);
        } else { /* ATTN: four matrices with zero biases */
            for (int blk = 0; blk < 4; blk++) {
                float *W = f->w + (size_t)blk * ((size_t)D * D + D);
                jp_nn_init_mat(&rng, W, D, D);
                memset(W + (size_t)D * D, 0, sizeof(float) * (size_t)D);
                memset(f->decay + (size_t)blk * ((size_t)D * D + D), 1,
                       (size_t)D * D);
                memset(f->decay + (size_t)blk * ((size_t)D * D + D) + (size_t)D * D,
                       0, (size_t)D);
            }
        }
    }
    return f;
}

void jp_fusion_destroy(jp_fusion *f) {
    if (!f) return;
    free(f->w); free(f->g); free(f->m); free(f->v); free(f->decay);
    free(f->cat); free(f->X); free(f->Qp); free(f->Kp); free(f->Vp);
    free(f->P); free(f->O); free(f->mean);
    free(f);
}

jp_fusion_mode jp_fusion_get_mode(const jp_fusion *f) { return f->mode; }

int jp_fusion_out_dim(const jp_fusion *f) {
    return f->mode == JP_FUSION_CONCAT ? 2 * f->D : f->D;
}

static int cache_ensure(jp_fusion *f, int Q) {
    if (f->cache_Q >= Q && f->cat) return 0;
    free(f->cat); free(f->X); free(f->Qp); free(f->Kp); free(f->Vp);
    free(f->P); free(f->O); free(f->mean);
    f->cat = f->X = f->Qp = f->Kp = f->Vp = f->P = f->O = f->mean = NULL;
    int D = f->D;
    f->cat = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
    f->X = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
    f->Qp = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
    f->Kp = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
    f->Vp = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
    f->P = malloc(sizeof(float) * (size_t)Q * 4);
    f->O = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
    f->mean = malloc(sizeof(float) * (size_t)Q * (size_t)D);
    if (!f->cat || !f->X || !f->Qp || !f->Kp || !f->Vp || !f->P ||
        !f->O || !f->mean)
        return -1;
    f->cache_Q = Q;
    return 0;
}

/* ATTN block offsets (floats) for block blk in {0:q,1:k,2:v,3:o}. */
static long attn_W_off(int D, int blk) { return (long)blk * ((long)D * D + D); }
static long attn_b_off(int D, int blk) { return attn_W_off(D, blk) + (long)D * D; }

int jp_fusion_forward(jp_fusion *f, const float *a, const float *b,
                      int Q, float *out) {
    if (!f || !a || !b || !out || Q < 1) return -1;
    int D = f->D;
    switch (f->mode) {
        case JP_FUSION_CONCAT:
            f->cache_Q = Q;
            for (int q = 0; q < Q; q++) {
                memcpy(out + (size_t)q * 2 * D, a + (size_t)q * D,
                       sizeof(float) * (size_t)D);
                memcpy(out + (size_t)q * 2 * D + D, b + (size_t)q * D,
                       sizeof(float) * (size_t)D);
            }
            return 0;
        case JP_FUSION_MEAN:
            f->cache_Q = Q;
            for (long i = 0; i < (long)Q * D; i++)
                out[i] = 0.5f * (a[i] + b[i]);
            return 0;
        case JP_FUSION_PROJ: {
            if (cache_ensure(f, Q) != 0) return -1;
            for (int q = 0; q < Q; q++) {
                memcpy(f->cat + (size_t)q * 2 * D, a + (size_t)q * D,
                       sizeof(float) * (size_t)D);
                memcpy(f->cat + (size_t)q * 2 * D + D, b + (size_t)q * D,
                       sizeof(float) * (size_t)D);
            }
            jp_nn_linear_fwd(f->w, f->w + (size_t)D * 2 * D, f->cat,
                             Q, 2 * D, D, out);
            return 0;
        }
        case JP_FUSION_ATTN: {
            if (cache_ensure(f, Q) != 0) return -1;
            const float *Wq = f->w + attn_W_off(D, 0);
            const float *Wk = f->w + attn_W_off(D, 1);
            const float *Wv = f->w + attn_W_off(D, 2);
            const float *Wo = f->w + attn_W_off(D, 3);
            const float *bq = f->w + attn_b_off(D, 0);
            const float *bk = f->w + attn_b_off(D, 1);
            const float *bv = f->w + attn_b_off(D, 2);
            const float *bo = f->w + attn_b_off(D, 3);
            for (int q = 0; q < Q; q++) {
                float *X = f->X + (size_t)q * 2 * D;
                memcpy(X, a + (size_t)q * D, sizeof(float) * (size_t)D);
                memcpy(X + D, b + (size_t)q * D, sizeof(float) * (size_t)D);
                float *Qp = f->Qp + (size_t)q * 2 * D;
                float *Kp = f->Kp + (size_t)q * 2 * D;
                float *Vp = f->Vp + (size_t)q * 2 * D;
                float *O = f->O + (size_t)q * 2 * D;
                jp_nn_linear_fwd(Wq, bq, X, 2, D, D, Qp);
                jp_nn_linear_fwd(Wk, bk, X, 2, D, D, Kp);
                jp_nn_linear_fwd(Wv, bv, X, 2, D, D, Vp);
                jp_nn_attn_fwd(Qp, Kp, Vp, NULL, 2, 2, D, 1,
                               f->P + (size_t)q * 4, O);
                float *mn = f->mean + (size_t)q * D;
                for (int d = 0; d < D; d++) mn[d] = 0.5f * (O[d] + O[D + d]);
            }
            jp_nn_linear_fwd(Wo, bo, f->mean, Q, D, D, out);
            return 0;
        }
    }
    return -1;
}

int jp_fusion_backward(jp_fusion *f, const float *d_out,
                       float *d_a, float *d_b) {
    if (!f || !d_out) return -1;
    int D = f->D;
    int Q = f->cache_Q;
    switch (f->mode) {
        case JP_FUSION_CONCAT:
            if (d_a) for (int q = 0; q < Q; q++)
                memcpy(d_a + (size_t)q * D, d_out + (size_t)q * 2 * D,
                       sizeof(float) * (size_t)D);
            if (d_b) for (int q = 0; q < Q; q++)
                memcpy(d_b + (size_t)q * D, d_out + (size_t)q * 2 * D + D,
                       sizeof(float) * (size_t)D);
            return 0;
        case JP_FUSION_MEAN:
            if (d_a) for (long i = 0; i < (long)Q * D; i++)
                d_a[i] = 0.5f * d_out[i];
            if (d_b) for (long i = 0; i < (long)Q * D; i++)
                d_b[i] = 0.5f * d_out[i];
            return 0;
        case JP_FUSION_PROJ: {
            float *dcat = malloc(sizeof(float) * (size_t)Q * 2 * (size_t)D);
            if (!dcat) return -1;
            jp_nn_linear_bwd(f->w, f->cat, d_out, Q, 2 * D, D,
                             f->g, f->g + (size_t)D * 2 * D, dcat);
            if (d_a) for (int q = 0; q < Q; q++)
                memcpy(d_a + (size_t)q * D, dcat + (size_t)q * 2 * D,
                       sizeof(float) * (size_t)D);
            if (d_b) for (int q = 0; q < Q; q++)
                memcpy(d_b + (size_t)q * D, dcat + (size_t)q * 2 * D + D,
                       sizeof(float) * (size_t)D);
            free(dcat);
            return 0;
        }
        case JP_FUSION_ATTN: {
            const float *Wq = f->w + attn_W_off(D, 0);
            const float *Wk = f->w + attn_W_off(D, 1);
            const float *Wv = f->w + attn_W_off(D, 2);
            const float *Wo = f->w + attn_W_off(D, 3);
            float *gWq = f->g + attn_W_off(D, 0);
            float *gWk = f->g + attn_W_off(D, 1);
            float *gWv = f->g + attn_W_off(D, 2);
            float *gWo = f->g + attn_W_off(D, 3);
            float *gbq = f->g + attn_b_off(D, 0);
            float *gbk = f->g + attn_b_off(D, 1);
            float *gbv = f->g + attn_b_off(D, 2);
            float *gbo = f->g + attn_b_off(D, 3);
            float *dmean = malloc(sizeof(float) * (size_t)Q * (size_t)D);
            float *tmp = malloc(sizeof(float) * (size_t)2 * (size_t)D);
            float *dO = malloc(sizeof(float) * (size_t)2 * (size_t)D);
            float *dQ = malloc(sizeof(float) * (size_t)2 * (size_t)D);
            float *dK = malloc(sizeof(float) * (size_t)2 * (size_t)D);
            float *dV = malloc(sizeof(float) * (size_t)2 * (size_t)D);
            float *dX = malloc(sizeof(float) * (size_t)2 * (size_t)D);
            if (!dmean || !tmp || !dO || !dQ || !dK || !dV || !dX) {
                free(dmean); free(tmp); free(dO); free(dQ); free(dK);
                free(dV); free(dX);
                return -1;
            }
            jp_nn_linear_bwd(Wo, f->mean, d_out, Q, D, D, gWo, gbo, dmean);
            for (int q = 0; q < Q; q++) {
                float *Qp = f->Qp + (size_t)q * 2 * D;
                float *Kp = f->Kp + (size_t)q * 2 * D;
                float *Vp = f->Vp + (size_t)q * 2 * D;
                float *X = f->X + (size_t)q * 2 * D;
                const float *dm = dmean + (size_t)q * D;
                for (int d = 0; d < D; d++) {
                    dO[d] = 0.5f * dm[d];
                    dO[D + d] = 0.5f * dm[d];
                }
                jp_nn_attn_bwd(Qp, Kp, Vp, f->P + (size_t)q * 4, dO,
                               2, 2, D, 1, dQ, dK, dV);
                float *dxa = d_a ? d_a + (size_t)q * D : NULL;
                float *dxb = d_b ? d_b + (size_t)q * D : NULL;
                /* dx accumulates the three projections' shares;
                 * linear_bwd zeroes its dx, so use tmp per call. */
                memset(dX, 0, sizeof(float) * (size_t)2 * (size_t)D);
                jp_nn_linear_bwd(Wq, X, dQ, 2, D, D, gWq, gbq, tmp);
                for (long i = 0; i < 2L * D; i++) dX[i] += tmp[i];
                jp_nn_linear_bwd(Wk, X, dK, 2, D, D, gWk, gbk, tmp);
                for (long i = 0; i < 2L * D; i++) dX[i] += tmp[i];
                jp_nn_linear_bwd(Wv, X, dV, 2, D, D, gWv, gbv, tmp);
                for (long i = 0; i < 2L * D; i++) dX[i] += tmp[i];
                if (dxa) memcpy(dxa, dX, sizeof(float) * (size_t)D);
                if (dxb) memcpy(dxb, dX + D, sizeof(float) * (size_t)D);
            }
            free(dmean); free(tmp); free(dO); free(dQ); free(dK);
            free(dV); free(dX);
            return 0;
        }
    }
    return -1;
}

long jp_fusion_param_count(const jp_fusion *f) { return f->n_params; }
float *jp_fusion_weights(jp_fusion *f) { return f->w; }

int jp_fusion_set_weights(jp_fusion *f, const float *w, long n) {
    if (!f || n != f->n_params) return -1;
    if (n > 0) memcpy(f->w, w, sizeof(float) * (size_t)n);
    return 0;
}

float *jp_fusion_grads(jp_fusion *f) { return f->g; }

void jp_fusion_zero_grads(jp_fusion *f) {
    if (f && f->g) memset(f->g, 0, sizeof(float) * (size_t)f->n_params);
}

void jp_fusion_adamw_step(jp_fusion *f, long step, float lr, float wd) {
    if (!f || f->n_params == 0) return;
    jp_nn_adamw_masked(f->w, f->g, f->m, f->v, f->decay, f->n_params,
                       step, lr, wd);
}

void jp_fusion_optim_state(jp_fusion *f, float **m_out, float **v_out) {
    if (m_out) *m_out = f->m;
    if (v_out) *v_out = f->v;
}
