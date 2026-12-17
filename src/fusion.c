/* fusion.c ... see fusion.h. Flat weight layout shared by
 * weights, gradients, optimizer state and checkpoints; a
 * per-parameter decay mask (matrices decay, biases, embeddings
 * and norm gains do not) follows the G2 convention. */
#include "fusion.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "rng.h"

typedef struct {
    long projL_w, projL_b, projR_w, projR_b;
    long bemb, aemb, qemb, meta_w, meta_b;
    long ln1_g, ln1_b;
    long wq, bq, wk, bk, wv, bv, wo, bo;
    long wc_w, wc_b;
    long ln2_g, ln2_b;
    long mlp1_w, mlp1_b, mlp2_w, mlp2_b;
    long headL_w, headL_b, headR_w, headR_b;
    long total;
} flayout;

static flayout layout_build(const jp_fusion_config *c) {
    flayout L;
    long cur = 0;
    int D = c->d_model, Q = c->n_queries, K = c->k_max;
    int M = JP_QUERY_META;
#define TAKE(field, n) do { L.field = cur; cur += (long)(n); } while (0)
    TAKE(projL_w, (long)D * D);  TAKE(projL_b, D);
    TAKE(projR_w, (long)D * D);  TAKE(projR_b, D);
    TAKE(bemb, 2L * D);
    TAKE(aemb, (long)K * D);
    TAKE(qemb, (long)Q * D);
    TAKE(meta_w, (long)D * M);   TAKE(meta_b, D);
    TAKE(ln1_g, D);              TAKE(ln1_b, D);
    if (c->kind == JP_FUSION_ATTN) {
        TAKE(wq, (long)D * D); TAKE(bq, D);
        TAKE(wk, (long)D * D); TAKE(bk, D);
        TAKE(wv, (long)D * D); TAKE(bv, D);
        TAKE(wo, (long)D * D); TAKE(bo, D);
        L.wc_w = cur; L.wc_b = cur;
    } else {
        L.wq = L.bq = L.wk = L.bk = L.wv = L.bv = L.wo = L.bo = cur;
        TAKE(wc_w, (long)D * (2L * K * D)); TAKE(wc_b, D);
    }
    TAKE(ln2_g, D);              TAKE(ln2_b, D);
    TAKE(mlp1_w, (long)2 * D * D); TAKE(mlp1_b, 2L * D);
    TAKE(mlp2_w, (long)D * 2 * D); TAKE(mlp2_b, D);
    TAKE(headL_w, (long)D * D);  TAKE(headL_b, D);
    TAKE(headR_w, (long)D * D);  TAKE(headR_b, D);
    L.total = cur;
#undef TAKE
    return L;
}

struct jp_fusion {
    jp_fusion_config cfg;
    flayout lay;
    float *w, *g, *m, *v;
    unsigned char *decay;
    /* forward cache (sized for k_max) */
    int K, any_valid;
    unsigned char key_valid[64];       /* 2 * k_max <= 64 */
    float *proj;      /* [2][k_max][Q][D] */
    float *X;         /* [Q][2*k_max][D] */
    float *u;         /* [Q][D] */
    float *aq, *ak, *av, *ao;  /* [Q][D], [Q][2k][D], [Q][2k][D], [Q][D] */
    float *P;         /* [Q][H][2*k_max] */
    float *res1;      /* [Q][D] pre-ln1 */
    float *h1;        /* [Q][D] */
    float *ln1_mean, *ln1_rstd;
    float *mlp_pre;   /* [Q][2D] */
    float *mlp_act;   /* [Q][2D] */
    float *res2;      /* [Q][D] pre-ln2 */
    float *ln2_mean, *ln2_rstd;
    float *fused;     /* [Q][D] */
    /* backward scratch */
    float *dproj;     /* [2][k_max][Q][D] */
    float *dX;        /* [Q][2*k_max][D] */
    float *du;        /* [Q][D] */
    float *daq, *dak, *dav;  /* like aq/ak/av */
    float *dfused;    /* [Q][D] */
    float *dh;        /* [Q][D] generic temp */
    float *dh1;       /* [Q][D] gradient wrt h1 */
    float *dtmp;      /* [Q][D] second generic temp */
    float *dtmpX;     /* [Q][2*k_max][D] token-shaped temp (Wk/Wv
                         backward outputs; dtmp is too small) */
    float *dmlp;      /* [Q][2D] */
};

static float *wp(jp_fusion *f, long off) { return f->w + off; }
static const float *cwp(const jp_fusion *f, long off) { return f->w + off; }
static float *gp(jp_fusion *f, long off) { return f->g + off; }

jp_fusion *jp_fusion_create(const jp_fusion_config *cfg) {
    if (cfg->d_model <= 0 || cfg->n_queries <= 0 || cfg->k_max <= 0 ||
        cfg->k_max > 32 || cfg->n_heads <= 0 ||
        cfg->d_model % cfg->n_heads != 0)
        return NULL;
    jp_fusion *f = calloc(1, sizeof *f);
    if (!f) return NULL;
    f->cfg = *cfg;
    f->lay = layout_build(cfg);
    long n = f->lay.total;
    int D = cfg->d_model, Q = cfg->n_queries, K = cfg->k_max;
    f->w = malloc(sizeof(float) * (size_t)n);
    f->g = calloc((size_t)n, sizeof(float));
    f->m = calloc((size_t)n, sizeof(float));
    f->v = calloc((size_t)n, sizeof(float));
    f->decay = calloc((size_t)n, 1);
    size_t pqd = (size_t)2 * K * Q * D;
    size_t qkd = (size_t)Q * 2 * K * D;
    f->proj = malloc(sizeof(float) * pqd);
    f->dproj = malloc(sizeof(float) * pqd);
    f->X = malloc(sizeof(float) * qkd);
    f->dX = malloc(sizeof(float) * qkd);
    f->ak = malloc(sizeof(float) * qkd);
    f->dak = malloc(sizeof(float) * qkd);
    f->av = malloc(sizeof(float) * qkd);
    f->dav = malloc(sizeof(float) * qkd);
    f->u = malloc(sizeof(float) * (size_t)Q * D);
    f->du = malloc(sizeof(float) * (size_t)Q * D);
    f->aq = malloc(sizeof(float) * (size_t)Q * D);
    f->daq = malloc(sizeof(float) * (size_t)Q * D);
    f->ao = malloc(sizeof(float) * (size_t)Q * D);
    f->P = malloc(sizeof(float) * (size_t)Q * cfg->n_heads * 2 * K);
    f->res1 = malloc(sizeof(float) * (size_t)Q * D);
    f->h1 = malloc(sizeof(float) * (size_t)Q * D);
    f->ln1_mean = malloc(sizeof(float) * (size_t)Q);
    f->ln1_rstd = malloc(sizeof(float) * (size_t)Q);
    f->mlp_pre = malloc(sizeof(float) * (size_t)Q * 2 * D);
    f->mlp_act = malloc(sizeof(float) * (size_t)Q * 2 * D);
    f->dmlp = malloc(sizeof(float) * (size_t)Q * 2 * D);
    f->res2 = malloc(sizeof(float) * (size_t)Q * D);
    f->ln2_mean = malloc(sizeof(float) * (size_t)Q);
    f->ln2_rstd = malloc(sizeof(float) * (size_t)Q);
    f->fused = malloc(sizeof(float) * (size_t)Q * D);
    f->dfused = malloc(sizeof(float) * (size_t)Q * D);
    f->dh = malloc(sizeof(float) * (size_t)Q * D);
    f->dh1 = malloc(sizeof(float) * (size_t)Q * D);
    f->dtmp = malloc(sizeof(float) * (size_t)Q * D);
    f->dtmpX = malloc(sizeof(float) * qkd);
    if (!f->w || !f->g || !f->m || !f->v || !f->decay || !f->proj ||
        !f->dproj || !f->X || !f->dX || !f->ak || !f->dak || !f->av ||
        !f->dav || !f->u || !f->du || !f->aq || !f->daq || !f->ao ||
        !f->P || !f->res1 || !f->h1 || !f->ln1_mean || !f->ln1_rstd ||
        !f->mlp_pre || !f->mlp_act || !f->dmlp || !f->res2 ||
        !f->ln2_mean || !f->ln2_rstd || !f->fused || !f->dfused || !f->dh ||
        !f->dh1 || !f->dtmp || !f->dtmpX) {
        jp_fusion_destroy(f);
        return NULL;
    }
    /* init */
    jp_rng rng;
    jp_rng_seed(&rng, cfg->seed);
    flayout *L = &f->lay;
    jp_nn_init_mat(&rng, wp(f, L->projL_w), D, D);
    jp_nn_init_mat(&rng, wp(f, L->projR_w), D, D);
    jp_nn_init_mat(&rng, wp(f, L->bemb), 2, D);
    jp_nn_init_mat(&rng, wp(f, L->aemb), K, D);
    jp_nn_init_mat(&rng, wp(f, L->qemb), Q, D);
    jp_nn_init_mat(&rng, wp(f, L->meta_w), D, JP_QUERY_META);
    for (int i = 0; i < D; i++) { wp(f, L->ln1_g)[i] = 1.0f; wp(f, L->ln2_g)[i] = 1.0f; }
    if (cfg->kind == JP_FUSION_ATTN) {
        jp_nn_init_mat(&rng, wp(f, L->wq), D, D);
        jp_nn_init_mat(&rng, wp(f, L->wk), D, D);
        jp_nn_init_mat(&rng, wp(f, L->wv), D, D);
        jp_nn_init_mat(&rng, wp(f, L->wo), D, D);
    } else {
        jp_nn_init_mat(&rng, wp(f, L->wc_w), D, 2 * K * D);
    }
    jp_nn_init_mat(&rng, wp(f, L->mlp1_w), 2 * D, D);
    jp_nn_init_mat(&rng, wp(f, L->mlp2_w), D, 2 * D);
    jp_nn_init_mat(&rng, wp(f, L->headL_w), D, D);
    jp_nn_init_mat(&rng, wp(f, L->headR_w), D, D);
    /* the G2 output-scale lesson: heads start at 0.1x Xavier */
    for (long i = 0; i < (long)D * D; i++) {
        wp(f, L->headL_w)[i] *= 0.1f;
        wp(f, L->headR_w)[i] *= 0.1f;
    }
    /* decay mask: weight matrices only */
    struct { long off, n; } mats[] = {
        { L->projL_w, (long)D * D }, { L->projR_w, (long)D * D },
        { L->meta_w, (long)D * JP_QUERY_META },
        { L->wq, cfg->kind == JP_FUSION_ATTN ? (long)D * D : 0 },
        { L->wk, cfg->kind == JP_FUSION_ATTN ? (long)D * D : 0 },
        { L->wv, cfg->kind == JP_FUSION_ATTN ? (long)D * D : 0 },
        { L->wo, cfg->kind == JP_FUSION_ATTN ? (long)D * D : 0 },
        { L->wc_w, cfg->kind == JP_FUSION_CONCAT ? (long)D * 2 * K * D : 0 },
        { L->mlp1_w, (long)2 * D * D }, { L->mlp2_w, (long)2 * D * D },
        { L->headL_w, (long)D * D }, { L->headR_w, (long)D * D },
    };
    for (size_t i = 0; i < sizeof mats / sizeof mats[0]; i++)
        for (long j = 0; j < mats[i].n; j++) f->decay[mats[i].off + j] = 1;
    return f;
}

void jp_fusion_destroy(jp_fusion *f) {
    if (!f) return;
    free(f->w); free(f->g); free(f->m); free(f->v); free(f->decay);
    free(f->proj); free(f->dproj); free(f->X); free(f->dX);
    free(f->ak); free(f->dak); free(f->av); free(f->dav);
    free(f->u); free(f->du); free(f->aq); free(f->daq); free(f->ao);
    free(f->P); free(f->res1); free(f->h1); free(f->ln1_mean);
    free(f->ln1_rstd); free(f->mlp_pre); free(f->mlp_act); free(f->dmlp);
    free(f->res2); free(f->ln2_mean); free(f->ln2_rstd);
    free(f->fused); free(f->dfused); free(f->dh); free(f->dh1);
    free(f->dtmp);
    free(f->dtmpX);
    free(f);
}

long jp_fusion_param_count(const jp_fusion *f) { return f->lay.total; }
float *jp_fusion_weights(jp_fusion *f) { return f->w; }
float *jp_fusion_grads(jp_fusion *f) { return f->g; }

int jp_fusion_set_weights(jp_fusion *f, const float *w, long n) {
    if (n != f->lay.total) return -1;
    memcpy(f->w, w, sizeof(float) * (size_t)n);
    return 0;
}

void jp_fusion_zero_grads(jp_fusion *f) {
    memset(f->g, 0, sizeof(float) * (size_t)f->lay.total);
}

void jp_fusion_adamw_step(jp_fusion *f, long step, float lr, float wd) {
    jp_nn_adamw_masked(f->w, f->g, f->m, f->v, f->decay, f->lay.total,
                       step, lr, wd);
}

void jp_fusion_optim_state(jp_fusion *f, float **m_out, float **v_out) {
    *m_out = f->m;
    *v_out = f->v;
}

/* Shared forward. When cache is non-NULL the intermediates are
 * stored into f for the backward call. */
static int fusion_forward_impl(jp_fusion *f, const float *prop,
                               const unsigned char *valid, int K,
                               const float *meta, float *fused_out,
                               float *pred_l, float *pred_r) {
    const jp_fusion_config *c = &f->cfg;
    flayout *L = &f->lay;
    int D = c->d_model, Q = c->n_queries, H = c->n_heads;
    int NK = 2 * K;
    if (K <= 0 || K > c->k_max) return -1;
    f->K = K;
    /* 1. per-branch projections, batched over queries */
    for (int b = 0; b < 2; b++) {
        const float *W = cwp(f, b ? L->projR_w : L->projL_w);
        const float *bb = cwp(f, b ? L->projR_b : L->projL_b);
        for (int a = 0; a < K; a++) {
            size_t off = ((size_t)b * K + a) * (size_t)Q * D;
            jp_nn_linear_fwd(W, bb, prop + off, Q, D, D, f->proj + off);
        }
    }
    /* 2. tokens with embeddings; invalid pairs exactly zero */
    f->any_valid = 0;
    for (int b = 0; b < 2; b++)
        for (int a = 0; a < K; a++) {
            f->key_valid[b * K + a] = valid[b * K + a];
            if (valid[b * K + a]) f->any_valid = 1;
        }
    for (int q = 0; q < Q; q++)
        for (int j = 0; j < NK; j++) {
            int b = j / K, a = j % K;
            float *x = f->X + ((size_t)q * NK + j) * D;
            if (!valid[j]) { memset(x, 0, sizeof(float) * (size_t)D); continue; }
            const float *p = f->proj + ((size_t)b * K + a) * (size_t)Q * D
                             + (size_t)q * D;
            const float *be = cwp(f, L->bemb) + (size_t)b * D;
            const float *ae = cwp(f, L->aemb) + (size_t)a * D;
            for (int d = 0; d < D; d++) x[d] = p[d] + be[d] + ae[d];
        }
    /* 3. query vectors */
    jp_nn_linear_fwd(cwp(f, L->meta_w), cwp(f, L->meta_b), meta, Q,
                     JP_QUERY_META, D, f->u);
    for (int q = 0; q < Q; q++)
        for (int d = 0; d < D; d++)
            f->u[(size_t)q * D + d] += cwp(f, L->qemb)[(size_t)q * D + d];
    /* 4. trunk input */
    if (c->kind == JP_FUSION_ATTN) {
        jp_nn_linear_fwd(cwp(f, L->wq), cwp(f, L->bq), f->u, Q, D, D, f->aq);
        jp_nn_linear_fwd(cwp(f, L->wk), cwp(f, L->bk), f->X, Q * NK, D, D,
                         f->ak);
        jp_nn_linear_fwd(cwp(f, L->wv), cwp(f, L->bv), f->X, Q * NK, D, D,
                         f->av);
        for (int q = 0; q < Q; q++) {
            float *ao = f->ao + (size_t)q * D;
            if (!f->any_valid) {
                memset(ao, 0, sizeof(float) * (size_t)D);
                memset(f->P + (size_t)q * H * NK, 0,
                       sizeof(float) * (size_t)H * NK);
                continue;
            }
            jp_nn_attn_fwd(f->aq + (size_t)q * D,
                           f->ak + (size_t)q * NK * D,
                           f->av + (size_t)q * NK * D,
                           f->key_valid, 1, NK, D, H,
                           f->P + (size_t)q * H * NK, ao);
        }
        jp_nn_linear_fwd(cwp(f, L->wo), cwp(f, L->bo), f->ao, Q, D, D,
                         f->res1);
        for (long i = 0; i < (long)Q * D; i++) f->res1[i] += f->u[i];
    } else {
        jp_nn_linear_fwd(cwp(f, L->wc_w), cwp(f, L->wc_b), f->X, Q,
                         NK * D, D, f->res1);
        for (long i = 0; i < (long)Q * D; i++) f->res1[i] += f->u[i];
    }
    jp_nn_layernorm_fwd(cwp(f, L->ln1_g), cwp(f, L->ln1_b), f->res1, Q, D,
                        f->h1, f->ln1_mean, f->ln1_rstd);
    /* 5. MLP + residual + ln2 */
    jp_nn_linear_fwd(cwp(f, L->mlp1_w), cwp(f, L->mlp1_b), f->h1, Q, D,
                     2 * D, f->mlp_pre);
    jp_nn_gelu_fwd(f->mlp_pre, (long)Q * 2 * D, f->mlp_act);
    jp_nn_linear_fwd(cwp(f, L->mlp2_w), cwp(f, L->mlp2_b), f->mlp_act, Q,
                     2 * D, D, f->res2);
    for (long i = 0; i < (long)Q * D; i++) f->res2[i] += f->h1[i];
    jp_nn_layernorm_fwd(cwp(f, L->ln2_g), cwp(f, L->ln2_b), f->res2, Q, D,
                        f->fused, f->ln2_mean, f->ln2_rstd);
    if (fused_out) memcpy(fused_out, f->fused, sizeof(float) * (size_t)Q * D);
    if (pred_l)
        jp_nn_linear_fwd(cwp(f, L->headL_w), cwp(f, L->headL_b), f->fused,
                         Q, D, D, pred_l);
    if (pred_r)
        jp_nn_linear_fwd(cwp(f, L->headR_w), cwp(f, L->headR_b), f->fused,
                         Q, D, D, pred_r);
    return 0;
}

int jp_fusion_forward(const jp_fusion *f, const float *prop,
                      const unsigned char *valid, int K,
                      const float *meta, float *fused,
                      float *pred_l, float *pred_r) {
    /* forward writes the cache; the object is logically mutable */
    return fusion_forward_impl((jp_fusion *)f, prop, valid, K, meta,
                               fused, pred_l, pred_r);
}

int jp_fusion_forward_backward(jp_fusion *f, const float *prop,
                               const unsigned char *valid, int K,
                               const float *meta,
                               const float *d_pred_l, const float *d_pred_r,
                               float *d_prop, float *fused,
                               float *pred_l, float *pred_r) {
    const jp_fusion_config *c = &f->cfg;
    flayout *L = &f->lay;
    int D = c->d_model, Q = c->n_queries, H = c->n_heads;
    int NK = 2 * K;
    float *pl = malloc(sizeof(float) * (size_t)Q * D);
    float *pr = malloc(sizeof(float) * (size_t)Q * D);
    if (!pl || !pr) { free(pl); free(pr); return -1; }
    if (fusion_forward_impl(f, prop, valid, K, meta, fused, pl, pr) != 0) {
        free(pl); free(pr);
        return -1;
    }
    if (pred_l) memcpy(pred_l, pl, sizeof(float) * (size_t)Q * D);
    if (pred_r) memcpy(pred_r, pr, sizeof(float) * (size_t)Q * D);
    free(pl); free(pr);

    /* Buffer discipline: every backward call gets dy and dx in
     * DISTINCT buffers. dh = temp A, dtmp = temp B, dh1 = grad wrt
     * h1, dfused = grad wrt the fused state. */
    /* heads -> dfused */
    memset(f->dfused, 0, sizeof(float) * (size_t)Q * D);
    jp_nn_linear_bwd(cwp(f, L->headL_w), f->fused, d_pred_l, Q, D, D,
                     gp(f, L->headL_w), gp(f, L->headL_b), f->dh);
    for (long i = 0; i < (long)Q * D; i++) f->dfused[i] += f->dh[i];
    jp_nn_linear_bwd(cwp(f, L->headR_w), f->fused, d_pred_r, Q, D, D,
                     gp(f, L->headR_w), gp(f, L->headR_b), f->dh);
    for (long i = 0; i < (long)Q * D; i++) f->dfused[i] += f->dh[i];
    /* ln2 backward -> dh = grad wrt res2; both residual branches
     * (h1 and the MLP output) receive exactly this gradient */
    jp_nn_layernorm_bwd(cwp(f, L->ln2_g), f->res2, f->dfused, f->ln2_mean,
                        f->ln2_rstd, Q, D, gp(f, L->ln2_g), gp(f, L->ln2_b),
                        f->dh);
    memcpy(f->dh1, f->dh, sizeof(float) * (size_t)Q * D);
    /* mlp2 backward (dy = dh = grad wrt mlp2 output) -> dmlp */
    jp_nn_linear_bwd(cwp(f, L->mlp2_w), f->mlp_act, f->dh, Q, 2 * D, D,
                     gp(f, L->mlp2_w), gp(f, L->mlp2_b), f->dmlp);
    jp_nn_gelu_bwd(f->mlp_pre, f->dmlp, (long)Q * 2 * D, f->dmlp);
    jp_nn_linear_bwd(cwp(f, L->mlp1_w), f->h1, f->dmlp, Q, D, 2 * D,
                     gp(f, L->mlp1_w), gp(f, L->mlp1_b), f->dh);
    for (long i = 0; i < (long)Q * D; i++) f->dh1[i] += f->dh[i];
    /* ln1 backward -> dh = d_res1 */
    jp_nn_layernorm_bwd(cwp(f, L->ln1_g), f->res1, f->dh1, f->ln1_mean,
                        f->ln1_rstd, Q, D, gp(f, L->ln1_g), gp(f, L->ln1_b),
                        f->dh);
    float *d_res1 = f->dh;
    /* trunk input split: res1 = u + (attention or concat output) */
    memset(f->du, 0, sizeof(float) * (size_t)Q * D);
    memset(f->dX, 0, sizeof(float) * (size_t)Q * NK * D);
    if (c->kind == JP_FUSION_ATTN) {
        for (long i = 0; i < (long)Q * D; i++) f->du[i] += d_res1[i];
        jp_nn_linear_bwd(cwp(f, L->wo), f->ao, d_res1, Q, D, D,
                         gp(f, L->wo), gp(f, L->bo), f->dtmp);
        /* dtmp now holds d_ao */
        memset(f->daq, 0, sizeof(float) * (size_t)Q * D);
        memset(f->dak, 0, sizeof(float) * (size_t)Q * NK * D);
        memset(f->dav, 0, sizeof(float) * (size_t)Q * NK * D);
        if (f->any_valid) {
            for (int q = 0; q < Q; q++) {
                jp_nn_attn_bwd(f->aq + (size_t)q * D,
                               f->ak + (size_t)q * NK * D,
                               f->av + (size_t)q * NK * D,
                               f->P + (size_t)q * H * NK,
                               f->dtmp + (size_t)q * D,
                               1, NK, D, H,
                               f->daq + (size_t)q * D,
                               f->dak + (size_t)q * NK * D,
                               f->dav + (size_t)q * NK * D);
            }
        }
        jp_nn_linear_bwd(cwp(f, L->wq), f->u, f->daq, Q, D, D,
                         gp(f, L->wq), gp(f, L->bq), f->dtmp);
        for (long i = 0; i < (long)Q * D; i++) f->du[i] += f->dtmp[i];
        jp_nn_linear_bwd(cwp(f, L->wk), f->X, f->dak, Q * NK, D, D,
                         gp(f, L->wk), gp(f, L->bk), f->dtmpX);
        for (long i = 0; i < (long)Q * NK * D; i++) f->dX[i] += f->dtmpX[i];
        jp_nn_linear_bwd(cwp(f, L->wv), f->X, f->dav, Q * NK, D, D,
                         gp(f, L->wv), gp(f, L->bv), f->dtmpX);
        for (long i = 0; i < (long)Q * NK * D; i++) f->dX[i] += f->dtmpX[i];
    } else {
        for (long i = 0; i < (long)Q * D; i++) f->du[i] += d_res1[i];
        jp_nn_linear_bwd(cwp(f, L->wc_w), f->X, d_res1, Q, NK * D, D,
                         gp(f, L->wc_w), gp(f, L->wc_b), f->dX);
    }
    /* query path: qemb grads and meta projection grads */
    for (int q = 0; q < Q; q++)
        for (int d = 0; d < D; d++)
            gp(f, L->qemb)[(size_t)q * D + d] += f->du[(size_t)q * D + d];
    jp_nn_linear_bwd(cwp(f, L->meta_w), meta, f->du, Q, JP_QUERY_META, D,
                     gp(f, L->meta_w), gp(f, L->meta_b), NULL);
    /* tokens -> projections */
    memset(f->dproj, 0, sizeof(float) * (size_t)2 * K * Q * D);
    for (int q = 0; q < Q; q++)
        for (int j = 0; j < NK; j++) {
            if (!valid[j]) continue;
            int b = j / K, a = j % K;
            const float *dx = f->dX + ((size_t)q * NK + j) * D;
            float *dp = f->dproj + ((size_t)b * K + a) * (size_t)Q * D
                        + (size_t)q * D;
            float *gbe = gp(f, L->bemb) + (size_t)b * D;
            float *gae = gp(f, L->aemb) + (size_t)a * D;
            for (int d = 0; d < D; d++) {
                dp[d] += dx[d];
                gbe[d] += dx[d];
                gae[d] += dx[d];
            }
        }
    if (d_prop) memset(d_prop, 0, sizeof(float) * (size_t)2 * K * Q * D);
    for (int b = 0; b < 2; b++) {
        const float *W = cwp(f, b ? L->projR_w : L->projL_w);
        float *gW = gp(f, b ? L->projR_w : L->projL_w);
        float *gb = gp(f, b ? L->projR_b : L->projL_b);
        for (int a = 0; a < K; a++) {
            size_t off = ((size_t)b * K + a) * (size_t)Q * D;
            jp_nn_linear_bwd(W, prop + off, f->dproj + off, Q, D, D,
                             gW, gb, d_prop ? d_prop + off : NULL);
        }
    }
    return 0;
}

/* ---- checkpoint -------------------------------------------------- */

#define JP_FUSION_MAGIC 0x4A464331u  /* "JFC1" */

int jp_fusion_checkpoint_save(const char *path,
                              const jp_fusion_checkpoint *ck) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint32_t hdr[4] = { JP_FUSION_MAGIC, 1, 0, 0 };
    long n = jp_fusion_param_count_from_cfg(&ck->cfg);
    int64_t step = ck->step, nn = n;
    fwrite(hdr, sizeof hdr, 1, fp);
    fwrite(&ck->cfg.d_model, sizeof(int), 1, fp);
    fwrite(&ck->cfg.n_queries, sizeof(int), 1, fp);
    fwrite(&ck->cfg.k_max, sizeof(int), 1, fp);
    fwrite(&ck->cfg.n_heads, sizeof(int), 1, fp);
    fwrite(&ck->cfg.kind, sizeof(int), 1, fp);
    fwrite(&ck->cfg.seed, sizeof(uint64_t), 1, fp);
    fwrite(ck->arm, 1, sizeof ck->arm, fp);
    fwrite(ck->fusion_name, 1, sizeof ck->fusion_name, fp);
    fwrite(ck->branch_l, 1, sizeof ck->branch_l, fp);
    fwrite(ck->branch_r, 1, sizeof ck->branch_r, fp);
    fwrite(ck->teacher_l, 1, sizeof ck->teacher_l, fp);
    fwrite(ck->teacher_r, 1, sizeof ck->teacher_r, fp);
    fwrite(&step, sizeof step, 1, fp);
    fwrite(&nn, sizeof nn, 1, fp);
    fwrite(ck->w, sizeof(float), (size_t)n, fp);
    int has_opt = ck->m && ck->v;
    fwrite(&has_opt, sizeof has_opt, 1, fp);
    if (has_opt) {
        fwrite(ck->m, sizeof(float), (size_t)n, fp);
        fwrite(ck->v, sizeof(float), (size_t)n, fp);
    }
    int bad = ferror(fp);
    fclose(fp);
    return bad ? -1 : 0;
}

long jp_fusion_param_count_from_cfg(const jp_fusion_config *cfg) {
    flayout L = layout_build(cfg);
    return L.total;
}

int jp_fusion_checkpoint_load(const char *path, jp_fusion_checkpoint *ck) {
    memset(ck, 0, sizeof *ck);
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t hdr[4];
    if (fread(hdr, sizeof hdr, 1, fp) != 1 || hdr[0] != JP_FUSION_MAGIC) {
        fclose(fp);
        return -1;
    }
    int64_t step = 0, nn = 0;
    if (fread(&ck->cfg.d_model, sizeof(int), 1, fp) != 1 ||
        fread(&ck->cfg.n_queries, sizeof(int), 1, fp) != 1 ||
        fread(&ck->cfg.k_max, sizeof(int), 1, fp) != 1 ||
        fread(&ck->cfg.n_heads, sizeof(int), 1, fp) != 1 ||
        fread(&ck->cfg.kind, sizeof(int), 1, fp) != 1 ||
        fread(&ck->cfg.seed, sizeof(uint64_t), 1, fp) != 1 ||
        fread(ck->arm, 1, sizeof ck->arm, fp) != sizeof ck->arm ||
        fread(ck->fusion_name, 1, sizeof ck->fusion_name, fp) !=
            sizeof ck->fusion_name ||
        fread(ck->branch_l, 1, sizeof ck->branch_l, fp) != sizeof ck->branch_l ||
        fread(ck->branch_r, 1, sizeof ck->branch_r, fp) != sizeof ck->branch_r ||
        fread(ck->teacher_l, 1, sizeof ck->teacher_l, fp) !=
            sizeof ck->teacher_l ||
        fread(ck->teacher_r, 1, sizeof ck->teacher_r, fp) !=
            sizeof ck->teacher_r ||
        fread(&step, sizeof step, 1, fp) != 1 ||
        fread(&nn, sizeof nn, 1, fp) != 1) {
        fclose(fp);
        return -1;
    }
    ck->step = (long)step;
    long expect = jp_fusion_param_count_from_cfg(&ck->cfg);
    if (nn != expect || nn <= 0) { fclose(fp); return -1; }
    ck->w = malloc(sizeof(float) * (size_t)nn);
    if (!ck->w || fread(ck->w, sizeof(float), (size_t)nn, fp) != (size_t)nn) {
        fclose(fp);
        return -1;
    }
    int has_opt = 0;
    if (fread(&has_opt, sizeof has_opt, 1, fp) != 1) { fclose(fp); return -1; }
    if (has_opt) {
        ck->m = malloc(sizeof(float) * (size_t)nn);
        ck->v = malloc(sizeof(float) * (size_t)nn);
        if (!ck->m || !ck->v ||
            fread(ck->m, sizeof(float), (size_t)nn, fp) != (size_t)nn ||
            fread(ck->v, sizeof(float), (size_t)nn, fp) != (size_t)nn) {
            fclose(fp);
            return -1;
        }
    }
    fclose(fp);
    return 0;
}

void jp_fusion_checkpoint_free(jp_fusion_checkpoint *ck) {
    free(ck->w);
    free(ck->m);
    free(ck->v);
    memset(ck, 0, sizeof *ck);
}
