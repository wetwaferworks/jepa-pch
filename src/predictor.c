/* predictor.c ... canonical-query JEPA predictor (brief 6.1).
 *
 * Query embeddings (linear over JP_QUERY_META metadata features)
 * cross-attend to the context latents in stacked pre-norm blocks
 * (cross-attention + GELU MLP of width 4D), then a final LayerNorm
 * and a linear head produce the predicted target latents [Q][D].
 * The context latents enter only as attention keys/values; no
 * target-side information of any kind enters this pathway.
 *
 * Flat weight layout:
 *   query embed W [D][JP_QUERY_META], b [D]
 *   per layer: lnq g,b | Wq,bq (queries) | Wk,bk (context) |
 *              Wv,bv (context) | Wo,bo | ln2 g,b |
 *              W1 [4D][D], b1 | W2 [D][4D], b2
 *   final ln g,b | head W [D][D], head b [D]
 * The head matrix is initialized at 0.1x the Xavier scale: the
 * target latents live at LayerNorm scale while a full-scale random
 * head starts far from them, and the G1 smoke showed early steps
 * otherwise go mostly into learning the output scale. */
#include "predictor.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"

#define KQ JP_QUERY_META

struct jp_predictor {
    jp_predictor_config cfg;
    int D, L, H, M;
    long n_params;
    float *w, *g, *adam_m, *adam_v;
    unsigned char *decay;
    long off_emb_w, off_emb_b, off_layers, layer_stride;
    long off_lnf_g, off_lnf_b, off_head_w, off_head_b;
    int capQ, capN;
    float *E0;           /* [capQ][D] query embeddings */
    float **c_Ein, **c_A, **c_Qp, **c_Kc, **c_Vc, **c_P, **c_O;
    float **c_Emid, **c_B, **c_U, **c_G;
    float **c_lnq_mean, **c_lnq_rstd, **c_ln2_mean, **c_ln2_rstd;
    float *c_Efin, *c_Z, *c_lnf_mean, *c_lnf_rstd;
    float *ctx_copy;     /* [capN][D] context of the last forward */
    unsigned char *valid_copy;
    float *s_d1, *s_d2, *s_d3, *s_dM, *s_dQ, *s_dK, *s_dV, *s_dctx;
    int last_N, last_Q;
};

/* Per-layer offsets (same scheme as the encoder). */
static long lay_lnq_g(int D, int M) { (void)D; (void)M; return 0; }
static long lay_lnq_b(int D, int M) { (void)M; return D; }
static long lay_Wq(int D, int M) { (void)M; return 2L * D; }
static long lay_bq(int D, int M) { (void)M; return 2L * D + (long)D * D; }
static long lay_Wk(int D, int M) { (void)M; return 3L * D + (long)D * D; }
static long lay_bk(int D, int M) { (void)M; return 3L * D + 2L * D * D; }
static long lay_Wv(int D, int M) { (void)M; return 4L * D + 2L * D * D; }
static long lay_bv(int D, int M) { (void)M; return 4L * D + 3L * D * D; }
static long lay_Wo(int D, int M) { (void)M; return 5L * D + 3L * D * D; }
static long lay_bo(int D, int M) { (void)M; return 5L * D + 4L * D * D; }
static long lay_ln2_g(int D, int M) { (void)M; return 6L * D + 4L * D * D; }
static long lay_ln2_b(int D, int M) { (void)M; return 7L * D + 4L * D * D; }
static long lay_W1(int D, int M) { (void)M; return 8L * D + 4L * D * D; }
static long lay_b1(int D, int M) { return 8L * D + 4L * D * D + (long)M * D; }
static long lay_W2(int D, int M) { return 9L * D + 4L * D * D + (long)M * D; }
static long lay_b2(int D, int M) { return 9L * D + 4L * D * D + 2L * M * D; }
static long lay_stride(int D, int M) { return 10L * D + 4L * D * D + 2L * M * D; }

static float **alloc2(int n, size_t elems) {
    float **a = malloc(sizeof(float *) * (size_t)n);
    if (!a) return NULL;
    for (int i = 0; i < n; i++) {
        a[i] = malloc(sizeof(float) * elems);
        if (!a[i]) return NULL;
    }
    return a;
}
static void free2(float **a, int n) {
    if (!a) return;
    for (int i = 0; i < n; i++) free(a[i]);
    free(a);
}

jp_predictor *jp_predictor_create(const jp_predictor_config *cfg) {
    jp_predictor *p = calloc(1, sizeof *p);
    if (!p || !cfg) { free(p); return NULL; }
    p->cfg = *cfg;
    p->D = cfg->d_model;
    p->L = cfg->n_layers;
    p->H = cfg->n_heads;
    p->M = 4 * cfg->d_model;
    int D = p->D, M = p->M;
    p->layer_stride = lay_stride(D, M);
    p->off_emb_w = 0;
    p->off_emb_b = (long)D * KQ;
    p->off_layers = p->off_emb_b + D;
    p->off_lnf_g = p->off_layers + p->layer_stride * p->L;
    p->off_lnf_b = p->off_lnf_g + D;
    p->off_head_w = p->off_lnf_b + D;
    p->off_head_b = p->off_head_w + (long)D * D;
    p->n_params = p->off_head_b + D;
    p->capQ = cfg->n_queries > 0 ? cfg->n_queries : 1;
    p->capN = cfg->max_tokens > 0 ? cfg->max_tokens : 1;

    p->w = calloc((size_t)p->n_params, sizeof(float));
    p->g = calloc((size_t)p->n_params, sizeof(float));
    p->adam_m = calloc((size_t)p->n_params, sizeof(float));
    p->adam_v = calloc((size_t)p->n_params, sizeof(float));
    p->decay = calloc((size_t)p->n_params, 1);
    p->E0 = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->c_Efin = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->c_Z = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->c_lnf_mean = malloc(sizeof(float) * (size_t)p->capQ);
    p->c_lnf_rstd = malloc(sizeof(float) * (size_t)p->capQ);
    p->ctx_copy = malloc(sizeof(float) * (size_t)p->capN * D);
    p->valid_copy = malloc((size_t)p->capN);
    p->s_d1 = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->s_d2 = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->s_d3 = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->s_dM = malloc(sizeof(float) * (size_t)p->capQ * M);
    p->s_dQ = malloc(sizeof(float) * (size_t)p->capQ * D);
    p->s_dK = malloc(sizeof(float) * (size_t)p->capN * D);
    p->s_dV = malloc(sizeof(float) * (size_t)p->capN * D);
    p->s_dctx = malloc(sizeof(float) * (size_t)p->capN * D);
    int L = p->L;
    p->c_Ein = alloc2(L, (size_t)p->capQ * D);
    p->c_A = alloc2(L, (size_t)p->capQ * D);
    p->c_Qp = alloc2(L, (size_t)p->capQ * D);
    p->c_Kc = alloc2(L, (size_t)p->capN * D);
    p->c_Vc = alloc2(L, (size_t)p->capN * D);
    p->c_P = alloc2(L, (size_t)p->capQ * p->capN * p->H);
    p->c_O = alloc2(L, (size_t)p->capQ * D);
    p->c_Emid = alloc2(L, (size_t)p->capQ * D);
    p->c_B = alloc2(L, (size_t)p->capQ * D);
    p->c_U = alloc2(L, (size_t)p->capQ * M);
    p->c_G = alloc2(L, (size_t)p->capQ * M);
    p->c_lnq_mean = alloc2(L, p->capQ);
    p->c_lnq_rstd = alloc2(L, p->capQ);
    p->c_ln2_mean = alloc2(L, p->capQ);
    p->c_ln2_rstd = alloc2(L, p->capQ);
    if (!p->w || !p->g || !p->adam_m || !p->adam_v || !p->decay ||
        !p->E0 || !p->c_Efin || !p->c_Z || !p->ctx_copy || !p->s_d1 ||
        !p->c_Ein || !p->c_A || !p->c_Qp || !p->c_Kc || !p->c_Vc ||
        !p->c_P || !p->c_O || !p->c_Emid || !p->c_B || !p->c_U || !p->c_G) {
        jp_predictor_destroy(p);
        return NULL;
    }

    jp_rng rng;
    jp_rng_seed(&rng, cfg->seed);
    float *w = p->w;
    jp_nn_init_mat(&rng, w + p->off_emb_w, D, KQ);
    for (long i = 0; i < (long)D * KQ; i++) p->decay[p->off_emb_w + i] = 1;
    for (int l = 0; l < L; l++) {
        long base = p->off_layers + (long)l * p->layer_stride;
        for (int i = 0; i < D; i++) {
            w[base + lay_lnq_g(D, M) + i] = 1.0f;
            w[base + lay_ln2_g(D, M) + i] = 1.0f;
        }
        jp_nn_init_mat(&rng, w + base + lay_Wq(D, M), D, D);
        jp_nn_init_mat(&rng, w + base + lay_Wk(D, M), D, D);
        jp_nn_init_mat(&rng, w + base + lay_Wv(D, M), D, D);
        jp_nn_init_mat(&rng, w + base + lay_Wo(D, M), D, D);
        jp_nn_init_mat(&rng, w + base + lay_W1(D, M), M, D);
        jp_nn_init_mat(&rng, w + base + lay_W2(D, M), D, M);
        const long mats[6] = { lay_Wq(D, M), lay_Wk(D, M), lay_Wv(D, M),
                               lay_Wo(D, M), lay_W1(D, M), lay_W2(D, M) };
        const long msz[6] = { (long)D * D, (long)D * D, (long)D * D,
                              (long)D * D, (long)M * D, (long)D * M };
        for (int a = 0; a < 6; a++)
            for (long i = 0; i < msz[a]; i++) p->decay[base + mats[a] + i] = 1;
    }
    for (int i = 0; i < D; i++) w[p->off_lnf_g + i] = 1.0f;
    jp_nn_init_mat(&rng, w + p->off_head_w, D, D);
    for (long i = 0; i < (long)D * D; i++) {
        w[p->off_head_w + i] *= 0.1f;
        p->decay[p->off_head_w + i] = 1;
    }
    return p;
}

void jp_predictor_destroy(jp_predictor *p) {
    if (!p) return;
    free(p->w); free(p->g); free(p->adam_m); free(p->adam_v); free(p->decay);
    free(p->E0); free(p->c_Efin); free(p->c_Z);
    free(p->c_lnf_mean); free(p->c_lnf_rstd);
    free(p->ctx_copy); free(p->valid_copy);
    free(p->s_d1); free(p->s_d2); free(p->s_d3); free(p->s_dM);
    free(p->s_dQ); free(p->s_dK); free(p->s_dV); free(p->s_dctx);
    int L = p->L;
    free2(p->c_Ein, L); free2(p->c_A, L); free2(p->c_Qp, L); free2(p->c_Kc, L);
    free2(p->c_Vc, L); free2(p->c_P, L); free2(p->c_O, L); free2(p->c_Emid, L);
    free2(p->c_B, L); free2(p->c_U, L); free2(p->c_G, L);
    free2(p->c_lnq_mean, L); free2(p->c_lnq_rstd, L);
    free2(p->c_ln2_mean, L); free2(p->c_ln2_rstd, L);
    free(p);
}

long jp_predictor_param_count(const jp_predictor *p) { return p->n_params; }
float *jp_predictor_weights(jp_predictor *p) { return p->w; }
float *jp_predictor_grads(jp_predictor *p) { return p->g; }

int jp_predictor_set_weights(jp_predictor *p, const float *w, long n) {
    if (n != p->n_params) return -1;
    memcpy(p->w, w, sizeof(float) * (size_t)n);
    return 0;
}

void jp_predictor_zero_grads(jp_predictor *p) {
    memset(p->g, 0, sizeof(float) * (size_t)p->n_params);
}

void jp_predictor_adamw_step(jp_predictor *p, long step, float lr, float wd) {
    jp_nn_adamw_masked(p->w, p->g, p->adam_m, p->adam_v, p->decay,
                       p->n_params, step, lr, wd);
}

void jp_predictor_optim_state(jp_predictor *p, float **m_out, float **v_out) {
    if (m_out) *m_out = p->adam_m;
    if (v_out) *v_out = p->adam_v;
}

static int pred_forward(jp_predictor *p, const float *context,
                        const unsigned char *valid, int N,
                        const float *query_meta, int Q, float *pred) {
    if (N > p->capN || Q > p->capQ) return -1;
    int D = p->D, M = p->M, L = p->L;
    const float *w = p->w;
    p->last_N = N;
    p->last_Q = Q;
    memcpy(p->ctx_copy, context, sizeof(float) * (size_t)N * D);
    memcpy(p->valid_copy, valid, (size_t)N);

    jp_nn_linear_fwd(w + p->off_emb_w, w + p->off_emb_b, query_meta,
                     Q, KQ, D, p->E0);
    const float *Ecur = p->E0;
    for (int l = 0; l < L; l++) {
        long base = p->off_layers + (long)l * p->layer_stride;
        memcpy(p->c_Ein[l], Ecur, sizeof(float) * (size_t)Q * D);
        jp_nn_layernorm_fwd(w + base + lay_lnq_g(D, M), w + base + lay_lnq_b(D, M),
                            Ecur, Q, D, p->c_A[l], p->c_lnq_mean[l], p->c_lnq_rstd[l]);
        jp_nn_linear_fwd(w + base + lay_Wq(D, M), w + base + lay_bq(D, M),
                         p->c_A[l], Q, D, D, p->c_Qp[l]);
        jp_nn_linear_fwd(w + base + lay_Wk(D, M), w + base + lay_bk(D, M),
                         context, N, D, D, p->c_Kc[l]);
        jp_nn_linear_fwd(w + base + lay_Wv(D, M), w + base + lay_bv(D, M),
                         context, N, D, D, p->c_Vc[l]);
        jp_nn_attn_fwd(p->c_Qp[l], p->c_Kc[l], p->c_Vc[l], valid, Q, N, D, p->H,
                       p->c_P[l], p->c_O[l]);
        jp_nn_linear_fwd(w + base + lay_Wo(D, M), w + base + lay_bo(D, M),
                         p->c_O[l], Q, D, D, p->c_Emid[l]);
        for (long i = 0; i < (long)Q * D; i++) p->c_Emid[l][i] += p->c_Ein[l][i];
        jp_nn_layernorm_fwd(w + base + lay_ln2_g(D, M), w + base + lay_ln2_b(D, M),
                            p->c_Emid[l], Q, D, p->c_B[l],
                            p->c_ln2_mean[l], p->c_ln2_rstd[l]);
        jp_nn_linear_fwd(w + base + lay_W1(D, M), w + base + lay_b1(D, M),
                         p->c_B[l], Q, D, M, p->c_U[l]);
        jp_nn_gelu_fwd(p->c_U[l], (long)Q * M, p->c_G[l]);
        jp_nn_linear_fwd(w + base + lay_W2(D, M), w + base + lay_b2(D, M),
                         p->c_G[l], Q, M, D, p->c_Ein[l]); /* reuse Ein as output */
        for (long i = 0; i < (long)Q * D; i++) p->c_Ein[l][i] += p->c_Emid[l][i];
        Ecur = p->c_Ein[l];
    }
    memcpy(p->c_Efin, Ecur, sizeof(float) * (size_t)Q * D);
    jp_nn_layernorm_fwd(w + p->off_lnf_g, w + p->off_lnf_b, p->c_Efin, Q, D,
                        p->c_Z, p->c_lnf_mean, p->c_lnf_rstd);
    jp_nn_linear_fwd(w + p->off_head_w, w + p->off_head_b, p->c_Z,
                     Q, D, D, pred);
    return 0;
}

int jp_predictor_forward(const jp_predictor *p, const float *context,
                         const unsigned char *valid, int N,
                         const float *query_meta, int Q, float *pred) {
    return pred_forward((jp_predictor *)p, context, valid, N, query_meta, Q, pred);
}

int jp_predictor_forward_backward(jp_predictor *p, const float *context,
                                  const unsigned char *valid, int N,
                                  const float *query_meta, int Q,
                                  const float *d_pred, float *d_context,
                                  float *pred_out) {
    int D = p->D, M = p->M, L = p->L;
    float *w = p->w, *g = p->g;
    float *pbuf = pred_out ? pred_out : p->s_d1;
    if (pred_forward(p, context, valid, N, query_meta, Q, pbuf) != 0) return -1;

    memset(d_context, 0, sizeof(float) * (size_t)N * D);
    /* Head + final LN. dZ in s_d2, dE in s_d1. */
    jp_nn_linear_bwd(w + p->off_head_w, p->c_Z, d_pred, Q, D, D,
                     g + p->off_head_w, g + p->off_head_b, p->s_d2);
    float *dE = p->s_d1;
    jp_nn_layernorm_bwd(w + p->off_lnf_g, p->c_Efin, p->s_d2,
                        p->c_lnf_mean, p->c_lnf_rstd, Q, D,
                        g + p->off_lnf_g, g + p->off_lnf_b, dE);

    for (int l = L - 1; l >= 0; l--) {
        long base = p->off_layers + (long)l * p->layer_stride;
        const float *Ein = (l == 0) ? p->E0 : p->c_Ein[l - 1];
        /* MLP branch */
        float *dB = p->s_d2;
        jp_nn_linear_bwd(w + base + lay_W2(D, M), p->c_G[l], dE, Q, M, D,
                         g + base + lay_W2(D, M), g + base + lay_b2(D, M),
                         p->s_dM);
        jp_nn_gelu_bwd(p->c_U[l], p->s_dM, (long)Q * M, p->s_dM);
        jp_nn_linear_bwd(w + base + lay_W1(D, M), p->c_B[l], p->s_dM, Q, D, M,
                         g + base + lay_W1(D, M), g + base + lay_b1(D, M), dB);
        float *dEmid = p->s_d3;
        jp_nn_layernorm_bwd(w + base + lay_ln2_g(D, M), p->c_Emid[l], dB,
                            p->c_ln2_mean[l], p->c_ln2_rstd[l], Q, D,
                            g + base + lay_ln2_g(D, M), g + base + lay_ln2_b(D, M),
                            dEmid);
        for (long i = 0; i < (long)Q * D; i++) dEmid[i] += dE[i];
        /* Cross-attention branch */
        float *dA = p->s_d2;
        jp_nn_linear_bwd(w + base + lay_Wo(D, M), p->c_O[l], dEmid, Q, D, D,
                         g + base + lay_Wo(D, M), g + base + lay_bo(D, M),
                         p->s_d1 /* dO */);
        jp_nn_attn_bwd(p->c_Qp[l], p->c_Kc[l], p->c_Vc[l], p->c_P[l], p->s_d1,
                       Q, N, D, p->H, p->s_dQ, p->s_dK, p->s_dV);
        jp_nn_linear_bwd(w + base + lay_Wq(D, M), p->c_A[l], p->s_dQ, Q, D, D,
                         g + base + lay_Wq(D, M), g + base + lay_bq(D, M), dA);
        /* Context gradients accumulate over layers. */
        jp_nn_linear_bwd(w + base + lay_Wk(D, M), p->ctx_copy, p->s_dK, N, D, D,
                         g + base + lay_Wk(D, M), g + base + lay_bk(D, M),
                         p->s_dctx);
        for (long i = 0; i < (long)N * D; i++) d_context[i] += p->s_dctx[i];
        jp_nn_linear_bwd(w + base + lay_Wv(D, M), p->ctx_copy, p->s_dV, N, D, D,
                         g + base + lay_Wv(D, M), g + base + lay_bv(D, M),
                         p->s_dctx);
        for (long i = 0; i < (long)N * D; i++) d_context[i] += p->s_dctx[i];
        /* dEin = dEmid + LNq_bwd(dA), written into s_d1 */
        jp_nn_layernorm_bwd(w + base + lay_lnq_g(D, M), Ein, dA,
                            p->c_lnq_mean[l], p->c_lnq_rstd[l], Q, D,
                            g + base + lay_lnq_g(D, M), g + base + lay_lnq_b(D, M),
                            p->s_d1);
        for (long i = 0; i < (long)Q * D; i++) p->s_d1[i] += dEmid[i];
        dE = p->s_d1;
    }
    /* Query embedding backward (meta is data). */
    jp_nn_linear_bwd(w + p->off_emb_w, query_meta, dE, Q, KQ, D,
                     g + p->off_emb_w, g + p->off_emb_b, NULL);
    /* Invalid context tokens receive no gradient. */
    for (int i = 0; i < N; i++)
        if (!valid[i]) memset(d_context + (size_t)i * D, 0, sizeof(float) * (size_t)D);
    return 0;
}
