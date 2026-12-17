/* encoder.c ... compact transformer token encoder (brief 6.1).
 *
 * Per frame: token features [rgb(3), positional(16)] are embedded
 * to D, passed through n_layers pre-norm transformer blocks
 * (multi-head self-attention with invalid keys masked, GELU MLP
 * of width 4D), and a final LayerNorm. Invalid tokens attend to
 * nothing, are attended by nobody, and their output rows are zero.
 *
 * Flat weight layout (the layout the teacher EMA, the gradient
 * buffer, the Adam state and the checkpoint format all share):
 *   embed W [D][19], embed b [D]
 *   per layer: ln1 g,b | Wq,bq | Wk,bk | Wv,bv | Wo,bo |
 *              ln2 g,b | W1 [4D][D], b1 | W2 [D][4D], b2
 *   final ln g,b
 * A parallel decay mask marks matrices (decay) vs biases and norm
 * parameters (no decay), per the brief's pilot defaults. */
#include "encoder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"
#include "positional.h"
#include "types.h"

#define FIN (3 + JP_POS_FEATURES)   /* rgb + positional features */

struct jp_encoder {
    jp_encoder_config cfg;
    int D, L, H, M;
    long n_params;
    float *w, *g, *adam_m, *adam_v;
    unsigned char *decay;
    long off_embed_w, off_embed_b, off_layers, layer_stride, off_lnf_g, off_lnf_b;
    /* forward caches, sized [max_tokens] rows (allocated once) */
    int cap;
    float *feat;         /* [cap][FIN] */
    float *H0;           /* [cap][D] embedding output */
    float **c_Hin, **c_A, **c_Q, **c_K, **c_V, **c_P, **c_O;
    float **c_Hmid, **c_B, **c_U, **c_G;
    float **c_ln1_mean, **c_ln1_rstd, **c_ln2_mean, **c_ln2_rstd;
    float *c_Hfin, *c_lnf_mean, *c_lnf_rstd;
    /* backward scratch */
    float *s_d1, *s_d2, *s_d3, *s_dM;
    float *s_dQ, *s_dK, *s_dV;
    int last_N;
    unsigned char *valid_copy;
};

/* Per-layer parameter offsets, relative to the layer base. */
static long lay_ln1_g(int D, int M) { (void)D; (void)M; return 0; }
static long lay_ln1_b(int D, int M) { (void)M; return D; }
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

static float **alloc2(int n, size_t rows, int cols) {
    float **a = malloc(sizeof(float *) * (size_t)n);
    if (!a) return NULL;
    for (int i = 0; i < n; i++) {
        a[i] = malloc(sizeof(float) * rows * (size_t)cols);
        if (!a[i]) return NULL;
    }
    return a;
}
static void free2(float **a, int n) {
    if (!a) return;
    for (int i = 0; i < n; i++) free(a[i]);
    free(a);
}

jp_encoder *jp_encoder_create(const jp_encoder_config *cfg) {
    jp_encoder *e = calloc(1, sizeof *e);
    if (!e || !cfg) { free(e); return NULL; }
    e->cfg = *cfg;
    e->D = cfg->d_model;
    e->L = cfg->n_layers;
    e->H = cfg->n_heads;
    e->M = 4 * cfg->d_model;
    int D = e->D, M = e->M;
    e->layer_stride = lay_stride(D, M);
    e->off_embed_w = 0;
    e->off_embed_b = (long)D * FIN;
    e->off_layers = e->off_embed_b + D;
    e->off_lnf_g = e->off_layers + e->layer_stride * e->L;
    e->off_lnf_b = e->off_lnf_g + D;
    e->n_params = e->off_lnf_b + D;
    e->cap = cfg->max_tokens > 0 ? cfg->max_tokens : 1;

    e->w = calloc((size_t)e->n_params, sizeof(float));
    e->g = calloc((size_t)e->n_params, sizeof(float));
    e->adam_m = calloc((size_t)e->n_params, sizeof(float));
    e->adam_v = calloc((size_t)e->n_params, sizeof(float));
    e->decay = calloc((size_t)e->n_params, 1);
    e->feat = malloc(sizeof(float) * (size_t)e->cap * FIN);
    e->H0 = malloc(sizeof(float) * (size_t)e->cap * D);
    e->c_Hfin = malloc(sizeof(float) * (size_t)e->cap * D);
    e->c_lnf_mean = malloc(sizeof(float) * (size_t)e->cap);
    e->c_lnf_rstd = malloc(sizeof(float) * (size_t)e->cap);
    e->s_d1 = malloc(sizeof(float) * (size_t)e->cap * D);
    e->s_d2 = malloc(sizeof(float) * (size_t)e->cap * D);
    e->s_d3 = malloc(sizeof(float) * (size_t)e->cap * D);
    e->s_dM = malloc(sizeof(float) * (size_t)e->cap * M);
    e->s_dQ = malloc(sizeof(float) * (size_t)e->cap * D);
    e->s_dK = malloc(sizeof(float) * (size_t)e->cap * D);
    e->s_dV = malloc(sizeof(float) * (size_t)e->cap * D);
    e->valid_copy = malloc((size_t)e->cap);
    int L = e->L;
    e->c_Hin = alloc2(L, e->cap, D);
    e->c_A = alloc2(L, e->cap, D);
    e->c_Q = alloc2(L, e->cap, D);
    e->c_K = alloc2(L, e->cap, D);
    e->c_V = alloc2(L, e->cap, D);
    e->c_P = alloc2(L, (size_t)e->cap * e->cap * e->H, 1);
    e->c_O = alloc2(L, e->cap, D);
    e->c_Hmid = alloc2(L, e->cap, D);
    e->c_B = alloc2(L, e->cap, D);
    e->c_U = alloc2(L, e->cap, M);
    e->c_G = alloc2(L, e->cap, M);
    e->c_ln1_mean = alloc2(L, e->cap, 1);
    e->c_ln1_rstd = alloc2(L, e->cap, 1);
    e->c_ln2_mean = alloc2(L, e->cap, 1);
    e->c_ln2_rstd = alloc2(L, e->cap, 1);
    if (!e->w || !e->g || !e->adam_m || !e->adam_v || !e->decay ||
        !e->feat || !e->H0 || !e->c_Hfin || !e->s_d1 || !e->c_Hin ||
        !e->c_A || !e->c_Q || !e->c_K || !e->c_V || !e->c_P || !e->c_O ||
        !e->c_Hmid || !e->c_B || !e->c_U || !e->c_G || !e->valid_copy) {
        jp_encoder_destroy(e);
        return NULL;
    }

    /* Seeded init: matrices Xavier, biases zero, LN gains one. */
    jp_rng rng;
    jp_rng_seed(&rng, cfg->seed);
    float *w = e->w;
    jp_nn_init_mat(&rng, w + e->off_embed_w, D, FIN);
    for (long i = 0; i < (long)D * FIN; i++) e->decay[e->off_embed_w + i] = 1;
    for (int l = 0; l < L; l++) {
        long base = e->off_layers + (long)l * e->layer_stride;
        for (int i = 0; i < D; i++) {
            w[base + lay_ln1_g(D, M) + i] = 1.0f;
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
            for (long i = 0; i < msz[a]; i++) e->decay[base + mats[a] + i] = 1;
    }
    for (int i = 0; i < D; i++) w[e->off_lnf_g + i] = 1.0f;
    return e;
}

void jp_encoder_destroy(jp_encoder *e) {
    if (!e) return;
    free(e->w); free(e->g); free(e->adam_m); free(e->adam_v); free(e->decay);
    free(e->feat); free(e->H0); free(e->c_Hfin);
    free(e->c_lnf_mean); free(e->c_lnf_rstd);
    free(e->s_d1); free(e->s_d2); free(e->s_d3); free(e->s_dM);
    free(e->s_dQ); free(e->s_dK); free(e->s_dV); free(e->valid_copy);
    int L = e->L;
    free2(e->c_Hin, L); free2(e->c_A, L); free2(e->c_Q, L); free2(e->c_K, L);
    free2(e->c_V, L); free2(e->c_P, L); free2(e->c_O, L); free2(e->c_Hmid, L);
    free2(e->c_B, L); free2(e->c_U, L); free2(e->c_G, L);
    free2(e->c_ln1_mean, L); free2(e->c_ln1_rstd, L);
    free2(e->c_ln2_mean, L); free2(e->c_ln2_rstd, L);
    free(e);
}

long jp_encoder_param_count(const jp_encoder *e) { return e->n_params; }
float *jp_encoder_weights(jp_encoder *e) { return e->w; }
float *jp_encoder_grads(jp_encoder *e) { return e->g; }

int jp_encoder_set_weights(jp_encoder *e, const float *w, long n) {
    if (n != e->n_params) return -1;
    memcpy(e->w, w, sizeof(float) * (size_t)n);
    return 0;
}

void jp_encoder_zero_grads(jp_encoder *e) {
    memset(e->g, 0, sizeof(float) * (size_t)e->n_params);
}

void jp_encoder_adamw_step(jp_encoder *e, long step, float lr, float wd) {
    jp_nn_adamw_masked(e->w, e->g, e->adam_m, e->adam_v, e->decay,
                       e->n_params, step, lr, wd);
}

void jp_encoder_optim_state(jp_encoder *e, float **m_out, float **v_out) {
    if (m_out) *m_out = e->adam_m;
    if (v_out) *v_out = e->adam_v;
}

/* Forward through the whole encoder, filling caches. Latents for
 * invalid tokens are zeroed. e is logically const; caches are
 * scratch and written through the cast. */
static int enc_forward(jp_encoder *e, const float *rgb, const float *xy,
                       const float *ray, const unsigned char *valid,
                       int N, float *latents) {
    if (N > e->cap) return -1;
    int D = e->D, M = e->M, L = e->L;
    const float *w = e->w;
    e->last_N = N;
    memcpy(e->valid_copy, valid, (size_t)N);

    for (int i = 0; i < N; i++) {
        float *f = e->feat + (size_t)i * FIN;
        f[0] = rgb[(size_t)i * 3 + 0];
        f[1] = rgb[(size_t)i * 3 + 1];
        f[2] = rgb[(size_t)i * 3 + 2];
        jp_positional_encode(xy[(size_t)i * 2 + 0], xy[(size_t)i * 2 + 1],
                             ray[(size_t)i * 3 + 0], ray[(size_t)i * 3 + 1],
                             ray[(size_t)i * 3 + 2], f + 3);
    }
    jp_nn_linear_fwd(w + e->off_embed_w, w + e->off_embed_b, e->feat,
                     N, FIN, D, e->H0);

    const float *Hcur = e->H0;
    for (int l = 0; l < L; l++) {
        long base = e->off_layers + (long)l * e->layer_stride;
        memcpy(e->c_Hin[l], Hcur, sizeof(float) * (size_t)N * D);
        jp_nn_layernorm_fwd(w + base + lay_ln1_g(D, M), w + base + lay_ln1_b(D, M),
                            Hcur, N, D, e->c_A[l], e->c_ln1_mean[l], e->c_ln1_rstd[l]);
        jp_nn_linear_fwd(w + base + lay_Wq(D, M), w + base + lay_bq(D, M),
                         e->c_A[l], N, D, D, e->c_Q[l]);
        jp_nn_linear_fwd(w + base + lay_Wk(D, M), w + base + lay_bk(D, M),
                         e->c_A[l], N, D, D, e->c_K[l]);
        jp_nn_linear_fwd(w + base + lay_Wv(D, M), w + base + lay_bv(D, M),
                         e->c_A[l], N, D, D, e->c_V[l]);
        jp_nn_attn_fwd(e->c_Q[l], e->c_K[l], e->c_V[l], valid, N, N, D, e->H,
                       e->c_P[l], e->c_O[l]);
        /* Hmid = Hin + O * Wo^T + bo */
        jp_nn_linear_fwd(w + base + lay_Wo(D, M), w + base + lay_bo(D, M),
                         e->c_O[l], N, D, D, e->c_Hmid[l]);
        for (long i = 0; i < (long)N * D; i++) e->c_Hmid[l][i] += e->c_Hin[l][i];
        jp_nn_layernorm_fwd(w + base + lay_ln2_g(D, M), w + base + lay_ln2_b(D, M),
                            e->c_Hmid[l], N, D, e->c_B[l],
                            e->c_ln2_mean[l], e->c_ln2_rstd[l]);
        jp_nn_linear_fwd(w + base + lay_W1(D, M), w + base + lay_b1(D, M),
                         e->c_B[l], N, D, M, e->c_U[l]);
        jp_nn_gelu_fwd(e->c_U[l], (long)N * M, e->c_G[l]);
        jp_nn_linear_fwd(w + base + lay_W2(D, M), w + base + lay_b2(D, M),
                         e->c_G[l], N, M, D, e->c_Hin[l]); /* reuse Hin as output */
        for (long i = 0; i < (long)N * D; i++) e->c_Hin[l][i] += e->c_Hmid[l][i];
        Hcur = e->c_Hin[l];
    }
    memcpy(e->c_Hfin, Hcur, sizeof(float) * (size_t)N * D);
    jp_nn_layernorm_fwd(w + e->off_lnf_g, w + e->off_lnf_b, e->c_Hfin, N, D,
                        latents, e->c_lnf_mean, e->c_lnf_rstd);
    for (int i = 0; i < N; i++)
        if (!valid[i])
            memset(latents + (size_t)i * D, 0, sizeof(float) * (size_t)D);
    return 0;
}

int jp_encoder_forward(const jp_encoder *e, const float *rgb,
                       const float *xy, const float *ray,
                       const unsigned char *valid, int N, float *latents) {
    return enc_forward((jp_encoder *)e, rgb, xy, ray, valid, N, latents);
}

int jp_encoder_forward_backward(jp_encoder *e, const float *rgb,
                                const float *xy, const float *ray,
                                const unsigned char *valid, int N,
                                const float *d_latents, float *latents_out) {
    int D = e->D, M = e->M, L = e->L;
    float *w = e->w, *g = e->g;
    /* Forward into the caller's buffer, or into scratch (whose
     * contents are then free for the backward pass to reuse). */
    float *zbuf = latents_out ? latents_out : e->s_d3;
    if (enc_forward(e, rgb, xy, ray, valid, N, zbuf) != 0) return -1;

    /* dH = gradient wrt final-LN input, in s_d1. */
    float *dH = e->s_d1;
    memcpy(e->s_d2, d_latents, sizeof(float) * (size_t)N * D);
    for (int i = 0; i < N; i++)
        if (!valid[i]) memset(e->s_d2 + (size_t)i * D, 0, sizeof(float) * (size_t)D);
    jp_nn_layernorm_bwd(w + e->off_lnf_g, e->c_Hfin, e->s_d2,
                        e->c_lnf_mean, e->c_lnf_rstd, N, D,
                        g + e->off_lnf_g, g + e->off_lnf_b, dH);

    for (int l = L - 1; l >= 0; l--) {
        long base = e->off_layers + (long)l * e->layer_stride;
        /* Output of layer l sits in c_Hin[l]; its input was the
         * previous buffer: H0 for l == 0 else c_Hin[l-1]... but
         * c_Hin[l] was overwritten with the layer OUTPUT above.
         * The layer input is recoverable: it is c_Hin[l] only
         * before the MLP add. We stored the pre-block input in
         * c_Hin[l] at block start, then overwrote it with the
         * output. The pre-attention input is therefore lost; use
         * the stored Hin copy semantics: c_Hin[l] currently holds
         * the layer output. The block input equals the previous
         * layer's output buffer, which for l > 0 is c_Hin[l-1]
         * (already overwritten too, but only AFTER this backward
         * pass reaches it: we go in reverse, so c_Hin[l-1] still
         * holds layer l-1's output = layer l's input. For l == 0
         * the input is H0. */
        const float *Hin = (l == 0) ? e->H0 : e->c_Hin[l - 1];
        /* MLP branch: out = Hmid + W2 gelu(W1 LN2(Hmid) + b1) + b2 */
        float *dB = e->s_d2; /* reuse: gradient wrt B */
        jp_nn_linear_bwd(w + base + lay_W2(D, M), e->c_G[l], dH, N, M, D,
                         g + base + lay_W2(D, M), g + base + lay_b2(D, M),
                         e->s_dM /* dG */);
        jp_nn_gelu_bwd(e->c_U[l], e->s_dM, (long)N * M, e->s_dM);
        jp_nn_linear_bwd(w + base + lay_W1(D, M), e->c_B[l], e->s_dM, N, D, M,
                         g + base + lay_W1(D, M), g + base + lay_b1(D, M), dB);
        /* dHmid in s_d3 */
        float *dHmid = e->s_d3;
        jp_nn_layernorm_bwd(w + base + lay_ln2_g(D, M), e->c_Hmid[l], dB,
                            e->c_ln2_mean[l], e->c_ln2_rstd[l], N, D,
                            g + base + lay_ln2_g(D, M), g + base + lay_ln2_b(D, M),
                            dHmid);
        for (long i = 0; i < (long)N * D; i++) dHmid[i] += dH[i];
        /* Attention branch: Hmid = Hin + Wo(attn(LN1(Hin))) */
        float *dA = e->s_d2;
        jp_nn_linear_bwd(w + base + lay_Wo(D, M), e->c_O[l], dHmid, N, D, D,
                         g + base + lay_Wo(D, M), g + base + lay_bo(D, M),
                         e->s_d1 /* dO, temporarily */);
        jp_nn_attn_bwd(e->c_Q[l], e->c_K[l], e->c_V[l], e->c_P[l], e->s_d1,
                       N, N, D, e->H, e->s_dQ, e->s_dK, e->s_dV);
        jp_nn_linear_bwd(w + base + lay_Wq(D, M), e->c_A[l], e->s_dQ, N, D, D,
                         g + base + lay_Wq(D, M), g + base + lay_bq(D, M), dA);
        jp_nn_linear_bwd(w + base + lay_Wk(D, M), e->c_A[l], e->s_dK, N, D, D,
                         g + base + lay_Wk(D, M), g + base + lay_bk(D, M),
                         e->s_d1);
        for (long i = 0; i < (long)N * D; i++) dA[i] += e->s_d1[i];
        jp_nn_linear_bwd(w + base + lay_Wv(D, M), e->c_A[l], e->s_dV, N, D, D,
                         g + base + lay_Wv(D, M), g + base + lay_bv(D, M),
                         e->s_d1);
        for (long i = 0; i < (long)N * D; i++) dA[i] += e->s_d1[i];
        /* dHin = dHmid + LN1_bwd(dA) */
        jp_nn_layernorm_bwd(w + base + lay_ln1_g(D, M), Hin, dA,
                            e->c_ln1_mean[l], e->c_ln1_rstd[l], N, D,
                            g + base + lay_ln1_g(D, M), g + base + lay_ln1_b(D, M),
                            e->s_d1);
        for (long i = 0; i < (long)N * D; i++) e->s_d1[i] += dHmid[i];
        dH = e->s_d1; /* gradient wrt layer input, ready for l-1 */
        /* Note: dH buffer alternation: s_d1 holds dHin now; the
         * next iteration writes its dH outputs into s_d2/s_d3 and
         * reads dH from s_d1, then finishes with dH = s_d1 again.
         * s_d3 (dHmid) and s_d2 (dB/dA) are rewritten each iter. */
    }
    /* Embedding: H0 = feat * We^T + be; feat is data. */
    jp_nn_linear_bwd(w + e->off_embed_w, e->feat, dH, N, FIN, D,
                     g + e->off_embed_w, g + e->off_embed_b, NULL);
    return 0;
}
