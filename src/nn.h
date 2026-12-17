/* nn.h ... internal neural-network primitives shared by the G2
 * learning modules (encoder, predictor, probes). Not part of the
 * brief's module layout: it is a support module in the same sense
 * as rng.c / sha256.c / jsonw.c. Everything is plain FP32, row
 * major, hand-written forward and backward, no third-party code.
 *
 * Conventions: a linear layer stores W as [out][in] row major and
 * computes y[n][o] = b[o] + sum_i x[n][i] * W[o][i]. Gradient
 * buffers are accumulated (never zeroed) by the backward calls;
 * callers zero them once per optimizer step. */
#ifndef JEPA_NN_H
#define JEPA_NN_H

#include "rng.h"

/* Gaussian sample (Box-Muller) from the house RNG. */
float jp_nn_gauss(jp_rng *r);
/* Xavier-style init: gaussian * sqrt(2 / (rows + cols)). */
void jp_nn_init_mat(jp_rng *r, float *w, int rows, int cols);

/* y[n][out] = x[n][in] * W^T + b. W is [out][in]. */
void jp_nn_linear_fwd(const float *W, const float *b, const float *x,
                      int n, int in, int out, float *y);
/* Backward of linear_fwd. dx may be NULL. dW/db are accumulated. */
void jp_nn_linear_bwd(const float *W, const float *x, const float *dy,
                      int n, int in, int out,
                      float *dW, float *db, float *dx);

/* LayerNorm over the last dimension (per row), gain g, bias b.
 * mean/rstd are per-row caches [n] for the backward call. */
void jp_nn_layernorm_fwd(const float *g, const float *b, const float *x,
                         int n, int d, float *y, float *mean, float *rstd);
void jp_nn_layernorm_bwd(const float *g, const float *x, const float *dy,
                         const float *mean, const float *rstd,
                         int n, int d, float *dg, float *db, float *dx);

/* GELU (exact, via erf) applied in place is NOT used; these fill
 * separate buffers so the pre-activation survives for backward. */
void jp_nn_gelu_fwd(const float *x, long n, float *y);
void jp_nn_gelu_bwd(const float *x, const float *dy, long n, float *dx);

/* Row-wise softmax in place over [rows][cols]. Entries already set
 * to a very negative value (masked keys) become exactly 0. */
void jp_nn_softmax_rows(float *s, int rows, int cols);

/* Multi-head attention, forward and backward.
 *   Q [nq][D], K [nk][D], V [nk][D]; heads split D into H chunks.
 *   key_valid [nk] (may be NULL): invalid keys are masked out.
 *   P is a caller-provided probability cache [H][nq][nk].
 *   out [nq][D].
 * Backward consumes dout [nq][D] and accumulates dQ, dK, dV. */
void jp_nn_attn_fwd(const float *Q, const float *K, const float *V,
                    const unsigned char *key_valid, int nq, int nk,
                    int D, int H, float *P, float *out);
void jp_nn_attn_bwd(const float *Q, const float *K, const float *V,
                    const float *P, const float *dout,
                    int nq, int nk, int D, int H,
                    float *dQ, float *dK, float *dV);

/* One AdamW step over a flat array. decay != 0 applies decoupled
 * weight decay (the brief's pilot default decays matrices only;
 * callers pass decay = 0 for biases and norm gains). */
void jp_nn_adamw(float *w, const float *g, float *m, float *v, long n,
                 long step, float lr, float wd, int decay);
/* AdamW over a flat array with a per-parameter decay mask
 * (decay[i] != 0 decays parameter i). Used by modules whose flat
 * layout mixes matrices with biases and norm gains. */
void jp_nn_adamw_masked(float *w, const float *g, float *m, float *v,
                        const unsigned char *decay, long n,
                        long step, float lr, float wd);

/* Global L2 norm over several flat gradient arrays. */
double jp_nn_grad_norm(const float *const *arrs, const long *sizes, int n_arrs);
/* Scale several flat arrays by s (gradient clipping). */
void jp_nn_scale(float *const *arrs, const long *sizes, int n_arrs, float s);

#endif /* JEPA_NN_H */
