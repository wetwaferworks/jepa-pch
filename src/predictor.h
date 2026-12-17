/* predictor.h ... masked / context-query JEPA predictor.
 * Implemented at G2 (brief section 6.1). Design: query embeddings
 * (from canonical query metadata) cross-attend to the context
 * latents in stacked blocks with MLP feed-forward, then a final
 * norm and linear head produce the predicted target latents.
 * Target RGB and target token features never enter this pathway;
 * query position, time and allowed camera pose are legitimate
 * conditioning.
 *
 * Query metadata layout (Kq = JP_QUERY_META floats per query):
 * the JP_POS_FEATURES positional features of the query center,
 * then the normalized target-frame time. */
#ifndef JEPA_PREDICTOR_H
#define JEPA_PREDICTOR_H

#include <stdint.h>

#include "positional.h"

#define JP_QUERY_META (JP_POS_FEATURES + 1)

typedef struct jp_predictor jp_predictor;

typedef struct {
    int d_model;
    int n_layers;
    int n_heads;
    int n_queries;    /* canonical query count Q */
    int max_tokens;   /* context token capacity */
    uint64_t seed;
} jp_predictor_config;

jp_predictor *jp_predictor_create(const jp_predictor_config *cfg);
void jp_predictor_destroy(jp_predictor *p);
/* context [N][D] with valid mask; queries [Q][JP_QUERY_META].
 * Writes predictions [Q][D]. */
int jp_predictor_forward(const jp_predictor *p, const float *context,
                         const unsigned char *valid, int N,
                         const float *query_meta, int Q, float *pred);

/* --- training surface (G2) --- */

long jp_predictor_param_count(const jp_predictor *p);
float *jp_predictor_weights(jp_predictor *p);
int jp_predictor_set_weights(jp_predictor *p, const float *w, long n);
/* Forward with cache, then backward from d_pred [Q][D]:
 * accumulates parameter gradients and writes the gradient with
 * respect to the context latents into d_context [N][D] (rows of
 * invalid context tokens are zero). */
int jp_predictor_forward_backward(jp_predictor *p, const float *context,
                                  const unsigned char *valid, int N,
                                  const float *query_meta, int Q,
                                  const float *d_pred, float *d_context,
                                  float *pred_out);
float *jp_predictor_grads(jp_predictor *p);
void jp_predictor_zero_grads(jp_predictor *p);
void jp_predictor_adamw_step(jp_predictor *p, long step, float lr, float wd);
/* Borrowed pointers to the Adam moment buffers, for checkpoints. */
void jp_predictor_optim_state(jp_predictor *p, float **m_out, float **v_out);

#endif /* JEPA_PREDICTOR_H */
