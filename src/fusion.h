/* fusion.h ... the G2D metacognate and its matched baseline
 * (addendum section 4). Two kinds share one interface, one
 * training objective and the same downstream heads, so any gain
 * of the learned fusion over the baseline is checked against
 * capacity and input access, not plumbing:
 *
 *   JP_FUSION_ATTN    per query, a learned per-cell query (plus a
 *                     projection of the query metadata) attends
 *                     over the (branch, age) proposal tokens. Each
 *                     token is the branch proposal passed through
 *                     an independent per-branch linear projection,
 *                     plus a learned branch embedding and a
 *                     learned age embedding. Invalid (branch, age)
 *                     pairs are masked out of the attention.
 *   JP_FUSION_CONCAT  the same projected tokens, concatenated in
 *                     (branch, age) order and mapped by one linear
 *                     layer (invalid pairs contribute exact zeros),
 *                     then the same norm/MLP trunk.
 *
 * Both end in two linear heads predicting the two branches'
 * frozen teacher targets (the multi-task latent objective of the
 * protocol freeze). No geometric labels enter this module.
 *
 * Inputs: prop [2][K][Q][D] (branch-major, then age, then query),
 * valid [2][K] (per sample, shared across queries), meta
 * [Q][JP_QUERY_META]. K is the run's history length, <= k_max. */
#ifndef JEPA_FUSION_H
#define JEPA_FUSION_H

#include <stdint.h>

#include "predictor.h"   /* JP_QUERY_META */

typedef enum { JP_FUSION_ATTN = 0, JP_FUSION_CONCAT = 1 } jp_fusion_kind;

typedef struct {
    int d_model;
    int n_queries;
    int k_max;        /* history capacity the weights are built for */
    int n_heads;
    jp_fusion_kind kind;
    uint64_t seed;
} jp_fusion_config;

typedef struct jp_fusion jp_fusion;

jp_fusion *jp_fusion_create(const jp_fusion_config *cfg);
void jp_fusion_destroy(jp_fusion *f);
long jp_fusion_param_count(const jp_fusion *f);
long jp_fusion_param_count_from_cfg(const jp_fusion_config *cfg);
float *jp_fusion_weights(jp_fusion *f);
int jp_fusion_set_weights(jp_fusion *f, const float *w, long n);

/* Forward only: fused state [Q][D] and, when non-NULL, the two
 * head predictions pred_l / pred_r [Q][D]. K <= k_max. */
int jp_fusion_forward(const jp_fusion *f, const float *prop,
                      const unsigned char *valid, int K,
                      const float *meta, float *fused,
                      float *pred_l, float *pred_r);
/* Forward with cache, then backward from d_pred_l / d_pred_r
 * [Q][D]: accumulates parameter gradients and writes the gradient
 * with respect to prop into d_prop (same layout; invalid
 * (branch, age) slices are zero). fused/pred outputs optional. */
int jp_fusion_forward_backward(jp_fusion *f, const float *prop,
                               const unsigned char *valid, int K,
                               const float *meta,
                               const float *d_pred_l, const float *d_pred_r,
                               float *d_prop, float *fused,
                               float *pred_l, float *pred_r);
float *jp_fusion_grads(jp_fusion *f);
void jp_fusion_zero_grads(jp_fusion *f);
void jp_fusion_adamw_step(jp_fusion *f, long step, float lr, float wd);
void jp_fusion_optim_state(jp_fusion *f, float **m_out, float **v_out);

/* Checkpoint ("JFC1"): config, weights, optimizer state, and the
 * provenance of the two branch checkpoints the fusion was trained
 * on (run ids and teacher hashes, as strings). */
typedef struct {
    jp_fusion_config cfg;
    char arm[16];          /* e.g. "D8" */
    char fusion_name[16];  /* "attn" or "concat" */
    char branch_l[64], branch_r[64];       /* branch run ids */
    char teacher_l[65], teacher_r[65];     /* branch teacher hashes */
    long step;
    float *w, *m, *v;
} jp_fusion_checkpoint;

int jp_fusion_checkpoint_save(const char *path,
                              const jp_fusion_checkpoint *ck);
int jp_fusion_checkpoint_load(const char *path, jp_fusion_checkpoint *ck);
void jp_fusion_checkpoint_free(jp_fusion_checkpoint *ck);

#endif /* JEPA_FUSION_H */
