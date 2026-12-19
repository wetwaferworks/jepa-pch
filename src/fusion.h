/* fusion.h ... the initial lightweight metacognate fusion
 * (G3 directive section 6): a learned fusion and arbitration
 * mechanism over the two hemispheres' per-query predictor
 * representations. Four modes share one interface so any gain
 * can be checked against capacity alone:
 *
 *   JP_FUSION_CONCAT  out [Q][2D] = [a ; b]        (no params)
 *   JP_FUSION_MEAN    out [Q][D]  = (a + b) / 2    (no params)
 *   JP_FUSION_PROJ    out [Q][D]  = W [a ; b] + b  (learned
 *                     linear projection, 2D^2 + D params)
 *   JP_FUSION_ATTN    out [Q][D]  = Wo * mean(attn([a;b]))
 *                     (single-head attention over the two
 *                     tokens, then an output projection;
 *                     4D^2 + 4D params)
 *
 * a and b are the left and right hemispheres' predictor
 * outputs for the same canonical queries. The module holds no
 * hemisphere state and never writes into a or b. Forward
 * caches what backward needs; gradients accumulate into the
 * module's flat gradient buffer until jp_fusion_zero_grads,
 * exactly like the encoder/predictor training surface.
 * Attention here is the directive's comparison point, not a
 * transformer metacognate; the sophisticated version is a
 * later, separately chartered question.
 */
#ifndef JEPA_FUSION_H
#define JEPA_FUSION_H

#include <stdint.h>

typedef enum {
    JP_FUSION_CONCAT = 0,
    JP_FUSION_MEAN = 1,
    JP_FUSION_PROJ = 2,
    JP_FUSION_ATTN = 3
} jp_fusion_mode;

typedef struct jp_fusion jp_fusion;

typedef struct {
    int d_model;
    jp_fusion_mode mode;
    uint64_t seed;
} jp_fusion_config;

jp_fusion *jp_fusion_create(const jp_fusion_config *cfg);
void jp_fusion_destroy(jp_fusion *f);
jp_fusion_mode jp_fusion_get_mode(const jp_fusion *f);
int jp_fusion_out_dim(const jp_fusion *f);

/* a, b: [Q][D]. out: [Q][out_dim]. Returns 0 on success. */
int jp_fusion_forward(jp_fusion *f, const float *a, const float *b,
                      int Q, float *out);
/* Backward from d_out [Q][out_dim] (the buffers of the most
 * recent forward). Accumulates parameter gradients; writes
 * d_a and d_b [Q][D] (either may be NULL). */
int jp_fusion_backward(jp_fusion *f, const float *d_out,
                       float *d_a, float *d_b);

long jp_fusion_param_count(const jp_fusion *f);
float *jp_fusion_weights(jp_fusion *f);
int jp_fusion_set_weights(jp_fusion *f, const float *w, long n);
float *jp_fusion_grads(jp_fusion *f);
void jp_fusion_zero_grads(jp_fusion *f);
void jp_fusion_adamw_step(jp_fusion *f, long step, float lr, float wd);
void jp_fusion_optim_state(jp_fusion *f, float **m_out, float **v_out);

#endif /* JEPA_FUSION_H */
