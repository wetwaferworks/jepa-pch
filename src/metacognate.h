/* metacognate.h ... compact transformer commit arbiter (brief
 * section 6.3). INTERFACE ONLY. Gate: G5. Contract: input is the
 * two frozen hemispheres' proposals ([Q][2][D] with source ID,
 * query positions, uncertainty scalars, validity) and nothing else:
 * no depth labels, no teacher targets, no extra observations. The
 * same commit interface is implemented by the simple fusion
 * baselines (mean, concat MLP, confidence-weighted) so any gain can
 * be checked against capacity alone. Only the arbiter writes
 * commits. */
#ifndef JEPA_METACOGNATE_H
#define JEPA_METACOGNATE_H

#include <stdint.h>
#include "bus.h"

typedef struct jp_metacognate jp_metacognate;

typedef struct {
    int d_model;
    int n_layers;     /* start 1..2 */
    int n_heads;      /* start 4 where divisible */
    uint64_t seed;
} jp_metacognate_config;

jp_metacognate *jp_metacognate_create(const jp_metacognate_config *cfg);
void jp_metacognate_destroy(jp_metacognate *m);
/* Arbitrate one round: validated L/R proposals in, commit out.
 * A missing hemisphere yields PARTIAL or ABSTAIN per config, never
 * a fabricated agreement. */
int jp_metacognate_commit(jp_metacognate *m, const jp_proposal *left,
                          const jp_proposal *right, jp_commit *out);

#endif /* JEPA_METACOGNATE_H */
