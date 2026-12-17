/* hemisphere.h ... one isolated JEPA hemisphere (brief section 2
 * and 6.2). INTERFACE ONLY. Gate: G4. Contract: a hemisphere owns
 * private encoder/predictor weights and state. It reads only its
 * own retinal packet and the previous committed snapshot (when
 * feedback is enabled at a later gate). It emits an immutable
 * proposal (see bus.h). It never sees the other hemisphere's
 * activations, tensors or proposal before commit. */
#ifndef JEPA_HEMISPHERE_H
#define JEPA_HEMISPHERE_H

#include <stdint.h>
#include "bus.h"

typedef struct jp_hemisphere jp_hemisphere;

typedef struct {
    jp_source_id source;   /* JP_SRC_LEFT or JP_SRC_RIGHT */
    int d_model;
    int n_queries;
    uint64_t seed;         /* independent per hemisphere */
} jp_hemisphere_config;

jp_hemisphere *jp_hemisphere_create(const jp_hemisphere_config *cfg);
void jp_hemisphere_destroy(jp_hemisphere *h);
/* Run one prediction round on a retinal packet (tokens + metadata)
 * and write the resulting proposal. The proposal is a detached
 * copy: later hemisphere work cannot mutate it. */
int jp_hemisphere_propose(jp_hemisphere *h, const float *retina_rgb,
                          const float *sample_xy, const float *footprint,
                          const unsigned char *valid, int N,
                          const char *scene_id, long round_id,
                          jp_proposal *out);

#endif /* JEPA_HEMISPHERE_H */
