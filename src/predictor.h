/* predictor.h ... masked / context-query JEPA predictor.
 * INTERFACE ONLY. Gate: G2 (brief section 6.1). Contract: consumes
 * context latents and canonical query coordinates and predicts the
 * target encoder's latents at the query positions. Target RGB and
 * target token features never enter this pathway; query position,
 * time and allowed camera pose are legitimate conditioning. */
#ifndef JEPA_PREDICTOR_H
#define JEPA_PREDICTOR_H

#include <stdint.h>

typedef struct jp_predictor jp_predictor;

typedef struct {
    int d_model;
    int n_layers;
    int n_heads;
    int n_queries;    /* canonical query count Q */
    uint64_t seed;
} jp_predictor_config;

jp_predictor *jp_predictor_create(const jp_predictor_config *cfg);
void jp_predictor_destroy(jp_predictor *p);
/* context [N][D] with valid mask; queries [Q][Kq] metadata.
 * Writes predictions [Q][D]. */
int jp_predictor_forward(const jp_predictor *p, const float *context,
                         const unsigned char *valid, int N,
                         const float *query_meta, int Q, float *pred);

#endif /* JEPA_PREDICTOR_H */
