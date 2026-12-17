/* encoder.h ... small visual token encoder. INTERFACE ONLY.
 * Gate: G2 (Stage A of brief section 6.1). No implementation exists
 * yet. Contract: a compact transformer over retinal tokens (RGB +
 * positional features), factorized per frame; invalid tokens are
 * masked out, never read as evidence. Weights are plain FP32
 * buffers owned by the struct; initialization is seeded. */
#ifndef JEPA_ENCODER_H
#define JEPA_ENCODER_H

#include <stdint.h>

typedef struct jp_encoder jp_encoder;

typedef struct {
    int d_model;      /* embedding width D */
    int n_layers;
    int n_heads;
    int max_tokens;
    uint64_t seed;
} jp_encoder_config;

jp_encoder *jp_encoder_create(const jp_encoder_config *cfg);
void jp_encoder_destroy(jp_encoder *e);
/* Encode one frame of tokens: rgb [N][3], xy [N][2], valid [N].
 * Writes latents [N][D]. Returns 0 on success. */
int jp_encoder_forward(const jp_encoder *e, const float *rgb,
                       const float *xy, const unsigned char *valid,
                       int N, float *latents);

#endif /* JEPA_ENCODER_H */
