/* encoder.h ... small visual token encoder. Implemented at G2
 * (Stage A of brief section 6.1): a compact transformer over
 * retinal tokens, factorized per frame; invalid tokens are masked
 * out of attention and zeroed on output, never read as evidence.
 * Weights are plain FP32 buffers owned by the struct, laid out as
 * one flat array (see encoder.c); initialization is seeded.
 *
 * Interface completion recorded at G2: the forward signature also
 * takes the token rays. Brief section 5.3 makes the unit ray a
 * first-class per-token tensor, and the positional features
 * (positional.h) are defined over coordinates AND ray, so the ray
 * travels with the token exactly as sample_xy does. xy is passed
 * normalized to [0,1] by the caller (pixel coords divided by the
 * image size); rgb is in [0,1]. */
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
/* Encode one frame of tokens: rgb [N][3], xy [N][2] normalized,
 * ray [N][3] unit camera-frame, valid [N].
 * Writes latents [N][D] (rows of invalid tokens are zero).
 * Returns 0 on success. */
int jp_encoder_forward(const jp_encoder *e, const float *rgb,
                       const float *xy, const float *ray,
                       const unsigned char *valid,
                       int N, float *latents);

/* --- training surface (G2) --- */

/* Total number of FP32 parameters in the flat weight layout. */
long jp_encoder_param_count(const jp_encoder *e);
/* Flat weight buffer (owned by the encoder). The teacher's EMA
 * and the checkpoint format both speak in this layout. */
float *jp_encoder_weights(jp_encoder *e);
/* Copy a flat weight buffer in (checkpoint restore, teacher
 * instantiation). n must equal jp_encoder_param_count. */
int jp_encoder_set_weights(jp_encoder *e, const float *w, long n);
/* Forward with cache, then backward from d_latents [N][D]:
 * accumulates parameter gradients (see jp_encoder_grads) and
 * zeroes d_latents rows of invalid tokens first. Inputs are data
 * (no input gradients are produced). Returns the forward loss
 * inputs' latents in latents_out if non-NULL. */
int jp_encoder_forward_backward(jp_encoder *e, const float *rgb,
                                const float *xy, const float *ray,
                                const unsigned char *valid, int N,
                                const float *d_latents, float *latents_out);
/* Flat gradient buffer, same layout as the weights. Zeroed by
 * jp_encoder_zero_grads; accumulated by forward_backward. */
float *jp_encoder_grads(jp_encoder *e);
void jp_encoder_zero_grads(jp_encoder *e);
/* One AdamW step over all parameters (matrices decay, biases and
 * norm gains do not, per the brief's pilot defaults). */
void jp_encoder_adamw_step(jp_encoder *e, long step, float lr, float wd);
/* Borrowed pointers to the Adam first/second moment buffers
 * (each jp_encoder_param_count long), for checkpoint save/load. */
void jp_encoder_optim_state(jp_encoder *e, float **m_out, float **v_out);

#endif /* JEPA_ENCODER_H */
