/* positional.h ... coordinate / ray features. INTERFACE ONLY.
 * Gate: G2. No implementation exists yet; nothing in G0/G1 calls
 * this. The contract, from brief section 5.3: token coordinates and
 * optional ray/time are encoded with deterministic Fourier features
 * or a small coordinate MLP. No sequence-position embedding may be
 * added here: it would confound the permutation-invariance control
 * (B3). */
#ifndef JEPA_POSITIONAL_H
#define JEPA_POSITIONAL_H

#define JP_POS_FEATURES 16

/* Fill out[JP_POS_FEATURES] with deterministic Fourier features
 * of the normalized pixel coordinate (x/W, y/H) and the
 * camera-frame ray. Implemented at G2; see positional.c for the
 * exact feature layout. */
void jp_positional_encode(float x_norm, float y_norm,
                          float ray_x, float ray_y, float ray_z,
                          float out[JP_POS_FEATURES]);

#endif /* JEPA_POSITIONAL_H */
