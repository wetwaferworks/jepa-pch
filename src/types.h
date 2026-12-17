/* types.h ... shared types and the JEPA-PCH tensor contract.
 *
 * The brief (docs/BRIEF.md section 5.3) specifies these tensors, FP32
 * unless noted. In C they are flat heap buffers with the documented
 * index order; B (batch) is handled by processing one sequence at a
 * time in the smoke tier, so per-sequence tensors omit the B axis.
 *
 *   RGB          [T][3][H][W]        sensor only, normalized RGB
 *   sample_xy    [T][N][2]           original pixel coordinates
 *   footprint    [T][N][2]           radial / angular extents (px)
 *   retina_rgb   [T][N][3]           filtered local color
 *   valid        [T][N]  (uint8)     valid sampled locations
 *   ray          [T][N][3]           unit camera-frame direction
 *   time         [T][1]              normalized timestamp
 *   camera_K     [T][3][3]           calibrated intrinsics
 *   pose         [T][4][4]           camera transform (when enabled)
 *   H_L / H_R    [T][N_L or N_R][D]  private latent tokens
 *   proposal     [Q][D]              canonical-query predictions
 *   uncertainty  [Q][1]              predicted scale / score
 *   fused state  [Q][D]              metacognate committed state
 *
 * Index helpers below keep every module honest about the layout.
 */
#ifndef JEPA_TYPES_H
#define JEPA_TYPES_H

#include <stdint.h>
#include <stddef.h>

#define JP_PI 3.14159265358979323846

/* Flat index helpers for the per-sequence tensors. */
static inline size_t jp_idx_rgb(int t, int c, int y, int x, int H, int W) {
    return (((size_t)t * 3u + (size_t)c) * (size_t)H + (size_t)y) * (size_t)W + (size_t)x;
}
static inline size_t jp_idx_tok(int t, int n, int d, int N) {
    return ((size_t)t * (size_t)N + (size_t)n) * (size_t)d;
}

#endif /* JEPA_TYPES_H */
