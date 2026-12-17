/* retina.h ... the artificial retina as a sampling operator
 * (brief section 5). A retina is not a learned model: it maps an
 * image to a fixed set of tokens with known pixel coordinates,
 * footprints, validity and camera-frame rays.
 *
 * Polar construction (section 5.1): annuli i = 0..Nr-1, sectors
 * k = 0..Na-1, plus one explicit center sample at the gaze point.
 *   r_edge_j = R * (j/Nr)^gamma
 *   r_i      = R * ((i+0.5)/Nr)^gamma
 *   phi_i,k  = 2*pi*(k+0.5)/Na + phase_i
 * In radial mode phase_i = 0. In spiral modes phase_i twists by
 * dir * i * (pi/Na), dir = +1 for CCW and -1 for CW, so the sample
 * lattice itself spirals and the CW/CCW lattices are mirror images
 * across the horizontal line through the gaze. Image coordinates
 * have y down, so a positive angle rotates clockwise on screen;
 * "CCW" here is in the mathematical (y-up) sense of the formula.
 *
 * Validity is declared, never faked: a token is valid iff its center
 * lies inside the image rectangle and at least one quadrature tap
 * lands in bounds. Out-of-image evidence is never wrapped or clamped
 * into existence (section 5.1).
 *
 * Footprint sampling uses a fixed taps x taps deterministic
 * quadrature over the cell (radial x tangential extents), each tap
 * read with bilinear interpolation. A single point sample from a
 * large peripheral cell would not be a valid area average. Every tap
 * actually read is counted in pixel_reads (the budget audit).
 *
 * Arrival order: radial and uniform modes use construction order.
 * Spiral modes order tokens along a spiral scan: annulus-major with
 * the starting sector rotated by one step per annulus (dir steps),
 * which makes the scan seam wind outward. The order is always a
 * bijection over the token set; coordinates travel with the tokens.
 */
#ifndef JEPA_RETINA_H
#define JEPA_RETINA_H

#include "camera.h"

typedef enum {
    JP_RETINA_UNIFORM = 0,
    JP_RETINA_RADIAL,
    JP_RETINA_SPIRAL_CW,
    JP_RETINA_SPIRAL_CCW,
    JP_RETINA_COMPLEMENTARY_SPLIT
} jp_retina_mode;

typedef struct {
    int   Nr, Na;     /* annuli, sectors (polar modes) */
    float R;          /* outer radius, pixels */
    float gamma;      /* concentration exponent >= 1 */
    float gx, gy;     /* gaze point, pixel-center coordinates */
    int   taps;       /* quadrature taps per side (3 = 9 taps) */
} jp_retina_params;

typedef struct {
    int            N;           /* token count */
    float         *sample_xy;   /* [N][2] pixel-center coordinates */
    float         *footprint;   /* [N][2] radial, angular extents (px) */
    float         *rgb;         /* [N][3] filtered local color */
    unsigned char *valid;       /* [N] */
    float         *ray;         /* [N][3] unit camera-frame direction */
    int           *order;       /* [N] arrival order: order[pos] = token */
    long           pixel_reads; /* source taps actually read */
    int            n_valid;
} jp_retina_output;

const char *jp_retina_mode_name(jp_retina_mode mode);

/* Sample one frame. rgb is planar [3][H][W] floats in [0,1].
 * Returns 0 on success. For JP_RETINA_COMPLEMENTARY_SPLIT this fills
 * the full canonical set and marks membership via jp_retina_split_of:
 * use jp_retina_sample_split to get the two halves directly. */
int jp_retina_sample(const float *rgb, int W, int H, const jp_camera *cam,
                     const jp_retina_params *p, jp_retina_mode mode,
                     jp_retina_output *out);

/* Complementary split (section 5.2): the canonical polar set is
 * divided into disjoint halves by alternating polar cells
 * ((i + k) even -> L, odd -> R); the center token goes to L.
 * Union of the halves is exactly the canonical set. */
int jp_retina_sample_split(const float *rgb, int W, int H, const jp_camera *cam,
                           const jp_retina_params *p,
                           jp_retina_output *outL, jp_retina_output *outR);

void jp_retina_output_free(jp_retina_output *out);

#endif /* JEPA_RETINA_H */
