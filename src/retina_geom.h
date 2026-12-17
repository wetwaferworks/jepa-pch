/* retina_geom.h ... the G2D sensor geometry layer (addendum
 * section 3): sample location, footprint and arrival order as
 * three INDEPENDENT, separately testable functions, plus branch
 * sampling for dual conditions and the read ledger hookup.
 *
 * A jp_site is one candidate sample:
 *   x, y       sample location, pixel-center coordinates
 *   ext_a/b    footprint extents (px) along the footprint axes
 *   ax, ay     footprint axis a (unit vector); axis b is the
 *              in-plane perpendicular (-ay, ax), exactly as the
 *              legacy quadrature computes its tangential direction
 *   ci, cj     integer cell identity, per builder: polar modes use
 *              (annulus, sector) with (-1,-1) for the center token;
 *              checkerboard uses the integer pixel (x, y); uniform
 *              uses (grid column, grid row)
 *
 * Location builders produce a site set. Order functions produce a
 * permutation of a set (ord[pos] = site index) without touching
 * coordinates. Selection picks a budgeted prefix of an ordered
 * set, optionally filtered by checkerboard parity. Sampling
 * (jp_retina_sample_sites) reads the RGB raster through the same
 * fixed quadrature as the legacy retina, so values for the legacy
 * geometries are bit-identical to jp_retina_sample.
 *
 * No function in this module reads anything but the RGB raster
 * and declared parameters: no depth, segmentation, IDs, future
 * frames, object state or renderer internals (addendum section 3).
 */
#ifndef JEPA_RETINA_GEOM_H
#define JEPA_RETINA_GEOM_H

#include "retina.h"
#include "readledger.h"

typedef struct {
    float x, y;
    float ext_a, ext_b;
    float ax, ay;
    int   ci, cj;
} jp_site;

typedef struct {
    jp_site *sites;
    int n, cap;
} jp_site_set;

int  jp_site_set_init(jp_site_set *s, int cap);
void jp_site_set_free(jp_site_set *s);
int  jp_site_set_push(jp_site_set *s, const jp_site *site);

/* ---- sample location ------------------------------------------- */

/* Canonical polar set (brief 5.1): center token first, then
 * (annulus, sector) construction order. dir is the legacy lattice
 * twist: 0 radial, +1 spiral CCW, -1 spiral CW. The twist is part
 * of the LOCATION for spiral modes, exactly as the legacy
 * implementation constructs it; the fixed-lattice control is the
 * dir = 0 set under an independent arrival order. */
int jp_sites_polar(const jp_retina_params *p, int dir, jp_site_set *out);

/* Uniform Cartesian grid over the same disk support as the polar
 * modes (the legacy uniform construction, moved unchanged). */
int jp_sites_uniform(const jp_retina_params *p, jp_site_set *out);

/* Cartesian checkerboard candidate lattice (addendum section 3):
 * every integer pixel (x, y) of the image whose center lies within
 * radius R of the gaze, in row-major order. Parity of a candidate
 * is ((x + y) & 1) in integer image coordinates. The candidate set
 * is defined without reference to parity, so the two parity
 * classes are disjoint and their union is the candidate set. */
int jp_sites_checker_candidates(int W, int H, const jp_retina_params *p,
                                jp_site_set *out);

/* Parity of a checkerboard candidate, from its integer cell. */
int jp_checker_parity(const jp_site *s);

/* ---- footprint -------------------------------------------------- */
/* Footprints travel with the sites (ext_a/ext_b): polar cells use
 * (radial extent, tangential extent) as in the legacy retina;
 * checkerboard candidates use the 1x1 pixel cell; uniform uses the
 * grid step. jp_site_footprint_area returns ext_a * ext_b. */
double jp_site_footprint_area(const jp_site *s);

/* ---- arrival order ---------------------------------------------- */

typedef enum {
    JP_ORDER_IDENTITY = 0,       /* construction order */
    JP_ORDER_CENTER_OUT,         /* by distance from gaze, then (y, x) */
    JP_ORDER_SQUARE_SPIRAL,      /* square-spiral walk over integer cells */
    JP_ORDER_LINES_CENTER_OUT    /* center-out line-by-line sweep */
} jp_order_kind;

void jp_order_identity(int *ord, int n);

/* Center-out: increasing squared distance from (gx, gy);
 * tie-break by row (smaller y first), then column (smaller x). */
int jp_order_center_out(const jp_site_set *set, float gx, float gy, int *ord);

/* Square-spiral walk over the sites' integer cells (ci, cj),
 * centered on the integer anchor nearest the gaze: the anchor
 * cell first if it is in the set, then walk left, up, right, down
 * with segment lengths 1,1,2,2,3,3,... (image coordinates: up is
 * decreasing y). Only eligible sites are emitted; coordinates are
 * never altered. Sites must have distinct integer cells. Handles
 * an anchor outside the image and an empty set. */
int jp_order_square_spiral(const jp_site_set *set, float gx, float gy, int *ord);

/* Line-by-line center-out sweep over the sites' integer cells:
 * rows ordered by increasing |row - anchor row|, the row above
 * before the row below at equal distance; within a row, columns
 * by increasing |col - anchor col|, the left column before the
 * right at equal distance. This tie-break is the documented one
 * for the G2D fixtures. */
int jp_order_lines_center_out(const jp_site_set *set, float gx, float gy, int *ord);

/* The legacy spiral scan over polar tokens (annulus-major with
 * the starting sector rotated by dir*i steps in annulus i).
 * Preserved for compatibility with jp_retina_sample's spiral
 * modes. */
void jp_order_spiral_legacy(const jp_site_set *set, int Nr, int Na, int dir,
                            int *ord);

int jp_order_apply(jp_order_kind kind, const jp_site_set *set,
                   float gx, float gy, int *ord);

/* ---- selection ---------------------------------------------------- */

/* Copy the first `budget` sites of `in` (in the sequence given by
 * ord) whose checkerboard parity equals `parity` (-1 keeps all).
 * budget <= 0 keeps every matching site. Selection never creates
 * sites: the output is a subset of the input, coordinates intact. */
int jp_sites_select(const jp_site_set *in, const int *ord, int parity,
                    int budget, jp_site_set *out);

/* ---- sampling ----------------------------------------------------- */

/* Sample a site set from the planar RGB raster with the legacy
 * fixed quadrature (taps x taps taps per token, bilinear reads,
 * out-of-bounds taps skipped, never wrapped or clamped). Fills a
 * jp_retina_output in site order; `order` (may be NULL for
 * identity) becomes the output's arrival order. If `ledger` is
 * non-NULL every token and every tap actually read is recorded.
 * If `tok_reads` is non-NULL it receives per-token tap counts. */
int jp_retina_sample_sites(const float *rgb, int W, int H, const jp_camera *cam,
                           int taps, const jp_site_set *set, const int *order,
                           jp_read_ledger *ledger, long *tok_reads,
                           jp_retina_output *out);

/* ---- dual-condition branches -------------------------------------- */

typedef enum {
    JP_BRANCH_POLAR_SPLIT = 0,  /* one half of the canonical polar split */
    JP_BRANCH_CHECKER,          /* one checkerboard parity class */
    JP_BRANCH_UNIFORM_PART      /* one part of the balanced uniform partition */
} jp_branch_kind;

typedef struct {
    jp_branch_kind kind;
    int part;            /* POLAR_SPLIT: 0 = L, 1 = R.
                            UNIFORM_PART: 0 or 1.
                            CHECKER: the parity class, 0 or 1. */
    int budget;          /* tokens; 0 = the branch's full eligible set.
                            For dual conditions use 65 (branch holding
                            the gaze-center site) and 64 (the other),
                            against the canonical 129-token budget. */
    jp_order_kind order; /* arrival order for the branch's set;
                            CHECKER selection walks this order. */
} jp_branch_spec;

/* Sample one branch of a dual condition. Polar-split branches use
 * the canonical complementary rule ((annulus + sector) even -> L,
 * center -> L) on the fixed (dir = 0) lattice. Checker branches
 * select from the candidate lattice by parity. Uniform branches
 * partition the uniform set by alternating assignment in
 * center-out order, so both parts interleave over the whole
 * support and their counts differ by at most one. */
int jp_retina_sample_branch(const float *rgb, int W, int H, const jp_camera *cam,
                            const jp_retina_params *p, const jp_branch_spec *spec,
                            jp_read_ledger *ledger, jp_retina_output *out);

#endif /* JEPA_RETINA_GEOM_H */
