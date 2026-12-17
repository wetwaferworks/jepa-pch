/* readledger.h ... the sensor-side read ledger (G2D addendum
 * section 3, "Budget ledger"). A ledger observes sampling: it is
 * fed one record per token and one record per quadrature tap
 * actually read, and it accounts, separately and never conflated:
 *
 *   nominal_tokens    sites in the sampled set
 *   valid_tokens      sites declared valid by the sampler
 *   quadrature_taps   bilinear tap evaluations actually performed
 *                     (the quantity the G1 budget calls pixel_reads:
 *                     1,161 for the canonical smoke retina)
 *   source_refs       source-pixel references, with multiplicity:
 *                     every bilinear tap references 4 source pixels
 *                     (edge taps repeat a pixel through clamping;
 *                     the reference is still counted)
 *   unique_pixels     distinct source pixels referenced at least
 *                     once... the effective sensory access
 *   repeated_refs     source_refs - unique_pixels: references
 *                     beyond the first per pixel, i.e. cached and
 *                     repeated reads accounted separately
 *   footprint_area    sum of declared footprint areas (px^2) over
 *                     valid tokens
 *
 * Taps are never equated to unique source pixels: a 3x3 quadrature
 * over one cell is 9 taps, up to 36 references, and possibly far
 * fewer unique pixels. Two ledgers over the same image can be
 * intersected (jp_ledger_overlap) to measure branch overlap in
 * unique effective source pixels.
 *
 * The ledger sees only tap coordinates and token validity. It has
 * no access to scene state, depth, segmentation or any other
 * ground truth, and it never feeds back into sampling.
 */
#ifndef JEPA_READLEDGER_H
#define JEPA_READLEDGER_H

typedef struct {
    int   W, H;
    long  nominal_tokens;
    long  valid_tokens;
    long  quadrature_taps;
    long  source_refs;
    double footprint_area;
    /* open-addressing set of referenced pixel keys (y*W + x) + 1;
     * slot value 0 means empty. */
    unsigned int *slots;
    int   slot_cap;    /* power of two */
    long  unique_pixels;
} jp_read_ledger;

int  jp_ledger_init(jp_read_ledger *l, int W, int H);
void jp_ledger_free(jp_read_ledger *l);

/* Record one sampled token. footprint_area is the token's declared
 * footprint area in px^2; it is accumulated for valid tokens only. */
void jp_ledger_token(jp_read_ledger *l, int valid, double footprint_area);

/* Record one bilinear tap actually read at continuous coordinates
 * (x, y). The caller guarantees the tap succeeded (in bounds), so
 * the corner computation mirrors the sampler's bilinear exactly,
 * including edge clamping of the +1 corners. */
void jp_ledger_tap(jp_read_ledger *l, float x, float y);

long jp_ledger_repeated_refs(const jp_read_ledger *l);
int  jp_ledger_contains(const jp_read_ledger *l, int x, int y);

/* Number of unique source pixels referenced by both ledgers.
 * Both ledgers must be over the same image dimensions. */
long jp_ledger_overlap(const jp_read_ledger *a, const jp_read_ledger *b);

#endif /* JEPA_READLEDGER_H */
