# JEPA-PCH Gate G2D-0 Prep Report: Dual-Geometry Sensor Plumbing

Date: 2026-12-16 (America/New_York)
Branch: `g2d/sensor-prep`, cut from main tip `2ea6ca0f` (the G2
report commit). Nothing in this branch is merged to main, and no
commit was made to main. G2.1, running on main, was not touched:
all work happened in a separate clone (`~/workspace/jepa-pch-g2d`).
Addendum: docs/G2D-DUAL-GEOMETRY-BRIEF-2026-12-16.md, filed in
this branch with its status stated at the top... PROPOSED,
pending JD's authorization of the frozen protocol.
Compiler: cc (Ubuntu 13.3.0), C17, -O2 -Wall -Wextra, zero
warnings. Pure C, standard library plus libm only.

## Gate language, stated plainly

This is G2D-0 plumbing prep only. PASS in this report means the
plumbing works as specified: geometry, parity, ordering,
clipping, accounting and interface discipline. It is NOT
perceptual evidence. No experiment arm was run: D0 to D10 are
NOT RUN. No training, no fusion, no history, no event recorder.
No existing behavior changed (proof below). The G2D pilot and
its frozen protocol await JD's explicit authorization, and the
G2.1 report freezes first.

**G2D-0 plumbing verdict: PASS** (fixtures green, budgets
verified, non-interference proven). Everything beyond plumbing
is NOT RUN.

## What was built

New files:

- `src/retina_geom.h` / `src/retina_geom.c` ... the geometry
  layer. A `jp_site` carries location (x, y), footprint extents
  along a footprint axis, and an integer cell identity. Three
  independent function families, per addendum section 3:
  - Location: `jp_sites_polar` (canonical polar set; the legacy
    lattice twist stays available as dir = +/-1, and dir = 0 is
    the fixed lattice), `jp_sites_uniform` (the legacy uniform
    construction), `jp_sites_checker_candidates` (Cartesian
    candidate lattice: integer pixels within radius R of the
    gaze, parity `((x + y) & 1)` in integer image coordinates).
  - Footprint: extents travel with each site; the sampling core
    applies the legacy fixed quadrature over (extent along the
    site's axis, extent along its in-plane perpendicular).
  - Arrival order: `jp_order_identity`, `jp_order_center_out`,
    `jp_order_square_spiral`, `jp_order_lines_center_out`, and
    `jp_order_spiral_legacy` (the legacy spiral scan, preserved).
    Orders are permutations of a set; they never alter
    coordinates. `jp_sites_select` takes a budgeted prefix of an
    ordered set, optionally filtered by parity, and never
    creates sites.
  - Sampling: `jp_retina_sample_sites` reads the RGB raster
    through the one shared quadrature core, optionally feeding a
    read ledger. `jp_retina_sample_branch` samples one branch of
    a dual condition: polar split half, checkerboard parity
    class, or uniform partition part.
- `src/readledger.h` / `src/readledger.c` ... the budget/read
  ledger as a sensor-side accounting module. It records, per
  branch: nominal tokens, valid tokens, quadrature taps, actual
  source-pixel references (4 per bilinear tap, with
  multiplicity), unique effective source pixels, repeated
  references (refs minus unique: cached and repeated reads
  accounted separately), and footprint area over valid tokens.
  `jp_ledger_overlap` intersects two branches' unique-pixel
  sets. The ledger observes tap coordinates only; it cannot see
  scene state and never feeds back into sampling.
- `tests/test_g2d.c` ... the G2D-0 fixture suite, wired into
  `make test` as `build/test_jepa_g2d`.

Changed files:

- `src/retina.c` ... the legacy entry points (`jp_retina_sample`,
  `jp_retina_sample_split`, mode names, output free) reimplemented
  on the geometry layer: location builders, the shared sampling
  core and the legacy spiral order moved to `retina_geom.c`.
  Arithmetic is unchanged; byte-identity is proven below.
- `Makefile` ... one additional test binary, following the
  existing pattern.
- `docs/G2D-DUAL-GEOMETRY-BRIEF-2026-12-16.md` ... the filed
  addendum (see interpretation 7).

Square-spiral order, as implemented and fixtured: the walk is
over integer cells, centered on the integer anchor nearest the
gaze; the anchor cell is emitted first if eligible; the walk
goes left, up, right, down with segment lengths 1,1,2,2,3,3,...
(image coordinates, up is decreasing y); only eligible sites are
emitted, coordinates never change; for the opposite parity the
first valid site need not be the center (fixtured: parity 1 on a
5x5 lattice starts at (1,2), not the center). Odd/even
dimensions, an anchor outside the image and an empty eligible
set are all handled and fixtured.

Line-by-line order, as implemented and fixtured: rows by
increasing distance from the anchor row, the row above before
the row below at equal distance; within a row, columns by
increasing distance from the anchor column, left before right
at equal distance. That tie-break is the documented one.

Uniform dual partition: the uniform set is ordered center-out
and assigned alternately to the two parts, so both parts
interleave over the whole support and their counts differ by at
most one (57 and 56 at smoke geometry).

Dual allocation: dual branches take 65 and 64 tokens against
the canonical 129. The 65 side is the branch holding the
gaze-center site: L for the polar split (as in G1), and the
anchor pixel's parity class for the checkerboard (parity 0 at
the smoke gaze (32,32)).

## Fixture results

Command: `make test` (clean rebuild).

- G1 suite: 16,936 checks, 0 failures (unchanged).
- G2 suite: 206 checks, 0 failures (unchanged).
- G2D suite: **45,629 checks, 0 failures.**

The G2D suite covers, per the G2D-0 gate list in addendum
section 7:

- Canonical budget verification (below).
- Parity disjoint-union for the canonical C split on three
  geometries (64x64 smoke disk, 63x65 odd dimensions at full
  cover, 64x63 corner gaze): the parity classes are disjoint,
  duplicate-free, and their union is exactly the candidate set;
  every candidate's parity equals `((x + y) & 1)`.
- Square-spiral and line-by-line orders against hand-computed
  5x5 sequences (all 25 positions, both orders), plus bijection
  checks on an even-dimension 6x6 lattice.
- The same eligible set under both orders: identical sets, and
  identical per-site sample values matched by coordinates.
- Fixed-lattice permutation: the fixed (dir = 0) polar set under
  identity vs center-out order... same sample values per site,
  arrival order a genuine permutation. This is the order-only
  control path the G1 report flagged for the original G3
  campaign, now plumbed.
- Center/gaze edge cases: corner gaze with taps = 1 returning
  exact source pixels; gaze outside the image with the disk
  still overlapping (candidates clipped to the image, never
  wrapped); gaze far outside (empty eligible set; orders and
  branch sampling return zero tokens without manufacturing
  samples).
- Clipping with no wrap: every sampled coordinate of every new
  sampler lies inside the image; taps = 1 values equal the exact
  source pixels at the integer sites.
- Dual checker allocation: 65 (parity 0, first arrival is the
  gaze center under the spiral walk) and 64 (parity 1), sets
  disjoint, parities correct for every token.
- Uniform balanced partition: counts differ by at most one,
  disjoint, union exactly the uniform set.
- Read-ledger unit fixtures: a corner tap at (63,63) records 1
  tap, 4 references, 1 unique pixel, 3 repeated references
  (edge clamping made visible in the accounting, as the
  addendum requires); footprint area accumulates for valid
  tokens only; overlap of two hand-fed ledgers is exact.
- Mixed S/C overlap and read accounting on a known scene
  (rendered scene, seed 20261216, frame 0): polar-split L with
  ledger vs checkerboard parity 1 at budget 64. Ledger taps
  equal the sampler's own pixel_reads for both branches. The
  branch overlap computed by `jp_ledger_overlap` equals a
  brute-force per-pixel intersection count done independently
  in the test. Measured: S(L) 585 taps, 1,117 unique pixels;
  C 576 taps, 175 unique pixels; **overlap 171 unique pixels**
  (mixed sets are not disjoint, now measured rather than
  assumed).
- RGB-only interface discipline: the new samplers take only the
  RGB raster and declared parameters. Fixture: outputs are
  byte-identical across repeated calls while an unrelated
  stand-in "truth" buffer in the same process changes value.
  The sampling signatures have no parameter that could carry
  depth, segmentation, IDs, future frames, object state or
  renderer internals, and the G1 leakage suite passes unchanged.

## Budget ledger verification against the canonical numbers

The addendum says: start from the G1 canonical budget of 129
nominal tokens and 1,161 quadrature taps, allocate 65+64 for
dual arms, and verify against the actual implementation.
Verified, no discrepancy found:

| Quantity | Addendum / G1 | Measured here |
|---|---|---|
| Canonical tokens | 129 | 129 |
| Canonical taps (taps = 3) | 1,161 | 1,161 |
| Split L / R tokens | 65 / 64 | 65 / 64 |
| Split L / R taps | 585 / 576 (G1) | 585 / 576 |

Full canonical radial ledger at smoke geometry: nominal 129,
valid 129, taps 1,161, source references 4,644, **unique
effective source pixels 1,485**, repeated references 3,159,
footprint area 2,805.56 px^2. The gap between 1,161 taps and
1,485 unique pixels (against 4,644 references) is exactly why
the addendum forbids equating taps with unique pixels; the
ledger now reports all three numbers separately for every
branch.

Checkerboard eligible classes at smoke geometry (R = 30, gaze
(32,32)): 2,821 candidates... 1,425 parity 0 and 1,396 parity 1.
The dual budgets (65/64) are therefore selections from much
larger eligible classes; see interpretation 3.

One measured contrast the pilot charter should see: at nearly
equal tap counts (585 vs 576), the polar half touches 1,117
unique source pixels with footprint area 1,402.89 px^2, while
the checkerboard branch touches 175 unique pixels with
footprint area 64.00 px^2. That is the footprint decision in
interpretation 2, made visible by the ledger. It is plumbing
data, not a quality judgment.

## Proof of non-interference

Baseline was captured on the unmodified branch base (2ea6ca0f)
before any edit, and the full set was re-run on the finished
tree:

- `make test` before: G1 16,936 checks, 0 failures; G2 206
  checks, 0 failures. After: identical counts, 0 failures (plus
  the new G2D suite).
- `make b1smoke` before and after: B1 SMOKE: PASS, unchanged
  numbers.
- `make smoke` artifacts before and after: SHA-256 compared
  over all 402 generated files (dataset packets, manifests,
  retina views, coverage and mask images, stats)... **every
  file byte-identical**, including all radial and spiral
  outputs on the smoke config. (Two tracked `.gitkeep`
  placeholders are not generated files and are excluded from
  the count; they are untouched.)
- Inside the G2D suite itself: the sites path reproduces the
  legacy radial output byte-for-byte, and the polar branch
  sampler reproduces the legacy complementary split halves
  byte-for-byte, both checked with memcmp over every output
  array.

## Interpretations (where the spec met the real code)

1. **Checkerboard support.** The addendum says the candidate
   lattice is "centered on the gaze" without pinning a support.
   Reading taken: candidates are the integer pixels within
   radius R of the gaze, the same disk support the polar and
   uniform modes use, so supports are comparable across
   geometries. The alternative (the whole image) would make the
   checkerboard's support silently larger than every other
   arm's.
2. **Checkerboard footprint.** The addendum does not pin C's
   footprint. Reading taken: the 1x1 pixel cell, sampled with
   the same taps policy as the polar modes (taps = 3 quadrature
   inside the cell, every tap ledgered). No samples are created
   at excluded sites, and no interpolation reaches outside the
   declared cell except the bilinear corner reads at tap
   positions inside it, which the ledger counts as references.
   Consequence, measured above: C's unique-pixel access per tap
   is far smaller than the polar modes'. Whether that is the
   intended comparison, or whether C should carry a declared
   wider footprint with its reads counted, is a protocol
   decision for the pilot charter, not something prep should
   silently settle.
3. **Budget selection rule.** "Retain the requested parity"
   plus a 65/64 token budget implies selecting from the
   eligible class, which is much larger than the budget.
   Reading taken: selection walks the branch's arrival order
   (square-spiral by default in the fixtures) and takes the
   first `budget` eligible sites... a center-out prefix. The
   eligible set itself is order-independent and is what the
   disjoint-union fixtures pin down.
4. **The 65 side.** Assigned to the branch holding the
   gaze-center site (polar L; the anchor parity for C), matching
   G1's 65/64 split.
5. **Square-spiral anchor.** The integer pixel nearest the gaze
   (round half away from zero). With a fractional gaze the walk
   needs an integer anchor; the choice is documented in the
   header and exercised by the even-dimension fixture (gaze
   (2.5, 2.0)).
6. **Uniform partition rule.** "Balanced partition" is not
   pinned by the addendum. Reading taken: alternating assignment
   in center-out order (balanced counts, interleaved coverage).
   A contiguous half-split would also be "balanced" in count
   but not in coverage.
7. **Filed brief.** The addendum is filed verbatim, including
   its own punctuation, under a registrar filing note that
   states its proposed status. The house no-em-dash rule governs
   documents the crews author (this report and the new code
   comments comply); a verbatim filing preserves the exact text
   a future charter will cite.
8. **Polar branch path.** `JP_BRANCH_POLAR_SPLIT` samples the
   half through the new sites path rather than by calling the
   legacy split function, keeping one sampling core. The
   fixtures prove the outputs byte-identical to the legacy
   split, so the choice is invisible to consumers.

## Open items for the pilot charter

- JD's authorization of the frozen G2D protocol is pending;
  G2.1's report freezes first. Arms D0 to D10 remain NOT RUN
  and G3 remains closed.
- The checkerboard footprint decision (interpretation 2) must
  be frozen by the charter: 1x1 pixel cell as plumbed, or a
  declared wider footprint with counted reads. The ledger
  supports either; the comparison's fairness depends on the
  choice being explicit.
- The frozen arrival order for main G2D (the addendum requires
  one frozen order; both candidate orders are plumbed and
  fixtured).
- Pilot-tier geometry (128x128, reference retina parameters)
  should re-run these fixtures when the charter freezes pilot
  configs; the plumbing is size-independent, but the budget
  prefixes and eligible-class sizes at pilot scale are not yet
  measured.
- Event records, temporal history (K frames), and fusion are
  later gates' work and were correctly out of scope here. The
  branch spec and the read ledger are the interface they will
  consume; the addendum's `pch_retina_event` sketch was noted
  but not implemented, since nothing at G2D-0 may carry
  latents yet.
- Merge note for the registrar: this branch's base (2ea6ca0f)
  predates the G2.1 test binary on main. When the branch is
  eventually merged, the Makefile `test` target will carry both
  `test_jepa_g21` and `test_jepa_g2d`; the two additions are in
  adjacent lines and should reconcile trivially, but they will
  not auto-merge silently.

## Reproduce

```bash
git checkout g2d/sensor-prep
make test     # G1 16,936 + G2 206 + G2D 45,629 checks, 0 failures
make smoke    # artifacts byte-identical to the 2ea6ca0f baseline
make b1smoke  # B1 SMOKE: PASS
```

## Commits

- Filed addendum plus sensor plumbing (geometry layer, read
  ledger, legacy refactor, fixtures, Makefile): committed on
  `g2d/sensor-prep`, authored as Elfie (registrar).
- This report: committed on the same branch. The branch is
  pushed to origin for review; main is untouched.
