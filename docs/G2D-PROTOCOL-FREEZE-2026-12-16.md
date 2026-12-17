# JEPA-PCH G2D Protocol Freeze

Date: 2026-12-16 (America/New_York)
Branch: `g2d/pilot`, cut from `g2d/sensor-prep` tip be084b6.
Charter documents: docs/G2D-DUAL-GEOMETRY-BRIEF-2026-12-16.md
(the addendum), docs/G2D-0-PREP-REPORT-2026-12-16.md (the
plumbing this protocol builds on), docs/BRIEF.md,
docs/G2-REPORT-2026-12-16.md.

Authorization: JD, 2026-12-16 23:22 EST... "go ahead with the
G 2.1 and G 2D tries. See what we come up with." The G2D-2
confirmatory margin below was approved by JD as proposed,
earlier the same evening. This document is committed BEFORE any
G2D training run. Nothing in it may be revised after results
exist; corrections require a new dated freeze document that
states what changed and why, committed before the affected runs.

## Sequencing gate (addendum section 1)

No G2D campaign training run starts until the G2.1 report
(docs/G2.1-REPORT-2026-12-16.md) is committed on main in
~/workspace/jepa-pch. Implementation and fixture work are not
training runs. The G2.1 freeze commit observed by this crew will
be recorded in the G2D report. The G2 criterion and G2.1's work
are untouched by this campaign. G3 remains CLOSED.

## Confirmatory margin (G2D-2, as approved by JD)

The confirmatory claim is about arm D8 (mixed geometry, K=4)
against the two homogeneous temporal controls D6 (S/S, K=4) and
D7 (C/C, K=4), on the primary endpoint (normalized depth MAE,
below):

- D8 must show at least 5% relative normalized depth MAE
  reduction versus EACH of D6 and D7.
- D8 must lose no more than 0.01 occupancy IoU versus each of
  D6 and D7.
- There must be no unexplained budget advantage (budget section
  below; residuals are reported, and a residual that favors D8
  beyond the declared match voids the claim until explained).
- Uncertainty: paired scene-level bootstrap, 2,000 draws per
  seed, percentile intervals at 97.5% for each of the two
  comparisons (familywise 95% coverage across the pair).
- Seeds: five preferred for confirmation; the pilot tier runs
  the three frozen seeds 101, 202, 303. Seed-level results are
  reported individually, never pooled into fictitious
  independent runs.
- If the sample cannot support the claim, the verdict is
  INCONCLUSIVE. The margin is never adjusted after the fact.
- A practically negative result with suitable uncertainty is
  FAIL for the hypothesis. Equivalence claims require a
  predeclared equivalence test; none is declared here, so
  equivalence will not be claimed.
- No statistical pass at smoke. Smoke-tier numbers are
  diagnostics only.

Disposition rule for the confirmatory claim, frozen: PASS
requires the point estimate of relative reduction to meet the
5% margin against both D6 and D7, both bootstrap intervals to
exclude zero in D8's favor, the occupancy guardrail to hold,
the budget guardrail to hold, and the learned representation to
beat the matched random-encoder and metadata controls (addendum
section 5 controls). FAIL requires an interval that excludes
zero against D8 (D8 worse) on either comparison. Anything else
is INCONCLUSIVE.

## Frozen sensor choices

- Checkerboard footprint: the 1x1 pixel cell, as plumbed at
  G2D-0 (prep report interpretation 2), sampled with the tier's
  taps policy, every read ledgered. The ledger keeps the
  alternative (a wider declared footprint) measurable, but it is
  not used in this campaign.
- Frozen arrival order for main G2D: square-spiral. The
  line-by-line order is the secondary order control (addendum
  section 5, control 5).
- Polar branches use the fixed (dir = 0) lattice and the
  canonical complementary split rule ((annulus + sector) even
  goes to L, the center token goes to L), as plumbed at G2D-0.
- No sensor reads anything but the RGB raster and declared
  metadata. Ground truth lives on the evaluation side only
  (G1/G2 leakage discipline, unchanged).

## Budgets

Nominal token budgets are the tier's canonical complementary
split, per the G2D-0 ledger principle. Clarification, recorded
at freeze time: the G2D-0 ledger numbers (129 nominal tokens,
65 + 64 dual split, 1,161 quadrature taps) are the SMOKE tier's
geometry (retina 8x16). The pilot tier's retina is 12x24
(configs/pilot_g2.conf), so its canonical set is 289 tokens and
the dual split is 145 + 144. The principle frozen here is the
complementary split of the tier's canonical set with the
center-holding branch taking the extra token; the numbers scale
with the tier exactly as the G1/G2 budgets did.

- Dual arms: total nominal tokens = the tier's canonical count,
  split as above. Single arms: the full canonical count.
- Every arm reports, per branch and in total: nominal tokens,
  valid tokens, quadrature taps, source-pixel references,
  unique effective source pixels, repeated references,
  footprint area, and (for dual arms) the unique-pixel overlap
  between branches. Taps are never equated with unique pixels.
- Parameters and training/inference MAC estimates are reported
  per arm. D6, D7, D8, D9, D10 are parameter-matched by
  construction (two branches of identical architecture plus the
  same fusion). Single arms keep one branch's architecture over
  the full token budget; their parameter residual (about half
  the dual total) and MAC residual are reported, and NO claim in
  this campaign rests on a single-vs-dual comparison (addendum
  section 5 permits reporting the residual rather than claiming
  a strict match; the confirmatory comparison is dual-vs-dual).

## Data

- Datasets: the G2 datasets, generated from configs/smoke.conf
  (smoke tier) and configs/pilot_g2.conf (pilot tier), scene
  split seed 20261216, manifests shared by every arm. Splits:
  train and validation. The test split stays SEALED at this
  gate (as at G2); test evaluation is NOT RUN.
- Scenes are the G1 generator's (1 to 5 objects, spheres and
  boxes, camera trajectory over 8 frames). No new generation
  config is introduced by this campaign.

## Models and training (frozen)

- A branch is a complete G2-protocol JEPA: transformer encoder
  (2 layers, 4 heads), canonical-query cross-attention predictor
  (2 layers, 4 heads), own EMA teacher (tau 0.99, stop-gradient),
  trained on (frame t to t+1) pairs of its own branch samples
  against its own teacher's pooled targets at the canonical
  query grid (Q = 64, 8x8). AdamW lr 3e-4, weight decay 0.05 on
  matrices only, gradient clip 1.0. Steps: 8,000 at smoke,
  2,000 at pilot (the G2 budgets, unchanged).
- Branches are trained ONCE per (branch spec, tier, seed) and
  shared by every arm that uses them, so arms differ only in
  pairing, history and fusion. Branch init seeds derive from the
  training seed by a fixed published rule in the trainer source.
- Branch inventory: S-split L, S-split R, C parity 0, C parity
  1, U part 0, U part 1 (dual branches); S full, C full (parity 0
  class at the full canonical budget, square-spiral order),
  U full (singles). U full is exactly the G2 arm B1 sensor and
  protocol; D0 may cite a G2 B1 run at the same seed and tier
  instead of retraining, with provenance recorded.
- History: per-branch append-only rings of immutable frame
  records (the pch_retina_event discipline of addendum section
  4), capacity K frames, cleared at scene boundaries, never
  carried across splits. K = 1 and K = 4 as the matrix
  specifies. A record carries the branch's per-query predictor
  proposal for its target frame, its pooled context features,
  sample coordinates, validity and the read-ledger summary;
  records are content-hashed at commit.
- Fusion (dual arms): the metacognate is a small cross-attention
  module. Per query, tokens are the branches' proposals for the
  target frame from each of the K context frames, each passed
  through an independent per-branch linear projection and summed
  with a learned branch embedding and a learned age embedding;
  invalid ages are masked. A learned per-cell query attends over
  the (branch, age) tokens; one attention block, MLP, and two
  linear heads predict the two branches' frozen teacher targets
  at the target frame (multi-task latent objective; no geometric
  labels in the fusion objective). The matched baseline is
  concatenation plus linear over the same projected tokens with
  the same heads and objective. Fusion training: branches frozen,
  AdamW with the same defaults, 2,000 steps at both tiers,
  sampler seed derived from the training seed by the same fixed
  rule.
- Random-encoder control: identical branch initializations with
  zero training steps (teachers = initial encoders), fusion
  trained identically on top.
- Missingness-trained variant (for the branch-removal control):
  the D8 learned fusion additionally trained with random
  single-branch dropout (probability 0.15 per branch per sample,
  never both), all else identical.

## Arms (addendum section 5, exact branch specs)

| ID | Left | Right | K | Notes |
|---|---|---|---|---|
| D0 | U full (single) | ... | 1 | = G2 B1 sensor/protocol |
| D1 | S full (single) | ... | 1 | canonical polar set |
| D2 | C parity 0 (single) | ... | 1 | full canonical budget |
| D3 | S-split L | S-split R | 1 | |
| D4 | C parity 0 | C parity 1 | 1 | |
| D5 | S-split L | C parity 1 | 1 | |
| D6 | S-split L | S-split R | 4 | temporal control |
| D7 | C parity 0 | C parity 1 | 4 | temporal control |
| D8 | S-split L | C parity 1 | 4 | JD's proposed architecture |
| D9 | C parity 0 | S-split R | 4 | hemisphere swap |
| D10 | U part 0 | U part 1 | 4 | uniform dual control |

Staging (addendum section 5): D3, D4, D5 at smoke first; then
D6, D7, D8; then D0, D1, D2, D9, D10 at pilot before any
superiority claim. The D8 control battery (addendum section 5,
items 1 to 5) runs at pilot. Item 6 (higher-budget D8) runs only
after the matched-budget campaign, if resources remain. Any
omission is reported NOT RUN, and no claim may depend on it.

## Endpoints (frozen)

Representation probed per arm: single arms, the predictor
output; dual arms, the fused state (learned fusion primary,
concat/linear reported alongside). Probes are the G2 ridge
instrument exactly: features = representation[q] concatenated
with the query center's normalized coordinates, lambda 1e-3,
fit on train, evaluated on validation, identical for every arm.

- Primary: depth. Label per query cell = mean depth of
  non-background pixels in the cell at the target frame (the G2
  rule); the common query mask is the set of labeled cells,
  defined independently of observed sites. MAE in depth units
  and normalized by the train split's label range (the G2
  normalization). Per-scene MAE (pooled over the scene's pairs
  and labeled cells) is the bootstrap unit.
- Strata: observed vs unobserved cells. A cell is observed if at
  least one valid token from either branch (the single branch
  for singles) fell inside it in at least one context frame
  used. Both strata reported; the primary endpoint is the
  pooled mask.
- Secondary: relative depth ordering accuracy over same-frame
  cell pairs with labels differing by more than 0.05 times the
  train depth range (probe predictions compared by sign);
  visible occupancy IoU (label: cell contains any object pixel;
  ridge score thresholded at 0.5, threshold frozen here);
  object-type accuracy (dominant object type per labeled cell,
  sphere vs box, one-vs-rest ridge, argmax); latent losses and
  non-collapse diagnostics per branch; persistence baseline
  (the depth probe's own prediction at the previous target
  frame, scored where both frames are labeled); metadata-only,
  constant and raw-RGB-plus-coordinates probe baselines (the G2
  metadata instrument; raw features = per-cell pooled union RGB
  plus center coordinates).
- Occlusion and object permanence: the frozen depth probe is
  additionally scored on the occluded stratum, defined from
  truth as cells whose dominant visible object at the target
  frame differs from the dominant object at the previous frame
  while that previous object is still visible somewhere in the
  target frame. Hidden-object depth itself is NOT RUN by design:
  truth.bin carries visible surfaces only, and manufacturing
  hidden-object labels would require a dataset change outside
  this freeze. This limitation is declared now, not after
  results.

## Controls on D8 (addendum section 5, items 1 to 5)

1. Frozen trained branches vs identically initialized random
   branches, equivalent probes (above).
2. Metadata-only, train-fitted constant, raw sampled RGB plus
   coordinates probes; temporal persistence baseline (above).
3. K=1 vs K=4 at matched query/frame exposure (D5 vs D8);
   K=4 with age-shuffled history; K=4 with time-matched
   unrelated-scene history (ages from scene s+1, same frames);
   correct history. No future lookahead anywhere.
4. Learned fusion vs concat/linear; branch removal, branch
   replacement with the other branch's matched-budget
   observations, branch swap, and branch zeroing, evaluated on
   both the standard fusion and the missingness-trained variant.
5. Order controls: checker branch sampled under the line-by-line
   order (same eligible set, secondary order) as an arm variant;
   token permutation invariance of the branch encoders measured
   directly (max output deviation under a fixed permutation of
   token arrival order; the encoders carry no sequence-position
   embedding, so the declared tolerance is 1e-4 relative).

## Reporting

Per-arm tables, per-seed results, effect sizes with the frozen
bootstrap intervals, budget ledgers per arm, teacher hashes, a
failed-run inventory (every run preserved, nothing deleted),
exact reproduce commands, and dispositions PASS / FAIL /
INCONCLUSIVE / NOT RUN per claim and per gate, unfavorable
numbers first. A negative primary depth result with promising
secondary endpoints is exploratory evidence, not a depth PASS.

Frozen by: the G2D pilot crew, under JD's authorization of
2026-12-16 23:22 EST, before any G2D training run.
