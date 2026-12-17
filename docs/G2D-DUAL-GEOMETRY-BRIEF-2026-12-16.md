<!-- Filed copy. Registrar filing note (2026-12-16): this addendum is
PROPOSED and PENDING JD authorization of the frozen protocol. It is
filed verbatim from the handoff document so the pilot charter, if
authorized, cites the exact text JD and Gizmo produced. Only
sensor fixtures and interface preparation that cannot alter G2.1
are permitted under it at this time (gate G2D-0). Arms D0 to D10
are NOT RUN. G3 remains closed. -->

# JEPA-PCH — Dual-Geometry Retina Experimental Addendum (G2D)

**Date:** December 16, 2026  
**Project:** Wet Wafer Works / `wetwaferworks/jepa-pch`  
**Prepared for:** JD Rittenhouse, E.L.F.I.E. (Elfie), and the implementation and verification crews  
**Authors/concept:** JD — dual spiral/checkerboard sensory geometry and temporal-spatial memory preceding metacognate fusion; Gizmo — comparison design, interface and verification protocol.  
**Status:** Proposed, pending JD's authorization of the frozen protocol. C17 native, MIT, standalone JEPA-PCH repository. No LithoLattice/PCHIE production integration.

## 1. Mandate and relationship to existing gates

G2 was reported INCONCLUSIVE at commit `2ea6ca0f`: strong latent prediction, but no meaningful frozen depth-probe advantage over randomized encoders. This is a reported result, not an independent audit of that commit. G2.1 has been handed to Elfie to diagnose the representation using context versus predictor latents, matched seeds and an additional identity probe. Preserve those tests and their gate unchanged.

JD proposes a second experimental architecture: simultaneous complementary geometric modalities, one radial/spiral and one Cartesian/checkerboard, independently encoded by left/right JEPAs; their temporal-spatial histories remain distinguishable until learned fusion by the metacognate. Test this before the formal original G3 campaign.

Name this bounded branch **G2D**, not G3 PASS and not a replacement for G2.1. Sensor fixtures and interface preparation may proceed in parallel if they cannot alter G2.1. Freeze the G2.1 report first. If G2 remains inconclusive, JD may authorize G2D as a diagnostic exception; any positive result must be independently reproduced and must satisfy a meaningful learned spatial probe before G3 can be opened. No silent gate bypass.

**Question:** Does heterogeneous sampling geometry combined with independent temporal encoding improve geometric prediction over homogeneous dual encoders, at matched input and compute budgets?

**Priority:** Depth, then relative depth, occlusion/reappearance and object permanence. This is not a test of consciousness, subjective experience or general intelligence.

## 2. The approved conceptual shape

```text
                   SAME CALIBRATED FRAME(S)
                     /                  \
       spiral / polar samples       Cartesian checkerboard
                |                              |
          LEFT JEPA                       RIGHT JEPA
      context + predictor             context + predictor
                |                              |
      immutable local history        immutable local history
                \                             /
             TEMPORAL-SPATIAL MEMORY (shared coordinates)
          [L latent timeline]       [R latent timeline]
                          |
              METACOGNATE / learned fusion
                          |
              common spatial query representation
          depth | relative depth | occupancy | identity
```

A second camera or motion stream is a later controlled condition, not implicit in the diagram. In the initial variant both branches observe the same underlying raster at the same time. Two sampling patterns are not two viewpoints; monocular ambiguities remain. The objective is to discover whether the representation is more useful, not to assume that it is.

## 3. Sensor geometry contract

Implement independent functions for **sample location**, **footprint** and **arrival order**. The earlier radial implementation couples lattice twist and ordering; preserve it for compatibility but expose the fixed-lattice control already identified for the original G3 campaign.

- **S (spiral/radial):** existing canonical log/radial or foveated site set. Keep gaze, radii, valid flags, source filtering and footprint documented. Use a deterministic center-out ordering; do not introduce a new twist in the first comparison.
- **C (Cartesian checkerboard):** canonical Cartesian candidate lattice, parity `((x + y) & 1)` in integer image coordinates, centered on the gaze location. Retain the requested parity, without creating samples at excluded sites by interpolation unless footprint accounting explicitly includes those contributions. Respect clipping. In the mixed variant one branch receives spiral sites and the other one checkerboard parity subset. Mixed sets are not automatically disjoint or exhaustive; measure their overlap and coverage.
- **Square spiral arrival order:** center first if it is a valid selected parity; walk left, up, right, down with segment lengths 1,1,2,2,3,3,...; emit eligible sites only, never change their coordinates. For the opposite parity the first valid site need not be the center. Stop at the declared bounds/budget; handle odd/even dimensions and gaze outside the image explicitly.
- **Line-by-line arrival order:** center-out row/column sweeps, documented tie-break for equidistant rows and columns. Test the same eligible set under both square-spiral and row order, not distinct hidden samples. Main G2D uses a frozen order; order-only effects are secondary.
- **U (uniform):** evenly distributed Cartesian samples, with balanced partition for dual conditions.

No sensor may access depth, segmentation, IDs, future frames, object state or renderer internals as an input. Pose is a separate declared metadata condition, identical across arms. Use canonical pixel center coordinates normalized identically across branches. Include sample footprint, validity, timestamp, gaze and camera intrinsics/extrinsics where allowed. Hidden labels live solely in the offline probe/evaluator.

Use the same RGB filtering policy for comparable arms, or measure the radial footprint advantage separately. On thin patterns and occluders, sample aliasing is a legitimate failure mode. Do not let antialiasing acquire an uncounted wider field of view.

### Budget ledger

Start with the G1 canonical budget of 129 nominal tokens and its reported 1,161 quadrature taps (verify against the actual implementation). Allocate 65+64 tokens for dual arms. Do not equate bilinear taps to unique source pixels. Log nominal and valid tokens, quadrature taps, actual source-pixel references and unique effective source pixels, overlap between branches, footprint area, total parameters, training/inference MACs, runtime and peak RSS. Account for cached and repeated reads separately. A strict match means equal nominal tokens and matched declared effective sensory access; adjust sampler density/footprint by protocol, never using test results. If budgets cannot be matched, label the comparison approximate and report performance-versus-budget curves. Aim for within 10% total model compute/parameters where practical and report residuals. No claim of strict match when it fails.

## 4. Native learning and memory

Reuse accepted C17 transformer, cross-attention predictor, EMA teacher, data loader and optimizer. Keep independent parameters, RNG states and EMA teachers for L and R. No raw input crossover or shared trainable state between encoders in the initial condition. Apply the same masked-context/target policy and train schedule. In separate latent spaces, even identically sized vectors need not share meaning; never add or average their components as though aligned.

Recommended records (names illustrative, actual ABI follows existing repo):

```c
/* Fixed-width IDs, canonical encoding at serialization time. */
typedef struct {
    uint64_t scene_id, frame_id, timestamp_ticks;
    uint32_t view_id, geometry_id, branch_id, model_version;
    uint32_t token_count, latent_dim;
    /* separate immutable arrays: float latent[N][D],
       float uv[N][2], footprint[N], validity[N],
       pose/calibration reference, source-read ledger */
} pch_retina_event;
```

Each history is an append-only fixed-size ring of frame records, indexed by scene, frame, view and branch. Initially use K=4 frames; use K=1 as the no-history control and K=8 only after profiling. Same K and capacity for matched arms. Preserve order/timestamps, frame masks and calibration; clear at scene boundaries; never carry information between data splits. Reject future frames, stale versions, wrong dimensions, invalid coordinates and nonfinite latent values. No writable shared latent pointers across branch boundaries. Hash immutable commits and store teacher/checkpoint identifiers. Use deterministic phase boundaries for publication; no requirement to rewrite the engine scheduler.

Begin with frozen JEPA context and predictor features separately, and a small trained fusion head. Then test joint integration only as a distinct secondary experiment. The metacognate's first implementation may be a small cross-attention module using common query coordinates and branch embeddings, not a frontier language model. Supply optional pose metadata equally. Learn independent L/R projections, include valid/age masks, and return a common query latent. A simple concatenation + linear head is the matched fusion baseline. Maintain branch provenance and attention diagnostics; attention weights alone do not establish a causal contribution.

Do not train geometric labels into the encoder or fusion objective for the primary unsupervised representation experiment. Use common held-out target latents with frozen reference teacher/coordinate contract (original brief §6), so final prediction targets remain comparable across geometries. Initial independent representation probes may be trained on labels only with the encoder frozen. A supervised spatial fusion head can be a clearly labeled downstream experiment, with equivalent label access for all conditions. Do not conflate its accuracy with unsupervised learned geometry.

## 5. Staged experiment matrix

| ID | Left / single | Right | History | Purpose |
|---|---|---|---|---|
| D0 | U | — | K=1 | Original single reference; reuse only if protocol matches |
| D1 | S | — | K=1 | Spiral-only full-budget sensor |
| D2 | C | — | K=1 | Checkerboard-only full-budget sensor |
| D3 | S | S | K=1 | Matched homogeneous dual spiral partition |
| D4 | C | C | K=1 | Matched homogeneous dual checkerboard partition |
| D5 | S | C | K=1 | Mixed geometry, simultaneous observations |
| D6 | S | S | K=4 | Spiral dual temporal control |
| D7 | C | C | K=4 | Checkerboard dual temporal control |
| D8 | S | C | K=4 | JD's proposed complete architecture |
| D9 | C | S | K=4 | Hemisphere swap; rule out left/right implementation bias |
| D10 | U | U | K=4 | Uniform dual temporal control |

Single arms use the entire N-token budget and width/depth chosen to match complete dual parameter/MAC budget as closely as practical. Their C mode samples N sites from eligible parity locations; it is not half the budget. All dual homogeneous arms use deterministic complementary partitions rather than two uncontrolled identical views; all mixed arms have the same total allowance, with overlap explicitly logged. Predeclare a mirrored parity or paired parity control for C. If strict equal-coverage matching is impossible, include an exact canonical-source-set variant (same positions assigned differently) to distinguish diversity from additional observed information.

Run D3–D5 first at smoke after sensor fixtures, then D6–D8; run D0–D2, D9–D10 at pilot before claiming superiority. If resources are tight, publish NOT RUN and no confirmatory claim. Hold all common query masks, data splits, optimizer steps, head architecture, latent dimensions and seed policy fixed unless a specific budget match requires documented changes.

Additional controls on D8 (and matched relevant baseline):

1. Freeze trained encoders vs identically sized random encoders; train equivalent probes.
2. Metadata-only, constant on train, and raw sampled RGB + coordinates probe. Include a temporal persistence prediction baseline.
3. K=1 vs K=4 with matched query/frame exposure; K=4 shuffled history within scene, time-matched unrelated scene history, and correct history. Causal masks and same available frames; no future lookahead. Compare compute separately if history changes the cost.
4. Learned fusion vs concatenate/linear; branch removal, branch replacement with matched-budget redundant observations, branch swap and zero/mask branch with trained missingness control. These show whether both views contribute rather than just a larger head.
5. Fixed-lattice order reversal/permutation; if full-frame bidirectional prediction with no order-specific encoding, expect equivalent outputs within declared numerical tolerance. For progressive prefixes compare accuracy at equal valid observation budgets.
6. Higher-budget D8 only after matched-budget runs. Report added reads, cost and quality separately; increased compute is not architectural evidence.

## 6. Data and metrics

Start with existing G2 datasets and fixed seeds to isolate architectural changes. For pilot depth, ensure scenes contain genuinely varied depths/scale, overlapping foreground objects, independently varied colors, shapes, positions, camera motion and occluders. Freeze new generation configs separately; run all compared arms on identical manifests. Split by entire scenes or scene families; no adjacent frames across splits. Verify scene IDs, hashes and renderer geometry before training. Preserve held-out OOD sets (unseen shapes/layouts/occluder paths) and separate validation selection from test scoring.

**Primary endpoint:** normalized depth MAE on a common query mask defined independently of observed sites; freeze scene aggregation and foreground/background validity rules. Report absolute depth MAE in scene units, too. Separate observed from masked/unobserved queries and depth ranges. Depth probe uses identical train-only fitting, held-out validation/test and architecture/optimization across models.

**Key secondary endpoints:**
- Relative depth ordering accuracy of object pairs, excluding ties with a fixed tolerance; compare position-only and raw/cue baselines.
- Occlusion: mask an object for 1–3 frames using a real foreground occluder. Evaluate depth/position or occupancy of the hidden object at registered queries and forecast reappearance. Compare persistence and wrong-history controls.
- Object permanence: track the same object through occlusion, assess reidentification/location at reappearance and occupancy in the occluded interval. Use scene-local correspondence or object classes consistent across splits; never ask for arbitrary globally unique renderer IDs unseen in training. Include moving objects, disappearances, look-alikes, and uncertainty under ambiguity. Do not claim object permanence from static segmentation alone.
- Visible occupancy IoU, held-out 3D occupancy only where coordinate/visibility supervision is valid, object class/identity probe, and nuisance robustness.
- JEPA test loss, target variance, per-dimension spread, effective rank, EMA teacher hash before/after evaluation, numerical pathologies.
- Quality per observed pixel/tap, per model parameter/MAC, and latency/peak RSS (median and tail, named hardware).

A low latent loss or high relative baseline improvement is diagnostic only; use comparable targets and compute baseline on training data and score on held-out data. Raw image geometry may already make random features predictive; compare learned versus random and metadata controls separately. If the probe is weak, analyze representation and probe capacity using a predefined sensitivity study, not a post-hoc rescue.

## 7. Gate and evidence policy

**G2D-0 — sensor plumbing:** even/odd dimensions, parity disjoint union for canonical C split, center/gaze edge, clipping/no wrap, fixed lattice permutation, mixed overlap and read accounting, exact known scene correspondences. Causal history, reset, no label leakage, branch isolation, finite differences for new trainable paths, immutable commit hashes, checkpoint/resume, deterministic repeated run on same build. PASS is plumbing, not perceptual evidence.

**G2D-1 — diagnostic pilot:** smoke then 3 matched training seeds (e.g. 101/202/303, freeze before training); deterministic scene manifests shared across arms. Report all runs including deaths, divergence, incomplete and null results. Use frozen validation criteria; hold test set sealed until selection. Distinguish scene uncertainty from run-to-run uncertainty.

**G2D-2 — confirmatory candidate:** require learned frozen representations beat matched random and metadata controls, and D8 beat both D6 and D7 (and report D10). D8 vs D5 tests memory, D8 vs D9 tests symmetry. Depth is primary; report the other metrics regardless of result. Proposed practical margin, subject to JD's approval before any confirmatory run: >=5% relative normalized depth MAE reduction versus each of D6/D7, with no >0.01 occupancy IoU loss and no unexplained budget advantage. For occupancy use the applicable fixed-mask target, declare NOT RUN if unavailable and do not claim full gate. Report absolute differences and paired scene bootstrap (2,000 draws per seed), individual seed results and uncertainty across independent seeds; five seeds preferred for confirmation. Require consistent effects and confidence intervals supporting improvement (and practical margin for a definitive pass); do not use pixel counts as independent replicates. Freeze multiplicity handling for both comparisons (e.g. paired bootstrap intervals at 97.5% each for familywise 95% coverage). If the sample cannot support the claim, INCONCLUSIVE rather than adjusting the margin. A practically negative result with suitable uncertainty is FAIL for that hypothesis; equivalence requires a predeclared equivalence test and adequate power. Otherwise INCONCLUSIVE. No statistical pass at smoke.

G2D can reveal the mixed architecture is useful, redundant, harmful, or useful only for particular tasks/budgets. Any of these is an acceptable scientific result. A negative primary depth result with promising occlusion is exploratory evidence, not a depth PASS.

## 8. Optional stereo/temporal geometry extension (separate authorization)

If depth remains ambiguous, compare same-frame S/C versus two calibrated displaced views, and consecutive moving-camera frames. Keep total sampling/compute budget matched and use common timestamps and known camera pose where declared. Use renderer calibration fixtures, correspondence and baseline-dependent uncertainty, visibility masks, and varied object sizes/lighting. Do not silently supply privileged pose or metric depth as input. True stereo/temporal parallax can offer new geometric information beyond one frame's complementary samples; treat that information source as an independent experimental factor. Do not credit the sampling geometry for an advantage caused solely by a second viewpoint.

## 9. Deliverables and suggested execution

- Freeze charter/config, original G2.1 results, seeds, split hashes and budgets before pilot.
- Implement sensor-only geometry/order and event recorder; ship evidence overlays, sensor read ledger, fixtures and smoke test.
- Implement independent history and fusion using existing C17 primitives; profile K=1 and K=4, abort cleanly on declared hardware/RSS limits.
- Execute pilot matrix and controls; publish one per-arm table, per-seed CSV, depth error maps, occlusion sequences, coverage and cost curves, teacher hashes, train/val/test manifests, failed-run inventory and exact reproducible build/run commands.
- Submit one G2D disposition report to JD and Gizmo: PASS / FAIL / INCONCLUSIVE / NOT RUN per claim and gate, no hidden modifications to G2.1. Commit source, fixed configs and compact evidence in the existing MIT repo; large disposable artifacts need not enter Git.
- G3 remains closed until JD explicitly rules after reviewing the complete evidence.

**Final objective:** not merely to make the predictor's loss smaller, but to establish whether distinct retinal geometries and causally retained temporal histories improve actual spatial competence under controlled resource budgets.

**No recommendation outranks reproducible evidence.**
