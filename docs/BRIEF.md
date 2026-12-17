# JEPA-PCH — Experimental Implementation Brief

**Wet Wafer Works · Independent research project**  
**Prepared for:** Elfie (Registrar and implementation lead) and JD (research director)  
**Prepared by:** Gizmo, technical consultant  
**Date:** 2026-12-16 · **Revision:** 0.1 · **Status:** Proposed experiment, not ratified architecture  
**Intended license:** MIT for original project code and documentation; check third-party dependencies and weights individually.

> **Charter:** Determine whether dual, differently sampled artificial retinas feeding isolated JEPA hemispheres can learn a more useful spatial world representation than a conventional, compute-matched visual predictive model, and whether a metacognate improves the use of that representation.

This is a standalone experiment. Do not modify LithoLattice, LithoKraft, Bolt PCHIE, Mjolnir, NanoTensor, or TensorBeing to make it work. Do not require an existing PCHIE binary, inherited model weights, a hosted model API, or a physical robot. JD wants evidence before integration. The final result may be positive, negative, mixed, or inconclusive; all four are legitimate outcomes.

## 1. Executive summary and theory of change

JD proposes that spatial perception should have an engineered geometry before learned visual processing begins. The proposed artificial retina has densely sampled central vision, progressively broader peripheral receptive fields, and two different spiral views of the same observation. Each hemisphere learns latent predictive representations independently. Their reports enter a controlled cross-communication space; a small transformer metacognate evaluates and commits a fused representation. Eventually this may support navigation, visual planning, robotics, or TensorBeing. None of those integrations are Phase 1 requirements.

JEPA (Joint-Embedding Predictive Architecture) predicts a target representation rather than necessarily reconstructing raw pixels. I-JEPA learns contextual prediction of masked image regions [1]; V-JEPA 2 extends latent prediction to video and action-conditioned planning [2]. These are relevant foundations, not proof of JD's proposal. A 2D feature grid or a learned embedding manifold is **not inherently a physically accurate 3D world model**. Retinal sampling establishes sensor geometry; calibrated motion/viewpoint information, predictive objectives and held-out spatial measurements are needed to test whether the resulting representations encode geometry.

### Hypotheses to freeze before running the confirmatory experiment

| ID | Hypothesis | What could falsify it |
|---|---|---|
| H1 | Foveated center-out sampling improves spatial prediction per observed pixel/token under a restricted observation budget. | Uniform sampling equals or beats it on preregistered geometric endpoints. |
| H2 | Complementary, isolated JEPA hemispheres improve generalization or uncertainty handling compared with a single model under matched budget. | The pooled single model performs equally well, or the dual gains disappear when total input or compute is matched. |
| H3 | A controlled transformer metacognate makes better spatial predictions than simple fusion of the same hemisphere reports. | Average/concatenation fusion or confidence selection matches or exceeds the learned arbiter. |
| H4 | Complementary calibrated views or temporal observations improve physical 3D inference beyond same-frame spiral scans. | No improvement on hidden depth, occlusion or novel-view prediction, or performance depends only on nuisance cues. |
| H5 (later) | Learned gaze selection improves the accuracy/latency tradeoff over fixed gaze. | Fixed sampling or a simple saliency heuristic is equally good. |

Neither subjective perception nor consciousness is an experimental endpoint. Neither a low latent loss nor a visually appealing latent map by itself establishes intelligent reasoning. No architecture superiority claim until baselines, repeated runs, and uncertainty are reported.

## 2. System boundary and architecture

```text
                     STANDALONE SYNTHETIC WORLD
               seeded scene + known camera calibration
                               |
                    rendered RGB observations
                               |
       +-----------------------+-----------------------+
       |                                               |
  Retina L: spiral A                            Retina R: spiral B
       |                                               |
  private encoder E_L                            private encoder E_R
  private predictor P_L                          private predictor P_R
       |                                               |
  canonical-query adapter A_L                    canonical-query adapter A_R
       |                                               |
       +------> immutable L/R proposal slots <----------+
                               |
             shared latent space (read-only snapshot)
                               |
             transformer metacognate / commit arbiter
                               |
             fused latent state + uncertainty + validity
                               |
       frozen evaluation probes (depth, occupancy, visibility)

   TRAINING ONLY: held-back RGB target views -> target encoder(s)
   EVALUATION ONLY: scene geometry -> ground truth labels / scoring
```

No direct L-to-R activations, mutable private tensors or alternating writes to a common state during a prediction round. Phase 1 uses one-pass arbitration; a bounded exchange on subsequent rounds is Phase 3. Model weights may be independently initialized; use the same architecture unless the ablation explicitly changes it. The metacognate is a small learned transformer aggregator, **not** a large language model in Phase 1. Its later connection to a traditional LLM can be explored separately.

## 3. Repository and tooling

Suggested repository name: `jepa-pch` (name subject to JD approval). Create local Git repository first; remote creation or publication requires a separate release decision. Initial stack: Python 3.11/3.12, PyTorch, NumPy, pytest, a lightweight offline visualization dependency, standard-library JSON/TOML or pinned YAML parser. No mandatory network downloads at runtime. Prefer a small independent implementation over cloning a production JEPA stack; cite prior work. If using existing code, preserve its license/attribution and ensure redistribution compatibility. MIT does not relicense external assets, weights or code.

```text
jepa-pch/
  LICENSE                       # MIT, copyright holder approved by JD
  README.md                      # setup, one-command smoke, limitations
  pyproject.toml                 # pinned runtime extras and Python version
  configs/                       # smoke, reference, ablation presets
  src/jepa_pch/
    scene.py                     # seeded geometric scene generator
    camera.py                    # exact camera convention / projection
    render.py                    # basic deterministic CPU renderer
    dataset.py                   # split manifests, motion, masks, metadata
    retina.py                    # foveation, spiral index, footprints
    positional.py                # coordinates / ray features
    encoder.py                   # small visual token encoder
    predictor.py                 # masked/context query JEPA predictor
    teacher.py                   # EMA target encoder, checkpoint/freeze
    hemisphere.py                # private state and adapter interfaces
    bus.py                       # immutable typed proposals / commit
    metacognate.py                # compact cross-attention fusion
    losses.py                    # latent objective / diagnostics
    probes.py                    # isolated supervised evaluation heads
    train.py                     # reproducible training CLI
    evaluate.py                  # metrics / bootstrap / paired comparisons
    visualize.py                 # coverage, latent and geometry plots
  tests/                         # geometry, isolation, leakage, determinism
  data/manifests/                 # seeds/configs, not proprietary imagery
  results/                       # ignored large artifacts; small summaries
  docs/                          # architecture, protocol, results, decisions
  scripts/                       # smoke, generate, train, reproduce, report
```

Environment setup must be validated on one supported device, then pinned. Record Python, PyTorch, CUDA/driver, device and dependency versions. Avoid hard-coding assumptions about installed toolchains. For JD's Acer RTX 3050 Ti (4 GB VRAM) and 16 GB RAM, default to small FP32 CPU smoke and modest GPU configurations; do not require frontier-scale training. AdamW, gradient accumulation and optional AMP are acceptable; record their effects. No dependency on Emscripten, web services, game engine builds or GPU ray tracing.

## 4. Synthetic world generator: independent and falsifiable

Start with a software renderer implemented in NumPy or PyTorch CPU. Ray intersections for spheres and axis-aligned boxes, ground plane, background, simple diffuse shading and optional textured surfaces are enough. A rotation feature can be added after the axis-aligned case works. Store exact scene state separately from model observations. Use an ordinary perspective pinhole camera with known intrinsics and extrinsics; set all coordinate conventions explicitly.

### Dataset design

- 1–5 objects, randomized positions, sizes, colors and shapes, with depth variation and occlusions. Include ground-plane/background cues, but randomize colors, shape/size correlations, lighting and textures to prevent shortcuts.
- Sequence of 8 frames at fixed simulated timing; move the camera on a bounded known trajectory, optionally move one or more objects. One sequence belongs to exactly one split.
- Render same-frame monocular views and, in a separate regime, two calibrated views or ego-motion views with known relative pose. Do not silently mix the two regimes.
- Training target RGB can be a held-back image region, frame or viewpoint. Ground-truth depth, object IDs, positions, visibility and occupancy are **never encoder input** and are never used in the self-supervised pretraining loss. Ground truth is available only to the evaluation program or explicitly labeled supervised probe.
- If pose is provided, use camera intrinsics and relative pose for every applicable baseline. Do not supply object pose, world transforms that directly expose scene state, or depth hidden in alpha/auxiliary channels.
- Partition by scene families/seeds before rendering any clips, not individual frames. Suggested pilot splits: 2,000 training, 300 validation and 500 held-out scenes; 8 frames each. Increase only after the pilot passes. Small smoke split: 64/16/16. Generate disjoint distribution-shift tests: unfamiliar object combinations, positions, occluders, lighting and camera paths. Hold out test labels from model selection.
- Build a deliberate ambiguity set: visually indistinguishable single views with different physical depth/size or hidden occupancy. Score uncertainty and observability, not impossible clairvoyance. Multi-view should reduce some ambiguity. Avoid exact geometry claims from monocular appearance alone.

Camera convention (proposal): right-handed world, camera looks along +Z in camera coordinates, +X right, +Y up; image y increases down. For a pixel center `(u,v)`, unnormalized camera ray is `[(u-cx)/fx, -(v-cy)/fy, 1]`. Normalize if depth is defined along ray; otherwise measure z-depth consistently. R_world_from_cam maps vectors to world; translation is camera origin. Project/unproject unit tests must agree. Specify pose, intrinsics and pixel-center convention in dataset schema.

Required renderer tests: exact sphere and box intersection fixtures, known plane depth, overlapping near/far objects, reproducible segmentation, camera motion projection, near clipping, empty/background cases, and no cross-split scene IDs. A random scene must round-trip from seed and generator version. Render hashes should match on the reference CPU configuration; cross-device byte identity is not assumed.

## 5. Matrix retina — spatial sampling and tensor contract

### 5.1 Fixed gaze and polar geometry

Treat a retina as a sampling operator, not a learned model. Let gaze `g=(gx,gy)`, radius in pixel units `R`, number of annuli `Nr`, sectors `Na`, and concentration exponent `gamma >= 1`.

```text
u_j        = j / Nr                  # j = 0..Nr
r_edge_j   = R * u_j**gamma
r_i        = R * ((i+0.5)/Nr)**gamma
phi_i,k    = 2*pi*(k+0.5)/Na + phase_i
x_i,k      = gx + r_i*cos(phi_i,k)
y_i,k      = gy + r_i*sin(phi_i,k)    # image coordinates: y down
```

`gamma=1` gives linear radial spacing; `gamma>1` concentrates sample centers near gaze. A log-polar grid is a distinct option; see [3] for retinotopic mapping background. The outer annulus may extend beyond the square image. Use a declared validity mask, not wrapping/clamping that creates fictitious repeated border evidence. Explicit center sample or small Cartesian foveal patch is optional; test off-center gaze and boundary cases. Make disk vs full-square coverage a controlled choice; the uniform baseline must cover the same valid support, or report the difference separately.

Use area-weighted supersampling or a fixed image-pyramid/low-pass filter at coarse footprints to control aliasing. A single bilinear point from a large peripheral cell is not a valid area average. A CPU 4-tap or 9-tap deterministic quadrature per cell is sufficient initially. Document footprint approximation and count **source samples/pixels read** as well as output tokens. PyTorch `grid_sample` [4] can be used for interpolation with declared normalized coordinates (`align_corners=False`), padding, and validity; fixed sampling grids can be generated outside the trainable graph. Verify actual deterministic mode behavior on the selected backend. Learned gaze is explicitly deferred.

### 5.2 Separate geometry, ordering and coverage

These are three independent experimental variables:

1. **Foveation:** changes where and at what density the scene is sampled.
2. **Spiral ordering:** changes the sequence or arrival order of the same samples. For a fully bidirectional transformer with coordinate embeddings and all tokens available simultaneously, permuting tokens alone is generally not an information advantage; test equivalence. Spiral order is meaningful under progressive/causal processing or partial-prefix budgets.
3. **Complementary coverage:** changes which observations each hemisphere sees. A and B use interleaved sample indices, phase offsets or complementary annular sectors with a declared overlap. Keep gaze and canonical coordinate frame consistent. An opposite spin alone is not a second optical viewpoint.

Implement separate modes `uniform`, `radial`, `spiral_cw`, `spiral_ccw`, `complementary_split`, `stereo_or_temporal`. For a same-frame matched pair, take one canonical set of N valid sites; give L and R disjoint halves initially, e.g. alternating polar cells, with configurable overlap later. Every baseline gets the same union of N samples, same source footprint/pixel allowance, and same metadata. For a progressive experiment, split into 25/50/75/100% prefixes, record union after every stage and score accuracy vs budget. A different sensing pattern is not necessarily a different camera.

### 5.3 Suggested initial tensors (FP32 unless noted)

`B=batch, T=frames, N=total retinal tokens per frame, D=embedding width, Q=canonical query count`.

| Tensor | Shape | Semantics |
|---|---|---|
| RGB | `[B,T,3,H,W]` | sensor only, normalized RGB |
| sample_xy | `[B,T,N,2]` | original pixel coordinates, not spiral index |
| footprint | `[B,T,N,2]` | radial/angular extents or effective radii |
| retina_rgb | `[B,T,N,3]` | filtered local color |
| valid | `[B,T,N]` bool | valid sampled locations |
| ray | `[B,T,N,3]` | unit camera-frame direction |
| time | `[B,T,1]` | normalized timestamp/sample age |
| camera_K | `[B,T,3,3]` | calibrated intrinsic parameters |
| pose | `[B,T,4,4]` | camera transform, only when enabled |
| H_L/H_R | `[B,T,N_L or N_R,D]` | private latent tokens, independent masks |
| proposal L/R | `[B,Q,D]` | aligned canonical-query predictions |
| uncertainty L/R | `[B,Q,1]` | predicted scale/score, calibrated on validation |
| query metadata | `[B,Q,Kq]` | explicit coordinates/time/rays/mask; no target RGB |
| fused state | `[B,Q,D]` | metacognate committed representation |

Keep every token's coordinates and validity aligned across shuffles. Encode x/y and optional ray/time with a small coordinate MLP or deterministic Fourier features. Do not add a sequence-position embedding that accidentally confounds the permutation-invariance control. Normalization statistics derive from training only.

### 5.4 Compute tiers (initial proposals, not measured)

| Configuration | Smoke | Reference pilot | Scale only after gates |
|---|---:|---:|---:|
| Resolution | 64x64 | 96x96 or 128x128 | 256x256 |
| Radial x angular | 8x16 | 12x24 | 32x64 |
| Total tokens/frame | 128 | 288 | 2048 |
| Context frames | 2 | 2–4 | 4–8 |
| Model width D | 64 | 96–128 | 128+ |
| Encoder layers | 2 | 3–4 | measured |
| Canonical queries Q | 64 | 64–144 | measured |
| Batch | 2 | start 2–4 | measured |

Avoid flattening 8 x 2048 tokens into a full-attention model on 4 GB VRAM. Use factorized per-frame encoding and short temporal pooling or sparse queries. Count parameters, multiply-accumulates estimate, wall time, RAM and peak GPU memory. Adjust batch/accumulation to fit; do not change the reference protocol after inspecting held-out outcomes. Foveal samples can be aggregated into feature cells; retain footprint metadata and audit pixel costs. No claimed speed or accuracy until measured.

## 6. JEPA learning and latent alignment

### 6.1 Stage A: canonical single-model baseline

A compact vision transformer receives visible RGB patches/tokens plus coordinates. A predictor consumes context features and target query coordinates and predicts latent features of withheld regions, future frames or held-back calibrated views. EMA target encoder receives the full **target-side RGB** during training only. Mask out entire patches or blocks, not just random isolated feature channels. Use a shared canonical query grid with known positions, e.g. an 8x8 grid. No target RGB/token features enter the predictor pathway. Target query position/time and allowed camera pose are legitimate conditioning.

Initialize target weights as a copy of the context encoder. Update after optimizer steps:

```text
E_target <- tau*E_target + (1-tau)*E_context
z_target = stop_gradient(E_target(target_rgb, target_coords))
z_hat    = P(E_context(context_rgb, context_coords), query_coords)
L_pred   = masked_mean(||z_hat - z_target||^2)
```

The exact target architecture, normalization, masks and EMA are inspired by I-JEPA [1], not asserted to reproduce its training recipe. Start with `tau=0.99` constant, AdamW `lr=3e-4`, weight decay `0.05`, gradient clipping `1.0`; all are pilot defaults. Validate finite gradients, warmup if needed, and baseline learning beyond a mean/constant predictor. Treat LeJEPA/SIGReg [5] as a later controlled alternative, not mixed into the baseline without a separate experiment.

### 6.2 Stage B: freeze a common reference space

Train the Stage A target/reference encoder first using only training RGB. Check non-collapse and diagnostic probe results on validation; freeze a checkpoint and its canonical query representation. Both L/R predictors learn against this same frozen target space, via independent adapters. This is the simplest reliable coordinate/representation alignment because unrelated learned bases are not directly comparable. This choice introduces a common teacher; do not call it independent learning in the absolute sense. Use independent private context/predictor weights, and label shared teacher explicitly.

```text
z*       = frozen_teacher(target_rgb, canonical_queries)
z_L      = A_L(P_L(E_L(retina_L), queries))
z_R      = A_R(P_R(E_R(retina_R), queries))
L_L      = masked_mean(distance(z_L, stopgrad(z*)))
L_R      = masked_mean(distance(z_R, stopgrad(z*)))
```

Stage B single-model and dual-model controls use the same frozen teacher and target definition. The teacher sees withheld observations in training but is unavailable at test inference. Equalize teacher training cost in end-to-end accounting; report separately if it is amortized across runs. Never supply teacher features from target images at inference. Later independent EMA teachers + learned alignment can be an ablation; avoid simultaneous uncontrolled changes to teacher, retina and fusion.

Watch for collapse: validation loss against mean predictor, per-channel std, covariance effective rank, distribution of pairwise sample distances, feature sensitivity to changed scene content while coordinates stay fixed, and frozen probe vs random encoder. Keep scale/calibration consistent. A low loss with a flat representation is a failed run even if optimization appears successful. Predefine collapse thresholds after smoke calibration and before confirmatory runs; report numeric measurements rather than claiming any fixed threshold is universal.

### 6.3 Stage C: metacognate arbitration

Start by training L and R separately; freeze both to isolate fusion improvements. Compare: mean, concatenation + small parameter-matched MLP, learned confidence-weighted mean, compact transformer cross-attention. All access the same two proposals, validity flags and position metadata. Do not give the transformer privileged depth labels, teacher targets at inference or extra observations unavailable to other fusion controls.

Suggested input: `[B,Q,2,D]` with source ID embeddings, query positions, uncertainty scalars and validity mask. A learned query per canonical cell attends to L/R reports; optional short cross-query attention gives spatial consistency. Output `[B,Q,D]`, confidence/uncertainty, validity. Train with the same latent target objective plus a validation-calibrated uncertainty loss (e.g., Gaussian residual NLL with bounded log variance); compare against a simple held-out calibration model. Use uncertainty to abstain on ambiguous locations rather than hallucinate detail. Report if an uncertainty head is superficial or not calibrated.

Start with 1–2 layers, width D, four heads where divisible. Include same-capacity fusion comparator; count total end-to-end FLOPs, parameters and teacher work. Only after the isolated fusion comparison consider joint fine-tuning; that is a separate run ID with an explicit gradient path ledger. Never quietly change a frozen model during the comparison.

## 7. Shared latent bus: minimal PCH contract

The bus is a protocol, not a third hidden model. It takes immutable reports, not pointers to private state. For Phase 1 a normal sequential Python implementation is adequate; no threading requirement, sockets, PCHIE dependency or process-level sandbox claims. Enforce isolation through module interfaces, detached copies in frozen mode, and tests. For future untrusted components, use process isolation separately.

```text
Proposal {
  run_id, scene_id, observation_id, round_id, parent_commit_id,
  source_id: LEFT | RIGHT,
  schema_version, coordinate_frame_id, query_grid_id,
  encoder_checkpoint_id, teacher_checkpoint_id,
  features[Q,D], uncertainty[Q,1], valid[Q],
  sample_budget, observed_time_range, created_step
}
Commit {
  run_id, scene_id, round_id, parent_commit_id,
  left_proposal_hash, right_proposal_hash, arbiter_checkpoint_id,
  fused_features[Q,D], uncertainty[Q,1], valid[Q],
  disposition: COMMITTED | PARTIAL | ABSTAIN,
  reason_code, content_hash
}
```

- Round begins at an immutable observation/version. Both hemispheres read the same previous committed snapshot if feedback is enabled; each receives its own sensor packet.
- Validate both proposals: finite values, expected lengths/dtype, same scene and round, expected frame/grid/parent, valid source, declared budget, no duplicate/late commit. Copy or freeze canonical bytes before hashing. Serialize metadata with sorted keys and explicit tensor dtype/endianness/shape. Hash with SHA-256 for reproducible provenance, not a claim of authentication or adversarial security.
- Only metacognate writes a commit. Baseline fusion modules implement the same commit interface. Reject non-finite or wrong-epoch packets. If one hemisphere unavailable, abstain or use a configured partial fallback; report degraded mode. Do not fabricate missing agreement.
- No hemisphere gets to edit the other's proposal. In Phase 1 both remain frozen during fusion training; backprop into them only under a separately declared joint fine-tuning configuration.
- A later bounded feedback experiment permits at most two rounds per observation, with new evidence/previous-state version recorded. Compare against a no-feedback baseline. Stop on budget expiration or no new information. Log repeated states and disagreements; never train the arbiter merely to suppress minority reports.

**Echo-chamber defense:** shared agreement is not truth. Record independent residuals against held-back observations and geometric probes, disagreement rates, conditional errors, and silence/fault tests. A fused state must outperform or calibrate better than the best single one, not just reduce disagreement. In particular, run missing-hemisphere, corrupted-input, wrong-pose and conflicting-evidence trials. The arbiter is not privileged ground truth.

## 8. Experimental matrix and fairness rules

Execute comparisons in stages. All rows use identical train/validation/test manifests, held-back query targets, optimizer update budgets in the initial controlled comparison, and checkpoint selection rules. Count complete system parameters, estimated training/inference MACs, source RGB sample reads, **union** of observed locations, total tokens, wall-clock time and memory. A dual model may have more parameters simply by being dual; report unconstrained scale and a budget-matched comparison separately. Use width/layer adjustment based on measured costs, not test scores. Record actual residual mismatches (target within 10% measured/estimated compute where practical; if this fails, report a Pareto curve rather than claiming a strict match). Also report performance vs actual token/pixel budget and elapsed time, not only fixed optimizer steps.

| ID | Model / retinal scheme | Fusion | Purpose |
|---|---|---|---|
| B0 | Frozen random encoder; constant/mean latent predictor | none | Detect trivial success, coordinate-only leakage and collapse |
| B1 | Single JEPA, uniform patches/samples, union budget N | none | Canonical baseline |
| B2 | Single JEPA, foveated geometry, same support/reads N | none | H1 sampling effect |
| B3a/b | Single JEPA, same sample set in CW vs CCW / random order | none | Order-only sanity control |
| B4 | Single JEPA, both complementary retinal packets as union | none | Rule out advantage from extra visual input |
| D1 | Two JEPA encoders, same observation (matched total reads/compute) | simple mean | Diversity without complementary geometry |
| D2 | Two encoders, complementary subsets | mean | H2 complementarity |
| D3 | Same as D2, independent proposals | parameter-matched concat MLP | Strong non-transformer fusion |
| D4 | Same as D2, independent proposals | confidence-weighted | Calibrated baseline |
| P1 | Same frozen D2 hemispheres | small transformer | H3 metacognate effect |
| P2 | P1 under missing/corrupted hemisphere | same | Robustness and abstention |
| V1/V2 | B4 and P1 with both calibrated views/temporal observations | respective | H4 physical viewpoint effect at matched observations |
| R1 (later) | P1 + bounded cross-round exchange | same | Incremental feedback vs echo chamber |
| G1 (later) | P1 + learned gaze under fixed observation budget | same | H5 adaptive sensing |

For B3, restore output coordinates after shuffling. A fully bidirectional permutation-equivariant encoder with no order-specific embedding should give near-equal outputs for identical token sets (numerical floating-point deviations allowed). For partial prefixes, compare at equal revealed support count. If a trained scan has lookahead, it must not access future samples. For D1, duplicated observations count toward actual sensor/computation budget; explicitly disclose whether duplicate reads are cached or repeated. Compare added parameters and information independently.

Do not try to run every row first. Start B0/B1/B2 and B3 sanity tests. Add B4/D2/D3/P1 after baseline validation; then viewpoint and robustness experiments. Negative results are valuable; do not conceal or restart failed seeds without retaining the logs.

## 9. Evaluation protocol and primary endpoints

Use frozen representation probes with equal architecture, parameter count, training data and optimizer settings per arm. Their training labels are allowed in the **probe only** and never update retina, encoder, predictor or fusion. Geometry is scored using held-out synthetic labels, not the shared teacher's opinion. Include a direct RGB/metadata probe and an untrained embedding control to distinguish useful representation learning from a label shortcut.

| Endpoint | Metric | Interpretation |
|---|---|---|
| Primary P1: depth | MAE normalized by fixed dataset depth range, valid non-background pixels; also report RMSE and scale-invariant error when relevant | lower is better; report known pose/scale regime |
| Primary P2: visible/occluded occupancy | IoU on a bounded canonical 3D voxel query grid (e.g. 16^3 for probes), visible and previously unobserved separately | higher is better; freeze visibility definition |
| Diagnostic: novel view / future | normalized target latent error against frozen teacher, plus geometric probe on predicted latent | teacher agreement is diagnostic, not final proof |
| Object relationships | relative depth order accuracy; position error; occlusion classification F1 | geometric rather than purely semantic |
| Robustness | performance drop on held-out camera paths, unseen combinations, corrupted or missing stream | smaller drop preferable |
| Calibration | error vs predicted uncertainty; NLL/coverage; risk vs retained fraction | flag uncertainty miscalibration |
| Efficiency | tokens, union pixels/footprint, MACs, latency p50/p95, peak RAM/VRAM, examples/sec | report device, batch, precision; sync GPU timings |
| Non-collapse | per-dimension variance, effective rank, pairwise distances, mean baseline, random-probe gap | diagnostic, not independent intelligence proof |

Use explicit 3D query coordinates for all occupancy probes, and disclose field of view and scene bounds. A query head may project coordinates into known camera(s) or attend over frozen fused latents; use the same head on each arm. A single image cannot recover hidden geometry uniquely. Report observed and unobserved strata with different expectations; score ambiguous examples with calibration or probabilistic occupancy, not unjustified binary certainty. Mark invalid pixels separately rather than using them as background labels.

**Statistical policy:** three training seeds for a pilot, five preferred for confirmatory results; all arms share paired dataset manifests. Use paired scene-level bootstrap (e.g. 2,000 resamples) within each training seed and report seed-level mean/std and individual results. Do not treat many correlated pixels/frames as independent samples. Avoid pooling repeated seeds into fictitious independent runs. Report 95% confidence intervals as descriptive under the stated sampling assumptions; no generalization beyond the generator unless tested.

Suggested preliminary practical-effect margins to approve/freeze with JD before confirmatory runs: 5% relative improvement in normalized depth MAE or +0.03 absolute occupancy IoU, non-inferiority on the other metric (no >2% relative MAE degradation or >0.01 IoU degradation), with no major unexplained budget advantage. Report both endpoints rather than select the winner post hoc. An isolated pilot trend is **promising, not a pass**. A confidence interval crossing zero or failing the agreed practical threshold is inconclusive unless the experiment supports equivalence with a preregistered margin and suitable power. All thresholds here are proposals, not claims of known attainable performance.

## 10. Acceptance gates and staged work orders

**G0 — charter / setup.** Separate repository, original license draft, dependency manifest, seed protocol, and CLI contract. No writes to existing projects. Deliver source map and smoke config.

**G1 — sensor correctness.** Renderer fixtures, coordinate transforms, retina geometry, footprint/validity tests, sample union coverage, order-only equivalence and split leakage tests pass. Produce actual observation/retina PNGs plus masks/coverage stats. Geometry and depth visually and numerically checked. CPU smoke repeatable. If not, stop and fix the sensor, not the model.

**G2 — JEPA baseline viable.** B0/B1 train on smoke then pilot. Loss finite, gradients nonzero, target EMA changes only as specified, no target leakage, train/validation logs and non-collapse diagnostics. Must improve over constant/mean prediction and show a meaningful frozen-probe signal beyond random/metadata-only baseline before escalating. Freeze the teacher and preserve hash. If collapsed or no signal, report failure and diagnose before building larger models.

**G3 — retinal hypothesis.** B1/B2/B3/B4 matched comparisons and progressive-prefix results. Verify scan permutations and actual read budgets. Record negative results. Foveation is not predeclared superior. If B2 loses, still run small dual pilot if worthwhile, but do not claim retinal success.

**G4 — isolated dual system.** D2 private models trained independently, immutable proposal slots, coordinate alignment, missing/conflict tests and no cross-private mutations. Compare D2 and B4; preserve exact frozen checkpoints. Review shared teacher as common dependency and check feature diversity.

**G5 — metacognate.** D2/D3/D4/P1 frozen-hemisphere fusion comparison, full provenance and calibrated uncertainty. G5 delivery must expose whether extra capacity alone explains any gain. Do not enable recurrent feedback until one-pass integrity is established.

**G6 — 3D evidence.** Matched monocular vs calibrated view/temporal experiments V1/V2, held-out spatial endpoints, ambiguity set and OOD conditions. Identify actual geometric improvement—or explicitly conclude no evidence yet. Confirmatory runs budget permitting, with pre-frozen configs and multiple seeds.

**G7 — release package.** Reproduction README, source/tests, pinned environment, experiment manifests, hashes, raw per-run metrics and compact report, negative findings included; publish only after JD's review. Mark exact capabilities and limitations. No LithoLattice integration until a separate acceptance decision.

Each gate report must name status **PASS / FAIL / INCONCLUSIVE / NOT RUN**, measured results with units, exact commands, commit/config IDs, relevant artifacts, and open defects. A stage's code landing is not proof its experimental hypothesis passed. Stop upon persistent unexplained leakage, collapse, corrupted manifests or a hardware budget breach.

## 11. CLI and reproducibility contract

Implement these command interfaces; names are suggested, not existing commands. Smoke should work without a GPU or external network once dependencies are installed.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m jepa_pch.dataset --config configs/smoke.toml --out data/manifests/smoke
python -m jepa_pch.visualize --config configs/smoke.toml --out results/smoke/retina
python -m jepa_pch.train --config configs/smoke.toml --arm B1 --seed 101 --out results/smoke/B1-s101
python -m jepa_pch.evaluate --run results/smoke/B1-s101 --split validation
# After acceptance, run each frozen reference arm with predeclared seeds:
python -m jepa_pch.train --config configs/reference.toml --arm B2 --seed 101 --out results/B2-s101
python -m jepa_pch.evaluate --run results/B2-s101 --split test
```

Make a one-command smoke driver that runs fixtures, generation, a few optimizer steps, eval and artifact validation; smoke is plumbing evidence only. Resume from explicit checkpoint including optimizer, RNG states, scheduler, sampler offset, teacher state and immutable configuration. Snapshot config and environment, don't trust a mutable config pathname. Prevent accidental overwrite of completed run IDs. Training seed independent from scene split seed; seed Python, NumPy and Torch, and record CUDA/deterministic backend flags. Exact CPU renderer reproducibility is a goal; cross-platform bit-identical neural training is not assumed. If a required kernel lacks deterministic support, fail loudly or label the run non-bit-exact. Never silently disable a gate.

Manifest example:

```json
{
  "schema_version": 1,
  "project": "JEPA-PCH",
  "run_id": "B2-s101-r1",
  "git_commit": "<actual SHA>",
  "config_sha256": "<actual digest>",
  "dataset_manifest_sha256": "<actual digest>",
  "teacher_sha256": "<actual digest or null if absent>",
  "arm": "B2",
  "training_seed": 101,
  "scene_split_seed": 20261216,
  "sensor_mode": "same_frame_foveated",
  "requested_tokens": 288,
  "actual_budget": {"valid_tokens_mean": null, "pixel_reads_mean": null},
  "hardware": {"device": "<actual>", "precision": "fp32"},
  "status": "NOT RUN"
}
```

Use JSONL records for training metrics and proposal/commit events; CSV or JSON for aggregate tables. Include per-episode/per-scene evaluation rows so comparisons can be reproduced. Store model weights locally with checksums; release only original/redistributable checkpoints after license review. Source dataset is generated software artifacts; preserve copyright/license for any third-party textures or code, or use fully procedural content.

## 12. Testing checklist for Elfie's crews

- **Renderer / camera:** intersections, near/far ordering, calibrated pose, ray-depth convention, occlusion masks, correct invalid/background handling, seeded regeneration.
- **Retina:** zero/gaze-center case, out-of-bounds, annulus coverage, sample order bijection, CW/CCW mirrored construction, anti-aliasing on a checkerboard, no NaN at radius zero, equal support in matched controls, observed token budget audit.
- **Data:** unique scene IDs and hash manifests across splits; no target RGB, hidden object state, depth or probe labels in forward packet; inspect batch keys and tensor channel layout; target withheld from inference; randomize scene appearance versus labels.
- **JEPA:** shape/gradient checks, EMA formula fixture, target no-grad, freeze checksum before/after, masking tests, coordinate-only and constant baselines, overfit tiny synthetic fixture without leakage, collapse detection.
- **Isolation:** mutate L input/proposal and ensure R private state unchanged before commit; reversed evaluation order with frozen settings yields same committed numeric output within tolerance; duplicate/late/wrong-frame/non-finite messages rejected; source IDs preserved.
- **Fusion:** all-valid, one-missing, both-missing, uncertainty calibration, disagreement, swapped source metadata, known synthetic compatibility fixture; frozen hemisphere weights remain unchanged throughout fusion training; simple fusion baseline always present.
- **Evaluation:** metric fixtures for perfect/wrong depth and occupancy, correct mask and scene-level aggregation, scale normalization, fixed probe epochs, train-vs-test contamination checks, paired seed comparisons and correct abstain handling.
- **Operations:** interrupted training restart, checkpoint integrity and schema mismatches, resource peak logging and fail-safe OOM handling, run-ID collisions, report links and command replay.

## 13. Implementation priorities and first handoff

JD's directive is exploration, not immediate engine integration. Elfie should begin by producing **G0/G1 artifacts and a small B1 smoke result**. Do not attempt massive pretraining, recurrent self-editing, learned gaze, stereo hardware, an LLM interface or a fully general robot before the basic sensing/learning pipeline is validated.

Suggested division of work (designations only, no agents have been tasked by Gizmo):

1. Renderer/camera/data crew: synthetic world and labels, split manifest, fixtures.
2. Retina crew: deterministic sampler, visualization, coverage budget.
3. JEPA crew: encoder/predictor/EMA and baseline smoke.
4. Verification crew: independent leakage, deterministic replay, collapse and budget checks.
5. Elfie: reconcile interfaces/commits, maintain stage results and preserve dissent; JD chooses whether to proceed past gates.

The small initial report should include actual scene and retina images, full sample coverage, B0/B1 learning curves if available, measured hardware cost, test totals and exact failures. Estimate later workload from observed throughput rather than guessing. No pressure to produce research-positive results; a failed hypothesis can save weeks of work.

Later optional experiments: independent teachers + learned alignment; motion-conditioned JEPA rollout with held-out control actions; active saccadic/gaze selection; bounded MCTS over latent candidate states; transparent comparison with a traditional language model conditioned on committed latents. Start from the frozen successful version, with separate ablations. Any integration with LithoLattice/TensorBeing, Mjolnir dream loops or PCHIE ledger remains an explicitly separate milestone upon JD's approval.

### Final charter decision

A two-dimensional feature arrangement is a starting point, not proof of world modeling. Evidence of geometry must survive changes in viewpoint, occlusion, visual nuisance, data split and compute budget. If two independently processed retinal streams improve actual spatial competence, then the result justifies further research. If not, document why and retain whichever component works.

**No recommendation outranks reproducible evidence.**

## 14. Research references (starting points)

1. Assran et al., *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*, CVPR 2023. Original masked latent prediction and EMA approach. https://arxiv.org/abs/2301.08243
2. Assran et al., *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*, 2025. Video representation and action-conditioned latent planning. https://arxiv.org/abs/2506.09985
3. *Foveated Retinotopy Improves Classification and Localization in Convolutional Neural Networks.* Example of log-polar retinal mapping; this does not establish benefits in JEPA-PCH. https://pmc.ncbi.nlm.nih.gov/articles/PMC13108125/
4. PyTorch documentation: grid sample (read coordinate and reproducibility caveats for installed version). https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html
5. Balestriero and LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, 2025 preprint. Alternative latent regularization approach for controlled future experiments. https://arxiv.org/abs/2511.08544

These are research starting points, not claims that the proposed dual-retina/metacognate configuration has already been validated. This document defines proposed architecture and acceptance criteria; no code, model, benchmark or training run has been executed in preparing it.

**End of brief — submitted for JD's approval and Elfie's implementation planning.**
