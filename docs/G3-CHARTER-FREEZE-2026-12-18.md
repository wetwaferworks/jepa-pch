# JEPA-PCH Gate G3 Charter Freeze: Hemispheric Introduction

Frozen 2026-12-18, before any G3 implementation or run. Source
charter: Gizmo's Research Directive of 2026-12-18
(`~/workspace/gizmo-directives/JEPA-G3-Overnight-Directive-2026-12-18.md`,
filed verbatim with the registrar), forwarded by JD with his
standing authorization of Gizmo's current research directives.
Where this freeze and the directive differ in wording, the
directive governs.

## 1. The amendment, stated honestly (directive section 1)

The director has elected to amend the research sequence and
authorize G3 hemispheric introduction before conducting
additional isolated JEPA scaling experiments. The objective is
to establish the complete foundational JEPA-PCH architecture
and subsequently investigate its properties as an integrated
system.

This amendment does NOT retroactively change any previous
experimental verdict, and it does NOT declare that the
original G3 prerequisites were satisfied. The record stands
exactly as it was: G2 INCONCLUSIVE, G2.1 INCONCLUSIVE,
G2.2 diagnostic complete, G2.2-C CONFIRMED for one narrow
claim (a smoke-scale predictor advantage at step 1000,
+15.85% relative over matched random on fresh seeds and
held-out scenes), G2D still running with no verdict. G3
opens by the director's amendment, not by prerequisite
satisfaction, and every G3 report shall say so.

## 2. Authorization boundaries (directive section 17)

- G3.0 (implementation and integrity): AUTHORIZED.
- G3.1 (hemispheric smoke experiments): authorized ONLY
  following a G3.0 integrity PASS and a frozen G3.1 protocol.
- G3.2 (integrated predictor scaling): protocol preparation
  only. Execution requires review of the initial hemispheric
  results and is NOT authorized by this freeze.
- G4: NOT authorized.
- Production integration (LithoLattice, primary PCHIE):
  NOT authorized.
- G2D continues unchanged under its frozen protocol. G3 work
  must never interrupt, reconfigure, or starve the G2D pilot
  campaign on the shared bench; G3 jobs run at reduced
  priority and schedule around it.
- No threshold in any G3 protocol may be modified after the
  corresponding outcomes are observed.

## 3. Branch and base

- Branch: `g3/hemispheric`, cut from the G2.2-C tip
  `ef31f1af` (branch `g22c/confirmation`), which carries the
  disclosed one-line header alignment repair `3f3a3c2`.
- Nothing merges to main under this charter. Unverified
  experimental changes never merge to main (directive
  section 11).
- The original single-stream JEPA implementation remains
  operational and independently testable at all times; G3
  code is additive (new modules and drivers), and the
  original suites must reproduce their frozen counts on this
  branch before new work builds on it.

## 4. What G3.0 must establish (directive section 11)

Implementation integrity ONLY, never architectural
superiority: native C17; deterministic behavior under
supported configurations; finite-difference gradient
verification of the new modules; independent hemisphere
initialization; verification of parameter isolation;
verification of shared-workspace commit rules; temporal
causality and leakage checks; reproducible checkpoint
loading; memory-bound verification; disabled-feature
equivalence tests; successful regression of the original
JEPA implementation (frozen counts: G1 16936, G2 206,
G2.1 24, G2.2 36 checks, zero failures, as reproduced by
the G2.2-C gate on the repaired tree).

## 5. Architecture commitments (directive sections 4-6, 9)

- Two hemispheres with independent encoder parameters,
  predictor parameters, EMA teacher parameters, optimizer
  states, random initialization, temporal-spatial memory,
  intermediate latents, and telemetry. No direct unrestricted
  modification of opposing hemisphere parameters.
- Shared latent workspace: immutable published
  representations within a processing step; explicit source
  identification; temporal identifiers; spatial metadata
  where applicable; defined tensor dimensions; deterministic
  communication boundaries; separate read and publication
  phases; auditable commit history; no same-step recursive
  communication; metacognate feedback reaches a hemisphere
  only at a defined subsequent processing boundary and is
  separately testable. Begin simple and bounded.
- Metacognate: initially a lightweight learned fusion and
  arbitration mechanism. Simple concatenation and learned
  projection are compared against attention-based fusion.
  Parameter count alone is never evidence of usefulness.
- Temporal-spatial memory (TSM): per hemisphere, bounded,
  supporting previous latent observations, temporal ordering,
  spatial association, prediction residuals, controlled
  expiration/replacement, deterministic reset and replay.
  Evaluation must prevent leakage from future observations
  or ground-truth labels. Memory must earn its inclusion
  through measurable improvement (a G3.1+ question; G3.0
  establishes only its integrity).

## 6. Retinal policy (directive section 8)

G3 initially employs the verified complementary
implementation of this codebase: the polar canonical set
split into disjoint halves by alternating polar cells
(`jp_retina_sample_split`), whose union is exactly the
canonical set. G2D's experiments are not modified to
accommodate G3. Complementary sampling of a single image is
NOT stereoscopic vision and shall never be described as
such; true stereo requires geometrically distinct
observations containing depth-dependent disparity.

## 7. Reporting (directive section 16)

Every G3 report distinguishes Implemented / Verified /
Exploratory / Confirmed / Inconclusive / Not supported /
Failed / Not run, includes branch, commit hashes,
configuration manifests, seed lists, resource budgets, raw
measurements, known defects, and reproduction instructions.
Unfavorable results receive equal prominence. Checkpoints,
failed runs, and intermediate diagnostics are preserved;
nothing is deleted.

## 8. Credits

JD (David Rittenhouse), originator and Research Director;
Gizmo, Research Directive and design; Elfie (registrar),
implementation and execution oversight. JD's thanks to the
crews are recorded with the charter: the crews are
appreciated and seen.
