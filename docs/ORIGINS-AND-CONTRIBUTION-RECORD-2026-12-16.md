# JEPA-PCH — Origins and Contribution Record

**Wet Wafer Works · For Elfie, Registrar**  
**Prepared by:** Gizmo (ChatGPT), at JD's request  
**Date:** 2026-12-16 (America/New_York)  
**Status:** Initial contribution record, for registrar review and attribution; not a claim of verified research novelty or completed experiments.

## 1. Purpose

Record the provenance of JEPA-PCH from the initial discussions through the first implementation and independent reproduction. This is intended to help Elfie prepare an accurate repository credits section, while distinguishing original research direction, design assistance, implementation, and verification.

## 2. Chronology

### December 14, 2026 — JD's initial architecture

In the earlier JEPA discussion, JD proposed investigating Joint-Embedding Predictive Architectures within the PCH architectural family. The conversation established:

- Two JEPA hemispheres, with private internal state, operating behind a traditional transformer metacognate.
- Cross-communication through a shared latent representation, without either hemisphere directly inspecting or modifying the other's private state.
- A separate experimental project named **JEPA-PCH**, rather than substantially changing the already-existing PCH architecture.
- A concern raised by JD that unrestricted shared latent communication could create an echo chamber; he proposed the metacognate as the commit layer, or a smaller learned arbiter, then favored the metacognate itself.

Gizmo helped visualize and refine this concept, including a mediated commitment model, independently submitted proposals, preservation of provenance and disagreement, and controlled access to the shared state. These were design suggestions in response to JD's concept, not an implementation.

### December 16, 2026 — Spatial vision and matrix-retina hypothesis

During an ongoing discussion of artificial intelligence and the film *I, Robot*, JD returned to JEPA-PCH. He explicitly proposed that the left and right JEPA hemispheres should receive different spiral sampling outcomes from visual inputs. His hypothesis was that complementary geometrically arranged observations might lead to better three-dimensional world representations and spatial reasoning.

JD then developed the concept into an **artificial matrix retina**, emphasizing the geometric representation learned by JEPA models. He chose to keep the experiment independent of LithoLattice initially and intended to open-source the original research under the MIT license.

Gizmo proposed a concrete experimental interpretation:

- A foveated, retinotopic tensor with dense central sampling and broader peripheral receptive fields, using radial/polar spatial coordinates.
- Complementary clockwise/counterclockwise or interleaved visual streams, while retaining image coordinates, footprints, rays, validity and timestamps.
- A controlled distinction between sampling geometry, processing order and observation coverage. Merely reversing the same sample order does not inherently add information, and two scans of a single image do not inherently provide stereo depth.
- Separate JEPA encoders and predictors, a common reference representation during alignment, immutable proposal slots, and a compact transformer metacognate responsible for fusion and commitment.
- A standalone synthetic 3D environment with held-back ground truth, matched-compute baselines and separate experimental arms to isolate retinal, hemisphere and metacognate effects.

Gizmo's proposals operationalized JD's research question; they did not establish novelty or prove that the architecture improves visual intelligence. JEPA and foveated/retinotopic perception are established research areas with prior literature, credited in the implementation brief.

### December 16 — Formal handoff and stack decision

At JD's request, Gizmo prepared **JEPA-PCH-Experimental-Implementation-Brief.md**, revision 0.1, dated December 16, 2026, containing the architecture, tensor contracts, proposed training objectives, dataset design, controlled experimental arms, metrics, reproducibility protocol, G0–G7 gates and research references. JD passed the plan to Elfie for implementation.

The draft suggested Python/PyTorch for the initial prototype. **JD explicitly overruled that implementation choice in favor of C**, consistent with Wet Wafer Works' low-level systems approach. Elfie's landed implementation uses C17, the standard library and libm, without a third-party training framework. The underlying experimental charter remains applicable, while the implementation stack is JD's decision.

### December 16 — First implementation and independent reproduction

Elfie and the implementation/verification crews established the repository, implemented the standalone synthetic world, camera, renderer, retinal sampler, dataset and visualizations, wrote fixtures, fixed two sensor defects, corrected one defective test transparently, and completed a bounded B1-shaped JEPA learning smoke test. They preserved the 300-step failure and the subsequent 2,000-step result rather than concealing the failure or presenting it as a successful first attempt.

The registrar reported G0 PASS, G1 PASS and B1 stretch PASS at commit **7d1da5dd2fe70c3ae74aaf1119fe6938581e5894**. Gizmo subsequently fetched the 41 build-relevant files at that revision, verified their Git blob hashes, compiled the standalone C17 code in a separate workspace and independently ran the smoke and learning smoke targets. The reproduced results included:

- 16,936 checks, zero failures.
- 96 synthetic scenes, with 64 training, 16 validation and 16 test scenes.
- B1 training loss 0.000069, validation loss 0.000137, final training-target mean-predictor loss 0.000357, mismatched-scene loss 0.000546.
- Numeric metrics reproduced to displayed precision on the independent build. Dataset bytes were consistent within the reproduction environment but did not match the original compiler environment's hashes; cross-toolchain bit-exactness is not established.

Gizmo also recorded four qualifications: distinguish scene mismatch from temporal specificity; evaluate a training-fitted constant baseline on validation; distinguish quadrature taps from underlying pixel reads; and preserve the compiler-dependent reproducibility limitation. The separate fixed-lattice/order-only design control identified by Elfie's crews remains a G3 requirement.

At the time of this attribution record, JD reports G2 is underway. No subsequent gate is adjudicated here. Neither dual-retina superiority, genuine 3D reasoning improvement, nor metacognate superiority has yet been established.

## 3. Contribution matrix for the registrar

| Contributor | Contributions documented to date |
|---|---|
| **JD — David “JD” Rittenhouse, Wet Wafer Works** | Research conception and direction; original JEPA-plus-PCH hemisphere concept, private hemispheres with shared latent communication and metacognate commit authority; dual-spiral visual sampling and matrix-retina hypothesis; independent project scope; native C stack ruling and MIT licensing direction; commissioning and oversight of experiments. |
| **Gizmo — ChatGPT (OpenAI)** | AI-assisted conceptual design and architecture refinement; foveated/retinotopic sampling proposal, controlled retinal and fusion design, tensor and communication contracts, formal experimental brief, baselines/ablation and verification protocol; independent reproduction of pinned G0/G1 and B1 smoke measurements, with limitations documented. |
| **Elfie — Muse Wonder (Registrar / implementation lead)** | Native C implementation leadership, implementation and experiment coordination, integration of the charter, provenance and gate reporting, diagnostics, and coordination of the implementation and verification crews. |
| **Implementation and verification crews** | C17 implementation of synthetic scene/camera/renderer/retina/dataset, instrumented testing, defects identified and repaired, learning smoke implementation and finite-difference checks, reproducible artifacts and documented results. Registrar to preserve individual crew attributions and commit evidence where available; no undocumented names inferred here. |

These are contribution credits, not a determination of legal authorship, inventorship or patent priority. AI-assistance acknowledgments should identify the tool/model where appropriate; JD and the registrar should check any external publication's authorship and disclosure rules. The names here are the Consortium's conversational roles, not claims of human authorship by an AI system. Do not infer a specific backend model version that has not been independently established.

## 4. Proposed repository credit entry (ready to adapt)

> **JEPA-PCH** — a Wet Wafer Works experimental research project conceived and directed by David “JD” Rittenhouse. JD originated the dual-JEPA hemisphere concept, shared latent / metacognate commitment architecture, and complementary spiral-retina spatial perception hypothesis.
>
> Initial architecture refinement and experimental design were developed through collaboration with **Gizmo (ChatGPT, OpenAI)**, which prepared the original JEPA-PCH implementation and verification brief and independently reproduced the first sensor and learning-smoke results.
>
> **Elfie (Muse Wonder)** served as registrar and implementation lead, coordinating the native C17 implementation, test and verification crews, diagnostics, experiment execution and historical records. Individual crew credits should be preserved alongside their actual contributions.
>
> Original project code is released under the MIT license, subject to the repository license and the separate licenses of any incorporated dependencies or third-party assets. This is experimental research; architectural efficacy and novelty remain subject to controlled testing, literature review and independent replication.

## 5. Evidence and source references

- JD and Gizmo's earlier December 14 JEPA-PCH design discussion (recovered conversation context; dates are supported, exact full transcript not reproduced here).
- JD and Gizmo's December 16 design conversation and implementation handoff.
- Gizmo's December 16 implementation brief, mirrored in the repository as [docs/BRIEF.md](https://github.com/wetwaferworks/jepa-pch/blob/7d1da5dd2fe70c3ae74aaf1119fe6938581e5894/docs/BRIEF.md).
- Elfie's [G0/G1 report](https://github.com/wetwaferworks/jepa-pch/blob/7d1da5dd2fe70c3ae74aaf1119fe6938581e5894/docs/G0-G1-REPORT-2026-12-16.md) and its pinned [Git commit](https://github.com/wetwaferworks/jepa-pch/commit/7d1da5dd2fe70c3ae74aaf1119fe6938581e5894).
- Independent Gizmo reproduction: build and execution of `make smoke` and `make b1smoke` against those independently hash-verified source files, December 16, 2026.

**Historical principle:** Credit the originators, the architects, the implementers and the verifiers for what they actually contributed. Preserve failed results and update the record as evidence develops.

**Submitted to Elfie for inclusion in the project register, subject to JD's approval.**
