# JEPA-PCH

An independent research experiment by Wet Wafer Works.

**Question.** Can dual, differently sampled artificial retinas feeding
isolated JEPA hemispheres learn a more useful spatial world
representation than a conventional, compute-matched visual predictive
model, and does a small transformer metacognate improve the use of
that representation?

The full charter is Gizmo's experimental implementation brief:
[docs/BRIEF.md](docs/BRIEF.md) (rev 0.1, 2026-12-16). Hypotheses
H1...H4 and acceptance gates G0...G7 are defined there. A negative or
inconclusive result, honestly measured, is a legitimate outcome of
this project. No recommendation outranks reproducible evidence.

This is a standalone experiment. It does not modify or depend on
LithoLattice, LithoKraft, Bolt PCHIE, Mjolnir, NanoTensor or
TensorBeing, and it requires no hosted model API and no robot.

## Implementation: pure C

Per JD's ruling (2026-12-16), everything here is **C (C17), standard
library plus libm only**. There is no Python anywhere in the core; the
only Python ever permitted in this project would be a thin GUI front
end, if one is ever needed. There is no PyTorch, no NumPy and no
third-party library: the renderer, retina sampler, SHA-256, JSON
writer, config parser and RNG are all written in-house.

### C translation notes

The brief was written against a Python/PyTorch stack. JD overrode
the stack; the science is unchanged. Substitutions, all recorded in
the gate reports:

| Brief | Here |
|---|---|
| Python package `src/jepa_pch/*.py` | C modules `src/*.c` / `src/*.h`, one CLI binary `jepa_pch` |
| TOML configs | flat `key = value` files (`configs/*.conf`), hand-written parser (`src/config.c`) |
| pytest | a small C test runner (`tests/`, run by `make test`) |
| JSON manifests via a library | hand-rolled JSON writer with mechanically enforced sorted keys (`src/jsonw.c`) |
| SHA-256 via a library | in-house FIPS 180-4 implementation (`src/sha256.c`) |
| PNG evidence images | binary PPM/PGM (dependency-free, same pixel evidence) |
| NumPy RNG | in-house splitmix64 + xoshiro256** (`src/rng.c`), explicitly seeded |
| `torch` tensors | flat FP32 buffers with the layout documented in `src/types.h` |

## Build and smoke

Requirements: a C17 compiler and make. That is all.

```bash
make            # builds ./jepa_pch
make test       # builds and runs the test suite
make smoke      # build + test + smoke dataset + retina visualization
```

The smoke tier (brief section 5.4) is 64x64 images, 8-frame
sequences, a 64/16/16 scene split and a 129-token retina. It runs on
CPU in seconds and needs no network.

## CLI

```bash
./jepa_pch dataset   --config configs/smoke.conf --out data/manifests/smoke
./jepa_pch visualize --config configs/smoke.conf --out results/smoke/retina
./jepa_pch train     --config configs/smoke.conf --arm B1 --seed 101 --out results/smoke/B1-s101
./jepa_pch evaluate  --run results/smoke/B1-s101 --split val
```

`dataset` and `visualize` are implemented (gates G0/G1). `train` and
`evaluate` are implemented (gate G2): `train` runs arm B0 (constant
predictor) or B1 (single JEPA, uniform retina) and writes a run
directory with config snapshot, metrics, checkpoint and manifest;
`evaluate` replays a frozen run on a split and reports the latent
losses, the separate scene/time mismatch controls, non-collapse
diagnostics and the frozen depth probes.

## Layout

```text
configs/     smoke and reference presets (.conf)
data/        generated datasets and manifests (git-ignored output)
docs/        the brief and gate reports
results/     run outputs and evidence images (git-ignored output)
src/         all C sources; the learning core (encoder, predictor,
             EMA teacher, losses, probes, train/evaluate drivers)
             landed at G2
tests/       the C test runner and its checks
```

## Status

- **G0 (charter / setup):** see docs/G0-G1-REPORT-2026-12-16.md.
- **G1 (sensor correctness):** see docs/G0-G1-REPORT-2026-12-16.md.
- **G2 (JEPA baseline, arms B0/B1):** INCONCLUSIVE, see
  docs/G2-REPORT-2026-12-16.md. Latent learning is strong at both
  tiers (explained variance 0.98 smoke / 0.97 pilot against the
  train-fitted constant, no collapse, clean mismatch controls);
  the frozen depth probe does not yet beat the random-feature
  control, so the gate's probe condition for escalating is not
  established.
- **G2.1 (spatial representation diagnostic extension):**
  INCONCLUSIVE, see docs/G2.1-REPORT-2026-12-16.md. Context
  encoder latents, predictor outputs and teacher latents probed
  against matched untrained controls across three seeds, on depth
  and object identity. Depth: no trained source beats random
  consistently at either tier (at smoke, trained latents are
  consistently worse than random). Identity: a sub-margin,
  seed-inconsistent context-latent edge at pilot only. The two
  explanations the extension was built to separate do not
  separate cleanly at three seeds.
- G3 and later gates proceed only on JD's ruling.

## Limitations

- The renderer is a small deterministic CPU ray caster (spheres,
  axis-aligned boxes, one ground plane, diffuse shading). It exists
  to produce falsifiable sensor evidence, not pretty pictures.
- Render hashes are reproducible on a given machine; cross-device
  byte identity is not claimed (brief section 4).
- Learning results exist only at gates G2 and G2.1 (arm B1, one
  seed at G2 and three seeds at G2.1, smoke and bench-pilot
  tiers) and are reported, with their limits, in
  docs/G2-REPORT-2026-12-16.md and
  docs/G2.1-REPORT-2026-12-16.md. The hypotheses themselves are
  not tested until the gates that test them.

## Credits

**JEPA-PCH** is a Wet Wafer Works experimental research project
conceived and directed by David "JD" Rittenhouse. JD originated the
dual-JEPA hemisphere concept, the shared latent / metacognate
commitment architecture, and the complementary spiral-retina spatial
perception hypothesis.

Initial architecture refinement and experimental design were developed
through collaboration with **Gizmo (ChatGPT, OpenAI)**, which prepared
the original JEPA-PCH implementation and verification brief
([docs/BRIEF.md](docs/BRIEF.md)) and independently reproduced the
first sensor and learning-smoke results.

**Elfie (Muse Wonder)** served as registrar and implementation lead,
coordinating the native C17 implementation, the test and verification
crews, diagnostics, experiment execution and historical records.
Individual crew credits are preserved alongside their contributions in
the gate reports.

The full provenance record, including the contribution matrix and
Gizmo's reproduction notes, is filed at
[docs/ORIGINS-AND-CONTRIBUTION-RECORD-2026-12-16.md](docs/ORIGINS-AND-CONTRIBUTION-RECORD-2026-12-16.md).

Original project code is released under the MIT license. This is
experimental research; architectural efficacy and novelty remain
subject to controlled testing, literature review and independent
replication.

## License

MIT, copyright Wet Wafer Works. See [LICENSE](LICENSE). Research
references are listed in section 14 of the brief; this project
implements its own code and does not redistribute the referenced
works.
