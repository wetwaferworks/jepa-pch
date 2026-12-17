/* evaluate.h ... metrics and paired comparisons. Implemented
 * at G2 (brief section 9): latent losses with the two mismatch
 * controls reported separately, the train-fitted constant
 * baseline, non-collapse diagnostics and frozen depth probes.
 * Contract: metrics are computed against evaluation-side ground
 * truth only; paired scene-level bootstrap (2,000 resamples)
 * within each training seed (confirmatory tooling, later gates);
 * per-scene rows are emitted so comparisons reproduce; a
 * confidence interval crossing zero is reported as inconclusive,
 * never rounded up to a pass. */
#ifndef JEPA_EVALUATE_H
#define JEPA_EVALUATE_H

/* Evaluate a finished run directory on a split ("train", "val",
 * "test"). Writes metrics JSON next to the run. */
int jp_evaluate_run(const char *run_dir, const char *split);

#endif /* JEPA_EVALUATE_H */
