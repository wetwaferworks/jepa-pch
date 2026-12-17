/* probe22.h ... gate G2.2, the Checkpoint and Representation
 * Diagnostic (Gizmo's brief, filed at
 * docs/G2.2-CHECKPOINT-DIAGNOSTIC-BRIEF-2026-12-17.md; protocol
 * frozen at docs/G2.2-PROTOCOL-FREEZE-2026-12-17.md).
 *
 * probe22 is probe21's instrument, unchanged in architecture,
 * targets, normalization, budgets and seed pairing (ridge,
 * lambda 1e-3, features [latent(D), cell cx, cell cy], fitted on
 * the train split, evaluated on the requested split), with two
 * additions the G2.2 charter requires:
 *
 *   1. A per-scene dump of the evaluation pass (probe22_scenes_
 *      <split>.csv in the run directory): per feature source and
 *      per scene, the summed absolute depth error and row count,
 *      and the identity correct count and row count. This feeds
 *      the scene-grouped paired bootstrap (boot22); tokens and
 *      frames are never treated as independent runs.
 *
 *   2. The common-reference readout (brief section 4, frozen in
 *      the protocol freeze, section 5): when a reference run
 *      directory is given (the step-1000 snapshot of the same
 *      seed and tier), each latent source of this snapshot is
 *      aligned to the reference teacher's pooled latents by a
 *      multi-output ridge with jp_probe's exact conventions
 *      (standardized features, lambda scaled by the fitted row
 *      count), fitted on train rows and evaluated on the
 *      requested split. The metric is validation MSE normalized
 *      by the reference targets' train-fitted variance. It is an
 *      auxiliary measure of recoverable reference information,
 *      not a training-loss comparison and not proof of geometry.
 *
 * Ground truth is opened only on the evaluation side, exactly
 * as in probe21. Teacher hashes are verified before and after,
 * evaluate's discipline. */
#ifndef JEPA_PROBE22_H
#define JEPA_PROBE22_H

/* Run the G2.2 probe on a B1 run (or snapshot) directory.
 * ref_dir may be NULL (alignment then reports null). Writes
 * probe22_<split>.json and probe22_scenes_<split>.csv into the
 * run directory. Returns 0 on success (teacher hash verified). */
int jp_probe22_run(const char *run_dir, const char *split,
                   const char *ref_dir);

/* The common-reference readout's multi-output ridge, exported
 * for the G2.2 test suite. Conventions mirror jp_probe:
 * features standardized with the fitted rows' statistics,
 * targets centered per dimension, diagonal penalty
 * lambda * (fitted rows). X is [n][d], Y is [n][D], ok (may be
 * NULL) selects fitted rows. W comes out [d][D]. */
int jp_ridge_multi_fit(const float *X, const float *Y,
                       const unsigned char *ok, long n, int d, int D,
                       double lambda, double *W, double *fmean,
                       double *fscale, double *ymean);
void jp_ridge_multi_predict(const double *W, const double *fmean,
                            const double *fscale, const double *ymean,
                            const float *x, int d, int D, double *out);

#endif /* JEPA_PROBE22_H */
