/* diag22.h ... gate G2.2, Work Order C: diagnose the rise in
 * validation latent loss. For one frozen snapshot (a run-shaped
 * directory), on the fixed train and validation manifests, with
 * the snapshot's own frozen teacher:
 *
 *   - own-teacher latent loss on train and on validation
 *     (jp_run_pair_predict + jp_loss_latent_mse, the shared
 *     forward path, per-pair masked mean as in evaluate);
 *   - a per-teacher constant baseline fitted on the snapshot's
 *     train targets, scored on validation (raw MSE reported
 *     alongside teacher mean, scale and variance... never a
 *     normalized metric alone);
 *   - per-dimension spread, active dimensions and effective
 *     rank of the validation teacher targets under the
 *     repository's existing definition (jp_collapse_diagnostics,
 *     used unchanged), embedding norm summaries, collapse check;
 *   - temporal specificity controls on validation with the
 *     snapshot's own teacher, mirroring evaluate's pair_loss
 *     conventions exactly: scene mismatch (target scene s+1,
 *     same t), wrong-time (target frame (t+3) mod T), and
 *     persistence (the context frame's pooled teacher targets
 *     scored as the prediction for t+1);
 *   - EMA tau and update count, optimizer state norms read from
 *     the checkpoint, sampler offset;
 *   - optionally, teacher drift against a second snapshot:
 *     pooled teacher targets on identical validation inputs,
 *     paired by scene, pair and query cell (mean L2, mean
 *     cosine), the two teachers' own.
 *
 * Writes diag22.json into the run directory. Teacher hash is
 * verified against the manifest. */
#ifndef JEPA_DIAG22_H
#define JEPA_DIAG22_H

/* drift_dir may be NULL. out_name is the JSON file name written
 * into the run directory ("diag22.json" for the base record).
 * Returns 0 on success. */
int jp_diag22_run(const char *run_dir, const char *drift_dir,
                  const char *out_name);

/* boot22 ... the scene-grouped paired bootstrap of the frozen
 * protocol (section 3 of the freeze). Reads a probe22 per-scene
 * CSV and resamples scenes with replacement (paired: the same
 * resampled scenes for both sources), reporting the percentile
 * 95 percent interval of the mean per-scene difference.
 * mode 0: depth, statistic random minus trained (positive
 * favors trained). mode 1: identity, trained minus random. */
int jp_boot22_run(const char *csv_path, const char *trained,
                  const char *random, int mode, double range, long draws,
                  unsigned long seed);

/* The bootstrap core, exported for the test suite: given the
 * per-scene paired differences, compute the observed mean and
 * the percentile interval over `draws` scene resamples. */
int jp_boot22_stats(const double *diff, int m, long draws,
                    unsigned long seed, double *obs_out, double *lo_out,
                    double *hi_out, double *bmean_out);

#endif /* JEPA_DIAG22_H */
