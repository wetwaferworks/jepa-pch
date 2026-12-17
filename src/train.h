/* train.h ... reproducible training driver. INTERFACE ONLY.
 * Gate: G2 (brief sections 6, 8, 11). The CLI subcommand exists
 * from G0 and reports NOT RUN until this gate is implemented.
 * Contract: configs are snapshotted into the run directory (never
 * trusted by pathname later); training seed is independent from
 * the scene split seed; checkpoints carry optimizer, RNG,
 * scheduler, sampler offset, teacher state and the immutable
 * config; completed run IDs cannot be overwritten. Pilot defaults
 * (section 6.1): AdamW lr 3e-4, weight decay 0.05, gradient clip
 * 1.0, EMA tau 0.99. */
#ifndef JEPA_TRAIN_H
#define JEPA_TRAIN_H

/* Run one arm (e.g. "B1") with a training seed into out_dir.
 * Returns 0 on success; the run manifest is written per section 11. */
int jp_train_run(const char *config_path, const char *arm,
                 unsigned long seed, const char *out_dir);

#endif /* JEPA_TRAIN_H */
