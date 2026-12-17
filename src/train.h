/* train.h ... reproducible training driver. Implemented at G2
 * for arms B0 and B1 (brief sections 6, 8, 11); other arms fail
 * loudly until their gates. Contract: configs are snapshotted
 * into the run directory (never trusted by pathname later);
 * training seed is independent from the scene split seed;
 * checkpoints carry optimizer, RNG, scheduler, sampler offset,
 * teacher state and the immutable config; completed run IDs
 * cannot be overwritten. Pilot defaults (section 6.1): AdamW
 * lr 3e-4, weight decay 0.05, gradient clip 1.0, EMA tau 0.99. */
#ifndef JEPA_TRAIN_H
#define JEPA_TRAIN_H

/* Run one arm (e.g. "B1") with a training seed into out_dir.
 * Returns 0 on success; the run manifest is written per section 11. */
int jp_train_run(const char *config_path, const char *arm,
                 unsigned long seed, const char *out_dir);

/* Gate G2.2 instrumentation (checkpoint diagnostic): request
 * checkpoint snapshots at the given training steps. Each snapshot
 * is written as a run-shaped directory <root_dir>/step-<k> holding
 * checkpoint.bin, manifest.json (status SNAPSHOT) and
 * config_snapshot.conf, so the frozen probe drivers consume it
 * unchanged. Capture is write-only: it consumes no RNG, mutates
 * no training state and changes no training mathematics. Call
 * before jp_train_run; NULL/0 disables (the default). B1 only. */
void jp_train_set_snapshot_plan(const long *steps, int n_steps,
                                const char *root_dir);

/* Gate G2.2 replay resilience: resume a B1 run from a snapshot
 * directory (one written by the snapshot plan above). The full
 * training state is restored from the snapshot's checkpoint:
 * weights, teacher, optimizer moments, sampler RNG state and
 * sampler offset. The sampler's current epoch order is
 * reconstructed by replaying the epoch shuffles from the
 * sampler seed (the sampler RNG is consumed by shuffles only);
 * the reconstruction is verified against the checkpoint's saved
 * RNG state and the run aborts if it does not match. Whether a
 * resumed run is the SAME trajectory as the run it continues is
 * decided afterwards by the frozen acceptance rule (final
 * checkpoint byte identity plus per-record metrics identity),
 * never assumed here. Call before jp_train_run; NULL disables
 * (the default). B1 only. */
void jp_train_set_resume_dir(const char *snapshot_dir);

#endif /* JEPA_TRAIN_H */
