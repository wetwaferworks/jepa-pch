/* train_g2d.h ... G2D training drivers (protocol freeze):
 * branch training (one retinal branch = one complete G2-protocol
 * JEPA on its own samples) and fusion training (frozen branches,
 * the metacognate or its concat baseline on the multi-task latent
 * objective). */
#ifndef JEPA_TRAIN_G2D_H
#define JEPA_TRAIN_G2D_H

/* Train one branch. branch_id per jp_g2d_branch_parse. The
 * effective seed follows the frozen rule in g2d.h. steps_override
 * < 0 takes the config's train_steps; steps 0 writes an
 * untrained (random-control) branch checkpoint. */
int jp_g2d_train_branch(const char *config_path, const char *branch_id,
                        unsigned long seed, long steps_override,
                        const char *out_dir);

/* Train a fusion for an arm on two frozen branch runs.
 * kind_name: "attn" or "concat". dropout_p > 0 trains the
 * missingness variant (per-sample single-branch dropout). */
int jp_g2d_train_fusion(const char *config_path, const char *arm_id,
                        const char *kind_name, unsigned long seed,
                        long steps, double dropout_p,
                        const char *bl_dir, const char *br_dir,
                        const char *out_dir);

#endif /* JEPA_TRAIN_G2D_H */
