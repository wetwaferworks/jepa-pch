/* evaluate_g2d.h ... G2D arm evaluation (protocol freeze
 * endpoints) and the paired-bootstrap comparison tool. */
#ifndef JEPA_EVALUATE_G2D_H
#define JEPA_EVALUATE_G2D_H

/* Evaluate one arm run on one split.
 *   kind_name: "attn" / "concat" for dual arms, "none" for singles
 *   control_name: per jp_g2d_control_parse ("correct" default)
 *   fusion_dir: the trained fusion run directory (dual arms)
 * Writes eval_<split>.json and eval_<split>_rows.jsonl into
 * out_dir. Refuses to overwrite an existing eval file. */
int jp_g2d_evaluate_arm(const char *config_path, const char *arm_id,
                        const char *kind_name, const char *control_name,
                        unsigned long seed,
                        const char *bl_dir, const char *br_dir,
                        const char *fusion_dir,
                        const char *split_name, const char *out_dir);

/* Paired scene bootstrap for the confirmatory comparison.
 * Each list is a comma-separated set of arm evaluation dirs (one
 * per seed, same order across arms), each holding
 * eval_val_rows.jsonl. Writes a JSON report to out_path and
 * prints a summary. */
int jp_g2d_bootstrap(const char *d6_list, const char *d7_list,
                     const char *d8_list, const char *out_path);

#endif /* JEPA_EVALUATE_G2D_H */
