/* dual.h ... the G3 dual-hemisphere JEPA (directive sections
 * 4-6 and 9) and its drivers. The original single-stream
 * implementation (train.c, arms B0/B1) is untouched; this
 * module is additive.
 *
 * Arms (train3):
 *   SOLO  one hemisphere through this code path (the control
 *         construction for the disabled-feature equivalence
 *         tests; with the uniform retina and all G3 features
 *         off it reproduces arm B1 bit for bit, which G3.0
 *         verifies against train.c's own checkpoint).
 *   H1    two hemispheres, identical sensory inputs (both see
 *         the full polar canonical set).
 *   H2    two hemispheres, complementary sensory inputs (the
 *         polar canonical set split into disjoint halves by
 *         alternating polar cells; union is the canonical
 *         set; total sensory reads equal H1's single set).
 *   H3    H2 plus controlled cross-communication through the
 *         shared latent workspace: at each step boundary each
 *         hemisphere may read the other's PREVIOUS step
 *         publication as one extra predictor context token.
 *   H4    H3 plus the learned metacognate: a projection fusion
 *         of the two predictor outputs, trained online on the
 *         fused latent loss (fusion parameters only), whose
 *         pooled output is published as the workspace META
 *         source and fed back to both hemispheres at the
 *         next step boundary.
 *
 * Feature toggles (config keys, all default off unless the arm
 * implies them): g3_tsm (per-hemisphere temporal-spatial
 * memory; its pooled summary enters the predictor as one extra
 * context token), g3_tsm_capacity. Communication is implied
 * by H3/H4 and cannot be enabled for H1/H2 (the arms are the
 * protocol's vocabulary; the G3.0 tests toggle the underlying
 * mechanisms directly).
 *
 * Hemisphere independence: each hemisphere owns its encoder,
 * predictor, EMA teacher, optimizer state (inside the
 * modules), sampler RNG and TSM. Hemisphere seeds derive from
 * the run seed by fixed disclosed offsets (L: the run seed
 * itself, exactly arm B1's derivation; R: run seed + 500001).
 * No code path in this module writes into the other
 * hemisphere's parameters; the workspace is the only channel,
 * and it is read-only, sealed, and one step delayed.
 *
 * Checkpoints ("JPD3") carry both hemispheres' full training
 * state (weights, optimizer moments, teacher weights, sampler
 * RNG state and offset, TSM state), the workspace audit count,
 * the metacognate state when present, and the step counter, so
 * a snapshot load reproduces the run state exactly.
 */
#ifndef JEPA_DUAL_H
#define JEPA_DUAL_H

#include "config.h"
#include "dataset.h"
#include "run_common.h"

/* ---------- model API (dual.c) ---------- */

typedef struct jp_dual jp_dual;

typedef struct {
    const jp_config *cfg;
    const jp_dataset_params *dp;
    int n_hemi;            /* 1 (SOLO) or 2 */
    int use_tsm;
    int tsm_capacity;
    int use_comm;          /* workspace cross-reads (H3/H4) */
    int use_meta;          /* learned metacognate (H4) */
    unsigned long seed;
    int D, Q;
    int enc_layers, pred_layers, n_heads;
    float tau;
} jp_dual_config;

/* D must be <= 128 (fixed-size summary scratch in the step
 * path; every G3 dual config uses D = 64). Hemispheres are
 * built by jp_dual_attach, which learns token counts from the
 * attached data. */
jp_dual *jp_dual_create(const jp_dual_config *cfg);
void jp_dual_destroy(jp_dual *du);
/* Attach split data (borrowed) and build the hemispheres.
 * sdR may be the same block as sdL (H1) or the complementary
 * half (H2/H3/H4); ignored when n_hemi == 1. The shared pair
 * schedule is built over sdL's scene/frame counts. */
int jp_dual_attach(jp_dual *du, const jp_split_data *sdL,
                   const jp_split_data *sdR);
/* Re-point one hemisphere at another split block (probe
 * drivers collect rows on several splits with one loaded
 * model). The block's token count must equal the attached
 * data's. Returns 0 on success. */
int jp_dual_set_data(jp_dual *du, int side, const jp_split_data *sd);
/* One synchronous training step for all hemispheres.
 * loss_out (optional) receives each hemisphere's pair loss. */
int jp_dual_train_step(jp_dual *du, float lr, float wd, float clip,
                       float *loss_out);
long jp_dual_step_count(const jp_dual *du);
long jp_dual_param_count(const jp_dual *du, int side);
/* Read-only weight access for the G3.0 integrity suite
 * (isolation and equivalence checks). The setter exists so
 * the suite can perturb one hemisphere and prove the other
 * hemisphere's step is unaffected; it is not used by any
 * training path. */
const float *jp_dual_enc_weights(jp_dual *du, int side, long *n_out);
const float *jp_dual_pred_weights(jp_dual *du, int side, long *n_out);
int jp_dual_set_enc_weights(jp_dual *du, int side, const float *w, long n);
long jp_dual_meta_param_count(const jp_dual *du);
int jp_dual_teacher_hash(jp_dual *du, int side, char hex[65]);
long jp_dual_ws_audit_count(const jp_dual *du);
void jp_dual_reset_tsm(jp_dual *du);
int jp_dual_n_hemi(const jp_dual *du);
int jp_dual_use_tsm(const jp_dual *du);
/* Forward-only prediction for one (context -> target) pair of
 * one hemisphere, on its attached data. On the probe path the
 * hemisphere's TSM is causal: frame t's prediction reads only
 * entries pushed for frames < t of the current sequence, and
 * frame t's own entry is pushed afterwards. Callers reset the
 * TSM at sequence boundaries (jp_dual_reset_tsm). pred_out /
 * ctx_out / target_out / mask_out are optional outputs
 * ([Q][D], [N][D], [Q][D], [Q]). */
int jp_dual_predict_pair(jp_dual *du, int side, int s, int t,
                         float *pred_out, float *ctx_out,
                         float *target_out, unsigned char *mask_out);
/* Mean plain latent loss of one hemisphere over a split
 * (forward only, no extra tokens, no state changes). */
double jp_dual_eval_loss(jp_dual *du, int side,
                         const jp_split_data *sd);

/* JPD3 checkpoint: full dual training state. Save returns 0
 * on success. Load restores into an already created+attached
 * dual whose configuration must match the checkpoint's. */
int jp_dual_save_checkpoint(jp_dual *du, const char *path,
                            const char *arm, unsigned long seed);
int jp_dual_load_checkpoint(jp_dual *du, const char *path,
                            char *arm_out, size_t arm_sz,
                            unsigned long *seed_out);
/* SOLO only: also write a train.c-compatible jp_checkpoint
 * ("checkpoint_b1.bin" style) for the G3.0 byte-equivalence
 * check against arm B1. */
int jp_dual_save_b1_checkpoint(jp_dual *du, const char *path,
                               unsigned long seed);

/* Run one G3 arm into out_dir (refuses to overwrite a run
 * directory that already holds a manifest). Snapshots follow
 * the train22 convention when a plan is set. Returns 0 on
 * success. */
int jp_train3_run(const char *config_path, const char *arm,
                  unsigned long seed, const char *out_dir);
void jp_train3_set_snapshot_plan(const long *steps, int n_steps,
                                 const char *root_dir);
/* Retina override for SOLO equivalence runs: "uniform" makes
 * SOLO consume exactly arm B1's token stream. NULL (default)
 * uses the arm's own retina policy. */
void jp_train3_set_retina_override(const char *mode);

/* Probe a finished dual run directory (or snapshot directory)
 * on a split: per-query depth rows for sources predL, predR,
 * ctxL, ctxR, fused concat/mean, and the matched random
 * controls, fitted with the frozen ridge instrument (lambda
 * 1e-3, features [latent, cx, cy], fit on train, evaluated on
 * the requested split). Writes probe3_<split>.json and
 * probe3_<split>_scenes.csv into the run directory. The
 * learned fusions (proj/attn) are fitted inside probe3 on the
 * train split only when --fusion is passed; see probe3.c
 * notes in dual.c. Returns 0 on success. */
int jp_probe3_run(const char *run_dir, const char *split,
                  const char *fusion_modes /* comma list or NULL */);

#endif /* JEPA_DUAL_H */
