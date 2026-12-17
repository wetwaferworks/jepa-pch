/* g2d_arm.h ... shared machinery for the G2D arm drivers
 * (train-fusion and evaluate-g2d): the arm table, branch model
 * loading from branch checkpoints, per-scene caches of branch
 * artifacts, and fusion-input assembly through the event/history
 * layer with the frozen control modes applied.
 *
 * Data discipline: branch models and caches are built from
 * packet-side data only (jp_split_data). Ground truth enters
 * solely in evaluate_g2d.c, never here. */
#ifndef JEPA_G2D_ARM_H
#define JEPA_G2D_ARM_H

#include "config.h"
#include "dataset.h"
#include "encoder.h"
#include "fusion.h"
#include "g2d.h"
#include "predictor.h"
#include "run_common.h"

/* ---- arm table -------------------------------------------------- */

typedef struct {
    const char *arm;      /* "D0".."D10" */
    int is_single;
    jp_g2d_branch_spec spec_l;
    jp_g2d_branch_spec spec_r;   /* singles: unused */
    int K;                       /* history length of the arm */
} jp_g2d_arm_def;

/* Look up an arm by id ("D8"). Returns 0 on success. */
int jp_g2d_arm_lookup(const char *arm, jp_g2d_arm_def *def);

/* ---- branch models ------------------------------------------------ */

typedef struct {
    jp_encoder *enc;
    jp_encoder *teacher_enc;   /* encoder instance carrying teacher weights */
    jp_predictor *pred;
    jp_checkpoint ck;
    int D, Q, N;
    long step;                 /* model_version for events */
    char teacher_sha[65];
    char run_id[128];
} jp_g2d_branch_model;

/* Load a branch checkpoint from a branch run directory. N is the
 * token count of the branch data the model will run on (the
 * encoder's max_tokens; shapes are checked through param counts). */
int jp_g2d_branch_model_load(const char *run_dir, const jp_config *cfg,
                             int N, jp_g2d_branch_model *bm);
void jp_g2d_branch_model_free(jp_g2d_branch_model *bm);

/* ---- per-scene branch cache --------------------------------------- */

/* Everything a fusion/evaluation sample needs from one branch for
 * one scene, precomputed once per scene:
 *   ctx_lat  [T][N][D]   context encoder latents per frame
 *   ctx_pool [T][Q][D]   ctx_lat pooled to the query grid
 *   tgt      [T][Q][D]   teacher targets per frame (frame = target)
 *   tgt_mask [T][Q]
 *   prop     [T][T][Q][D] predictor proposals: prop[t_ctx][t_tgt]
 * Only t_tgt > t_ctx entries are meaningful. */
typedef struct {
    int T, N, Q, D;
    float *ctx_lat, *ctx_pool, *tgt, *prop;
    unsigned char *tgt_mask;
} jp_g2d_scene_cache;

int jp_g2d_scene_cache_build(jp_g2d_branch_model *bm,
                             const jp_split_data *sd, int s,
                             const jp_query_grid *grid,
                             const jp_config *cfg,
                             const jp_dataset_params *dp,
                             jp_g2d_scene_cache *sc);
void jp_g2d_scene_cache_free(jp_g2d_scene_cache *sc);

/* ---- fusion input assembly ---------------------------------------- */

typedef enum {
    JP_G2D_CTRL_CORRECT = 0,
    JP_G2D_CTRL_SHUFFLE,      /* ages reversed */
    JP_G2D_CTRL_WRONGSCENE,   /* ages >= 1 from the other scene's cache */
    JP_G2D_CTRL_DROP_L,       /* L masked out */
    JP_G2D_CTRL_DROP_R,       /* R masked out */
    JP_G2D_CTRL_ZERO_L,       /* L proposals zeroed, validity kept */
    JP_G2D_CTRL_ZERO_R,
    JP_G2D_CTRL_SWAP,         /* branch slots exchanged */
    JP_G2D_CTRL_REPLACE_L,    /* L slot receives R's proposals */
    JP_G2D_CTRL_REPLACE_R     /* R slot receives L's proposals */
} jp_g2d_control;

int jp_g2d_control_parse(const char *name, jp_g2d_control *ctrl);

/* Assemble the fusion input for target frame tau of one scene
 * through the event/history layer: per branch, a history is reset
 * (scene boundary) and the context records for frames < tau are
 * appended in causal order; the ring then serves ages 0..K-1.
 *   caches[b]     the scene's branch caches (b = 0 L, 1 R)
 *   datas[b]      the branch data (for uv/valid/ledger fields)
 *   wrong[b]      for WRONGSCENE: the other scene's caches, with
 *                 wrong_datas[b] its branch data and s_wrong its
 *                 scene index (all NULL/-1 for other controls)
 *   prop_out      [2][K][Q][D], valid_out [2][K]
 *   meta_out      [Q][JP_QUERY_META] for target frame tau
 * Returns 0 on success. */
int jp_g2d_assemble(const jp_g2d_arm_def *def,
                    jp_g2d_branch_model *models[2],
                    jp_g2d_scene_cache *caches[2],
                    jp_g2d_scene_cache *wrong[2],
                    const jp_g2d_branch_data *datas[2],
                    const jp_g2d_branch_data *wrong_datas[2],
                    const jp_dataset_params *dp, int split, int s,
                    int s_wrong, int tau, jp_g2d_control ctrl,
                    const jp_query_grid *grid, const jp_config *cfg,
                    float *prop_out, unsigned char *valid_out,
                    float *meta_out);

#endif /* JEPA_G2D_ARM_H */
