/* probe21.h ... gate G2.1, the Spatial Representation Diagnostic
 * Extension (Gizmo's authorization, relayed by JD 2026-12-16).
 *
 * Diagnostic question: does JEPA training produce spatially
 * useful representations beyond those available from random,
 * untrained encoders? G2's frozen depth probe read only the
 * predictor's outputs and did not clear the random-feature
 * control. G2.1 keeps G2's probe, splits, budgets and criterion
 * exactly as frozen, and widens the measurement:
 *
 *   feature sources (per context -> target pair, per query cell)
 *     pred       trained predictor outputs [G2's original source]
 *     ctx        trained context-encoder latents of the context
 *                frame, pooled per query cell (jp_pool_targets)
 *     tgt        trained teacher latents of the target frame,
 *                pooled per query cell (the prediction targets)
 *     rand_pred  untrained model, predictor outputs
 *     rand_ctx   untrained model, context latents pooled
 *     rand_tgt   untrained model, target latents pooled
 *     meta       query position/time metadata only [G2 control]
 *     color      per-cell mean token RGB of the target frame
 *                (shortcut control for the identity target)
 *   The untrained model is initialized with the run seed's own
 *   offsets, exactly as G2's evaluator built its random control
 *   (encoder seed = training_seed + 1000003, predictor seed =
 *   that + 7919), so each trained seed has a matched control.
 *
 *   targets (evaluation side only, from eval/truth.bin)
 *     depth      G2's label, unchanged: mean depth of the cell's
 *                non-background pixels (probe: ridge regression,
 *                MAE normalized by the train label range)
 *     identity   the type (sphere/box) of the cell's dominant
 *                foreground object; invalid when the cell holds
 *                no foreground pixel. Object type is drawn
 *                independently of color and position by the
 *                generator (scene.c), and the meta/color controls
 *                measure whatever shortcut remains. Probe: the
 *                same ridge fitted on 0/1 labels, threshold 0.5.
 *
 * Latent features are [latent(D), cell cx, cell cy] (D+2), the
 * G2 layout; the probe is jp_probe with lambda 1e-3, fitted on
 * the train split and evaluated on the requested split. Ground
 * truth is opened only here, never by the model. B1 runs only:
 * a B0 run's pooled targets are the rand_tgt construction, which
 * this diagnostic measures directly on the matched control. */
#ifndef JEPA_PROBE21_H
#define JEPA_PROBE21_H

#include "dataset.h"
#include "probes.h"
#include "run_common.h"
#include "scene.h"

/* Run the G2.1 diagnostic on a finished B1 run directory.
 * Writes probe21_<split>.json into the run directory and prints
 * a summary. Returns 0 on success (and teacher hash verified). */
int jp_probe21_run(const char *run_dir, const char *split);

/* Mean depth of non-background pixels inside query cell q of one
 * truth frame (G2's label semantics, evaluate.c). Returns 1 and
 * sets *label if any such pixel exists. */
int jp_probe21_cell_depth(const jp_truth_data *td, int s, int t, int q,
                          int g, float *label);

/* Dominant foreground object (ids 1..n; background 0 and ground
 * 255 excluded) inside query cell q of one truth frame, by pixel
 * count; ties resolve to the lowest id. On success returns 1 and
 * sets *type_out (JP_OBJ_SPHERE / JP_OBJ_BOX, from the scene's
 * regenerated evaluation-side state) and, if non-NULL, *id_out
 * and *share_out (the dominant object's fraction of the cell's
 * foreground pixels). Returns 0 when the cell has no foreground
 * pixel. */
int jp_probe21_cell_identity(const jp_truth_data *td, const jp_scene *sc,
                             int s, int t, int q, int g,
                             int *type_out, int *id_out, float *share_out);

/* Classification metrics of a fitted 0/1 ridge probe over rows
 * X [n][stride] with labels y in {0,1} and validity ok (may be
 * NULL): accuracy at threshold 0.5, balanced accuracy (mean of
 * per-class recalls), and the two recalls. Counts of valid rows
 * and of each class go to the non-NULL out parameters. */
void jp_probe21_class_metrics(const jp_probe *p, const float *X,
                              const float *y, const unsigned char *ok,
                              long n, int stride,
                              double *acc_out, double *bal_out,
                              double *recall0_out, double *recall1_out,
                              long *n_out, long *n1_out);

#endif /* JEPA_PROBE21_H */
