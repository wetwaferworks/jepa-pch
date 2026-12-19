/* run_common.h ... internal support shared by the G2 training
 * and evaluation drivers (train.c, evaluate.c). Not part of the
 * brief's module layout; like nn.c it exists so the two drivers
 * cannot drift apart on data loading, the canonical query grid,
 * target pooling, or the checkpoint format.
 *
 * Data discipline: jp_run_load_split reads ONLY the encoder-side
 * packet.bin files. Ground truth (eval/truth.bin) is loaded by
 * jp_run_load_truth, which only the evaluation/probe code calls. */
#ifndef JEPA_RUN_COMMON_H
#define JEPA_RUN_COMMON_H

#include <stddef.h>
#include <stdint.h>

#include "config.h"
#include "dataset.h"
#include "retina.h"

/* One split of retina-sampled sequences, from packet.bin files. */
typedef struct {
    int W, H, T, N;        /* image size, frames, tokens per frame */
    int n_scenes;
    int split;
    float *rgb;            /* [scene][T][N][3] */
    float *xy;             /* [scene][T][N][2] pixel coordinates */
    float *ray;            /* [scene][T][N][3] */
    unsigned char *valid;  /* [scene][T][N] */
    double valid_tokens_mean;  /* measured, per frame */
    double pixel_reads_mean;   /* measured source taps read, per frame */
    int taps;                  /* quadrature taps per side (config) */
} jp_split_data;

/* Evaluation-side ground truth for one split (truth.bin files). */
typedef struct {
    int W, H, T, n_scenes;
    float *depth;          /* [scene][T][H][W] */
    unsigned char *ids;    /* [scene][T][H][W] */
} jp_truth_data;

/* Canonical query grid (brief 6.1): Q = g x g cells over the
 * image. Query index q = cy * g + cx. */
typedef struct {
    int Q, g;
    float *center_norm;    /* [Q][2] normalized center coordinates */
    float *center_px;      /* [Q][2] pixel coordinates */
} jp_query_grid;

/* Derive the dataset directory for a config path:
 * configs/<stem>.conf -> data/manifests/<stem>. */
int jp_run_dataset_dir(const char *config_path, char *out, size_t out_sz);
/* Generate the dataset into dir if its manifest is absent.
 * Returns 0 on success (or if it already existed). */
int jp_run_ensure_dataset(const jp_config *cfg, const char *config_path,
                          const char *dir);
/* Load one split's packets and sample them with the given retina
 * mode. Scenes are regenerated only as seeds for bookkeeping;
 * pixels come from the packet files, never from eval/ files. */
int jp_run_load_split(const jp_config *cfg, const jp_dataset_params *dp,
                      const char *dataset_dir, int split,
                      jp_retina_mode mode, jp_split_data *out);
/* G3: load one split's packets and sample every frame with
 * the complementary split retina (jp_retina_sample_split).
 * outL and outR are ordinary split-data blocks over the two
 * disjoint halves of the polar canonical set (their token
 * counts differ; their union is the canonical set). */
int jp_run_load_split_halves(const jp_config *cfg,
                             const jp_dataset_params *dp,
                             const char *dataset_dir, int split,
                             jp_split_data *outL, jp_split_data *outR);
void jp_run_split_free(jp_split_data *sd);
/* Load one split's truth files (evaluation side only). */
int jp_run_load_truth(const jp_dataset_params *dp, const char *dataset_dir,
                        int split, jp_truth_data *out);
void jp_run_truth_free(jp_truth_data *td);

int jp_query_grid_build(jp_query_grid *grid, int Q);
void jp_query_grid_free(jp_query_grid *grid);
/* Fill query metadata [Q][JP_QUERY_META] for a target frame:
 * positional features of the query center (ray from the target
 * frame's camera) plus the normalized target time. */
void jp_query_grid_meta(const jp_query_grid *grid, const jp_config *cfg,
                        const jp_dataset_params *dp, int target_frame,
                        float *meta_out);
/* Pool per-token latents into per-query targets: the mean of the
 * valid tokens whose pixel coordinates fall in each query cell.
 * mask[q] = 1 iff at least one valid token landed in the cell. */
void jp_pool_targets(const float *tok_latents, const float *xy_px,
                     const unsigned char *valid, int N, int D,
                     const jp_query_grid *grid, int W, int H,
                     float *target, unsigned char *mask);

/* Frame accessors into a loaded split. */
static inline const float *jp_split_rgb(const jp_split_data *sd, int s, int t) {
    return sd->rgb + (((size_t)s * sd->T + t) * (size_t)sd->N) * 3;
}
static inline const float *jp_split_xy(const jp_split_data *sd, int s, int t) {
    return sd->xy + (((size_t)s * sd->T + t) * (size_t)sd->N) * 2;
}
static inline const float *jp_split_ray(const jp_split_data *sd, int s, int t) {
    return sd->ray + (((size_t)s * sd->T + t) * (size_t)sd->N) * 3;
}
static inline const unsigned char *jp_split_valid(const jp_split_data *sd, int s, int t) {
    return sd->valid + ((size_t)s * sd->T + t) * (size_t)sd->N;
}

/* Fill xy_out [N][2] with the frame's token coordinates
 * normalized to [0,1] (the encoder's input convention). */
void jp_run_xy_normalized(const jp_split_data *sd, int s, int t, float *xy_out);

/* Forward-only prediction for one (context frame -> target
 * frame) pair, shared by training-time validation logging and by
 * the evaluator so the two can never drift apart:
 *   ctx_lat_out [N][D]     context encoder latents (may be NULL)
 *   pred_out    [Q][D]     predictor output (may be NULL)
 *   target_out  [Q][D]     pooled teacher targets (may be NULL)
 *   mask_out    [Q]        target mask (may be NULL)
 * teacher_enc is an encoder instance carrying the teacher
 * weights; it is required iff target_out is requested. pred is
 * required iff pred_out is requested. Returns 0 on success. */
struct jp_encoder;
struct jp_predictor;
int jp_run_pair_predict(struct jp_encoder *enc, struct jp_predictor *pred,
                        struct jp_encoder *teacher_enc,
                        const jp_split_data *sd, int s, int t_ctx, int t_tgt,
                        const jp_query_grid *grid, const jp_config *cfg,
                        const jp_dataset_params *dp, int D,
                        float *ctx_lat_out, float *pred_out,
                        float *target_out, unsigned char *mask_out);

/* Checkpoint (binary, native FP32; toolchain-local like all our
 * artifacts). Carries weights, optimizer state, RNG state,
 * sampler offset and teacher weights per train.h's contract. */
typedef struct {
    char arm[8];
    uint64_t training_seed;
    long step;
    int d_model, n_queries;
    long enc_n, pred_n;      /* pred_n == 0 for the B0 constant arm */
    int has_optim;
    float *enc_w, *pred_w, *teacher_w;
    float *enc_m, *enc_v, *pred_m, *pred_v;
    float *constant;         /* B0 only: [d_model] */
    uint64_t rng_state[4];
    long sampler_offset;
} jp_checkpoint;

int jp_checkpoint_save(const char *path, const jp_checkpoint *ck);
int jp_checkpoint_load(const char *path, jp_checkpoint *ck);
void jp_checkpoint_free(jp_checkpoint *ck);

/* Small file helpers. */
int jp_run_mkdir_p(const char *path);
int jp_run_read_file(const char *path, char **buf_out, size_t *len_out);
int jp_run_write_file(const char *path, const void *buf, size_t len);
int jp_run_copy_file(const char *src, const char *dst);
/* Current git HEAD of the working tree, or "unknown". */
void jp_run_git_commit(char out[65]);
/* Naive manifest field readers (our own manifests only). */
int jp_manifest_get_str(const char *path, const char *key, char *out, size_t out_sz);
int jp_manifest_get_ll(const char *path, const char *key, long long *out);

#endif /* JEPA_RUN_COMMON_H */
