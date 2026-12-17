/* g2d.h ... G2D dual-geometry campaign support (addendum
 * sections 3 and 4): branch specifications, per-branch dataset
 * loading with the read ledger, and the immutable frame-record /
 * history machinery the fusion stage consumes.
 *
 * A branch is one retinal view: a polar split half, a checkerboard
 * parity class, a uniform partition part, or a full-budget single
 * view. Branch data is loaded from the packet.bin files only
 * (encoder side); ground truth never enters this module.
 *
 * Frame records (jp_g2d_event) follow the addendum's
 * pch_retina_event sketch: fixed-width IDs, separate immutable
 * arrays, a content hash computed at commit. Histories are
 * append-only rings of records, one per branch, cleared at scene
 * boundaries, never carried across splits. */
#ifndef JEPA_G2D_H
#define JEPA_G2D_H

#include <stdint.h>

#include "config.h"
#include "dataset.h"
#include "retina_geom.h"
#include "run_common.h"   /* jp_split_data */

/* ---- branch specifications ------------------------------------ */

typedef enum {
    JP_G2D_S_SPLIT = 0,   /* polar complementary split half */
    JP_G2D_C_PARITY,      /* checkerboard parity class, dual budget */
    JP_G2D_U_PART,        /* uniform balanced partition part */
    JP_G2D_S_FULL,        /* single: full canonical polar set */
    JP_G2D_C_FULL,        /* single: parity 0 at full canonical budget */
    JP_G2D_U_FULL         /* single: legacy uniform (= G2 B1 sensor) */
} jp_g2d_branch_kind;

typedef struct {
    jp_g2d_branch_kind kind;
    int part;             /* split half / parity / partition part */
    jp_order_kind order;  /* checker selection order (frozen:
                             square-spiral; lines = order control) */
} jp_g2d_branch_spec;

/* Parse a branch id: "S-L", "S-R", "C-0", "C-1", "U-0", "U-1",
 * "S-F", "C-F", "U-F", and the order-control variant "C-1L"
 * (parity 1 under the line-by-line order). Returns 0 on success. */
int jp_g2d_branch_parse(const char *id, jp_g2d_branch_spec *spec);
/* Canonical id for a spec (buf must hold 8 bytes). */
void jp_g2d_branch_id(const jp_g2d_branch_spec *spec, char buf[8]);
/* Slot number for the frozen seed-derivation rule (0 for U-F,
 * which keeps the exact G2 B1 seed convention). */
int jp_g2d_branch_slot(const jp_g2d_branch_spec *spec);
/* Effective branch seed for a training seed:
 * U-F: seed itself; all other branches: seed + 100000 * slot.
 * The C-1L control shares C-1's slot on purpose: identical
 * initialization, only the sensor selection differs. */
uint64_t jp_g2d_branch_seed(const jp_g2d_branch_spec *spec,
                            unsigned long seed);
/* 1 if the spec is a single (full-budget) branch. */
int jp_g2d_branch_is_single(const jp_g2d_branch_spec *spec);
/* Nominal token budget of the branch at the config's retina
 * geometry (dual branches: the complementary split of the
 * canonical count; 0 for the uniform partition, whose natural
 * set size is data-dependent and measured instead). */
int jp_g2d_branch_budget(const jp_config *cfg,
                         const jp_g2d_branch_spec *spec);

/* ---- branch data loading -------------------------------------- */

/* Per-frame ledger aggregates, means over the split's frames. */
typedef struct {
    double nominal_tokens;
    double valid_tokens;
    double taps;            /* quadrature taps actually read */
    double source_refs;     /* source-pixel references, with multiplicity */
    double unique_pixels;   /* unique effective source pixels */
    double repeated_refs;   /* refs - unique */
    double footprint_area;  /* px^2 over valid tokens */
    double overlap_unique;  /* pair loads only: unique pixels shared
                               with the other branch, per frame */
} jp_g2d_budget;

typedef struct {
    jp_split_data sd;       /* rgb / xy / ray / valid, [scene][T][N] */
    jp_g2d_budget budget;
    float *fp_area;         /* [scene][T][N] footprint areas, px^2 */
    long *frame_taps;       /* [scene][T] read-ledger summary */
    long *frame_refs;       /* [scene][T] */
    long *frame_unique;     /* [scene][T] */
} jp_g2d_branch_data;

/* Load one split sampled by one branch spec. Reads packet.bin
 * files only. Returns 0 on success. */
int jp_g2d_load_branch(const jp_config *cfg, const jp_dataset_params *dp,
                       const char *dataset_dir, int split,
                       const jp_g2d_branch_spec *spec,
                       jp_g2d_branch_data *out);
/* Load two branches of the same split in one pass, additionally
 * filling overlap_unique in both outputs (the two values are
 * equal by construction). */
int jp_g2d_load_pair(const jp_config *cfg, const jp_dataset_params *dp,
                     const char *dataset_dir, int split,
                     const jp_g2d_branch_spec *spec_l,
                     const jp_g2d_branch_spec *spec_r,
                     jp_g2d_branch_data *out_l, jp_g2d_branch_data *out_r);
void jp_g2d_branch_data_free(jp_g2d_branch_data *bd);

/* ---- frame records and histories ------------------------------- */

#define JP_G2D_EVENT_MAGIC 0x4A324445u  /* "J2DE" */

typedef struct {
    uint64_t scene_id;        /* scene seed (identity, not an index) */
    uint32_t frame_id;        /* context frame index */
    uint32_t target_frame;    /* frame the proposal predicts */
    uint64_t timestamp_ticks; /* declared clock: the frame index */
    uint32_t view_id;         /* 0: the single calibrated view */
    uint32_t geometry_id;     /* jp_g2d_branch_kind */
    uint32_t branch_id;       /* branch slot (seed rule) */
    uint32_t model_version;   /* branch checkpoint step count */
    uint32_t token_count;     /* N_b */
    uint32_t latent_dim;      /* D */
    uint32_t n_queries;       /* Q */
    uint32_t valid_tokens;
    uint64_t taps;            /* read-ledger summary of the frame */
    uint64_t source_refs;
    uint64_t unique_pixels;
    float *proposal;          /* [Q][D] predictor proposal */
    float *context;           /* [Q][D] pooled context features */
    float *uv;                /* [N_b][2] sample pixel coordinates */
    float *footprint;         /* [N_b] footprint areas, px^2 */
    unsigned char *valid;     /* [N_b] */
    char hash[65];            /* SHA-256 hex, set by jp_g2d_event_commit */
} jp_g2d_event;

/* Allocate the arrays of an event (proposal/context/uv/footprint/
 * valid) for the given dims; the scalar fields are the caller's. */
int jp_g2d_event_alloc(jp_g2d_event *ev, int n_tokens, int Q, int D);
void jp_g2d_event_free(jp_g2d_event *ev);
/* Deep copy src into dst (dst's arrays are (re)allocated). */
int jp_g2d_event_copy(jp_g2d_event *dst, const jp_g2d_event *src);
/* Validate an event: dims positive, arrays present, every float
 * finite. Returns 0 when valid, a negative code otherwise. */
int jp_g2d_event_validate(const jp_g2d_event *ev);
/* Compute the content hash over the canonical serialization
 * (fixed field order, native FP32 bytes) and store it in
 * ev->hash. The hash covers every scalar field and every array. */
int jp_g2d_event_commit(jp_g2d_event *ev);
/* Recompute and compare against ev->hash. 1 = intact. */
int jp_g2d_event_verify(const jp_g2d_event *ev);

enum {
    JP_G2D_HIST_OK = 0,
    JP_G2D_HIST_ERR_SCENE = -1,   /* scene mismatch (reset first) */
    JP_G2D_HIST_ERR_ORDER = -2,   /* frame_id not strictly increasing */
    JP_G2D_HIST_ERR_VERSION = -3, /* stale/mismatched model_version */
    JP_G2D_HIST_ERR_DIMS = -4,    /* dims disagree with the ring */
    JP_G2D_HIST_ERR_EVENT = -5    /* event itself invalid */
};

typedef struct {
    int capacity;             /* K */
    int count;                /* records currently held, <= capacity */
    jp_g2d_event *slots;      /* ring storage (owned deep copies) */
    uint64_t scene_id;        /* bound scene; UINT64_MAX = unbound */
    int32_t last_frame;       /* frame_id of the newest record */
    uint32_t model_version;   /* version of the ring's records */
    uint32_t latent_dim, n_queries, token_count;
} jp_g2d_history;

int jp_g2d_history_init(jp_g2d_history *h, int capacity);
void jp_g2d_history_free(jp_g2d_history *h);
/* Scene boundary: drop every record and unbind. */
void jp_g2d_history_reset(jp_g2d_history *h);
/* Append a deep copy of ev. Enforces, in order: event validity,
 * scene binding, strictly increasing frame_id (no future or
 * replayed frames relative to the ring), a single model_version
 * per ring (stale versions rejected), and consistent dims.
 * Returns JP_G2D_HIST_OK or a negative code; on rejection the
 * ring is unchanged. */
int jp_g2d_history_append(jp_g2d_history *h, const jp_g2d_event *ev);
/* Record by age: 0 = newest. NULL when age >= count. */
const jp_g2d_event *jp_g2d_history_get(const jp_g2d_history *h, int age);

#endif /* JEPA_G2D_H */
