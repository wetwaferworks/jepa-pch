/* bus.h ... shared latent bus: the minimal PCH contract (brief
 * section 7). INTERFACE ONLY. Gate: G4. The bus is a protocol, not
 * a third hidden model: it takes immutable proposals, validates
 * them (finite values, shapes, matching scene/round/frame/grid,
 * declared budget, no duplicates), and only the metacognate writes
 * a commit. Metadata serializes with sorted keys; content hashes
 * are SHA-256 over canonical bytes (dtype, endianness, shape made
 * explicit), for reproducible provenance only. */
#ifndef JEPA_BUS_H
#define JEPA_BUS_H

typedef enum { JP_SRC_LEFT = 0, JP_SRC_RIGHT = 1 } jp_source_id;
typedef enum {
    JP_COMMITTED = 0, JP_PARTIAL = 1, JP_ABSTAIN = 2
} jp_disposition;

typedef struct {
    char  run_id[64];
    char  scene_id[64];
    char  observation_id[64];
    long  round_id;
    long  parent_commit_id;
    jp_source_id source_id;
    int   schema_version;
    char  coordinate_frame_id[32];
    char  query_grid_id[32];
    char  encoder_checkpoint_id[65];
    char  teacher_checkpoint_id[65];
    float *features;      /* [Q][D], owned by the proposal */
    float *uncertainty;   /* [Q][1] */
    unsigned char *valid; /* [Q] */
    int   Q, D;
    long  sample_budget;
    long  created_step;
    char  content_hash[65];
} jp_proposal;

typedef struct {
    char  run_id[64];
    char  scene_id[64];
    long  round_id;
    long  parent_commit_id;
    char  left_proposal_hash[65];
    char  right_proposal_hash[65];
    char  arbiter_checkpoint_id[65];
    float *fused_features; /* [Q][D] */
    float *uncertainty;    /* [Q][1] */
    unsigned char *valid;  /* [Q] */
    int   Q, D;
    jp_disposition disposition;
    char  reason_code[32];
    char  content_hash[65];
} jp_commit;

/* Validate a proposal against the round's expectations.
 * Returns 0 if valid; nonzero reason codes are documented at G4. */
int jp_bus_validate_proposal(const jp_proposal *p, const char *scene_id,
                             long round_id, long expected_budget);
/* Compute the canonical content hash of a proposal. */
int jp_bus_hash_proposal(jp_proposal *p);

#endif /* JEPA_BUS_H */
