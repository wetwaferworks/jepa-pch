/* workspace.h ... the shared latent workspace (G3 directive
 * section 5): controlled communication between the hemispheres
 * without either overwriting the other's private state. This is
 * the simple bounded implementation the directive asks for
 * first; it is a protocol, not a third model.
 *
 * Rules enforced by construction:
 *  - Publication and read phases are separate. A step is opened
 *    (jp_ws_begin_step), receives at most one publication per
 *    source, and is then sealed (jp_ws_seal_step). Publishing
 *    with no open step, publishing twice for one source in one
 *    step, or reopening a step id all fail loudly.
 *  - Published representations are immutable: publication
 *    copies the caller's buffer, and no API mutates a stored
 *    publication. A sealed step can never be written again.
 *  - No same-step recursive communication: jp_ws_read only
 *    ever returns publications from sealed steps STRICTLY
 *    OLDER than the caller's current step. Feedback (including
 *    metacognate output, source JP_WS_META) therefore reaches
 *    a hemisphere only at a subsequent processing boundary.
 *  - Every publication appends an audit record carrying a
 *    SHA-256 content hash chained to the previous record's
 *    hash, so the commit history is auditable end to end
 *    (jp_ws_audit_verify). Provenance only, per the house
 *    sha256 contract; not a security claim.
 *  - Storage is bounded: only the newest `steps_kept` sealed
 *    steps are retained for reading; older steps expire. The
 *    audit history itself is retained in full for the life of
 *    the workspace object.
 *
 * Each publication carries an explicit source id, a temporal
 * id (the frame index it summarizes), an uncertainty scalar,
 * and a fixed-dimension latent vector (the tensor dimension is
 * set at creation and checked on every call).
 */
#ifndef JEPA_WORKSPACE_H
#define JEPA_WORKSPACE_H

typedef enum {
    JP_WS_LEFT = 0,
    JP_WS_RIGHT = 1,
    JP_WS_META = 2,
    JP_WS_N_SOURCES = 3
} jp_ws_source;

typedef struct jp_workspace jp_workspace;

typedef struct {
    int dim;          /* latent width of every publication */
    int steps_kept;   /* sealed steps retained for reading */
} jp_ws_config;

jp_workspace *jp_ws_create(const jp_ws_config *cfg);
void jp_ws_destroy(jp_workspace *ws);

/* Open the publication phase for `step`. Fails if a step is
 * already open or `step` is not greater than every previously
 * begun step. */
int jp_ws_begin_step(jp_workspace *ws, long step);
/* Publish one representation for `source` into the open step.
 * features [dim] is copied. Fails if no step is open or the
 * source already published in this step. */
int jp_ws_publish(jp_workspace *ws, int source, const float *features,
                  float uncertainty, long temporal_id);
/* Seal the open step. After sealing, its publications are
 * immutable and become readable by later steps. */
int jp_ws_seal_step(jp_workspace *ws);

/* Read the newest sealed publication from `source` whose step
 * is strictly less than `current_step`. Returns 1 and fills
 * the outputs when found, 0 when no such publication exists
 * (never published, or already expired). */
int jp_ws_read(const jp_workspace *ws, long current_step, int source,
               float *features_out, float *uncertainty_out,
               long *temporal_out, long *step_out);

/* Audit: number of publications recorded, chain verification
 * (0 = intact), and per-record inspection (hash as hex). */
long jp_ws_audit_count(const jp_workspace *ws);
int jp_ws_audit_verify(const jp_workspace *ws);
int jp_ws_audit_record(const jp_workspace *ws, long idx, long *step_out,
                       int *source_out, char hash_hex[65]);

#endif /* JEPA_WORKSPACE_H */
