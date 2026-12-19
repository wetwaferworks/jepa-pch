/* tsm.h ... bounded temporal-spatial memory (G3 directive
 * section 9). One instance per hemisphere; hemispheres never
 * share a TSM. An entry is one processed frame's pooled latent
 * summary plus its temporal identifier (frame index within its
 * sequence), the processing step that produced it, and the
 * prediction residual (latent loss) observed for that frame's
 * pair. The store is a bounded FIFO: pushing past capacity
 * expires the oldest entry (controlled expiration, directive
 * section 9). Reads never mutate the store. Reset is total and
 * deterministic: after jp_tsm_reset the store is empty and a
 * replay of the same push sequence reproduces the same state
 * bit for bit.
 *
 * Causality discipline: this module records temporal ids but
 * does not police them; the CALLER (dual.c) guarantees that a
 * read for frame t happens before the push of frame t's entry,
 * so a read can only observe entries with temporal ids from
 * frames already processed. The G3.0 suite verifies that
 * discipline end to end on the probe path.
 */
#ifndef JEPA_TSM_H
#define JEPA_TSM_H

typedef struct jp_tsm jp_tsm;

typedef struct {
    int capacity;   /* maximum entries retained (>= 1) */
    int d_model;    /* latent width D of each entry */
} jp_tsm_config;

jp_tsm *jp_tsm_create(const jp_tsm_config *cfg);
void jp_tsm_destroy(jp_tsm *m);
void jp_tsm_reset(jp_tsm *m);
int jp_tsm_count(const jp_tsm *m);
int jp_tsm_capacity(const jp_tsm *m);

/* Append one entry (latent [D] is copied). When full, the
 * oldest entry expires. Returns 0 on success. */
int jp_tsm_push(jp_tsm *m, const float *latent, long temporal_id,
                long step_id, float residual);
/* Mean of the stored latents into out [D]. Returns the number
 * of entries averaged (0 when empty; out is then zeroed). */
int jp_tsm_read_mean(const jp_tsm *m, float *out);
/* Entry access in logical order (0 = oldest retained). */
const float *jp_tsm_entry_latent(const jp_tsm *m, int i);
long jp_tsm_entry_temporal(const jp_tsm *m, int i);
long jp_tsm_entry_step(const jp_tsm *m, int i);
float jp_tsm_entry_residual(const jp_tsm *m, int i);

/* Checkpoint state: a flat float buffer plus a small int
 * header. state_floats() is the exact buffer length for the
 * configured capacity (full or not), so checkpoint layout does
 * not depend on fill level. write/read round-trip exactly. */
long jp_tsm_state_floats(const jp_tsm *m);
int jp_tsm_write_state(const jp_tsm *m, float *buf, long n);
int jp_tsm_read_state(jp_tsm *m, const float *buf, long n);

#endif /* JEPA_TSM_H */
