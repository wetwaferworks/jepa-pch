/* tsm.c ... bounded temporal-spatial memory. See tsm.h for the
 * contract. Storage is a ring buffer; logical order (oldest
 * first) is recovered through the head index, so expiration is
 * O(1) and the retained set is always the most recent
 * `capacity` pushes, in push order. All operations are
 * deterministic: no clocks, no addresses, no RNG. */
#include "tsm.h"

#include <stdlib.h>
#include <string.h>

struct jp_tsm {
    int capacity;
    int d_model;
    int count;          /* entries currently retained */
    int head;           /* ring index of the oldest entry */
    float *latent;      /* [capacity][D] */
    long *temporal;     /* [capacity] */
    long *step;         /* [capacity] */
    float *residual;    /* [capacity] */
};

jp_tsm *jp_tsm_create(const jp_tsm_config *cfg) {
    if (!cfg || cfg->capacity < 1 || cfg->d_model < 1) return NULL;
    jp_tsm *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->capacity = cfg->capacity;
    m->d_model = cfg->d_model;
    size_t cap = (size_t)cfg->capacity;
    m->latent = malloc(sizeof(float) * cap * (size_t)cfg->d_model);
    m->temporal = malloc(sizeof(long) * cap);
    m->step = malloc(sizeof(long) * cap);
    m->residual = malloc(sizeof(float) * cap);
    if (!m->latent || !m->temporal || !m->step || !m->residual) {
        jp_tsm_destroy(m);
        return NULL;
    }
    return m;
}

void jp_tsm_destroy(jp_tsm *m) {
    if (!m) return;
    free(m->latent);
    free(m->temporal);
    free(m->step);
    free(m->residual);
    free(m);
}

void jp_tsm_reset(jp_tsm *m) {
    if (!m) return;
    m->count = 0;
    m->head = 0;
    memset(m->latent, 0, sizeof(float) * (size_t)m->capacity * (size_t)m->d_model);
    memset(m->temporal, 0, sizeof(long) * (size_t)m->capacity);
    memset(m->step, 0, sizeof(long) * (size_t)m->capacity);
    memset(m->residual, 0, sizeof(float) * (size_t)m->capacity);
}

int jp_tsm_count(const jp_tsm *m) { return m ? m->count : 0; }
int jp_tsm_capacity(const jp_tsm *m) { return m ? m->capacity : 0; }

static int ring_at(const jp_tsm *m, int logical) {
    return (m->head + logical) % m->capacity;
}

int jp_tsm_push(jp_tsm *m, const float *latent, long temporal_id,
                long step_id, float residual) {
    if (!m || !latent) return -1;
    int slot;
    if (m->count < m->capacity) {
        slot = ring_at(m, m->count);
        m->count++;
    } else {
        slot = m->head;                    /* expire the oldest */
        m->head = (m->head + 1) % m->capacity;
    }
    memcpy(m->latent + (size_t)slot * (size_t)m->d_model, latent,
           sizeof(float) * (size_t)m->d_model);
    m->temporal[slot] = temporal_id;
    m->step[slot] = step_id;
    m->residual[slot] = residual;
    return 0;
}

int jp_tsm_read_mean(const jp_tsm *m, float *out) {
    if (!m || !out) return -1;
    memset(out, 0, sizeof(float) * (size_t)m->d_model);
    if (m->count == 0) return 0;
    for (int i = 0; i < m->count; i++) {
        const float *e = m->latent + (size_t)ring_at(m, i) * (size_t)m->d_model;
        for (int d = 0; d < m->d_model; d++) out[d] += e[d];
    }
    float inv = 1.0f / (float)m->count;
    for (int d = 0; d < m->d_model; d++) out[d] *= inv;
    return m->count;
}

const float *jp_tsm_entry_latent(const jp_tsm *m, int i) {
    if (!m || i < 0 || i >= m->count) return NULL;
    return m->latent + (size_t)ring_at(m, i) * (size_t)m->d_model;
}

long jp_tsm_entry_temporal(const jp_tsm *m, int i) {
    if (!m || i < 0 || i >= m->count) return -1;
    return m->temporal[ring_at(m, i)];
}

long jp_tsm_entry_step(const jp_tsm *m, int i) {
    if (!m || i < 0 || i >= m->count) return -1;
    return m->step[ring_at(m, i)];
}

float jp_tsm_entry_residual(const jp_tsm *m, int i) {
    if (!m || i < 0 || i >= m->count) return 0.0f;
    return m->residual[ring_at(m, i)];
}

/* State layout (floats): [0]=count, [1]=head, then per ring
 * slot: temporal (as float; ids are small), step, residual,
 * latent[D]. Capacity and D come from the destination store,
 * so a state only loads into an identically configured TSM. */
long jp_tsm_state_floats(const jp_tsm *m) {
    if (!m) return -1;
    return 2 + (long)m->capacity * (3 + m->d_model);
}

int jp_tsm_write_state(const jp_tsm *m, float *buf, long n) {
    if (!m || !buf || n < jp_tsm_state_floats(m)) return -1;
    long o = 0;
    buf[o++] = (float)m->count;
    buf[o++] = (float)m->head;
    for (int s = 0; s < m->capacity; s++) {
        buf[o++] = (float)m->temporal[s];
        buf[o++] = (float)m->step[s];
        buf[o++] = m->residual[s];
        memcpy(buf + o, m->latent + (size_t)s * (size_t)m->d_model,
               sizeof(float) * (size_t)m->d_model);
        o += m->d_model;
    }
    return 0;
}

int jp_tsm_read_state(jp_tsm *m, const float *buf, long n) {
    if (!m || !buf || n < jp_tsm_state_floats(m)) return -1;
    long o = 0;
    int count = (int)buf[o++];
    int head = (int)buf[o++];
    if (count < 0 || count > m->capacity || head < 0 || head >= m->capacity)
        return -1;
    m->count = count;
    m->head = head;
    for (int s = 0; s < m->capacity; s++) {
        m->temporal[s] = (long)buf[o++];
        m->step[s] = (long)buf[o++];
        m->residual[s] = buf[o++];
        memcpy(m->latent + (size_t)s * (size_t)m->d_model, buf + o,
               sizeof(float) * (size_t)m->d_model);
        o += m->d_model;
    }
    return 0;
}
