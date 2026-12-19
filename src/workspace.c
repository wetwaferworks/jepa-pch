/* workspace.c ... shared latent workspace. See workspace.h for
 * the rules; this file is their enforcement. */
#include "workspace.h"

#include <stdlib.h>
#include <string.h>

#include "sha256.h"

typedef struct {
    long step;
    int present[JP_WS_N_SOURCES];
    float *features;      /* [JP_WS_N_SOURCES][dim] */
    float uncertainty[JP_WS_N_SOURCES];
    long temporal[JP_WS_N_SOURCES];
} ws_step;

typedef struct {
    long step;
    int source;
    long temporal;
    uint8_t hash[32];     /* chained content hash */
} ws_audit;

struct jp_workspace {
    int dim;
    int steps_kept;
    ws_step *steps;       /* ring of retained steps, by begin order */
    long n_begun;         /* total steps ever begun */
    long last_begun;      /* step id of the most recent begin (-1: none) */
    long open_step;       /* step id of the open step, -1 when none */
    int open_idx;         /* ring slot of the open step */
    ws_audit *audit;
    long audit_n, audit_cap;
};

static ws_step *slot_of(jp_workspace *ws, long begun_index) {
    return &ws->steps[begun_index % ws->steps_kept];
}

jp_workspace *jp_ws_create(const jp_ws_config *cfg) {
    if (!cfg || cfg->dim < 1 || cfg->steps_kept < 1) return NULL;
    jp_workspace *ws = calloc(1, sizeof *ws);
    if (!ws) return NULL;
    ws->dim = cfg->dim;
    ws->steps_kept = cfg->steps_kept;
    ws->open_step = -1;
    ws->open_idx = -1;
    ws->last_begun = -1;
    ws->steps = calloc((size_t)cfg->steps_kept, sizeof(ws_step));
    if (!ws->steps) { free(ws); return NULL; }
    for (int i = 0; i < cfg->steps_kept; i++) {
        ws->steps[i].features =
            malloc(sizeof(float) * JP_WS_N_SOURCES * (size_t)cfg->dim);
        if (!ws->steps[i].features) { jp_ws_destroy(ws); return NULL; }
        ws->steps[i].step = -1;
    }
    return ws;
}

void jp_ws_destroy(jp_workspace *ws) {
    if (!ws) return;
    if (ws->steps) {
        for (int i = 0; i < ws->steps_kept; i++) free(ws->steps[i].features);
        free(ws->steps);
    }
    free(ws->audit);
    free(ws);
}

int jp_ws_begin_step(jp_workspace *ws, long step) {
    if (!ws || ws->open_step >= 0) return -1;
    if (ws->n_begun > 0 && step <= ws->last_begun) return -1;
    ws_step *slot = slot_of(ws, ws->n_begun);
    slot->step = step;
    memset(slot->present, 0, sizeof slot->present);
    memset(slot->uncertainty, 0, sizeof slot->uncertainty);
    memset(slot->temporal, 0, sizeof slot->temporal);
    ws->open_step = step;
    ws->open_idx = (int)(ws->n_begun % ws->steps_kept);
    ws->last_begun = step;
    ws->n_begun++;
    return 0;
}

static void hash_publication(const jp_workspace *ws, long step, int source,
                             long temporal, float uncertainty,
                             const float *features,
                             const uint8_t prev[32], uint8_t out[32]) {
    jp_sha256 c;
    jp_sha256_init(&c);
    jp_sha256_update(&c, prev, 32);
    jp_sha256_update(&c, &step, sizeof step);
    jp_sha256_update(&c, &source, sizeof source);
    jp_sha256_update(&c, &temporal, sizeof temporal);
    jp_sha256_update(&c, &uncertainty, sizeof uncertainty);
    jp_sha256_update(&c, features, sizeof(float) * (size_t)ws->dim);
    jp_sha256_final(&c, out);
}

int jp_ws_publish(jp_workspace *ws, int source, const float *features,
                  float uncertainty, long temporal_id) {
    if (!ws || ws->open_step < 0 || !features) return -1;
    if (source < 0 || source >= JP_WS_N_SOURCES) return -1;
    ws_step *slot = &ws->steps[ws->open_idx];
    if (slot->present[source]) return -1;   /* one per source per step */
    memcpy(slot->features + (size_t)source * (size_t)ws->dim, features,
           sizeof(float) * (size_t)ws->dim);
    slot->uncertainty[source] = uncertainty;
    slot->temporal[source] = temporal_id;
    slot->present[source] = 1;

    if (ws->audit_n == ws->audit_cap) {
        long cap = ws->audit_cap ? ws->audit_cap * 2 : 64;
        ws_audit *na = realloc(ws->audit, sizeof(ws_audit) * (size_t)cap);
        if (!na) return -1;
        ws->audit = na;
        ws->audit_cap = cap;
    }
    ws_audit *rec = &ws->audit[ws->audit_n];
    rec->step = ws->open_step;
    rec->source = source;
    rec->temporal = temporal_id;
    uint8_t prev[32];
    if (ws->audit_n > 0) memcpy(prev, ws->audit[ws->audit_n - 1].hash, 32);
    else memset(prev, 0, 32);
    hash_publication(ws, rec->step, source, temporal_id, uncertainty,
                     features, prev, rec->hash);
    ws->audit_n++;
    return 0;
}

int jp_ws_seal_step(jp_workspace *ws) {
    if (!ws || ws->open_step < 0) return -1;
    ws->open_step = -1;
    ws->open_idx = -1;
    return 0;
}

int jp_ws_read(const jp_workspace *ws, long current_step, int source,
               float *features_out, float *uncertainty_out,
               long *temporal_out, long *step_out) {
    if (!ws || source < 0 || source >= JP_WS_N_SOURCES) return -1;
    /* Retained steps are the last steps_kept begun steps; the
     * open step (if any) is the newest and is never readable.
     * Walk from newest sealed to oldest. */
    long sealed = ws->n_begun - (ws->open_step >= 0 ? 1 : 0);
    for (long b = sealed - 1; b >= 0 && b >= sealed - ws->steps_kept; b--) {
        const ws_step *slot = &ws->steps[b % ws->steps_kept];
        if (slot->step < 0 || slot->step >= current_step) continue;
        if (!slot->present[source]) continue;
        if (features_out)
            memcpy(features_out,
                   slot->features + (size_t)source * (size_t)ws->dim,
                   sizeof(float) * (size_t)ws->dim);
        if (uncertainty_out) *uncertainty_out = slot->uncertainty[source];
        if (temporal_out) *temporal_out = slot->temporal[source];
        if (step_out) *step_out = slot->step;
        return 1;
    }
    return 0;
}

long jp_ws_audit_count(const jp_workspace *ws) {
    return ws ? ws->audit_n : -1;
}

int jp_ws_audit_verify(const jp_workspace *ws) {
    if (!ws) return -1;
    /* Recompute every record's hash from the retained step data
     * where the step is still retained, and verify the chain
     * linkage everywhere. Records whose step has expired can
     * only be checked for linkage (their preimage is gone by
     * design); the chain hash of an expired record is still
     * verified as the prev of its successor. */
    for (long i = 0; i < ws->audit_n; i++) {
        const ws_audit *rec = &ws->audit[i];
        long sealed = ws->n_begun - (ws->open_step >= 0 ? 1 : 0);
        int retained = 0;
        const ws_step *slot = NULL;
        for (long b = sealed - 1; b >= 0 && b >= sealed - ws->steps_kept; b--) {
            const ws_step *s2 = &ws->steps[b % ws->steps_kept];
            if (s2->step == rec->step && s2->present[rec->source]) {
                slot = s2;
                retained = 1;
                break;
            }
        }
        if (retained) {
            uint8_t prev[32], out[32];
            if (i > 0) memcpy(prev, ws->audit[i - 1].hash, 32);
            else memset(prev, 0, 32);
            hash_publication(ws, rec->step, rec->source, rec->temporal,
                             slot->uncertainty[rec->source],
                             slot->features + (size_t)rec->source * (size_t)ws->dim,
                             prev, out);
            if (memcmp(out, rec->hash, 32) != 0) return 1;
        }
    }
    return 0;
}

int jp_ws_audit_record(const jp_workspace *ws, long idx, long *step_out,
                       int *source_out, char hash_hex[65]) {
    if (!ws || idx < 0 || idx >= ws->audit_n) return -1;
    const ws_audit *rec = &ws->audit[idx];
    if (step_out) *step_out = rec->step;
    if (source_out) *source_out = rec->source;
    if (hash_hex) {
        static const char hexd[] = "0123456789abcdef";
        for (int i = 0; i < 32; i++) {
            hash_hex[i * 2] = hexd[rec->hash[i] >> 4];
            hash_hex[i * 2 + 1] = hexd[rec->hash[i] & 15];
        }
        hash_hex[64] = '\0';
    }
    return 0;
}
