/* teacher.c ... EMA target encoder state (brief section 6.1).
 * The teacher is a flat FP32 weight buffer with the same layout as
 * the context encoder's weights, plus the EMA rule and a SHA-256
 * provenance hash. It holds no forward machinery of its own: the
 * training driver instantiates an encoder over these weights to
 * produce targets (stop-gradient by construction... the teacher
 * buffer is only ever written by jp_teacher_init_from and
 * jp_teacher_ema_update). */
#include "teacher.h"

#include <stdlib.h>
#include <string.h>

#include "sha256.h"

struct jp_teacher {
    float tau;
    float *w;      /* flat encoder-layout weights */
    long n;        /* number of weights; 0 until bound */
};

jp_teacher *jp_teacher_create(const jp_teacher_config *cfg) {
    jp_teacher *t = calloc(1, sizeof *t);
    if (!t) return NULL;
    t->tau = cfg ? cfg->tau : 0.99f;
    return t;
}

void jp_teacher_destroy(jp_teacher *t) {
    if (!t) return;
    free(t->w);
    free(t);
}

int jp_teacher_init_from(jp_teacher *t, const float *weights, long n) {
    float *w = malloc(sizeof(float) * (size_t)n);
    if (!w) return -1;
    memcpy(w, weights, sizeof(float) * (size_t)n);
    free(t->w);
    t->w = w;
    t->n = n;
    return 0;
}

int jp_teacher_ema_update(jp_teacher *t, const float *context_weights,
                          long n_weights) {
    if (!t || !t->w || t->n != n_weights) return -1;
    float tau = t->tau;
    for (long i = 0; i < n_weights; i++)
        t->w[i] = tau * t->w[i] + (1.0f - tau) * context_weights[i];
    return 0;
}

const float *jp_teacher_weights(const jp_teacher *t, long *n_out) {
    if (n_out) *n_out = t ? t->n : 0;
    return t ? t->w : NULL;
}

int jp_teacher_hash(const jp_teacher *t, char hex[65]) {
    if (!t || !t->w || t->n <= 0) return -1;
    jp_sha256_hex(t->w, sizeof(float) * (size_t)t->n, hex);
    return 0;
}
