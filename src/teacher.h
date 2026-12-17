/* teacher.h ... EMA target encoder and frozen reference space.
 * INTERFACE ONLY. Gates: G2 (EMA, brief section 6.1) and the Stage B
 * freeze (section 6.2). Contract:
 *   E_target <- tau * E_target + (1 - tau) * E_context, tau = 0.99
 *   z_target  = stop_gradient(E_target(target_rgb, target_coords))
 * The frozen Stage B teacher is a checkpoint with a SHA-256 hash;
 * both hemispheres learn against that one space, and the shared
 * teacher is labeled as a common dependency in every report. The
 * teacher is unavailable at test inference. */
#ifndef JEPA_TEACHER_H
#define JEPA_TEACHER_H

#include <stdint.h>

typedef struct jp_teacher jp_teacher;

typedef struct {
    float tau;        /* EMA coefficient, pilot default 0.99 */
    uint64_t seed;
} jp_teacher_config;

jp_teacher *jp_teacher_create(const jp_teacher_config *cfg);
void jp_teacher_destroy(jp_teacher *t);
/* Bind the teacher to a copy of the given encoder weights. The
 * EMA rule is only defined once bound; ema_update before this
 * (or with a mismatched count) fails loudly. */
int jp_teacher_init_from(jp_teacher *t, const float *weights, long n);
/* One EMA update from the context encoder's weights. */
int jp_teacher_ema_update(jp_teacher *t, const float *context_weights,
                          long n_weights);
/* Read-only access to the bound weights (for target forward
 * passes through an encoder instance and for checkpoints). */
const float *jp_teacher_weights(const jp_teacher *t, long *n_out);
/* SHA-256 (hex) of the frozen teacher weights, for manifests. */
int jp_teacher_hash(const jp_teacher *t, char hex[65]);

#endif /* JEPA_TEACHER_H */
