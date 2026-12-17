/* vec.h ... small float vector helpers (header only). */
#ifndef JEPA_VEC_H
#define JEPA_VEC_H

#include <math.h>

typedef struct { float x, y, z; } jp_vec3;

static inline jp_vec3 jp_v3(float x, float y, float z) { jp_vec3 v = { x, y, z }; return v; }
static inline jp_vec3 jp_vadd(jp_vec3 a, jp_vec3 b) { return jp_v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline jp_vec3 jp_vsub(jp_vec3 a, jp_vec3 b) { return jp_v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline jp_vec3 jp_vscale(jp_vec3 a, float s) { return jp_v3(a.x * s, a.y * s, a.z * s); }
static inline float   jp_vdot(jp_vec3 a, jp_vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline jp_vec3 jp_vcross(jp_vec3 a, jp_vec3 b) {
    return jp_v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float jp_vlen(jp_vec3 a) { return sqrtf(jp_vdot(a, a)); }
static inline jp_vec3 jp_vnorm(jp_vec3 a) {
    float l = jp_vlen(a);
    if (l <= 0.0f) return jp_v3(0, 0, 0);
    return jp_vscale(a, 1.0f / l);
}

#endif /* JEPA_VEC_H */
