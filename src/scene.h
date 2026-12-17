/* scene.h ... seeded synthetic scene generator (brief section 4).
 * A scene is exact state: object list, ground plane, light, background.
 * It is stored separately from observations and is written only to the
 * evaluation side of a dataset. The generator is a pure function of
 * (seed, generator version): same seed, same scene, byte for byte. */
#ifndef JEPA_SCENE_H
#define JEPA_SCENE_H

#include <stdint.h>
#include "vec.h"

#define JP_SCENE_MAX_OBJECTS 5
#define JP_GENERATOR_VERSION "0.1.0"

enum { JP_OBJ_SPHERE = 0, JP_OBJ_BOX = 1 };

typedef struct {
    int     type;        /* JP_OBJ_SPHERE or JP_OBJ_BOX */
    jp_vec3 center;      /* base position (frame 0) */
    float   radius;      /* sphere only */
    jp_vec3 half;        /* box half extents only */
    jp_vec3 color;       /* albedo, components in [0,1] */
    jp_vec3 velocity;    /* world units per frame step (usually 0) */
} jp_object;

typedef struct {
    uint64_t  seed;
    int       family;        /* seed / 100000: splits own disjoint blocks */
    int       n_objects;     /* 1..JP_SCENE_MAX_OBJECTS */
    jp_object objects[JP_SCENE_MAX_OBJECTS];
    float     ground_y;      /* ground plane height */
    jp_vec3   ground_color;
    jp_vec3   bg_horizon;
    jp_vec3   bg_zenith;
    jp_vec3   light_dir;     /* unit vector pointing toward the light */
} jp_scene;

/* Generate a scene from a seed. family is derived from the seed. */
void jp_scene_generate(jp_scene *sc, uint64_t seed);
/* Center of object i at the given frame (base + velocity * frame). */
jp_vec3 jp_scene_object_center(const jp_scene *sc, int i, int frame);

#endif /* JEPA_SCENE_H */
