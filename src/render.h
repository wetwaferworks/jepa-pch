/* render.h ... deterministic CPU renderer (brief section 4).
 * Ray intersections against spheres, axis-aligned boxes and the
 * ground plane; simple diffuse shading. Pure function of scene,
 * camera and frame: same inputs, same pixels, bit for bit on a given
 * machine. Outputs are the observation (RGB) plus evaluation-only
 * buffers (z-depth and object IDs) that the dataset writer keeps on
 * the truth side. ID values: 0 = background, 1..n = objects in scene
 * order, 255 = ground plane. */
#ifndef JEPA_RENDER_H
#define JEPA_RENDER_H

#include "scene.h"
#include "camera.h"

#define JP_ID_BACKGROUND 0
#define JP_ID_GROUND 255
#define JP_NEAR_PLANE 0.1f
#define JP_FAR_PLANE 100.0f

typedef struct {
    float         *rgb;    /* [3][H][W] floats in [0,1] */
    float         *depth;  /* [H][W] z-depth; JP_FAR_PLANE if no hit */
    unsigned char *ids;    /* [H][W] */
    int W, H;
} jp_frame;

/* Allocate/free a frame buffer set. */
int  jp_frame_alloc(jp_frame *fr, int W, int H);
void jp_frame_free(jp_frame *fr);

/* Render one frame. frame_index selects object motion state and must
 * match the camera trajectory index used by the caller. */
void jp_render(const jp_scene *sc, const jp_camera *cam, int frame_index, jp_frame *out);

/* Single-ray query, exposed for fixture tests. Returns the hit
 * distance t along dir (unit), or -1 for a miss. On a hit, *id_out
 * and *normal_out (if non-NULL) describe the surface. */
float jp_render_trace(const jp_scene *sc, int frame_index,
                      jp_vec3 origin, jp_vec3 dir,
                      int *id_out, jp_vec3 *normal_out);

#endif /* JEPA_RENDER_H */
