/* camera.h ... pinhole camera with the brief's exact convention
 * (section 4): right-handed world; in camera coordinates +Z is
 * forward, +X right, +Y up; image y increases downward. Pixel-center
 * coordinates are continuous: pixel index (px,py) has center
 * (px + 0.5, py + 0.5). The unnormalized camera ray through pixel
 * center (u,v) is [(u-cx)/fx, -(v-cy)/fy, 1].
 *
 * R is world-from-camera, stored row major: world = R * cam + t,
 * where the columns of R are the camera axes expressed in world.
 * Depth is always camera-space z of the hit point (z-depth), never
 * ray length. */
#ifndef JEPA_CAMERA_H
#define JEPA_CAMERA_H

#include "vec.h"

typedef struct {
    float fx, fy, cx, cy;
    float R[9];   /* row major world-from-camera rotation */
    jp_vec3 t;    /* camera origin in world */
    int W, H;
} jp_camera;

/* Intrinsics from horizontal FOV (degrees); cx,cy at the image center. */
void jp_camera_init(jp_camera *cam, int W, int H, float fov_deg);
void jp_camera_identity_pose(jp_camera *cam);
/* Build R from eye/target with world up +Y. */
void jp_camera_look_at(jp_camera *cam, jp_vec3 eye, jp_vec3 target);
/* Deterministic bounded trajectory used by the dataset (frame 0..T-1). */
void jp_camera_trajectory(jp_camera *cam, int frame);
/* Unit world-space ray direction through pixel center (u,v). */
jp_vec3 jp_camera_ray_dir(const jp_camera *cam, float u, float v);
/* Unit camera-frame ray direction through pixel center (u,v). */
jp_vec3 jp_camera_ray_dir_cam(const jp_camera *cam, float u, float v);
/* Project a world point; returns 0 if behind the camera. z_out is
 * camera-space z. */
int jp_camera_project(const jp_camera *cam, jp_vec3 p, float *u, float *v, float *z_out);
/* Inverse of project: world point at pixel (u,v) and z-depth z. */
jp_vec3 jp_camera_unproject(const jp_camera *cam, float u, float v, float z);

#endif /* JEPA_CAMERA_H */
