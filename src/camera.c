#include "camera.h"

#include <math.h>
#include "types.h"

void jp_camera_init(jp_camera *cam, int W, int H, float fov_deg) {
    cam->W = W;
    cam->H = H;
    float f = (float)(W * 0.5) / tanf(fov_deg * (float)JP_PI / 360.0f);
    cam->fx = f;
    cam->fy = f;
    cam->cx = W * 0.5f;
    cam->cy = H * 0.5f;
    jp_camera_identity_pose(cam);
}

void jp_camera_identity_pose(jp_camera *cam) {
    static const float I[9] = { 1,0,0, 0,1,0, 0,0,1 };
    for (int i = 0; i < 9; i++) cam->R[i] = I[i];
    cam->t = jp_v3(0, 0, 0);
}

void jp_camera_look_at(jp_camera *cam, jp_vec3 eye, jp_vec3 target) {
    jp_vec3 zaxis = jp_vnorm(jp_vsub(target, eye));        /* cam +Z in world */
    jp_vec3 up = jp_v3(0, 1, 0);
    jp_vec3 xaxis = jp_vnorm(jp_vcross(up, zaxis));        /* cam +X in world */
    jp_vec3 yaxis = jp_vcross(zaxis, xaxis);               /* cam +Y in world */
    cam->R[0] = xaxis.x; cam->R[1] = yaxis.x; cam->R[2] = zaxis.x;
    cam->R[3] = xaxis.y; cam->R[4] = yaxis.y; cam->R[5] = zaxis.y;
    cam->R[6] = xaxis.z; cam->R[7] = yaxis.z; cam->R[8] = zaxis.z;
    cam->t = eye;
}

void jp_camera_trajectory(jp_camera *cam, int frame) {
    float f = (float)frame;
    jp_vec3 eye = jp_v3(0.55f * sinf(0.22f * f),
                        0.30f * sinf(0.17f * f + 0.8f),
                        -0.4f + 0.05f * f);
    jp_camera_look_at(cam, eye, jp_v3(0.0f, 0.2f, 5.0f));
}

jp_vec3 jp_camera_ray_dir_cam(const jp_camera *cam, float u, float v) {
    return jp_vnorm(jp_v3((u - cam->cx) / cam->fx, -(v - cam->cy) / cam->fy, 1.0f));
}

jp_vec3 jp_camera_ray_dir(const jp_camera *cam, float u, float v) {
    jp_vec3 d = jp_camera_ray_dir_cam(cam, u, v);
    jp_vec3 w = jp_v3(
        cam->R[0] * d.x + cam->R[1] * d.y + cam->R[2] * d.z,
        cam->R[3] * d.x + cam->R[4] * d.y + cam->R[5] * d.z,
        cam->R[6] * d.x + cam->R[7] * d.y + cam->R[8] * d.z);
    return jp_vnorm(w);
}

int jp_camera_project(const jp_camera *cam, jp_vec3 p, float *u, float *v, float *z_out) {
    jp_vec3 q = jp_vsub(p, cam->t);
    /* cam = R^T * q: rows of R^T are the camera axes. */
    jp_vec3 c = jp_v3(
        cam->R[0] * q.x + cam->R[3] * q.y + cam->R[6] * q.z,
        cam->R[1] * q.x + cam->R[4] * q.y + cam->R[7] * q.z,
        cam->R[2] * q.x + cam->R[5] * q.y + cam->R[8] * q.z);
    if (c.z <= 0.0f) return 0;
    *u = cam->fx * c.x / c.z + cam->cx;
    *v = cam->cy - cam->fy * c.y / c.z;
    if (z_out) *z_out = c.z;
    return 1;
}

jp_vec3 jp_camera_unproject(const jp_camera *cam, float u, float v, float z) {
    jp_vec3 c = jp_v3((u - cam->cx) / cam->fx * z, (cam->cy - v) / cam->fy * z, z);
    jp_vec3 w = jp_v3(
        cam->R[0] * c.x + cam->R[1] * c.y + cam->R[2] * c.z,
        cam->R[3] * c.x + cam->R[4] * c.y + cam->R[5] * c.z,
        cam->R[6] * c.x + cam->R[7] * c.y + cam->R[8] * c.z);
    return jp_vadd(w, cam->t);
}
