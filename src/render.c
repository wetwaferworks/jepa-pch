#include "render.h"

#include <math.h>
#include <stdlib.h>
#include "types.h"

int jp_frame_alloc(jp_frame *fr, int W, int H) {
    fr->W = W;
    fr->H = H;
    fr->rgb = malloc(sizeof(float) * 3u * (size_t)W * (size_t)H);
    fr->depth = malloc(sizeof(float) * (size_t)W * (size_t)H);
    fr->ids = malloc((size_t)W * (size_t)H);
    if (!fr->rgb || !fr->depth || !fr->ids) {
        jp_frame_free(fr);
        return -1;
    }
    return 0;
}

void jp_frame_free(jp_frame *fr) {
    free(fr->rgb);
    free(fr->depth);
    free(fr->ids);
    fr->rgb = NULL;
    fr->depth = NULL;
    fr->ids = NULL;
}

static float hit_sphere(jp_vec3 o, jp_vec3 d, jp_vec3 c, float r, jp_vec3 *n_out) {
    jp_vec3 oc = jp_vsub(o, c);
    float b = jp_vdot(oc, d);
    float cc = jp_vdot(oc, oc) - r * r;
    float disc = b * b - cc;
    if (disc < 0.0f) return -1.0f;
    float sq = sqrtf(disc);
    float t = -b - sq;
    if (t < JP_NEAR_PLANE) t = -b + sq;
    if (t < JP_NEAR_PLANE) return -1.0f;
    if (n_out) {
        jp_vec3 p = jp_vadd(o, jp_vscale(d, t));
        *n_out = jp_vnorm(jp_vsub(p, c));
    }
    return t;
}

static float hit_box(jp_vec3 o, jp_vec3 d, jp_vec3 mn, jp_vec3 mx, jp_vec3 *n_out) {
    float oa[3] = { o.x, o.y, o.z };
    float da[3] = { d.x, d.y, d.z };
    float na[3] = { mn.x, mn.y, mn.z };
    float xa[3] = { mx.x, mx.y, mx.z };
    float tmin = JP_NEAR_PLANE, tmax = JP_FAR_PLANE;
    int axis = -1;
    float sign = 0.0f;
    for (int i = 0; i < 3; i++) {
        if (fabsf(da[i]) < 1e-12f) {
            if (oa[i] < na[i] || oa[i] > xa[i]) return -1.0f;
            continue;
        }
        float inv = 1.0f / da[i];
        float t0 = (na[i] - oa[i]) * inv;
        float t1 = (xa[i] - oa[i]) * inv;
        float s = -1.0f;
        if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; s = 1.0f; }
        if (t0 > tmin) { tmin = t0; axis = i; sign = s; }
        if (t1 < tmax) tmax = t1;
        if (tmax < tmin) return -1.0f;
    }
    if (axis < 0) return -1.0f; /* origin inside the box: no entry face */
    if (n_out) {
        float comp[3] = { 0, 0, 0 };
        comp[axis] = sign;
        *n_out = jp_v3(comp[0], comp[1], comp[2]);
    }
    return tmin;
}

float jp_render_trace(const jp_scene *sc, int frame_index,
                      jp_vec3 origin, jp_vec3 dir,
                      int *id_out, jp_vec3 *normal_out) {
    float best = JP_FAR_PLANE;
    int best_id = JP_ID_BACKGROUND;
    jp_vec3 best_n = jp_v3(0, 1, 0);

    /* Ground plane y = ground_y. */
    if (fabsf(dir.y) > 1e-12f) {
        float t = (sc->ground_y - origin.y) / dir.y;
        if (t >= JP_NEAR_PLANE && t < best) {
            best = t;
            best_id = JP_ID_GROUND;
            best_n = jp_v3(0, 1, 0);
        }
    }
    for (int i = 0; i < sc->n_objects; i++) {
        const jp_object *o = &sc->objects[i];
        jp_vec3 c = jp_scene_object_center(sc, i, frame_index);
        jp_vec3 n;
        float t;
        if (o->type == JP_OBJ_SPHERE) {
            t = hit_sphere(origin, dir, c, o->radius, &n);
        } else {
            jp_vec3 mn = jp_vsub(c, o->half);
            jp_vec3 mx = jp_vadd(c, o->half);
            t = hit_box(origin, dir, mn, mx, &n);
        }
        if (t > 0.0f && t < best) {
            best = t;
            best_id = i + 1;
            best_n = n;
        }
    }
    if (best_id == JP_ID_BACKGROUND) return -1.0f;
    if (id_out) *id_out = best_id;
    if (normal_out) *normal_out = best_n;
    return best;
}

static jp_vec3 shade(const jp_scene *sc, const jp_object *o, jp_vec3 n) {
    float diff = jp_vdot(n, sc->light_dir);
    if (diff < 0.0f) diff = 0.0f;
    float s = 0.25f + 0.75f * diff;
    return jp_vscale(o ? o->color : sc->ground_color, s);
}

void jp_render(const jp_scene *sc, const jp_camera *cam, int frame_index, jp_frame *out) {
    int W = cam->W, H = cam->H;
    for (int py = 0; py < H; py++) {
        for (int px = 0; px < W; px++) {
            float u = px + 0.5f, v = py + 0.5f;
            jp_vec3 dir = jp_camera_ray_dir(cam, u, v);
            int id;
            jp_vec3 n;
            float t = jp_render_trace(sc, frame_index, cam->t, dir, &id, &n);
            size_t pix = (size_t)py * (size_t)W + (size_t)px;
            jp_vec3 col;
            float zdepth;
            if (t < 0.0f) {
                float m = dir.y * 1.5f + 0.5f;
                if (m < 0.0f) m = 0.0f;
                if (m > 1.0f) m = 1.0f;
                col = jp_v3(
                    sc->bg_horizon.x + (sc->bg_zenith.x - sc->bg_horizon.x) * m,
                    sc->bg_horizon.y + (sc->bg_zenith.y - sc->bg_horizon.y) * m,
                    sc->bg_horizon.z + (sc->bg_zenith.z - sc->bg_horizon.z) * m);
                zdepth = JP_FAR_PLANE;
                out->ids[pix] = JP_ID_BACKGROUND;
            } else {
                const jp_object *o = (id >= 1 && id <= sc->n_objects) ? &sc->objects[id - 1] : NULL;
                col = shade(sc, o, n);
                /* z-depth: camera-space z of the hit point. */
                jp_vec3 hit = jp_vadd(cam->t, jp_vscale(dir, t));
                jp_vec3 q = jp_vsub(hit, cam->t);
                zdepth = cam->R[2] * q.x + cam->R[5] * q.y + cam->R[8] * q.z;
                out->ids[pix] = (unsigned char)id;
            }
            out->depth[pix] = zdepth;
            out->rgb[jp_idx_rgb(0, 0, py, px, H, W)] = col.x;
            out->rgb[jp_idx_rgb(0, 1, py, px, H, W)] = col.y;
            out->rgb[jp_idx_rgb(0, 2, py, px, H, W)] = col.z;
        }
    }
}
