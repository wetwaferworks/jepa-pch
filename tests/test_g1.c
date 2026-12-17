/* test_g1.c ... gate G1 test runner (brief sections 4, 5, 10, 12).
 *
 * Covers: SHA-256 / RNG support fixtures, camera convention and
 * project/unproject agreement, scene generator round-trip and
 * invariants, renderer fixtures (exact intersections, ordering,
 * clipping, background, reproducibility), retina geometry / validity
 * / ordering / budget / split tests, and dataset leakage and
 * determinism tests (packet headers, truth separation, byte-stable
 * regeneration).
 *
 * Run by `make test`. Exit status is the number of failed checks
 * clamped to 1: 0 means every check passed. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "camera.h"
#include "dataset.h"
#include "imageio.h"
#include "render.h"
#include "retina.h"
#include "rng.h"
#include "scene.h"
#include "sha256.h"
#include "types.h"

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

#define CHECK_NEAR(a, b, eps) do { \
    g_checks++; \
    double _d = fabs((double)(a) - (double)(b)); \
    if (!(_d <= (double)(eps))) { g_failures++; \
        printf("FAIL %s:%d: |%s - %s| = %g > %g (got %g, want %g)\n", \
               __FILE__, __LINE__, #a, #b, _d, (double)(eps), \
               (double)(a), (double)(b)); } \
} while (0)

static int feq(float a, float b, float eps) { return fabsf(a - b) <= eps; }
static int vnear(jp_vec3 a, jp_vec3 b, float eps) {
    return feq(a.x, b.x, eps) && feq(a.y, b.y, eps) && feq(a.z, b.z, eps);
}

/* ---------------------------------------------------------------- */
/* support modules                                                   */
/* ---------------------------------------------------------------- */

static void test_sha256(void) {
    char hex[65];
    jp_sha256_hex("", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    jp_sha256_hex("abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    /* streaming in two parts must match the one-shot result */
    jp_sha256 c;
    uint8_t out[32];
    char hex2[65];
    jp_sha256_init(&c);
    jp_sha256_update(&c, "a", 1);
    jp_sha256_update(&c, "bc", 2);
    jp_sha256_final(&c, out);
    for (int i = 0; i < 32; i++) snprintf(hex2 + 2 * i, 3, "%02x", out[i]);
    hex2[64] = '\0';
    CHECK(strcmp(hex, hex2) == 0);
}

static void test_rng(void) {
    jp_rng a, b, c;
    jp_rng_seed(&a, 42);
    jp_rng_seed(&b, 42);
    jp_rng_seed(&c, 43);
    int same_ab = 1, diff_ac = 0;
    for (int i = 0; i < 1000; i++) {
        uint64_t x = jp_rng_next(&a);
        if (x != jp_rng_next(&b)) same_ab = 0;
        if (x != jp_rng_next(&c)) diff_ac = 1;
    }
    CHECK(same_ab);
    CHECK(diff_ac);
    jp_rng_seed(&a, 7);
    for (int i = 0; i < 1000; i++) {
        double u = jp_rng_uniform(&a);
        CHECK(u >= 0.0 && u < 1.0);
        int k = jp_rng_int(&a, 5);
        CHECK(k >= 0 && k < 5);
    }
}

/* ---------------------------------------------------------------- */
/* camera                                                            */
/* ---------------------------------------------------------------- */

static void test_camera_ray_formula(void) {
    jp_camera cam;
    jp_camera_init(&cam, 64, 64, 60.0f);
    /* f = 32 / tan(30 deg) = 55.4256... */
    CHECK_NEAR(cam.fx, 55.4256, 1e-3);
    CHECK_NEAR(cam.cx, 32.0, 1e-6);
    CHECK_NEAR(cam.cy, 32.0, 1e-6);
    const float pts[4][2] = { {32.5f, 32.5f}, {0.5f, 0.5f}, {63.5f, 10.5f}, {17.25f, 44.75f} };
    for (int i = 0; i < 4; i++) {
        float u = pts[i][0], v = pts[i][1];
        jp_vec3 d = jp_camera_ray_dir_cam(&cam, u, v);
        jp_vec3 want = jp_vnorm(jp_v3((u - cam.cx) / cam.fx, -(v - cam.cy) / cam.fy, 1.0f));
        CHECK(vnear(d, want, 1e-5f));
        CHECK_NEAR(jp_vlen(d), 1.0, 1e-5);
    }
    /* image y is down: a pixel above center must ray upward (+Y cam) */
    jp_vec3 up = jp_camera_ray_dir_cam(&cam, 32.5f, 4.5f);
    CHECK(up.y > 0.0f);
    jp_vec3 dn = jp_camera_ray_dir_cam(&cam, 32.5f, 60.5f);
    CHECK(dn.y < 0.0f);
}

static void test_camera_project_unproject(void) {
    jp_camera cam;
    jp_camera_init(&cam, 64, 64, 60.0f);
    jp_camera_look_at(&cam, jp_v3(1.0f, 0.5f, -2.0f), jp_v3(0.0f, 0.2f, 5.0f));
    const jp_vec3 pts[5] = {
        {0, 0, 5}, {1, 1, 6}, {-1.5f, -0.5f, 4}, {0.3f, 0.9f, 8}, {2.0f, -1.0f, 10}
    };
    for (int i = 0; i < 5; i++) {
        float u, v, z;
        CHECK(jp_camera_project(&cam, pts[i], &u, &v, &z) == 1);
        CHECK(z > 0.0f);
        jp_vec3 back = jp_camera_unproject(&cam, u, v, z);
        CHECK_NEAR(jp_vlen(jp_vsub(back, pts[i])), 0.0, 1e-3);
    }
    /* the other direction: unproject then project is the identity */
    for (int px = 0; px < 64; px += 7) {
        for (int py = 0; py < 64; py += 7) {
            float u = px + 0.5f, v = py + 0.5f;
            jp_vec3 p = jp_camera_unproject(&cam, u, v, 5.0f);
            float u2, v2, z2;
            CHECK(jp_camera_project(&cam, p, &u2, &v2, &z2) == 1);
            CHECK_NEAR(u2, u, 1e-3);
            CHECK_NEAR(v2, v, 1e-3);
            CHECK_NEAR(z2, 5.0, 1e-3);
        }
    }
    /* a point behind an identity camera is rejected */
    jp_camera id;
    jp_camera_init(&id, 64, 64, 60.0f);
    float u, v, z;
    CHECK(jp_camera_project(&id, jp_v3(0, 0, -5), &u, &v, &z) == 0);
    /* unprojected points lie on the camera ray */
    jp_vec3 p = jp_camera_unproject(&id, 40.5f, 20.5f, 3.0f);
    jp_vec3 ray = jp_camera_ray_dir(&id, 40.5f, 20.5f);
    CHECK_NEAR(jp_vlen(jp_vcross(p, ray)), 0.0, 1e-4);
}

static void test_camera_trajectory(void) {
    jp_camera c0, c3;
    jp_camera_init(&c0, 64, 64, 60.0f);
    jp_camera_trajectory(&c0, 0);
    jp_camera_init(&c3, 64, 64, 60.0f);
    jp_camera_trajectory(&c3, 3);
    CHECK(jp_vlen(jp_vsub(c0.t, c3.t)) > 0.05f);
    float u0, v0, u3, v3, z;
    /* an off-axis point: the look-at target itself always projects
     * to the image center, so it cannot show camera motion */
    CHECK(jp_camera_project(&c0, jp_v3(1.5f, -0.5f, 6), &u0, &v0, &z) == 1);
    CHECK(jp_camera_project(&c3, jp_v3(1.5f, -0.5f, 6), &u3, &v3, &z) == 1);
    CHECK(fabsf(u0 - u3) + fabsf(v0 - v3) > 0.05f);
    /* trajectory is deterministic */
    jp_camera c0b;
    jp_camera_init(&c0b, 64, 64, 60.0f);
    jp_camera_trajectory(&c0b, 0);
    CHECK(memcmp(c0.R, c0b.R, sizeof c0.R) == 0);
    CHECK(c0.t.x == c0b.t.x && c0.t.y == c0b.t.y && c0.t.z == c0b.t.z);
}

/* ---------------------------------------------------------------- */
/* scene                                                             */
/* ---------------------------------------------------------------- */

static int scene_fields_equal(const jp_scene *a, const jp_scene *b) {
    if (a->seed != b->seed || a->family != b->family || a->n_objects != b->n_objects)
        return 0;
    if (a->ground_y != b->ground_y) return 0;
    if (!vnear(a->ground_color, b->ground_color, 0) ||
        !vnear(a->bg_horizon, b->bg_horizon, 0) ||
        !vnear(a->bg_zenith, b->bg_zenith, 0) ||
        !vnear(a->light_dir, b->light_dir, 0)) return 0;
    for (int i = 0; i < a->n_objects; i++) {
        const jp_object *x = &a->objects[i], *y = &b->objects[i];
        if (x->type != y->type || x->radius != y->radius) return 0;
        if (!vnear(x->center, y->center, 0) || !vnear(x->half, y->half, 0) ||
            !vnear(x->color, y->color, 0) || !vnear(x->velocity, y->velocity, 0))
            return 0;
    }
    return 1;
}

static void test_scene_roundtrip(void) {
    const uint64_t seeds[6] = { 0, 1, 777, 20261216ull, 21261219ull, 999999937ull };
    for (int i = 0; i < 6; i++) {
        jp_scene a, b;
        jp_scene_generate(&a, seeds[i]);
        jp_scene_generate(&b, seeds[i]);
        CHECK(scene_fields_equal(&a, &b));
        CHECK(a.family == (int)(seeds[i] / 100000ull));
    }
}

static void test_scene_invariants(void) {
    int saw_sphere = 0, saw_box = 0, saw_motion = 0;
    for (int s = 0; s < 200; s++) {
        jp_scene sc;
        jp_scene_generate(&sc, 500000ull + (uint64_t)s * 131ull);
        CHECK(sc.n_objects >= 1 && sc.n_objects <= JP_SCENE_MAX_OBJECTS);
        CHECK_NEAR(jp_vlen(sc.light_dir), 1.0, 1e-4);
        for (int i = 0; i < sc.n_objects; i++) {
            const jp_object *o = &sc.objects[i];
            CHECK(o->color.x >= 0.0f && o->color.x <= 1.0f);
            CHECK(o->color.y >= 0.0f && o->color.y <= 1.0f);
            CHECK(o->color.z >= 0.0f && o->color.z <= 1.0f);
            CHECK(o->center.z >= 3.5f && o->center.z <= 8.5f);
            if (o->type == JP_OBJ_SPHERE) {
                saw_sphere = 1;
                CHECK(o->radius >= 0.4f && o->radius <= 1.1f);
            } else {
                saw_box = 1;
                CHECK(o->half.x >= 0.3f && o->half.x <= 0.9f);
                CHECK(o->half.y >= 0.3f && o->half.y <= 0.9f);
                CHECK(o->half.z >= 0.3f && o->half.z <= 0.9f);
            }
            if (jp_vlen(o->velocity) > 0.0f) saw_motion = 1;
        }
    }
    CHECK(saw_sphere);
    CHECK(saw_box);
    CHECK(saw_motion);
}

static void test_scene_motion(void) {
    jp_scene sc;
    memset(&sc, 0, sizeof sc);
    sc.n_objects = 1;
    sc.objects[0].center = jp_v3(1, 2, 3);
    sc.objects[0].velocity = jp_v3(0.5f, -0.25f, 0.1f);
    jp_vec3 c = jp_scene_object_center(&sc, 0, 4);
    CHECK(vnear(c, jp_v3(3.0f, 1.0f, 3.4f), 1e-5f));
}

/* ---------------------------------------------------------------- */
/* renderer fixtures                                                 */
/* ---------------------------------------------------------------- */

static jp_scene blank_scene(float ground_y) {
    jp_scene sc;
    memset(&sc, 0, sizeof sc);
    sc.seed = 1;
    sc.family = 0;
    sc.n_objects = 0;
    sc.ground_y = ground_y;
    sc.ground_color = jp_v3(0.3f, 0.35f, 0.3f);
    sc.bg_horizon = jp_v3(0.6f, 0.65f, 0.8f);
    sc.bg_zenith = jp_v3(0.3f, 0.35f, 0.6f);
    sc.light_dir = jp_v3(0, 1, 0);
    return sc;
}

static void add_sphere(jp_scene *sc, jp_vec3 c, float r) {
    int i = sc->n_objects++;
    sc->objects[i].type = JP_OBJ_SPHERE;
    sc->objects[i].center = c;
    sc->objects[i].radius = r;
    sc->objects[i].half = jp_v3(0, 0, 0);
    sc->objects[i].color = jp_v3(0.9f, 0.2f, 0.2f);
    sc->objects[i].velocity = jp_v3(0, 0, 0);
}

static void add_box(jp_scene *sc, jp_vec3 c, jp_vec3 half) {
    int i = sc->n_objects++;
    sc->objects[i].type = JP_OBJ_BOX;
    sc->objects[i].center = c;
    sc->objects[i].radius = 0.0f;
    sc->objects[i].half = half;
    sc->objects[i].color = jp_v3(0.2f, 0.9f, 0.2f);
    sc->objects[i].velocity = jp_v3(0, 0, 0);
}

static void test_render_fixtures(void) {
    int id;
    jp_vec3 n;
    float t;

    /* exact sphere hit along +Z */
    jp_scene sc = blank_scene(-1.2f);
    add_sphere(&sc, jp_v3(0, 0, 5), 1.0f);
    t = jp_render_trace(&sc, 0, jp_v3(0, 0, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK_NEAR(t, 4.0, 1e-5);
    CHECK(id == 1);
    CHECK(vnear(n, jp_v3(0, 0, -1), 1e-5f));

    /* sphere miss: ray passes 3 units above the center */
    t = jp_render_trace(&sc, 0, jp_v3(0, 3, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK(t < 0.0f);

    /* sphere straddling the near plane: far root is the hit */
    jp_scene sc2 = blank_scene(-100.0f);
    add_sphere(&sc2, jp_v3(0, 0, 0.05f), 1.0f);
    t = jp_render_trace(&sc2, 0, jp_v3(0, 0, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK_NEAR(t, 1.05, 1e-4);
    CHECK(id == 1);

    /* sphere entirely inside the near plane: clipped, a miss */
    jp_scene sc3 = blank_scene(-100.0f);
    add_sphere(&sc3, jp_v3(0, 0, 0.05f), 0.01f);
    t = jp_render_trace(&sc3, 0, jp_v3(0, 0, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK(t < 0.0f);

    /* exact box hits, front and side */
    jp_scene sc4 = blank_scene(-100.0f);
    add_box(&sc4, jp_v3(0, 0, 5), jp_v3(1, 1, 1));
    t = jp_render_trace(&sc4, 0, jp_v3(0, 0, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK_NEAR(t, 4.0, 1e-5);
    CHECK(id == 1);
    CHECK(vnear(n, jp_v3(0, 0, -1), 1e-5f));
    t = jp_render_trace(&sc4, 0, jp_v3(5, 0, 5), jp_v3(-1, 0, 0), &id, &n);
    CHECK_NEAR(t, 4.0, 1e-5);
    CHECK(vnear(n, jp_v3(1, 0, 0), 1e-5f));
    /* box miss: ray passes above */
    t = jp_render_trace(&sc4, 0, jp_v3(0, 3, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK(t < 0.0f);

    /* ground plane at known depth */
    jp_scene sc5 = blank_scene(-1.2f);
    t = jp_render_trace(&sc5, 0, jp_v3(0, 2, 0), jp_v3(0, -1, 0), &id, &n);
    CHECK_NEAR(t, 3.2, 1e-5);
    CHECK(id == JP_ID_GROUND);
    CHECK(vnear(n, jp_v3(0, 1, 0), 1e-5f));

    /* near/far ordering, both insertion orders */
    jp_scene sc6 = blank_scene(-100.0f);
    add_sphere(&sc6, jp_v3(0, 0, 4), 0.5f);
    add_sphere(&sc6, jp_v3(0, 0, 7), 0.5f);
    t = jp_render_trace(&sc6, 0, jp_v3(0, 0, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK_NEAR(t, 3.5, 1e-5);
    CHECK(id == 1);
    jp_scene sc7 = blank_scene(-100.0f);
    add_sphere(&sc7, jp_v3(0, 0, 7), 0.5f);
    add_sphere(&sc7, jp_v3(0, 0, 4), 0.5f);
    t = jp_render_trace(&sc7, 0, jp_v3(0, 0, 0), jp_v3(0, 0, 1), &id, &n);
    CHECK_NEAR(t, 3.5, 1e-5);
    CHECK(id == 2);

    /* empty scene: up is a miss, down is the ground */
    jp_scene sc8 = blank_scene(-1.2f);
    t = jp_render_trace(&sc8, 0, jp_v3(0, 0, 0), jp_vnorm(jp_v3(0, 1, 0.2f)), &id, &n);
    CHECK(t < 0.0f);
    t = jp_render_trace(&sc8, 0, jp_v3(0, 0, 0), jp_v3(0, -1, 0), &id, &n);
    CHECK(id == JP_ID_GROUND);
    CHECK_NEAR(t, 1.2, 1e-5);
}

static void test_render_images(void) {
    /* empty 8x8: top row background, bottom row ground */
    jp_scene sc = blank_scene(-1.2f);
    jp_camera cam;
    jp_camera_init(&cam, 8, 8, 60.0f);
    jp_frame fr;
    CHECK(jp_frame_alloc(&fr, 8, 8) == 0);
    jp_render(&sc, &cam, 0, &fr);
    CHECK(fr.ids[0] == JP_ID_BACKGROUND);
    CHECK(fr.depth[0] == JP_FAR_PLANE);
    CHECK(fr.ids[7 * 8 + 0] == JP_ID_GROUND);
    CHECK(fr.depth[7 * 8 + 0] < JP_FAR_PLANE);
    jp_frame_free(&fr);

    /* occlusion: the near sphere owns the center pixel */
    jp_scene sc2 = blank_scene(-100.0f);
    add_sphere(&sc2, jp_v3(0, 0, 4), 1.0f);
    add_sphere(&sc2, jp_v3(0, 0, 7), 1.5f);
    jp_camera cam2;
    jp_camera_init(&cam2, 16, 16, 60.0f);
    jp_frame f2;
    CHECK(jp_frame_alloc(&f2, 16, 16) == 0);
    jp_render(&sc2, &cam2, 0, &f2);
    size_t center = (size_t)8 * 16 + 8;
    CHECK(f2.ids[center] == 1);
    CHECK(f2.depth[center] > 2.9f && f2.depth[center] < 3.1f);
    jp_frame_free(&f2);

    /* reproducibility: same scene and camera, byte-identical output */
    jp_scene gen;
    jp_scene_generate(&gen, 777);
    jp_camera cam3;
    jp_camera_init(&cam3, 32, 32, 60.0f);
    jp_camera_trajectory(&cam3, 0);
    jp_frame fa, fb;
    CHECK(jp_frame_alloc(&fa, 32, 32) == 0);
    CHECK(jp_frame_alloc(&fb, 32, 32) == 0);
    jp_render(&gen, &cam3, 0, &fa);
    jp_render(&gen, &cam3, 0, &fb);
    CHECK(memcmp(fa.rgb, fb.rgb, sizeof(float) * 3u * 32u * 32u) == 0);
    CHECK(memcmp(fa.depth, fb.depth, sizeof(float) * 32u * 32u) == 0);
    CHECK(memcmp(fa.ids, fb.ids, 32u * 32u) == 0);
    char ha[65], hb[65];
    jp_sha256_hex(fa.rgb, sizeof(float) * 3u * 32u * 32u, ha);
    jp_sha256_hex(fb.rgb, sizeof(float) * 3u * 32u * 32u, hb);
    CHECK(strcmp(ha, hb) == 0);
    /* a different seed renders differently */
    jp_scene gen2;
    jp_scene_generate(&gen2, 778);
    jp_render(&gen2, &cam3, 0, &fb);
    CHECK(memcmp(fa.rgb, fb.rgb, sizeof(float) * 3u * 32u * 32u) != 0);
    /* camera motion changes the image */
    jp_camera cam4;
    jp_camera_init(&cam4, 32, 32, 60.0f);
    jp_camera_trajectory(&cam4, 1);
    jp_render(&gen, &cam4, 1, &fb);
    CHECK(memcmp(fa.rgb, fb.rgb, sizeof(float) * 3u * 32u * 32u) != 0);
    jp_frame_free(&fa);
    jp_frame_free(&fb);
}

/* ---------------------------------------------------------------- */
/* retina                                                            */
/* ---------------------------------------------------------------- */

#define TW 64
#define TH 64

static jp_retina_params smoke_retina(void) {
    jp_retina_params p;
    p.Nr = 8;
    p.Na = 16;
    p.R = 30.0f;
    p.gamma = 2.0f;
    p.gx = 32.0f;
    p.gy = 32.0f;
    p.taps = 3;
    return p;
}

static float *const_image(float r, float g, float b) {
    float *img = malloc(sizeof(float) * 3u * TW * TH);
    for (int i = 0; i < TW * TH; i++) {
        img[i] = r;
        img[TW * TH + i] = g;
        img[2 * TW * TH + i] = b;
    }
    return img;
}

static float *checker_image(void) {
    float *img = malloc(sizeof(float) * 3u * TW * TH);
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < TH; y++)
            for (int x = 0; x < TW; x++)
                img[(size_t)c * TW * TH + (size_t)y * TW + x] = ((x + y) & 1) ? 1.0f : 0.0f;
    return img;
}

static void test_retina_constant_and_geometry(void) {
    float *img = const_image(0.37f, 0.5f, 0.62f);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();
    const jp_retina_mode modes[4] = {
        JP_RETINA_UNIFORM, JP_RETINA_RADIAL, JP_RETINA_SPIRAL_CW, JP_RETINA_SPIRAL_CCW
    };
    for (int m = 0; m < 4; m++) {
        jp_retina_output out;
        CHECK(jp_retina_sample(img, TW, TH, &cam, &p, modes[m], &out) == 0);
        CHECK(out.n_valid > 0);
        for (int t = 0; t < out.N; t++) {
            if (!out.valid[t]) continue;
            CHECK_NEAR(out.rgb[t * 3], 0.37, 1e-6);
            CHECK_NEAR(out.rgb[t * 3 + 1], 0.5, 1e-6);
            CHECK_NEAR(out.rgb[t * 3 + 2], 0.62, 1e-6);
        }
        jp_retina_output_free(&out);
    }

    /* polar geometry: center token at the gaze, annulus radii and
     * footprints follow the brief's formulas exactly */
    jp_retina_output out;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &out) == 0);
    CHECK(out.N == 1 + 8 * 16);
    CHECK(out.sample_xy[0] == 32.0f && out.sample_xy[1] == 32.0f);
    CHECK(out.valid[0] == 1);
    for (int i = 0; i < 8; i++) {
        float ri = 30.0f * powf(((float)i + 0.5f) / 8.0f, 2.0f);
        float rlo = 30.0f * powf((float)i / 8.0f, 2.0f);
        float rhi = 30.0f * powf((float)(i + 1) / 8.0f, 2.0f);
        for (int k = 0; k < 16; k++) {
            int t = 1 + i * 16 + k;
            float dx = out.sample_xy[t * 2] - 32.0f;
            float dy = out.sample_xy[t * 2 + 1] - 32.0f;
            CHECK_NEAR(sqrtf(dx * dx + dy * dy), ri, 1e-3);
            CHECK_NEAR(out.footprint[t * 2], rhi - rlo, 1e-3);
            CHECK_NEAR(out.footprint[t * 2 + 1], ri * 2.0f * (float)JP_PI / 16.0f, 1e-3);
        }
    }
    jp_retina_output_free(&out);
    free(img);
}

static void test_retina_order_and_mirror(void) {
    float *img = const_image(0.4f, 0.4f, 0.4f);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();
    const jp_retina_mode modes[4] = {
        JP_RETINA_UNIFORM, JP_RETINA_RADIAL, JP_RETINA_SPIRAL_CW, JP_RETINA_SPIRAL_CCW
    };
    for (int m = 0; m < 4; m++) {
        jp_retina_output out;
        CHECK(jp_retina_sample(img, TW, TH, &cam, &p, modes[m], &out) == 0);
        unsigned char *seen = calloc((size_t)out.N, 1);
        int ok = 1;
        for (int i = 0; i < out.N; i++) {
            int t = out.order[i];
            if (t < 0 || t >= out.N || seen[t]) ok = 0;
            else seen[t] = 1;
        }
        CHECK(ok); /* arrival order is a bijection over the token set */
        free(seen);
        if (modes[m] == JP_RETINA_RADIAL)
            for (int i = 0; i < out.N; i++) CHECK(out.order[i] == i);
        jp_retina_output_free(&out);
    }

    /* CW and CCW lattices are mirror images across the horizontal
     * line through the gaze: token (i,k) in CW mirrors token
     * (i, Na-1-k) in CCW. */
    jp_retina_output cw, ccw;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_SPIRAL_CW, &cw) == 0);
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_SPIRAL_CCW, &ccw) == 0);
    CHECK(cw.N == ccw.N);
    for (int i = 0; i < 8; i++) {
        for (int k = 0; k < 16; k++) {
            int a = 1 + i * 16 + k;
            int b = 1 + i * 16 + (16 - 1 - k);
            CHECK_NEAR(cw.sample_xy[a * 2], ccw.sample_xy[b * 2], 1e-4);
            CHECK_NEAR(cw.sample_xy[a * 2 + 1] + ccw.sample_xy[b * 2 + 1], 64.0, 1e-4);
        }
    }
    jp_retina_output_free(&cw);
    jp_retina_output_free(&ccw);

    /* radial, CW and CCW share the same support: identical multisets
     * of radial distances from the gaze */
    jp_retina_output rad;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &rad) == 0);
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_SPIRAL_CW, &cw) == 0);
    float *dr = malloc(sizeof(float) * (size_t)rad.N);
    float *dc = malloc(sizeof(float) * (size_t)cw.N);
    for (int t = 0; t < rad.N; t++) {
        float dx = rad.sample_xy[t * 2] - 32.0f, dy = rad.sample_xy[t * 2 + 1] - 32.0f;
        dr[t] = sqrtf(dx * dx + dy * dy);
        dx = cw.sample_xy[t * 2] - 32.0f, dy = cw.sample_xy[t * 2 + 1] - 32.0f;
        dc[t] = sqrtf(dx * dx + dy * dy);
    }
    int cmpf(const void *a, const void *b) {
        float x = *(const float *)a, y = *(const float *)b;
        return (x > y) - (x < y);
    }
    qsort(dr, (size_t)rad.N, sizeof(float), cmpf);
    qsort(dc, (size_t)cw.N, sizeof(float), cmpf);
    CHECK(rad.N == cw.N);
    for (int t = 0; t < rad.N; t++) CHECK_NEAR(dr[t], dc[t], 1e-4);
    free(dr);
    free(dc);
    jp_retina_output_free(&rad);
    jp_retina_output_free(&cw);
    free(img);
}

static void test_retina_validity(void) {
    float *img = const_image(0.4f, 0.4f, 0.4f);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);

    /* corner gaze: out-of-image centers are invalid, never wrapped
     * or clamped into evidence; with 3x3 taps, validity is exactly
     * "center in bounds" */
    jp_retina_params p = smoke_retina();
    p.gx = 3.0f;
    p.gy = 3.0f;
    jp_retina_output out;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &out) == 0);
    int n_invalid = 0;
    for (int t = 0; t < out.N; t++) {
        float x = out.sample_xy[t * 2], y = out.sample_xy[t * 2 + 1];
        int in = (x >= 0.0f && y >= 0.0f && x <= (float)(TW - 1) && y <= (float)(TH - 1));
        CHECK((int)out.valid[t] == in);
        if (!out.valid[t]) n_invalid++;
    }
    CHECK(n_invalid > 0);
    CHECK(out.n_valid == out.N - n_invalid);
    jp_retina_output_free(&out);

    /* off-center gaze inside the image */
    p.gx = 10.0f;
    p.gy = 50.0f;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &out) == 0);
    CHECK(out.valid[0] == 1);
    CHECK(out.n_valid < out.N);
    jp_retina_output_free(&out);

    /* finite outputs everywhere, unit rays, no NaN at the gaze
     * center (radius zero token) */
    p = smoke_retina();
    const jp_retina_mode modes[5] = {
        JP_RETINA_UNIFORM, JP_RETINA_RADIAL, JP_RETINA_SPIRAL_CW,
        JP_RETINA_SPIRAL_CCW, JP_RETINA_RADIAL
    };
    for (int m = 0; m < 5; m++) {
        CHECK(jp_retina_sample(img, TW, TH, &cam, &p, modes[m], &out) == 0);
        for (int t = 0; t < out.N; t++) {
            CHECK(isfinite(out.sample_xy[t * 2]) && isfinite(out.sample_xy[t * 2 + 1]));
            CHECK(isfinite(out.footprint[t * 2]) && isfinite(out.footprint[t * 2 + 1]));
            CHECK(isfinite(out.rgb[t * 3]) && isfinite(out.rgb[t * 3 + 1]) &&
                  isfinite(out.rgb[t * 3 + 2]));
            jp_vec3 r = jp_v3(out.ray[t * 3], out.ray[t * 3 + 1], out.ray[t * 3 + 2]);
            CHECK_NEAR(jp_vlen(r), 1.0, 1e-4);
        }
        jp_retina_output_free(&out);
    }
    free(img);
}

static void test_retina_antialiasing(void) {
    float *img = checker_image();
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();
    int outer = 1 + 7 * 16 + 0; /* outermost annulus, sector 0 */

    jp_retina_output o3, o1;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &o3) == 0);
    p.taps = 1;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &o1) == 0);

    /* the center token with one tap is a pure point sample: exactly
     * the pixel at the gaze, value 0 on this checkerboard */
    CHECK(o1.rgb[0] == 0.0f);
    /* the same token under 3x3 quadrature is pulled toward the local
     * mean but stays local */
    CHECK(o3.rgb[0] > 0.1f && o3.rgb[0] < 0.45f);
    /* the large peripheral cell: the area average sits near the
     * checkerboard mean 0.5, strictly closer than the point sample */
    CHECK(o3.rgb[outer * 3] > 0.45f && o3.rgb[outer * 3] < 0.75f);
    CHECK(fabsf(o3.rgb[outer * 3] - 0.5f) < fabsf(o1.rgb[outer * 3] - 0.5f));
    jp_retina_output_free(&o3);
    jp_retina_output_free(&o1);
    free(img);
}

static void test_retina_budget_and_split(void) {
    float *img = const_image(0.4f, 0.4f, 0.4f);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();

    /* centered gaze, 3x3 taps: every token reads all 9 taps */
    jp_retina_output full;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &full) == 0);
    CHECK(full.n_valid == full.N);
    CHECK(full.pixel_reads == 9L * full.N);

    /* one tap: pixel reads equal the valid token count exactly */
    jp_retina_params p1 = p;
    p1.taps = 1;
    jp_retina_output one;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p1, JP_RETINA_RADIAL, &one) == 0);
    CHECK(one.pixel_reads == (long)one.n_valid);
    jp_retina_output_free(&one);

    /* complementary split: halves are disjoint, union is exactly the
     * canonical set, and per-token read accounting adds up exactly */
    jp_retina_output L, R;
    CHECK(jp_retina_sample_split(img, TW, TH, &cam, &p, &L, &R) == 0);
    CHECK(L.N == 65); /* center plus 8 per annulus */
    CHECK(R.N == 64);
    CHECK(L.N + R.N == full.N);
    CHECK(L.pixel_reads + R.pixel_reads == full.pixel_reads);
    CHECK(L.n_valid + R.n_valid == full.n_valid);
    int cmp_xy(const void *a, const void *b) {
        const float *x = a, *y = b;
        if (x[0] != y[0]) return x[0] < y[0] ? -1 : 1;
        if (x[1] != y[1]) return x[1] < y[1] ? -1 : 1;
        return 0;
    }
    float *all = malloc(sizeof(float) * 2u * (size_t)full.N);
    memcpy(all, L.sample_xy, sizeof(float) * 2u * (size_t)L.N);
    memcpy(all + 2 * L.N, R.sample_xy, sizeof(float) * 2u * (size_t)R.N);
    float *canon = malloc(sizeof(float) * 2u * (size_t)full.N);
    memcpy(canon, full.sample_xy, sizeof(float) * 2u * (size_t)full.N);
    qsort(all, (size_t)full.N, sizeof(float) * 2, cmp_xy);
    qsort(canon, (size_t)full.N, sizeof(float) * 2, cmp_xy);
    for (int t = 0; t < full.N; t++) {
        CHECK_NEAR(all[t * 2], canon[t * 2], 1e-5);
        CHECK_NEAR(all[t * 2 + 1], canon[t * 2 + 1], 1e-5);
        if (t > 0) /* sorted union has no duplicates: halves disjoint */
            CHECK(all[t * 2] != all[(t - 1) * 2] || all[t * 2 + 1] != all[(t - 1) * 2 + 1]);
    }
    free(all);
    free(canon);
    jp_retina_output_free(&L);
    jp_retina_output_free(&R);
    jp_retina_output_free(&full);

    /* uniform mode: same disk support, comparable token count */
    jp_retina_output uni;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_UNIFORM, &uni) == 0);
    CHECK(uni.N >= 100 && uni.N <= 140);
    for (int t = 0; t < uni.N; t++) {
        float dx = uni.sample_xy[t * 2] - p.gx, dy = uni.sample_xy[t * 2 + 1] - p.gy;
        CHECK(sqrtf(dx * dx + dy * dy) <= p.R + 1e-3f);
    }
    jp_retina_output_free(&uni);
    free(img);
}

/* ---------------------------------------------------------------- */
/* dataset                                                           */
/* ---------------------------------------------------------------- */

static int mkdir_p_test(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *q = tmp + 1; *q; q++) {
        if (*q == '/') {
            *q = '\0';
            mkdir(tmp, 0775);
            *q = '/';
        }
    }
    return mkdir(tmp, 0775);
}

static unsigned char *read_file(const char *path, long *size_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc((size_t)(n > 0 ? n : 1));
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    *size_out = n;
    return buf;
}

static uint32_t rd_u32(const unsigned char *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static jp_dataset_params tiny_params(void) {
    jp_dataset_params dp;
    dp.width = 16;
    dp.height = 16;
    dp.frames = 2;
    dp.fov_deg = 60.0f;
    dp.scene_split_seed = 20261216ull;
    dp.split_counts[0] = 2;
    dp.split_counts[1] = 1;
    dp.split_counts[2] = 1;
    return dp;
}

static void test_dataset_seeds(void) {
    jp_config cfg;
    jp_dataset_params dp;
    /* load the real smoke config through the real parser */
    CHECK(jp_config_load(&cfg, "configs/smoke.conf") == 0);
    jp_dataset_params_from_config(&dp, &cfg);
    CHECK(dp.split_counts[0] == 64 && dp.split_counts[1] == 16 && dp.split_counts[2] == 16);
    uint64_t seeds[96];
    int fam[3][96];
    int nfam[3] = { 0, 0, 0 };
    int idx = 0;
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < dp.split_counts[s]; i++) {
            uint64_t seed = jp_dataset_scene_seed(&dp, s, i);
            seeds[idx++] = seed;
            jp_scene sc;
            jp_scene_generate(&sc, seed);
            int seen = 0;
            for (int j = 0; j < nfam[s]; j++) if (fam[s][j] == sc.family) seen = 1;
            if (!seen) fam[s][nfam[s]++] = sc.family;
        }
    }
    CHECK(idx == 96);
    for (int i = 0; i < 96; i++)
        for (int j = i + 1; j < 96; j++)
            CHECK(seeds[i] != seeds[j]);
    for (int a = 0; a < 3; a++)
        for (int b = a + 1; b < 3; b++)
            for (int i = 0; i < nfam[a]; i++)
                for (int j = 0; j < nfam[b]; j++)
                    CHECK(fam[a][i] != fam[b][j]); /* no family in two splits */
}

static void check_one_dataset(const char *root, const jp_dataset_params *dp) {
    const int W = dp->width, H = dp->height, T = dp->frames;
    const long pkt_expect = 24 + 4L * (3L * T * H * W + 9L * T + 16L * T + T);
    const long trt_expect = 20 + 4L * T * H * W + (long)T * H * W;
    for (int s = 0; s < 3; s++) {
        for (int i = 0; i < dp->split_counts[s]; i++) {
            char dir[1100], path[1200];
            snprintf(dir, sizeof dir, "%s/%s/scene_%06d", root, JP_SPLIT_NAMES[s], i);
            long n;
            unsigned char *buf;

            snprintf(path, sizeof path, "%s/input/packet.bin", dir);
            buf = read_file(path, &n);
            CHECK(buf != NULL);
            CHECK(n == pkt_expect);
            if (buf) {
                CHECK(rd_u32(buf) == 0x4A504B31u);
                CHECK(rd_u32(buf + 4) == 1u);
                CHECK(rd_u32(buf + 8) == (uint32_t)T);
                CHECK(rd_u32(buf + 12) == (uint32_t)H);
                CHECK(rd_u32(buf + 16) == (uint32_t)W);
                uint32_t flags = rd_u32(buf + 20);
                CHECK(flags == JP_PKT_INPUT_FLAGS);
                CHECK((flags & (JP_PKT_FLAG_DEPTH | JP_PKT_FLAG_IDS | JP_PKT_FLAG_STATE)) == 0);
                free(buf);
            }
            /* truth must not leak into the input side, nor the packet
             * into the eval side */
            snprintf(path, sizeof path, "%s/input/truth.bin", dir);
            FILE *f = fopen(path, "rb");
            CHECK(f == NULL);
            if (f) fclose(f);
            snprintf(path, sizeof path, "%s/eval/packet.bin", dir);
            f = fopen(path, "rb");
            CHECK(f == NULL);
            if (f) fclose(f);

            snprintf(path, sizeof path, "%s/eval/truth.bin", dir);
            buf = read_file(path, &n);
            CHECK(buf != NULL);
            CHECK(n == trt_expect);
            if (buf) {
                CHECK(rd_u32(buf) == 0x4A475431u);
                free(buf);
            }
            snprintf(path, sizeof path, "%s/eval/scene.json", dir);
            buf = read_file(path, &n);
            CHECK(buf != NULL && n > 0);
            if (buf) free(buf);
        }
    }
}

static void test_dataset_files(void) {
    jp_dataset_params dp = tiny_params();
    const char *root = "/tmp/jepa_g1_ds_a";
    mkdir_p_test(root);
    CHECK(jp_dataset_generate(&dp, NULL, root) == 0);
    check_one_dataset(root, &dp);
    long n;
    char mpath[1200];
    snprintf(mpath, sizeof mpath, "%s/manifest.json", root);
    unsigned char *man = read_file(mpath, &n);
    CHECK(man != NULL && n > 0);
    if (man) {
        CHECK(strstr((char *)man, "\"train-000000\"") != NULL);
        CHECK(strstr((char *)man, "\"packet_sha256\"") != NULL);
        free(man);
    }

    /* packet and truth content equal fresh renders of the same
     * scene, frame by frame; the evidence PPM matches too */
    uint64_t seed = jp_dataset_scene_seed(&dp, 0, 0);
    jp_scene sc;
    jp_scene_generate(&sc, seed);
    char path[1200];
    long pn, tn;
    snprintf(path, sizeof path, "%s/train/scene_000000/input/packet.bin", root);
    unsigned char *pkt = read_file(path, &pn);
    snprintf(path, sizeof path, "%s/train/scene_000000/eval/truth.bin", root);
    unsigned char *trt = read_file(path, &tn);
    CHECK(pkt != NULL && trt != NULL);
    jp_frame fr;
    CHECK(jp_frame_alloc(&fr, dp.width, dp.height) == 0);
    const int npx = dp.width * dp.height;
    for (int t = 0; t < dp.frames; t++) {
        jp_camera cam;
        jp_camera_init(&cam, dp.width, dp.height, dp.fov_deg);
        jp_camera_trajectory(&cam, t);
        jp_render(&sc, &cam, t, &fr);
        const float *pkt_rgb = (const float *)(pkt + 24) + (size_t)t * 3u * (size_t)npx;
        CHECK(memcmp(pkt_rgb, fr.rgb, sizeof(float) * 3u * (size_t)npx) == 0);
        const float *trt_dep = (const float *)(trt + 20) + (size_t)t * (size_t)npx;
        const unsigned char *trt_ids = trt + 20 + sizeof(float) * (size_t)dp.frames * (size_t)npx
                                       + (size_t)t * (size_t)npx;
        CHECK(memcmp(trt_dep, fr.depth, sizeof(float) * (size_t)npx) == 0);
        CHECK(memcmp(trt_ids, fr.ids, (size_t)npx) == 0);
        if (t == 0) {
            /* frame_0.ppm: P6 header then interleaved bytes of the
             * planar render */
            char ppath[1200];
            snprintf(ppath, sizeof ppath, "%s/train/scene_000000/input/frame_0.ppm", root);
            long en;
            unsigned char *ppm = read_file(ppath, &en);
            CHECK(ppm != NULL);
            if (ppm) {
                const char *hdr = "P6\n16 16\n255\n";
                size_t hl = strlen(hdr);
                CHECK(en == (long)(hl + 3u * (size_t)npx));
                CHECK(memcmp(ppm, hdr, hl) == 0);
                int ok = 1;
                for (int i = 0; i < npx && ok; i++) {
                    for (int c = 0; c < 3; c++) {
                        float v = fr.rgb[(size_t)c * (size_t)npx + (size_t)i];
                        if (v < 0.0f) v = 0.0f;
                        if (v > 1.0f) v = 1.0f;
                        unsigned char want = (unsigned char)(v * 255.0f + 0.5f);
                        if (ppm[hl + (size_t)i * 3 + c] != want) ok = 0;
                    }
                }
                CHECK(ok);
                free(ppm);
            }
        }
    }
    jp_frame_free(&fr);
    free(pkt);
    free(trt);
}

static void test_dataset_determinism(void) {
    jp_dataset_params dp = tiny_params();
    const char *ra = "/tmp/jepa_g1_ds_a";
    const char *rb = "/tmp/jepa_g1_ds_b";
    mkdir_p_test(rb);
    CHECK(jp_dataset_generate(&dp, NULL, rb) == 0);
    const char *rels[3] = {
        "train/scene_000000/input/packet.bin",
        "train/scene_000000/eval/truth.bin",
        "manifest.json"
    };
    for (int i = 0; i < 3; i++) {
        char pa[1200], pb[1200];
        snprintf(pa, sizeof pa, "%s/%s", ra, rels[i]);
        snprintf(pb, sizeof pb, "%s/%s", rb, rels[i]);
        long na, nb;
        unsigned char *a = read_file(pa, &na);
        unsigned char *b = read_file(pb, &nb);
        CHECK(a != NULL && b != NULL);
        if (a && b) {
            CHECK(na == nb);
            CHECK(memcmp(a, b, (size_t)na) == 0);
        }
        free(a);
        free(b);
    }
}

/* ---------------------------------------------------------------- */

int main(void) {
    test_sha256();
    test_rng();
    test_camera_ray_formula();
    test_camera_project_unproject();
    test_camera_trajectory();
    test_scene_roundtrip();
    test_scene_invariants();
    test_scene_motion();
    test_render_fixtures();
    test_render_images();
    test_retina_constant_and_geometry();
    test_retina_order_and_mirror();
    test_retina_validity();
    test_retina_antialiasing();
    test_retina_budget_and_split();
    test_dataset_seeds();
    test_dataset_files();
    test_dataset_determinism();
    printf("TESTS: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures > 0 ? 1 : 0;
}
