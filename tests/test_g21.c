/* test_g21.c ... gate G2.1 test runner.
 *
 * Covers the diagnostic's new instruments only (the G1/G2
 * suites cover the sensor and the learning core): the depth
 * label's semantics on a hand-built truth frame, the dominant
 * object identity label (plurality, tie to the lowest id,
 * ground/background exclusion, empty-cell invalidity), and the
 * 0/1 ridge classification metrics (a separable fixture must
 * score perfectly; a constant fixture must score the majority
 * rate). Run by `make test` (third binary). Exit status: 0 iff
 * every check passed. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "probe21.h"
#include "probes.h"
#include "run_common.h"
#include "scene.h"

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

#define CHECK_NEAR(a, b, eps) do { \
    g_checks++; \
    double _a = (a), _b = (b); \
    if (fabs(_a - _b) > (eps)) { g_failures++; \
        printf("FAIL %s:%d: %s (%.8g) vs %s (%.8g)\n", \
               __FILE__, __LINE__, #a, _a, #b, _b); } \
} while (0)

/* One scene, one frame, 8x8. Grid g = 2, so each cell is 4x4. */
static jp_truth_data make_truth(const unsigned char *ids, const float *depth) {
    jp_truth_data td;
    td.W = 8; td.H = 8; td.T = 1; td.n_scenes = 1;
    td.depth = malloc(sizeof(float) * 64);
    td.ids = malloc(64);
    memcpy(td.depth, depth, sizeof(float) * 64);
    memcpy(td.ids, ids, 64);
    return td;
}

static void test_depth_label(void) {
    unsigned char ids[64];
    float depth[64];
    for (int i = 0; i < 64; i++) { ids[i] = 0; depth[i] = 99.0f; }
    /* Cell 0 (x 0..3, y 0..3): two object pixels at depth 2 and
     * 4, one ground pixel at depth 8 (ground counts toward the
     * depth mean, as in G2: ids != 0), the rest background. */
    ids[0] = 1; depth[0] = 2.0f;
    ids[1] = 1; depth[1] = 4.0f;
    ids[2] = 255; depth[2] = 8.0f;
    jp_truth_data td = make_truth(ids, depth);
    float label = -1.0f;
    CHECK(jp_probe21_cell_depth(&td, 0, 0, 0, 2, &label) == 1);
    CHECK_NEAR(label, (2.0 + 4.0 + 8.0) / 3.0, 1e-6);
    /* Cell 3 (x 4..7, y 4..7) is all background: invalid. */
    CHECK(jp_probe21_cell_depth(&td, 0, 0, 3, 2, &label) == 0);
    free(td.depth); free(td.ids);
}

static void test_identity_label(void) {
    unsigned char ids[64];
    float depth[64];
    for (int i = 0; i < 64; i++) { ids[i] = 0; depth[i] = 1.0f; }
    /* Scene: object 1 is a box, object 2 is a sphere. */
    jp_scene sc;
    memset(&sc, 0, sizeof sc);
    sc.n_objects = 2;
    sc.objects[0].type = JP_OBJ_BOX;
    sc.objects[1].type = JP_OBJ_SPHERE;
    /* Cell 0 (x 0..3, y 0..3): 5 px of object 2, 3 px of
     * object 1, 2 px ground, rest background. Dominant
     * foreground = object 2 (sphere), share 5/8. */
    ids[0 * 8 + 0] = 2; ids[0 * 8 + 1] = 2; ids[0 * 8 + 2] = 2;
    ids[0 * 8 + 3] = 2; ids[1 * 8 + 0] = 2;
    ids[1 * 8 + 1] = 1; ids[1 * 8 + 2] = 1; ids[1 * 8 + 3] = 1;
    ids[2 * 8 + 0] = 255; ids[2 * 8 + 1] = 255;
    /* Cell 1 (x 4..7, y 0..3): tie 2 px vs 2 px between objects
     * 1 and 2: the lowest id (object 1, box) wins. */
    ids[0 * 8 + 4] = 1; ids[0 * 8 + 5] = 1;
    ids[1 * 8 + 4] = 2; ids[1 * 8 + 5] = 2;
    /* Cell 2 (x 0..3, y 4..7): ground only: invalid. */
    for (int y = 4; y < 8; y++)
        for (int x = 0; x < 4; x++) ids[y * 8 + x] = 255;
    jp_truth_data td = make_truth(ids, depth);
    int type = -1, id = -1;
    float share = -1.0f;
    CHECK(jp_probe21_cell_identity(&td, &sc, 0, 0, 0, 2, &type, &id, &share) == 1);
    CHECK(type == JP_OBJ_SPHERE);
    CHECK(id == 2);
    CHECK_NEAR(share, 5.0 / 8.0, 1e-6);
    CHECK(jp_probe21_cell_identity(&td, &sc, 0, 0, 1, 2, &type, &id, &share) == 1);
    CHECK(type == JP_OBJ_BOX);
    CHECK(id == 1);
    CHECK(jp_probe21_cell_identity(&td, &sc, 0, 0, 2, 2, &type, &id, &share) == 0);
    /* Cell 3 is all background: invalid. */
    CHECK(jp_probe21_cell_identity(&td, &sc, 0, 0, 3, 2, &type, &id, &share) == 0);
    free(td.depth); free(td.ids);
}

static void test_class_metrics(void) {
    /* Separable fixture: class = (x0 > 0), 40 rows. */
    enum { N = 40, D = 2 };
    float X[N * D], y[N];
    for (int i = 0; i < N; i++) {
        int cls = i % 2;
        X[i * D + 0] = cls ? 2.0f : -2.0f;
        X[i * D + 1] = (float)(i % 5) * 0.1f;
        y[i] = (float)cls;
    }
    jp_probe_config pc = { D, 0, 0, 0 };
    jp_probe *p = jp_probe_create(&pc);
    CHECK(p != NULL);
    CHECK(jp_probe_fit(p, X, y, NULL, N, 1e-3) == 0);
    double acc = 0.0, bal = 0.0, r0 = 0.0, r1 = 0.0;
    long n = 0, n1 = 0;
    jp_probe21_class_metrics(p, X, y, NULL, N, D, &acc, &bal, &r0, &r1, &n, &n1);
    CHECK(n == N);
    CHECK(n1 == N / 2);
    CHECK_NEAR(acc, 1.0, 1e-9);
    CHECK_NEAR(bal, 1.0, 1e-9);
    CHECK_NEAR(r0, 1.0, 1e-9);
    CHECK_NEAR(r1, 1.0, 1e-9);
    jp_probe_destroy(p);

    /* Constant fixture: features carry nothing, labels 3:1.
     * Accuracy must equal the majority rate and balanced
     * accuracy must sit at 0.5 (one class never predicted... or
     * always: either way one recall is 0 and the other 1). */
    enum { M = 40 };
    float Xc[M * D], yc[M];
    for (int i = 0; i < M; i++) {
        Xc[i * D + 0] = 1.0f;
        Xc[i * D + 1] = -1.0f;
        yc[i] = i < 30 ? 0.0f : 1.0f;
    }
    jp_probe *q = jp_probe_create(&pc);
    CHECK(q != NULL);
    CHECK(jp_probe_fit(q, Xc, yc, NULL, M, 1e-3) == 0);
    jp_probe21_class_metrics(q, Xc, yc, NULL, M, D, &acc, &bal, &r0, &r1, &n, &n1);
    CHECK_NEAR(acc, 0.75, 1e-9);
    CHECK_NEAR(bal, 0.5, 1e-9);
    jp_probe_destroy(q);
}

int main(void) {
    test_depth_label();
    test_identity_label();
    test_class_metrics();
    printf("test_g21: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
