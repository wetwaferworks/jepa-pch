/* test_g22.c ... gate G2.2 test runner.
 *
 * Covers the diagnostic's new instruments only (the G1/G2/G2.1
 * suites cover the sensor, the learning core and the G2.1
 * probe): the snapshot checkpoint round trip the replay
 * mechanism stands on (full JCK1 state, byte-stable under a
 * save/load/save cycle), the common-reference multi-output
 * ridge (a known linear map recovered; the alignment self-test
 * where the source IS the reference gives near-zero error;
 * masked fitting rows honored), and the scene-grouped paired
 * bootstrap (deterministic under its frozen seed, degenerate
 * differences collapse the interval, the sign convention holds).
 * Run by `make test` (fourth binary). Exit status: 0 iff every
 * check passed. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "diag22.h"
#include "probe22.h"
#include "rng.h"
#include "run_common.h"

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

/* ---------- snapshot checkpoint round trip ---------- */

static long file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fclose(f);
    return n;
}

static void test_snapshot_roundtrip(void) {
    const char *p1 = "build/test_g22_ckpt1.bin";
    const char *p2 = "build/test_g22_ckpt2.bin";
    jp_checkpoint ck;
    memset(&ck, 0, sizeof ck);
    snprintf(ck.arm, sizeof ck.arm, "B1");
    ck.training_seed = 202;
    ck.step = 500;                 /* a snapshot capture step */
    ck.d_model = 4;
    ck.n_queries = 64;
    ck.enc_n = 5;
    ck.pred_n = 3;
    ck.has_optim = 1;
    float ew[5] = { 1, 2, 3, 4, 5 }, pw[3] = { 6, 7, 8 }, tw[5] = { 9, 10, 11, 12, 13 };
    float em[5] = { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f }, ev[5] = { 1, 1, 1, 1, 1 };
    float pm[3] = { 2, 2, 2 }, pv[3] = { 3, 3, 3 };
    ck.enc_w = ew; ck.pred_w = pw; ck.teacher_w = tw;
    ck.enc_m = em; ck.enc_v = ev; ck.pred_m = pm; ck.pred_v = pv;
    ck.rng_state[0] = 11; ck.rng_state[1] = 22; ck.rng_state[2] = 33; ck.rng_state[3] = 44;
    ck.sampler_offset = 500 * 7 + 3;
    CHECK(jp_checkpoint_save(p1, &ck) == 0);
    jp_checkpoint ld;
    CHECK(jp_checkpoint_load(p1, &ld) == 0);
    CHECK(ld.step == 500 && ld.training_seed == 202);
    CHECK(ld.sampler_offset == ck.sampler_offset);
    CHECK(ld.rng_state[0] == 11 && ld.rng_state[3] == 44);
    CHECK(memcmp(ld.teacher_w, tw, sizeof tw) == 0);
    CHECK(memcmp(ld.enc_m, em, sizeof em) == 0);
    /* Save the loaded state again: the file must be identical,
     * which is what makes a snapshot directory a faithful,
     * resumable capture of the training state. */
    CHECK(jp_checkpoint_save(p2, &ld) == 0);
    jp_checkpoint_free(&ld);
    long n1 = file_size(p1), n2 = file_size(p2);
    CHECK(n1 > 0 && n1 == n2);
    FILE *f1 = fopen(p1, "rb"), *f2 = fopen(p2, "rb");
    CHECK(f1 != NULL && f2 != NULL);
    if (f1 && f2) {
        unsigned char *b1 = malloc((size_t)n1), *b2 = malloc((size_t)n2);
        CHECK(b1 != NULL && b2 != NULL);
        if (b1 && b2) {
            CHECK(fread(b1, 1, (size_t)n1, f1) == (size_t)n1);
            CHECK(fread(b2, 1, (size_t)n2, f2) == (size_t)n2);
            CHECK(memcmp(b1, b2, (size_t)n1) == 0);
        }
        free(b1); free(b2);
    }
    if (f1) fclose(f1);
    if (f2) fclose(f2);
}

/* ---------- multi-output ridge ---------- */

static void fill_rand(jp_rng *rng, float *x, long n) {
    for (long i = 0; i < n; i++)
        x[i] = (float)(jp_rng_uniform(rng) * 2.0 - 1.0);
}

/* Known map: Y = X A with d = 5, D = 3. The fit must recover
 * predictions on fresh rows. */
static void test_ridge_multi_map(void) {
    const int d = 5, D = 3;
    const long nf = 240, ne = 60;
    float *Xf = malloc(sizeof(float) * (size_t)nf * d);
    float *Yf = malloc(sizeof(float) * (size_t)nf * D);
    float *Xe = malloc(sizeof(float) * (size_t)ne * d);
    float *Ye = malloc(sizeof(float) * (size_t)ne * D);
    double A[5 * 3] = { 0.5, -1.0, 0.25,
                        1.5, 0.0, -0.75,
                        0.0, 2.0, 1.0,
                       -0.5, 0.5, 0.5,
                        1.0, -0.25, 0.0 };
    jp_rng rng;
    jp_rng_seed(&rng, 4242);
    fill_rand(&rng, Xf, nf * d);
    fill_rand(&rng, Xe, ne * d);
    for (long i = 0; i < nf; i++)
        for (int k = 0; k < D; k++) {
            double s = 0.3 * (k - 1);   /* per-dim offset */
            for (int a = 0; a < d; a++) s += Xf[(size_t)i * d + a] * A[a * D + k];
            Yf[(size_t)i * D + k] = (float)s;
        }
    for (long i = 0; i < ne; i++)
        for (int k = 0; k < D; k++) {
            double s = 0.3 * (k - 1);
            for (int a = 0; a < d; a++) s += Xe[(size_t)i * d + a] * A[a * D + k];
            Ye[(size_t)i * D + k] = (float)s;
        }
    double *W = malloc(sizeof(double) * (size_t)d * D);
    double *fm = malloc(sizeof(double) * (size_t)d);
    double *fs = malloc(sizeof(double) * (size_t)d);
    double *ym = malloc(sizeof(double) * (size_t)D);
    double *out = malloc(sizeof(double) * (size_t)D);
    CHECK(jp_ridge_multi_fit(Xf, Yf, NULL, nf, d, D, 1e-3, W, fm, fs, ym) == 0);
    double mse = 0.0;
    for (long i = 0; i < ne; i++) {
        jp_ridge_multi_predict(W, fm, fs, ym, Xe + (size_t)i * d, d, D, out);
        for (int k = 0; k < D; k++) {
            double e = out[k] - Ye[(size_t)i * D + k];
            mse += e * e;
        }
    }
    mse /= (double)(ne * D);
    CHECK(mse < 1e-4);
    /* Masked fit: fitting on a random half of the rows must
     * still recover the map (the mask selects rows, it does not
     * leak the held-out half). */
    unsigned char *ok = malloc((size_t)nf);
    for (long i = 0; i < nf; i++) ok[i] = (i % 2 == 0);
    CHECK(jp_ridge_multi_fit(Xf, Yf, ok, nf, d, D, 1e-3, W, fm, fs, ym) == 0);
    mse = 0.0;
    for (long i = 0; i < ne; i++) {
        jp_ridge_multi_predict(W, fm, fs, ym, Xe + (size_t)i * d, d, D, out);
        for (int k = 0; k < D; k++) {
            double e = out[k] - Ye[(size_t)i * D + k];
            mse += e * e;
        }
    }
    mse /= (double)(ne * D);
    CHECK(mse < 1e-3);
    free(Xf); free(Yf); free(Xe); free(Ye);
    free(W); free(fm); free(fs); free(ym); free(out); free(ok);
}

/* Alignment self-test: the source features ARE the reference
 * targets (plus two coordinate columns). The readout must
 * recover the targets with near-zero error. */
static void test_ridge_multi_selftest(void) {
    const int D = 4, d = D + 2;
    const long nf = 200, ne = 50;
    float *Xf = malloc(sizeof(float) * (size_t)nf * d);
    float *Yf = malloc(sizeof(float) * (size_t)nf * D);
    float *Xe = malloc(sizeof(float) * (size_t)ne * d);
    float *Ye = malloc(sizeof(float) * (size_t)ne * D);
    jp_rng rng;
    jp_rng_seed(&rng, 777);
    fill_rand(&rng, Xf, nf * d);
    fill_rand(&rng, Xe, ne * d);
    for (long i = 0; i < nf; i++)
        for (int k = 0; k < D; k++) Yf[(size_t)i * D + k] = Xf[(size_t)i * d + k];
    for (long i = 0; i < ne; i++)
        for (int k = 0; k < D; k++) Ye[(size_t)i * D + k] = Xe[(size_t)i * d + k];
    double *W = malloc(sizeof(double) * (size_t)d * D);
    double *fm = malloc(sizeof(double) * (size_t)d);
    double *fs = malloc(sizeof(double) * (size_t)d);
    double *ym = malloc(sizeof(double) * (size_t)D);
    double *out = malloc(sizeof(double) * (size_t)D);
    CHECK(jp_ridge_multi_fit(Xf, Yf, NULL, nf, d, D, 1e-3, W, fm, fs, ym) == 0);
    double mse = 0.0;
    for (long i = 0; i < ne; i++) {
        jp_ridge_multi_predict(W, fm, fs, ym, Xe + (size_t)i * d, d, D, out);
        for (int k = 0; k < D; k++) {
            double e = out[k] - Ye[(size_t)i * D + k];
            mse += e * e;
        }
    }
    mse /= (double)(ne * D);
    CHECK(mse < 1e-3);
    /* Standardization: shifting and scaling the feature space
     * (same targets) must not break recovery... the readout is
     * fit in standardized coordinates. */
    for (long i = 0; i < nf; i++)
        for (int a = 0; a < d; a++) Xf[(size_t)i * d + a] = Xf[(size_t)i * d + a] * 7.0f + 3.0f;
    for (long i = 0; i < ne; i++)
        for (int a = 0; a < d; a++) Xe[(size_t)i * d + a] = Xe[(size_t)i * d + a] * 7.0f + 3.0f;
    for (long i = 0; i < nf; i++)
        for (int k = 0; k < D; k++) Yf[(size_t)i * D + k] = (Xf[(size_t)i * d + k] - 3.0f) / 7.0f;
    for (long i = 0; i < ne; i++)
        for (int k = 0; k < D; k++) Ye[(size_t)i * D + k] = (Xe[(size_t)i * d + k] - 3.0f) / 7.0f;
    CHECK(jp_ridge_multi_fit(Xf, Yf, NULL, nf, d, D, 1e-3, W, fm, fs, ym) == 0);
    mse = 0.0;
    for (long i = 0; i < ne; i++) {
        jp_ridge_multi_predict(W, fm, fs, ym, Xe + (size_t)i * d, d, D, out);
        for (int k = 0; k < D; k++) {
            double e = out[k] - Ye[(size_t)i * D + k];
            mse += e * e;
        }
    }
    mse /= (double)(ne * D);
    CHECK(mse < 1e-3);
    free(Xf); free(Yf); free(Xe); free(Ye);
    free(W); free(fm); free(fs); free(ym); free(out);
}

/* ---------- bootstrap ---------- */

static void test_bootstrap(void) {
    double diff[8] = { 0.010, 0.012, 0.009, 0.011, 0.010, 0.013, 0.008, 0.011 };
    double obs, lo, hi, bm, obs2, lo2, hi2, bm2;
    CHECK(jp_boot22_stats(diff, 8, 2000, 20261217, &obs, &lo, &hi, &bm) == 0);
    CHECK(jp_boot22_stats(diff, 8, 2000, 20261217, &obs2, &lo2, &hi2, &bm2) == 0);
    /* Determinism under the frozen seed: bit-identical output. */
    CHECK(obs == obs2 && lo == lo2 && hi == hi2 && bm == bm2);
    /* All differences positive and tight: the interval must sit
     * above zero (the sign convention: positive favors trained). */
    CHECK_NEAR(obs, 0.0105, 1e-12);
    CHECK(lo > 0.0 && hi >= lo);
    /* Degenerate: constant differences collapse the interval. */
    double flat[5] = { 0.02, 0.02, 0.02, 0.02, 0.02 };
    CHECK(jp_boot22_stats(flat, 5, 500, 20261217, &obs, &lo, &hi, &bm) == 0);
    CHECK_NEAR(obs, 0.02, 1e-15);
    CHECK_NEAR(lo, 0.02, 1e-15);
    CHECK_NEAR(hi, 0.02, 1e-15);
    /* A different seed is allowed to differ (the seed is an
     * input, not a hidden constant)... only determinism per
     * seed is required, so no check on the values themselves. */
    CHECK(jp_boot22_stats(diff, 0, 2000, 20261217, &obs, &lo, &hi, &bm) != 0);
    /* CSV pairing: a fixture file must load and pair by scene. */
    const char *csv = "build/test_g22_scenes.csv";
    FILE *f = fopen(csv, "wb");
    CHECK(f != NULL);
    if (f) {
        fprintf(f, "source,scene,depth_abserr_sum,depth_n,id_correct,id_n\n");
        for (int s = 0; s < 4; s++) {
            fprintf(f, "ctx,%d,%.9g,100,60,100\n", s, 180.0 + s);
            fprintf(f, "rand_ctx,%d,%.9g,100,55,100\n", s, 200.0 + s);
        }
        fclose(f);
        /* depth: random MAE 2.00ish - trained 1.80ish > 0 */
        CHECK(jp_boot22_run(csv, "ctx", "rand_ctx", 0, 20.0, 200, 20261217) == 0);
        CHECK(jp_boot22_run(csv, "ctx", "rand_ctx", 1, 1.0, 200, 20261217) == 0);
        CHECK(jp_boot22_run(csv, "ctx", "nope", 0, 20.0, 200, 20261217) != 0);
    }
}

int main(void) {
    test_snapshot_roundtrip();
    test_ridge_multi_map();
    test_ridge_multi_selftest();
    test_bootstrap();
    printf("test_g22: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
