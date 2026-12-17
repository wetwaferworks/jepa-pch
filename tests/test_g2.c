/* test_g2.c ... gate G2 test runner (brief sections 6 and 12).
 *
 * Covers the JEPA checklist: latent-loss fixture, collapse
 * diagnostics fixtures, EMA formula fixture and teacher
 * stop-gradient (hash) checks, encoder and predictor gradient
 * checks against central finite differences, attention masking
 * (an invalid token cannot change valid outputs), a tiny
 * overfit fixture trained through the real module backward
 * paths, the ridge probe fixture, the query grid / target
 * pooling fixtures, and the checkpoint round-trip.
 *
 * Run by `make test` (second binary). Exit status: 0 iff every
 * check passed. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "encoder.h"
#include "losses.h"
#include "nn.h"
#include "positional.h"
#include "predictor.h"
#include "probes.h"
#include "rng.h"
#include "run_common.h"
#include "teacher.h"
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
    if (!(_d <= (eps))) { g_failures++; \
        printf("FAIL %s:%d: |%s - %s| = %.6g > %.6g (%.8g vs %.8g)\n", \
               __FILE__, __LINE__, #a, #b, _d, (double)(eps), \
               (double)(a), (double)(b)); } \
} while (0)

static float frand(jp_rng *r, float lo, float hi) {
    return lo + (hi - lo) * (float)jp_rng_uniform(r);
}

/* ---------------- losses ---------------- */

static void test_loss_fixture(void) {
    float zh[6] = { 1, 2, 3, 4, 5, 6 };
    float zt[6] = { 1, 2, 3, 1, 1, 1 };
    unsigned char mask[2] = { 1, 1 };
    /* row0 err 0; row1 err (3,4,5) -> 9+16+25 = 50; mean = 25 */
    CHECK_NEAR(jp_loss_latent_mse(zh, zt, mask, 2, 3), 25.0, 1e-5);
    mask[1] = 0;
    CHECK_NEAR(jp_loss_latent_mse(zh, zt, mask, 2, 3), 0.0, 1e-6);
    CHECK_NEAR(jp_loss_latent_mse(zh, zt, NULL, 2, 3), 25.0, 1e-5);
}

static void test_collapse_fixtures(void) {
    /* Constant rows: zero variance, rank 0, mean predictor perfect. */
    float zc[4 * 3];
    for (int i = 0; i < 4; i++) { zc[i * 3] = 1; zc[i * 3 + 1] = -2; zc[i * 3 + 2] = 0.5f; }
    jp_collapse_stats st;
    jp_collapse_diagnostics(zc, 4, 3, NULL, &st);
    CHECK_NEAR(st.mean_channel_std, 0.0, 1e-6);
    CHECK_NEAR(st.min_channel_std, 0.0, 1e-6);
    CHECK_NEAR(st.effective_rank, 0.0, 1e-6);
    CHECK_NEAR(st.mean_predictor_mse, 0.0, 1e-6);
    CHECK_NEAR(st.mean_pairwise_dist, 0.0, 1e-6);
    /* Axis rows: each dimension varies independently. */
    float za[4 * 3] = { 1, 0, 0, 0, 1, 0, 0, 0, 1, -1, -1, -1 };
    jp_collapse_diagnostics(za, 4, 3, NULL, &st);
    CHECK(st.mean_channel_std > 0.4f);
    CHECK(st.effective_rank > 1.5f);
    CHECK(st.mean_pairwise_dist > 1.0f);
    CHECK(st.mean_predictor_mse > 0.5f);
}

/* ---------------- positional / grid / pooling ---------------- */

static void test_positional_fixture(void) {
    float out[JP_POS_FEATURES];
    jp_positional_encode(0.0f, 0.0f, 0.0f, 0.0f, 1.0f, out);
    CHECK_NEAR(out[0], 0.0, 1e-7);
    CHECK_NEAR(out[2], 0.0, 1e-6);   /* sin(0) */
    CHECK_NEAR(out[3], 1.0, 1e-6);   /* cos(0) */
    CHECK_NEAR(out[14], 0.0, 1e-7);
    jp_positional_encode(0.5f, 0.25f, 0.1f, -0.2f, 0.97f, out);
    CHECK_NEAR(out[2], 1.0, 1e-6);   /* sin(pi/2) */
    CHECK_NEAR(out[10], 1.0, 1e-6);  /* sin(2 pi * 0.25) */
    CHECK_NEAR(out[15], -0.2, 1e-7);
    for (int i = 0; i < JP_POS_FEATURES; i++) CHECK(isfinite(out[i]));
}

static void test_query_grid_and_pooling(void) {
    jp_query_grid grid;
    CHECK(jp_query_grid_build(&grid, 63) != 0);
    CHECK(jp_query_grid_build(&grid, 64) == 0);
    CHECK(grid.g == 8);
    /* 4 tokens in known cells of a 4x4 grid over an 8x8 image */
    jp_query_grid g2;
    CHECK(jp_query_grid_build(&g2, 4) == 0);
    float lat[4 * 2] = { 1, 3, 5, 7, 9, 11, 13, 15 };
    float xy[4 * 2] = { 1, 1, 3, 1, 1, 5, 6, 6 };   /* cells 0, 0, 2, 3 */
    unsigned char valid[4] = { 1, 1, 1, 0 };        /* token 3 invalid */
    float target[4 * 2];
    unsigned char mask[4];
    jp_pool_targets(lat, xy, valid, 4, 2, &g2, 8, 8, target, mask);
    CHECK(mask[0] == 1 && mask[1] == 0 && mask[2] == 1 && mask[3] == 0);
    CHECK_NEAR(target[0], 3.0, 1e-6);   /* mean of (1,3),(5,7) */
    CHECK_NEAR(target[1], 5.0, 1e-6);
    CHECK_NEAR(target[4], 9.0, 1e-6);
    CHECK_NEAR(target[5], 11.0, 1e-6);
    jp_query_grid_free(&g2);
    jp_query_grid_free(&grid);
}

/* ---------------- teacher ---------------- */

static void test_teacher_ema_fixture(void) {
    jp_teacher_config cfg = { 0.99f, 42 };
    jp_teacher *t = jp_teacher_create(&cfg);
    CHECK(t != NULL);
    float ctx[4] = { 1, 2, 3, 4 };
    CHECK(jp_teacher_ema_update(t, ctx, 4) != 0);  /* unbound: loud failure */
    CHECK(jp_teacher_init_from(t, ctx, 4) == 0);
    char h0[65], h1[65];
    CHECK(jp_teacher_hash(t, h0) == 0);
    float upd[4] = { 2, 2, 2, 2 };
    CHECK(jp_teacher_ema_update(t, upd, 4) == 0);
    long n;
    const float *w = jp_teacher_weights(t, &n);
    CHECK(n == 4);
    CHECK_NEAR(w[0], 0.99 * 1 + 0.01 * 2, 1e-6);
    CHECK_NEAR(w[1], 0.99 * 2 + 0.01 * 2, 1e-6);
    CHECK_NEAR(w[3], 0.99 * 4 + 0.01 * 2, 1e-6);
    CHECK(jp_teacher_hash(t, h1) == 0);
    CHECK(strcmp(h0, h1) != 0);   /* EMA moved the weights */
    CHECK(jp_teacher_ema_update(t, upd, 5) != 0);  /* size mismatch: loud */
    jp_teacher_destroy(t);
}

static void test_teacher_stop_gradient(void) {
    /* Forward passes through an encoder carrying the teacher
     * weights must not change the teacher's hash: the target path
     * is stop-gradient by construction. */
    jp_encoder_config ecfg = { 16, 1, 4, 8, 1234 };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    CHECK(enc != NULL);
    long n = jp_encoder_param_count(enc);
    jp_teacher_config tcfg = { 0.99f, 7 };
    jp_teacher *t = jp_teacher_create(&tcfg);
    CHECK(jp_teacher_init_from(t, jp_encoder_weights(enc), n) == 0);
    char h0[65], h1[65];
    jp_teacher_hash(t, h0);
    float rgb[6 * 3], xy[6 * 2], ray[6 * 3], lat[6 * 16];
    unsigned char valid[6];
    jp_rng r;
    jp_rng_seed(&r, 99);
    for (int i = 0; i < 6; i++) {
        for (int c = 0; c < 3; c++) rgb[i * 3 + c] = frand(&r, 0, 1);
        xy[i * 2] = frand(&r, 0, 1);
        xy[i * 2 + 1] = frand(&r, 0, 1);
        ray[i * 3] = 0.1f; ray[i * 3 + 1] = -0.2f; ray[i * 3 + 2] = 0.97f;
        valid[i] = 1;
    }
    for (int k = 0; k < 5; k++)
        CHECK(jp_encoder_forward(enc, rgb, xy, ray, valid, 6, lat) == 0);
    jp_teacher_hash(t, h1);
    CHECK(strcmp(h0, h1) == 0);
    jp_teacher_destroy(t);
    jp_encoder_destroy(enc);
}

/* ---------------- gradient checks ---------------- */

static void fill_tokens(jp_rng *r, float *rgb, float *xy, float *ray,
                        unsigned char *valid, int N, int invalid_idx) {
    for (int i = 0; i < N; i++) {
        for (int c = 0; c < 3; c++) rgb[i * 3 + c] = frand(r, 0, 1);
        xy[i * 2] = frand(r, 0.05f, 0.95f);
        xy[i * 2 + 1] = frand(r, 0.05f, 0.95f);
        float rx = xy[i * 2] - 0.5f, ry = xy[i * 2 + 1] - 0.5f;
        float il = 1.0f / sqrtf(rx * rx + ry * ry + 1.0f);
        ray[i * 3] = rx * il; ray[i * 3 + 1] = ry * il; ray[i * 3 + 2] = il;
        valid[i] = (i == invalid_idx) ? 0 : 1;
    }
}

static void test_encoder_gradients(void) {
    enum { D = 16, N = 6 };
    jp_encoder_config ecfg = { D, 2, 4, N, 555 };
    jp_encoder *e = jp_encoder_create(&ecfg);
    CHECK(e != NULL);
    float rgb[N * 3], xy[N * 2], ray[N * 3], lat[N * D], dlat[N * D], proj[D];
    unsigned char valid[N];
    jp_rng r;
    jp_rng_seed(&r, 2024);
    fill_tokens(&r, rgb, xy, ray, valid, N, 5);
    for (int d = 0; d < D; d++) proj[d] = frand(&r, -1, 1);
    /* scalar loss = sum_d proj[d] * sum_i lat[i][d]; dlat = proj */
    for (int i = 0; i < N; i++)
        for (int d = 0; d < D; d++) dlat[i * D + d] = proj[d];
    jp_encoder_zero_grads(e);
    CHECK(jp_encoder_forward_backward(e, rgb, xy, ray, valid, N, dlat, lat) == 0);
    long npar = jp_encoder_param_count(e);
    float *w = jp_encoder_weights(e);
    float *g = jp_encoder_grads(e);
    double norm = 0.0;
    for (long i = 0; i < npar; i++) norm += (double)g[i] * g[i];
    CHECK(norm > 1e-6);   /* gradients are nonzero */
    /* finite differences on a deterministic sample of weights */
    const float eps = 2e-3f;
    int sampled = 0, bad = 0;
    for (long idx = 0; idx < npar; idx += 37) {
        float orig = w[idx];
        w[idx] = orig + eps;
        float lp = 0.0f;
        jp_encoder_forward(e, rgb, xy, ray, valid, N, lat);
        for (int i = 0; i < N * D; i++) lp += lat[i] * proj[i % D];
        w[idx] = orig - eps;
        float lm = 0.0f;
        jp_encoder_forward(e, rgb, xy, ray, valid, N, lat);
        for (int i = 0; i < N * D; i++) lm += lat[i] * proj[i % D];
        w[idx] = orig;
        double num = (lp - lm) / (2.0 * eps);
        double ana = g[idx];
        if (fabs(num - ana) > 2e-2 * (1.0 + fabs(num))) {
            if (bad < 5)
                printf("  grad mismatch idx %ld: analytic %.6g numeric %.6g\n",
                       idx, ana, num);
            bad++;
        }
        sampled++;
    }
    printf("  encoder grad check: %d sampled, %d bad\n", sampled, bad);
    CHECK(sampled > 30);
    CHECK(bad == 0);
    jp_encoder_destroy(e);
}

static void test_encoder_masking(void) {
    enum { D = 16, N = 6 };
    jp_encoder_config ecfg = { D, 2, 4, N, 777 };
    jp_encoder *e = jp_encoder_create(&ecfg);
    float rgb[N * 3], xy[N * 2], ray[N * 3], lat1[N * D], lat2[N * D];
    unsigned char valid[N];
    jp_rng r;
    jp_rng_seed(&r, 31337);
    fill_tokens(&r, rgb, xy, ray, valid, N, 4);   /* token 4 invalid */
    jp_encoder_forward(e, rgb, xy, ray, valid, N, lat1);
    /* poison the invalid token's inputs */
    rgb[4 * 3] = 1e6f; rgb[4 * 3 + 1] = -1e6f; rgb[4 * 3 + 2] = 1e6f;
    xy[4 * 2] = 50.0f; xy[4 * 2 + 1] = -50.0f;
    jp_encoder_forward(e, rgb, xy, ray, valid, N, lat2);
    for (int i = 0; i < N; i++) {
        if (i == 4) {
            for (int d = 0; d < D; d++) CHECK(lat1[i * D + d] == 0.0f);
            continue;
        }
        for (int d = 0; d < D; d++) CHECK(lat1[i * D + d] == lat2[i * D + d]);
    }
    /* determinism: same inputs, same bytes */
    jp_encoder_forward(e, rgb, xy, ray, valid, N, lat1);
    CHECK(memcmp(lat1, lat2, sizeof lat1) == 0);
    jp_encoder_destroy(e);
}

static void test_predictor_gradients_and_masking(void) {
    enum { D = 16, N = 6, Q = 4 };
    jp_predictor_config pcfg = { D, 2, 4, Q, N, 888 };
    jp_predictor *p = jp_predictor_create(&pcfg);
    CHECK(p != NULL);
    float ctx[N * D], meta[Q * JP_QUERY_META], pred[Q * D], dpred[Q * D];
    float dctx[N * D], proj[Q * D];
    unsigned char valid[N];
    jp_rng r;
    jp_rng_seed(&r, 4242);
    for (int i = 0; i < N * D; i++) ctx[i] = frand(&r, -0.5f, 0.5f);
    for (int i = 0; i < Q * JP_QUERY_META; i++) meta[i] = frand(&r, -1, 1);
    for (int i = 0; i < Q * D; i++) { proj[i] = frand(&r, -1, 1); dpred[i] = proj[i]; }
    for (int i = 0; i < N; i++) valid[i] = (i == 5) ? 0 : 1;
    jp_predictor_zero_grads(p);
    CHECK(jp_predictor_forward_backward(p, ctx, valid, N, meta, Q, dpred,
                                        dctx, pred) == 0);
    /* d_context rows of invalid tokens are exactly zero */
    for (int d = 0; d < D; d++) CHECK(dctx[5 * D + d] == 0.0f);
    long npar = jp_predictor_param_count(p);
    float *w = jp_predictor_weights(p);
    float *g = jp_predictor_grads(p);
    const float eps = 2e-3f;
    int sampled = 0, bad = 0;
    for (long idx = 0; idx < npar; idx += 41) {
        float orig = w[idx];
        w[idx] = orig + eps;
        jp_predictor_forward(p, ctx, valid, N, meta, Q, pred);
        double lp = 0.0;
        for (int i = 0; i < Q * D; i++) lp += pred[i] * proj[i];
        w[idx] = orig - eps;
        jp_predictor_forward(p, ctx, valid, N, meta, Q, pred);
        double lm = 0.0;
        for (int i = 0; i < Q * D; i++) lm += pred[i] * proj[i];
        w[idx] = orig;
        double num = (lp - lm) / (2.0 * eps);
        if (fabs(num - g[idx]) > 2e-2 * (1.0 + fabs(num))) {
            if (bad < 5)
                printf("  pred grad mismatch idx %ld: analytic %.6g numeric %.6g\n",
                       idx, (double)g[idx], num);
            bad++;
        }
        sampled++;
    }
    printf("  predictor grad check: %d sampled, %d bad\n", sampled, bad);
    CHECK(sampled > 30);
    CHECK(bad == 0);
    /* d_context finite differences on a few entries */
    int cbad = 0;
    for (int idx = 0; idx < N * D; idx += 13) {
        float orig = ctx[idx];
        ctx[idx] = orig + eps;
        jp_predictor_forward(p, ctx, valid, N, meta, Q, pred);
        double lp = 0.0;
        for (int i = 0; i < Q * D; i++) lp += pred[i] * proj[i];
        ctx[idx] = orig - eps;
        jp_predictor_forward(p, ctx, valid, N, meta, Q, pred);
        double lm = 0.0;
        for (int i = 0; i < Q * D; i++) lm += pred[i] * proj[i];
        ctx[idx] = orig;
        double num = (lp - lm) / (2.0 * eps);
        if (fabs(num - dctx[idx]) > 2e-2 * (1.0 + fabs(num))) cbad++;
    }
    CHECK(cbad == 0);
    /* masking: poison the invalid context token, outputs frozen */
    float pred1[Q * D], pred2[Q * D];
    jp_predictor_forward(p, ctx, valid, N, meta, Q, pred1);
    for (int d = 0; d < D; d++) ctx[5 * D + d] = 1e6f;
    jp_predictor_forward(p, ctx, valid, N, meta, Q, pred2);
    CHECK(memcmp(pred1, pred2, sizeof pred1) == 0);
    jp_predictor_destroy(p);
}

/* ---------------- overfit fixture ---------------- */

static void test_overfit_tiny(void) {
    /* One fixed pair, real modules, real backward paths: the
     * loss must fall substantially. The teacher is frozen at the
     * initial encoder weights (stop-gradient targets). */
    enum { D = 16, N = 8, Q = 4 };
    jp_encoder_config ecfg = { D, 1, 4, N, 20240 };
    jp_encoder *enc = jp_encoder_create(&ecfg);
    jp_encoder *tenc = jp_encoder_create(&ecfg);
    jp_predictor_config pcfg = { D, 1, 4, Q, N, 20241 };
    jp_predictor *pred = jp_predictor_create(&pcfg);
    CHECK(enc && tenc && pred);
    float rgb[N * 3], xy[N * 2], ray[N * 3];
    float xypx[N * 2];
    unsigned char valid[N];
    jp_rng r;
    jp_rng_seed(&r, 60606);
    fill_tokens(&r, rgb, xy, ray, valid, N, -1);
    for (int i = 0; i < N; i++) {
        xypx[i * 2] = xy[i * 2] * 8.0f;
        xypx[i * 2 + 1] = xy[i * 2 + 1] * 8.0f;
    }
    /* fixed target: pooled teacher latents over a 2x2 grid */
    jp_query_grid grid;
    CHECK(jp_query_grid_build(&grid, Q) == 0);
    float tgt_lat[N * D], target[Q * D];
    unsigned char mask[Q];
    jp_encoder_forward(tenc, rgb, xy, ray, valid, N, tgt_lat);
    jp_pool_targets(tgt_lat, xypx, valid, N, D, &grid, 8, 8, target, mask);
    float meta[Q * JP_QUERY_META];
    for (int q = 0; q < Q; q++) {
        jp_positional_encode(grid.center_norm[q * 2], grid.center_norm[q * 2 + 1],
                             0.0f, 0.0f, 1.0f, meta + q * JP_QUERY_META);
        meta[q * JP_QUERY_META + JP_POS_FEATURES] = 0.5f;
    }
    float ctx[N * D], pr[Q * D], dpr[Q * D], dctx[N * D];
    long mc = 0;
    for (int q = 0; q < Q; q++) if (mask[q]) mc++;
    CHECK(mc > 0);
    double first = 0.0, last = 0.0;
    for (int step = 1; step <= 400; step++) {
        jp_encoder_forward(enc, rgb, xy, ray, valid, N, ctx);
        jp_predictor_forward(pred, ctx, valid, N, meta, Q, pr);
        float loss = jp_loss_latent_mse(pr, target, mask, Q, D);
        if (step == 1) first = loss;
        last = loss;
        for (int q = 0; q < Q; q++)
            for (int d = 0; d < D; d++) {
                size_t i = (size_t)q * D + d;
                dpr[i] = mask[q] ? 2.0f * (pr[i] - target[i]) / (float)mc : 0.0f;
            }
        jp_encoder_zero_grads(enc);
        jp_predictor_zero_grads(pred);
        jp_predictor_forward_backward(pred, ctx, valid, N, meta, Q, dpr, dctx, NULL);
        jp_encoder_forward_backward(enc, rgb, xy, ray, valid, N, dctx, NULL);
        const float *garr[2] = { jp_encoder_grads(enc), jp_predictor_grads(pred) };
        long gsz[2] = { jp_encoder_param_count(enc), jp_predictor_param_count(pred) };
        double gn = jp_nn_grad_norm(garr, gsz, 2);
        if (gn > 1.0) {
            float *marr[2] = { jp_encoder_grads(enc), jp_predictor_grads(pred) };
            jp_nn_scale(marr, gsz, 2, (float)(1.0 / gn));
        }
        jp_encoder_adamw_step(enc, step, 3e-3f, 0.0f);
        jp_predictor_adamw_step(pred, step, 3e-3f, 0.0f);
    }
    printf("  overfit fixture: first loss %.6f, final %.6f\n", first, last);
    CHECK(last < 0.25 * first);
    jp_query_grid_free(&grid);
    jp_predictor_destroy(pred);
    jp_encoder_destroy(tenc);
    jp_encoder_destroy(enc);
}

/* ---------------- probe + checkpoint ---------------- */

static void test_probe_fixture(void) {
    enum { DIN = 3, M = 200 };
    float X[M * DIN], y[M];
    jp_rng r;
    jp_rng_seed(&r, 111);
    for (int i = 0; i < M; i++) {
        float x0 = frand(&r, -1, 1), x1 = frand(&r, -1, 1), x2 = frand(&r, -1, 1);
        X[i * DIN] = x0; X[i * DIN + 1] = x1; X[i * DIN + 2] = x2;
        y[i] = 2.0f * x0 - 1.0f * x1 + 0.5f;
    }
    jp_probe_config pcfg = { DIN, 0, 0, 0 };
    jp_probe *p = jp_probe_create(&pcfg);
    CHECK(p != NULL);
    CHECK(jp_probe_fit(p, X, y, NULL, M, 1e-6) == 0);
    float x[3] = { 0.3f, -0.7f, 0.9f };
    CHECK_NEAR(jp_probe_predict(p, x), 2.0 * 0.3 + 0.7 + 0.5, 0.02);
    jp_probe_destroy(p);
}

static void test_checkpoint_roundtrip(void) {
    const char *path = "build/test_ckpt.bin";
    jp_checkpoint ck;
    memset(&ck, 0, sizeof ck);
    snprintf(ck.arm, sizeof ck.arm, "B1");
    ck.training_seed = 101;
    ck.step = 1234;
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
    ck.sampler_offset = 987;
    CHECK(jp_checkpoint_save(path, &ck) == 0);
    jp_checkpoint ld;
    CHECK(jp_checkpoint_load(path, &ld) == 0);
    CHECK(strcmp(ld.arm, "B1") == 0);
    CHECK(ld.training_seed == 101 && ld.step == 1234 && ld.sampler_offset == 987);
    CHECK(ld.enc_n == 5 && ld.pred_n == 3 && ld.has_optim == 1);
    CHECK(memcmp(ld.enc_w, ew, sizeof ew) == 0);
    CHECK(memcmp(ld.pred_w, pw, sizeof pw) == 0);
    CHECK(memcmp(ld.teacher_w, tw, sizeof tw) == 0);
    CHECK(memcmp(ld.enc_m, em, sizeof em) == 0);
    CHECK(memcmp(ld.pred_v, pv, sizeof pv) == 0);
    CHECK(ld.rng_state[2] == 33);
    jp_checkpoint_free(&ld);
}

int main(void) {
    test_loss_fixture();
    test_collapse_fixtures();
    test_positional_fixture();
    test_query_grid_and_pooling();
    test_teacher_ema_fixture();
    test_teacher_stop_gradient();
    test_encoder_gradients();
    test_encoder_masking();
    test_predictor_gradients_and_masking();
    test_overfit_tiny();
    test_probe_fixture();
    test_checkpoint_roundtrip();
    printf("G2 TESTS: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures > 0 ? 1 : 0;
}
