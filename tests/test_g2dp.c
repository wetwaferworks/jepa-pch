/* test_g2dp.c ... gate G2D pilot fixtures (protocol freeze
 * 2026-12-16, section 6).
 *
 * Covers: branch spec parsing, canonical ids and the frozen seed
 * rule; event validation, content hashing (SHA-256) and tamper
 * detection; append-only history rules (order, scene, version,
 * dims, ring eviction, age indexing); metacognate and concat
 * fusion gradient checks against central finite differences;
 * fusion masking (an invalid branch cannot change the output),
 * determinism and checkpoint round-trip; branch budget audits on
 * the smoke dataset (65+64 complementary splits, disjointness,
 * checkerboard parity purity, full-budget singles, U-F identity
 * with the legacy G2 uniform split data); encoder token
 * permutation invariance (the set-input property the branch
 * design relies on).
 *
 * Run by `make test` (fifth binary). Exit status: 0 iff every
 * check passed. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "dataset.h"
#include "encoder.h"
#include "fusion.h"
#include "g2d.h"
#include "nn.h"
#include "predictor.h"
#include "retina.h"
#include "rng.h"
#include "run_common.h"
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

/* ---------------- branch specs and seeds ---------------- */

static void test_branch_specs(void) {
    const char *ids[10] = { "S-L", "S-R", "C-0", "C-1", "U-0", "U-1",
                            "S-F", "C-F", "U-F", "C-1L" };
    for (int i = 0; i < 10; i++) {
        jp_g2d_branch_spec sp;
        char buf[8];
        CHECK(jp_g2d_branch_parse(ids[i], &sp) == 0);
        jp_g2d_branch_id(&sp, buf);
        CHECK(strcmp(buf, ids[i]) == 0);
    }
    jp_g2d_branch_spec sp;
    CHECK(jp_g2d_branch_parse("bogus", &sp) != 0);
    CHECK(jp_g2d_branch_parse(NULL, &sp) != 0);

    jp_g2d_branch_spec uf, c1, c1l, sl;
    jp_g2d_branch_parse("U-F", &uf);
    jp_g2d_branch_parse("C-1", &c1);
    jp_g2d_branch_parse("C-1L", &c1l);
    jp_g2d_branch_parse("S-L", &sl);
    /* frozen seed rule */
    CHECK(jp_g2d_branch_slot(&uf) == 0);
    CHECK(jp_g2d_branch_seed(&uf, 101) == 101u);
    CHECK(jp_g2d_branch_seed(&c1, 101) == 101u + 100000u *
          (uint64_t)jp_g2d_branch_slot(&c1));
    CHECK(jp_g2d_branch_slot(&c1) == 4);
    CHECK(jp_g2d_branch_seed(&c1l, 101) == jp_g2d_branch_seed(&c1, 101));
    CHECK(jp_g2d_branch_seed(&sl, 202) == 202u + 100000u);
    CHECK(jp_g2d_branch_is_single(&uf) == 1);
    CHECK(jp_g2d_branch_is_single(&c1) == 0);

    /* nominal budgets at the smoke geometry (canonical 129) */
    jp_config cfg;
    CHECK(jp_config_load(&cfg, "configs/smoke.conf") == 0);
    jp_g2d_branch_spec s;
    jp_g2d_branch_parse("S-L", &s);
    CHECK(jp_g2d_branch_budget(&cfg, &s) == 65);
    jp_g2d_branch_parse("S-R", &s);
    CHECK(jp_g2d_branch_budget(&cfg, &s) == 64);
    jp_g2d_branch_parse("C-0", &s);
    CHECK(jp_g2d_branch_budget(&cfg, &s) == 65);
    jp_g2d_branch_parse("C-1", &s);
    CHECK(jp_g2d_branch_budget(&cfg, &s) == 64);
    jp_g2d_branch_parse("U-F", &s);
    /* the uniform set size is data-dependent: budget reports 0
     * and the count is measured at load (129 at this geometry,
     * checked in test_branch_budgets) */
    CHECK(jp_g2d_branch_budget(&cfg, &s) == 0);
    jp_g2d_branch_parse("C-F", &s);
    CHECK(jp_g2d_branch_budget(&cfg, &s) == 129);
}

/* ---------------- events ---------------- */

static void fill_event(jp_g2d_event *ev, uint64_t scene, uint32_t frame,
                       uint32_t version, int N, int Q, int D) {
    /* alloc first: it zeroes the struct, so scalars are set after */
    jp_g2d_event_alloc(ev, N, Q, D);
    ev->scene_id = scene;
    ev->frame_id = frame;
    ev->target_frame = frame + 1;
    ev->timestamp_ticks = frame;
    ev->view_id = 0;
    ev->geometry_id = JP_G2D_C_PARITY;
    ev->branch_id = 4;
    ev->model_version = version;
    for (int i = 0; i < Q * D; i++) {
        ev->proposal[i] = 0.01f * (i + 1);
        ev->context[i] = -0.02f * (i + 1);
    }
    for (int i = 0; i < N; i++) {
        ev->uv[i * 2] = (float)i;
        ev->uv[i * 2 + 1] = (float)(i % 7);
        ev->footprint[i] = 1.0f;
        ev->valid[i] = 1;
    }
    ev->valid_tokens = (uint32_t)N;
    ev->taps = 9u * (uint64_t)N;
    ev->source_refs = 36u * (uint64_t)N;
    ev->unique_pixels = (uint64_t)N;
}

static void test_events(void) {
    jp_g2d_event ev;
    fill_event(&ev, 12345, 5, 7, 5, 4, 3);
    CHECK(jp_g2d_event_validate(&ev) == 0);
    CHECK(jp_g2d_event_commit(&ev) == 0);
    CHECK(ev.hash[0] != '\0');
    CHECK(jp_g2d_event_verify(&ev) == 1);
    float saved = ev.proposal[0];
    ev.proposal[0] = saved + 1.0f;               /* tamper */
    CHECK(jp_g2d_event_verify(&ev) == 0);
    ev.proposal[0] = saved;                      /* bit-exact restore */
    CHECK(jp_g2d_event_verify(&ev) == 1);

    jp_g2d_event cp;
    CHECK(jp_g2d_event_copy(&cp, &ev) == 0);
    CHECK(jp_g2d_event_verify(&cp) == 1);
    ev.context[0] = 99.0f;                       /* copy is deep */
    CHECK(jp_g2d_event_verify(&cp) == 1);
    jp_g2d_event_free(&cp);

    ev.context[1] = NAN;                         /* nonfinite */
    CHECK(jp_g2d_event_validate(&ev) != 0);
    jp_g2d_event_free(&ev);
}

/* ---------------- histories ---------------- */

static void test_history(void) {
    jp_g2d_history hist;
    CHECK(jp_g2d_history_init(&hist, 2) == 0);
    jp_g2d_event e0, e1, e2;
    fill_event(&e0, 999, 0, 7, 5, 4, 3);
    fill_event(&e1, 999, 1, 7, 5, 4, 3);
    fill_event(&e2, 999, 2, 7, 5, 4, 3);
    jp_g2d_event_commit(&e0);
    jp_g2d_event_commit(&e1);
    jp_g2d_event_commit(&e2);
    CHECK(jp_g2d_history_append(&hist, &e0) == JP_G2D_HIST_OK);
    CHECK(jp_g2d_history_append(&hist, &e1) == JP_G2D_HIST_OK);
    CHECK(jp_g2d_history_append(&hist, &e2) == JP_G2D_HIST_OK);
    CHECK(hist.count == 2);                      /* ring evicted e0 */
    CHECK(jp_g2d_history_get(&hist, 0)->frame_id == 2);  /* newest */
    CHECK(jp_g2d_history_get(&hist, 1)->frame_id == 1);
    CHECK(jp_g2d_history_get(&hist, 2) == NULL);

    jp_g2d_event bad;
    fill_event(&bad, 999, 2, 7, 5, 4, 3);        /* replay */
    jp_g2d_event_commit(&bad);
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_ERR_ORDER);
    jp_g2d_event_free(&bad);
    fill_event(&bad, 999, 1, 7, 5, 4, 3);        /* stale frame */
    jp_g2d_event_commit(&bad);
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_ERR_ORDER);
    jp_g2d_event_free(&bad);
    fill_event(&bad, 1000, 3, 7, 5, 4, 3);       /* other scene */
    jp_g2d_event_commit(&bad);
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_ERR_SCENE);
    jp_g2d_event_free(&bad);
    fill_event(&bad, 999, 3, 8, 5, 4, 3);        /* stale version */
    jp_g2d_event_commit(&bad);
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_ERR_VERSION);
    jp_g2d_event_free(&bad);
    fill_event(&bad, 999, 3, 7, 5, 4, 4);        /* dims change */
    jp_g2d_event_commit(&bad);
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_ERR_DIMS);
    jp_g2d_event_free(&bad);
    fill_event(&bad, 999, 3, 7, 5, 4, 3);        /* invalid event */
    bad.proposal[0] = NAN;
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_ERR_EVENT);
    jp_g2d_event_free(&bad);
    CHECK(hist.count == 2);                      /* rejections are clean */

    jp_g2d_history_reset(&hist);
    CHECK(hist.count == 0);
    fill_event(&bad, 1000, 0, 8, 5, 4, 3);       /* rebind after reset */
    jp_g2d_event_commit(&bad);
    CHECK(jp_g2d_history_append(&hist, &bad) == JP_G2D_HIST_OK);
    jp_g2d_event_free(&bad);

    jp_g2d_event_free(&e0);
    jp_g2d_event_free(&e1);
    jp_g2d_event_free(&e2);
    jp_g2d_history_free(&hist);
}

/* ---------------- fusion ---------------- */

#define FT_Q 3
#define FT_D 16
#define FT_K 2

typedef struct {
    jp_fusion *f;
    float prop[2 * FT_K * FT_Q * FT_D];
    unsigned char valid[2 * FT_K];
    float meta[FT_Q * JP_QUERY_META];
    float tgt[2][FT_Q * FT_D];
    unsigned char tmask[FT_Q];
} fusion_fixture;

static double fixture_loss(fusion_fixture *fx, const float *pl,
                           const float *pr) {
    int cnt = 0;
    for (int q = 0; q < FT_Q; q++) cnt += fx->tmask[q];
    if (cnt == 0) return 0.0;
    double denom = (double)cnt * FT_D;
    double s = 0.0;
    for (int h = 0; h < 2; h++) {
        const float *p = h ? pr : pl;
        for (int q = 0; q < FT_Q; q++) {
            if (!fx->tmask[q]) continue;
            for (int d = 0; d < FT_D; d++) {
                double e = (double)p[q * FT_D + d] - fx->tgt[h][q * FT_D + d];
                s += e * e;
            }
        }
    }
    return 0.5 * s / denom;
}

static void fixture_dpred(fusion_fixture *fx, const float *pl,
                          const float *pr, float *dpl, float *dpr) {
    int cnt = 0;
    for (int q = 0; q < FT_Q; q++) cnt += fx->tmask[q];
    double denom = (double)cnt * FT_D;
    for (int h = 0; h < 2; h++) {
        const float *p = h ? pr : pl;
        float *dp = h ? dpr : dpl;
        for (int q = 0; q < FT_Q; q++)
            for (int d = 0; d < FT_D; d++)
                dp[q * FT_D + d] = fx->tmask[q]
                    ? (float)(0.5 * 2.0 * (p[q * FT_D + d] -
                              fx->tgt[h][q * FT_D + d]) / denom)
                    : 0.0f;
    }
}

static void fixture_init(fusion_fixture *fx, int kind, uint64_t seed) {
    jp_fusion_config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.d_model = FT_D;
    cfg.n_queries = FT_Q;
    cfg.k_max = FT_K;
    cfg.n_heads = 2;
    cfg.kind = (jp_fusion_kind)kind;
    cfg.seed = seed;
    fx->f = jp_fusion_create(&cfg);
    jp_rng rng;
    jp_rng_seed(&rng, 4242);
    for (int i = 0; i < 2 * FT_K * FT_Q * FT_D; i++)
        fx->prop[i] = frand(&rng, -0.5f, 0.5f);
    for (int i = 0; i < 2 * FT_K; i++) fx->valid[i] = 1;
    for (int i = 0; i < FT_Q * JP_QUERY_META; i++)
        fx->meta[i] = frand(&rng, -1.0f, 1.0f);
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < FT_Q * FT_D; i++)
            fx->tgt[h][i] = frand(&rng, -0.5f, 0.5f);
    for (int q = 0; q < FT_Q; q++) fx->tmask[q] = 1;
    fx->tmask[2] = 0;
}

static void test_fusion_gradients_for(int kind) {
    fusion_fixture fx;
    fixture_init(&fx, kind, 777);
    CHECK(fx.f != NULL);
    long np = jp_fusion_param_count(fx.f);
    CHECK(np > 0);
    float pl[FT_Q * FT_D], pr[FT_Q * FT_D];
    float dpl[FT_Q * FT_D], dpr[FT_Q * FT_D];
    float dprop[2 * FT_K * FT_Q * FT_D];
    CHECK(jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta,
                            NULL, pl, pr) == 0);
    double loss = fixture_loss(&fx, pl, pr);
    CHECK(isfinite(loss) && loss > 0.0);
    fixture_dpred(&fx, pl, pr, dpl, dpr);
    jp_fusion_zero_grads(fx.f);
    CHECK(jp_fusion_forward_backward(fx.f, fx.prop, fx.valid, FT_K,
                                     fx.meta, dpl, dpr, dprop,
                                     NULL, NULL, NULL) == 0);
    float *grads = jp_fusion_grads(fx.f);
    float *w = jp_fusion_weights(fx.f);

    jp_rng irng;
    jp_rng_seed(&irng, 99);
    const float h = 1e-3f;
    for (int t = 0; t < 28; t++) {
        long idx = (long)(jp_rng_uniform(&irng) * (double)np);
        if (idx >= np) idx = np - 1;
        float save = w[idx];
        float pa[FT_Q * FT_D], pb[FT_Q * FT_D];
        w[idx] = save + h;
        jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta,
                          NULL, pa, pb);
        double lp = fixture_loss(&fx, pa, pb);
        w[idx] = save - h;
        jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta,
                          NULL, pa, pb);
        double lm = fixture_loss(&fx, pa, pb);
        w[idx] = save;
        double fd = (lp - lm) / (2.0 * h);
        double an = grads[idx];
        double tol = 2e-2 * (fabs(fd) > 1.0 ? fabs(fd) : 1.0) + 2e-3;
        g_checks++;
        if (fabs(fd - an) > tol) {
            g_failures++;
            printf("FAIL fusion grad kind=%d idx=%ld fd=%.6g an=%.6g\n",
                   kind, idx, fd, an);
        }
    }
    for (int t = 0; t < 6; t++) {
        int idx = (int)(jp_rng_uniform(&irng) * (2 * FT_K * FT_Q * FT_D));
        float save = fx.prop[idx];
        float pa[FT_Q * FT_D], pb[FT_Q * FT_D];
        fx.prop[idx] = save + h;
        jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta,
                          NULL, pa, pb);
        double lp = fixture_loss(&fx, pa, pb);
        fx.prop[idx] = save - h;
        jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta,
                          NULL, pa, pb);
        double lm = fixture_loss(&fx, pa, pb);
        fx.prop[idx] = save;
        double fd = (lp - lm) / (2.0 * h);
        double an = dprop[idx];
        double tol = 2e-2 * (fabs(fd) > 1.0 ? fabs(fd) : 1.0) + 2e-3;
        g_checks++;
        if (fabs(fd - an) > tol) {
            g_failures++;
            printf("FAIL fusion dprop kind=%d idx=%d fd=%.6g an=%.6g\n",
                   kind, idx, fd, an);
        }
    }
    jp_fusion_destroy(fx.f);
}

static void test_fusion_masking_for(int kind) {
    fusion_fixture fx;
    fixture_init(&fx, kind, 31);
    /* R branch fully invalid */
    for (int a = 0; a < FT_K; a++) fx.valid[1 * FT_K + a] = 0;
    float f1[FT_Q * FT_D], p1l[FT_Q * FT_D], p1r[FT_Q * FT_D];
    float f2[FT_Q * FT_D], p2l[FT_Q * FT_D], p2r[FT_Q * FT_D];
    jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta, f1, p1l, p1r);
    for (int a = 0; a < FT_K; a++)
        for (int i = 0; i < FT_Q * FT_D; i++)
            fx.prop[(1 * FT_K + a) * FT_Q * FT_D + i] = 123.0f + i;
    jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta, f2, p2l, p2r);
    CHECK(memcmp(f1, f2, sizeof f1) == 0);
    CHECK(memcmp(p1l, p2l, sizeof p1l) == 0);
    CHECK(memcmp(p1r, p2r, sizeof p1r) == 0);
    /* determinism */
    jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta, f2, p2l, p2r);
    CHECK(memcmp(f1, f2, sizeof f1) == 0);
    /* all invalid: finite outputs */
    for (int i = 0; i < 2 * FT_K; i++) fx.valid[i] = 0;
    jp_fusion_forward(fx.f, fx.prop, fx.valid, FT_K, fx.meta, f2, p2l, p2r);
    int finite = 1;
    for (int i = 0; i < FT_Q * FT_D; i++)
        if (!isfinite(f2[i]) || !isfinite(p2l[i])) finite = 0;
    CHECK(finite);
    jp_fusion_destroy(fx.f);
}

static void test_fusion_checkpoint(void) {
    jp_fusion_config cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.d_model = FT_D;
    cfg.n_queries = FT_Q;
    cfg.k_max = FT_K;
    cfg.n_heads = 2;
    cfg.kind = JP_FUSION_ATTN;
    cfg.seed = 2024;
    jp_fusion *f = jp_fusion_create(&cfg);
    CHECK(f != NULL);
    jp_fusion_checkpoint ck;
    memset(&ck, 0, sizeof ck);
    ck.cfg = cfg;
    snprintf(ck.arm, sizeof ck.arm, "D8");
    snprintf(ck.fusion_name, sizeof ck.fusion_name, "attn");
    snprintf(ck.branch_l, sizeof ck.branch_l, "S-L-s101");
    snprintf(ck.branch_r, sizeof ck.branch_r, "C-1-s101");
    memset(ck.teacher_l, 'a', 64);
    memset(ck.teacher_r, 'b', 64);
    ck.step = 2000;
    ck.w = jp_fusion_weights(f);
    jp_fusion_optim_state(f, &ck.m, &ck.v);
    const char *path = "build/g2dp_fusion_ckpt.bin";
    CHECK(jp_fusion_checkpoint_save(path, &ck) == 0);
    jp_fusion_checkpoint ld;
    CHECK(jp_fusion_checkpoint_load(path, &ld) == 0);
    CHECK(ld.cfg.kind == cfg.kind && ld.step == 2000);
    CHECK(strcmp(ld.arm, "D8") == 0);
    long np = jp_fusion_param_count(f);
    CHECK(memcmp(ld.w, ck.w, sizeof(float) * (size_t)np) == 0);
    jp_fusion_checkpoint_free(&ld);
    remove(path);
    jp_fusion_destroy(f);
}

/* ---------------- branch budgets on the smoke dataset --------- */

static int xy_seen(const float *xy, int n, float x, float y) {
    for (int i = 0; i < n; i++)
        if (xy[i * 2] == x && xy[i * 2 + 1] == y) return 1;
    return 0;
}

static void test_branch_budgets(void) {
    jp_config cfg;
    CHECK(jp_config_load(&cfg, "configs/smoke.conf") == 0);
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    char dir[1024];
    CHECK(jp_run_dataset_dir("configs/smoke.conf", dir, sizeof dir) == 0);
    CHECK(jp_run_ensure_dataset(&cfg, "configs/smoke.conf", dir) == 0);

    const char *ids[7] = { "S-L", "S-R", "C-0", "C-1", "S-F", "C-F", "U-F" };
    /* U-F: the uniform grid over the R=30 disk holds 113 sites at
     * the smoke geometry (its budget is measured, not canonical;
     * the legacy uniform split data has the same 113, checked
     * below). All other counts are the canonical 129 and its
     * complementary 65+64 split. */
    int expect_n[7] = { 65, 64, 65, 64, 129, 129, 113 };
    jp_g2d_branch_data bd[7];
    for (int i = 0; i < 7; i++) {
        jp_g2d_branch_spec sp;
        CHECK(jp_g2d_branch_parse(ids[i], &sp) == 0);
        CHECK(jp_g2d_load_branch(&cfg, &dp, dir, JP_SPLIT_TRAIN, &sp,
                                 &bd[i]) == 0);
        CHECK(bd[i].sd.N == expect_n[i]);
        CHECK_NEAR(bd[i].budget.nominal_tokens, (double)expect_n[i], 0.01);
        CHECK(bd[i].budget.taps > 0.0);
        CHECK(bd[i].budget.unique_pixels > 0.0);
    }
    /* polar split: disjoint halves whose union is the S-F set
     * (scene 0, frame 0 token coordinates) */
    {
        const float *xl = bd[0].sd.xy, *xr = bd[1].sd.xy, *xf = bd[4].sd.xy;
        int overlap = 0, missing = 0;
        for (int i = 0; i < 65; i++) {
            if (xy_seen(xr, 64, xl[i * 2], xl[i * 2 + 1])) overlap = 1;
            if (!xy_seen(xf, 129, xl[i * 2], xl[i * 2 + 1])) missing = 1;
        }
        for (int i = 0; i < 64; i++)
            if (!xy_seen(xf, 129, xr[i * 2], xr[i * 2 + 1])) missing = 1;
        CHECK(overlap == 0);
        CHECK(missing == 0);
    }
    /* checkerboard: parity purity and a disjoint 129-cell union */
    {
        const float *x0 = bd[2].sd.xy, *x1 = bd[3].sd.xy;
        int pure = 1, overlap = 0;
        for (int i = 0; i < 65; i++) {
            int x = (int)lrint((double)x0[i * 2]);
            int y = (int)lrint((double)x0[i * 2 + 1]);
            if (((x + y) & 1) != 0) pure = 0;
        }
        for (int i = 0; i < 64; i++) {
            int x = (int)lrint((double)x1[i * 2]);
            int y = (int)lrint((double)x1[i * 2 + 1]);
            if (((x + y) & 1) != 1) pure = 0;
            if (xy_seen(x0, 65, x1[i * 2], x1[i * 2 + 1])) overlap = 1;
        }
        CHECK(pure == 1);
        CHECK(overlap == 0);
    }
    /* U-F reproduces the legacy G2 uniform split data exactly
     * (scene 0, frame 0: rgb, xy, valid) */
    {
        jp_split_data sd;
        CHECK(jp_run_load_split(&cfg, &dp, dir, JP_SPLIT_TRAIN,
                                JP_RETINA_UNIFORM, &sd) == 0);
        CHECK(sd.N == bd[6].sd.N);
        int n = sd.N;
        CHECK(memcmp(sd.xy, bd[6].sd.xy, sizeof(float) * (size_t)n * 2) == 0);
        CHECK(memcmp(sd.rgb, bd[6].sd.rgb, sizeof(float) * (size_t)n * 3) == 0);
        CHECK(memcmp(sd.valid, bd[6].sd.valid, (size_t)n) == 0);
        jp_run_split_free(&sd);
    }
    for (int i = 0; i < 7; i++) jp_g2d_branch_data_free(&bd[i]);
}

/* ---------------- encoder permutation invariance -------------- */

static void test_encoder_permutation(void) {
    jp_encoder_config ecfg;
    memset(&ecfg, 0, sizeof ecfg);
    ecfg.d_model = 16;
    ecfg.n_heads = 2;
    ecfg.n_layers = 1;
    ecfg.max_tokens = 32;
    ecfg.seed = 60606;
    jp_encoder *enc = jp_encoder_create(&ecfg);
    CHECK(enc != NULL);
    int N = 17, D = 16;
    jp_rng rng;
    jp_rng_seed(&rng, 808);
    float *rgb = malloc(sizeof(float) * (size_t)N * 3);
    float *xy = malloc(sizeof(float) * (size_t)N * 2);
    float *ray = malloc(sizeof(float) * (size_t)N * 3);
    unsigned char *valid = malloc(sizeof(unsigned char) * N);
    for (int i = 0; i < N * 3; i++) rgb[i] = frand(&rng, 0.0f, 1.0f);
    for (int i = 0; i < N * 2; i++) xy[i] = frand(&rng, -1.0f, 1.0f);
    for (int i = 0; i < N * 3; i++) ray[i] = frand(&rng, -1.0f, 1.0f);
    for (int i = 0; i < N; i++) valid[i] = 1;
    valid[3] = 0;

    float *z1 = malloc(sizeof(float) * (size_t)N * D);
    float *z2 = malloc(sizeof(float) * (size_t)N * D);
    CHECK(jp_encoder_forward(enc, rgb, xy, ray, valid, N, z1) == 0);
    float *rgb2 = malloc(sizeof(float) * (size_t)N * 3);
    float *xy2 = malloc(sizeof(float) * (size_t)N * 2);
    float *ray2 = malloc(sizeof(float) * (size_t)N * 3);
    unsigned char *valid2 = malloc(sizeof(unsigned char) * N);
    for (int i = 0; i < N; i++) {
        int j = N - 1 - i;
        memcpy(rgb2 + (size_t)i * 3, rgb + (size_t)j * 3, sizeof(float) * 3);
        memcpy(xy2 + (size_t)i * 2, xy + (size_t)j * 2, sizeof(float) * 2);
        memcpy(ray2 + (size_t)i * 3, ray + (size_t)j * 3, sizeof(float) * 3);
        valid2[i] = valid[j];
    }
    CHECK(jp_encoder_forward(enc, rgb2, xy2, ray2, valid2, N, z2) == 0);
    double maxd = 0.0;
    for (int i = 0; i < N; i++) {
        int j = N - 1 - i;
        for (int d = 0; d < D; d++) {
            double dd = fabs((double)z1[(size_t)j * D + d] -
                             (double)z2[(size_t)i * D + d]);
            if (dd > maxd) maxd = dd;
        }
    }
    printf("encoder permutation max abs deviation: %.3g\n", maxd);
    CHECK(maxd < 1e-3);
    free(rgb); free(xy); free(ray); free(valid);
    free(rgb2); free(xy2); free(ray2); free(valid2);
    free(z1); free(z2);
    jp_encoder_destroy(enc);
}

int main(void) {
    test_branch_specs();
    test_events();
    test_history();
    test_fusion_gradients_for(JP_FUSION_ATTN);
    test_fusion_gradients_for(JP_FUSION_CONCAT);
    test_fusion_masking_for(JP_FUSION_ATTN);
    test_fusion_masking_for(JP_FUSION_CONCAT);
    test_fusion_checkpoint();
    test_branch_budgets();
    test_encoder_permutation();
    printf("G2D PILOT TESTS: %d checks, %d failures\n",
           g_checks, g_failures);
    return g_failures > 0 ? 1 : 0;
}
