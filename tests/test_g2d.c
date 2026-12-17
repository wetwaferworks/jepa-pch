/* test_g2d.c ... gate G2D-0 sensor plumbing fixtures (addendum
 * sections 3 and 7). These fixtures prove PLUMBING ONLY: geometry,
 * parity, ordering, clipping, budget accounting and leakage
 * discipline of the new samplers. They are not perceptual
 * evidence and no experiment arm (D0 to D10) is run here.
 *
 * Covers: canonical budget verification against the G1 numbers
 * (129 tokens, 1,161 taps, 65+64 split); parity disjoint-union on
 * even and odd image dimensions; square-spiral and line-by-line
 * arrival orders against hand-computed sequences; the same
 * eligible set under both orders; fixed-lattice permutation with
 * identical sample values; center/gaze edge cases including gaze
 * outside the image; clipping with no wrap (taps=1 exactness);
 * uniform balanced partition; dual checker allocation 65+64;
 * mixed S/C overlap and read accounting on a rendered scene,
 * cross-checked by brute force; read-ledger unit fixtures; and
 * the RGB-only interface discipline of the new samplers.
 *
 * Run by `make test`. Exit status is the number of failed checks
 * clamped to 1. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "camera.h"
#include "readledger.h"
#include "render.h"
#include "retina.h"
#include "retina_geom.h"
#include "scene.h"
#include "types.h"

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
} while (0)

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

/* Distinct value per pixel and channel so any wrap, clamp or
 * channel mix-up changes the sampled numbers. */
static float *gradient_image(int W, int H) {
    float *img = malloc(sizeof(float) * 3u * (size_t)W * (size_t)H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            img[(size_t)y * W + x] = (float)x / (float)W;
            img[(size_t)W * H + (size_t)y * W + x] = (float)y / (float)H;
            img[2u * (size_t)W * H + (size_t)y * W + x] =
                (float)((x * 7 + y * 13) % 251) / 251.0f;
        }
    return img;
}

static int out_equal(const jp_retina_output *a, const jp_retina_output *b) {
    if (a->N != b->N || a->pixel_reads != b->pixel_reads || a->n_valid != b->n_valid)
        return 0;
    if (memcmp(a->sample_xy, b->sample_xy, sizeof(float) * 2u * (size_t)a->N)) return 0;
    if (memcmp(a->footprint, b->footprint, sizeof(float) * 2u * (size_t)a->N)) return 0;
    if (memcmp(a->rgb, b->rgb, sizeof(float) * 3u * (size_t)a->N)) return 0;
    if (memcmp(a->valid, b->valid, (size_t)a->N)) return 0;
    if (memcmp(a->ray, b->ray, sizeof(float) * 3u * (size_t)a->N)) return 0;
    if (memcmp(a->order, b->order, sizeof(int) * (size_t)a->N)) return 0;
    return 1;
}

static int cmp_xy(const void *va, const void *vb) {
    const float *a = va, *b = vb;
    if (a[1] != b[1]) return a[1] < b[1] ? -1 : 1;
    if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
    return 0;
}

/* Sorted copy of a site set's (x, y) locations, for set equality. */
static float *sorted_locations(const jp_site_set *set) {
    float *xy = malloc(sizeof(float) * 2u * (size_t)(set->n ? set->n : 1));
    for (int i = 0; i < set->n; i++) {
        xy[i * 2] = set->sites[i].x;
        xy[i * 2 + 1] = set->sites[i].y;
    }
    qsort(xy, (size_t)set->n, sizeof(float) * 2, cmp_xy);
    return xy;
}

/* ------------------------------------------------------------------ */
/* canonical budget: 129 tokens, 1,161 taps, 65+64                     */
/* ------------------------------------------------------------------ */

static void test_canonical_budget(void) {
    float *img = gradient_image(TW, TH);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();

    /* legacy radial vs the sites path: byte-identical, ledgered */
    jp_retina_output legacy;
    CHECK(jp_retina_sample(img, TW, TH, &cam, &p, JP_RETINA_RADIAL, &legacy) == 0);
    jp_site_set sites;
    CHECK(jp_sites_polar(&p, 0, &sites) == 0);
    CHECK(sites.n == 129);
    jp_read_ledger led;
    CHECK(jp_ledger_init(&led, TW, TH) == 0);
    jp_retina_output via;
    CHECK(jp_retina_sample_sites(img, TW, TH, &cam, p.taps, &sites, NULL,
                                 &led, NULL, &via) == 0);
    CHECK(out_equal(&legacy, &via));
    CHECK(led.nominal_tokens == 129);
    CHECK(led.valid_tokens == 129);
    CHECK(led.quadrature_taps == 1161);          /* the G1 budget number */
    CHECK(via.pixel_reads == 1161);
    CHECK(led.source_refs == 4 * 1161);
    CHECK(led.unique_pixels > 0 && led.unique_pixels <= TW * TH);
    CHECK(led.unique_pixels < led.source_refs);  /* taps != unique pixels */
    CHECK(jp_ledger_repeated_refs(&led) == led.source_refs - led.unique_pixels);
    CHECK(led.footprint_area > 0.0);
    jp_ledger_free(&led);
    jp_site_set_free(&sites);
    jp_retina_output_free(&legacy);
    jp_retina_output_free(&via);

    /* legacy split vs branch sampling: byte-identical halves */
    jp_retina_output L0, R0;
    CHECK(jp_retina_sample_split(img, TW, TH, &cam, &p, &L0, &R0) == 0);
    CHECK(L0.N == 65 && R0.N == 64);
    CHECK(L0.pixel_reads == 585 && R0.pixel_reads == 576);
    jp_branch_spec spec = { JP_BRANCH_POLAR_SPLIT, 0, 0, JP_ORDER_IDENTITY };
    jp_read_ledger ledL, ledR;
    CHECK(jp_ledger_init(&ledL, TW, TH) == 0);
    CHECK(jp_ledger_init(&ledR, TW, TH) == 0);
    jp_retina_output L1, R1;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, &ledL, &L1) == 0);
    spec.part = 1;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, &ledR, &R1) == 0);
    CHECK(out_equal(&L0, &L1));
    CHECK(out_equal(&R0, &R1));
    CHECK(ledL.nominal_tokens == 65 && ledR.nominal_tokens == 64);
    CHECK(ledL.quadrature_taps == 585 && ledR.quadrature_taps == 576);
    CHECK(ledL.quadrature_taps + ledR.quadrature_taps == 1161);
    jp_ledger_free(&ledL);
    jp_ledger_free(&ledR);
    jp_retina_output_free(&L0);
    jp_retina_output_free(&R0);
    jp_retina_output_free(&L1);
    jp_retina_output_free(&R1);
    free(img);
}

/* ------------------------------------------------------------------ */
/* checkerboard candidates and the parity disjoint-union               */
/* ------------------------------------------------------------------ */

static void parity_fixture(int W, int H, float R, float gx, float gy) {
    jp_retina_params p = smoke_retina();
    p.R = R;
    p.gx = gx;
    p.gy = gy;
    jp_site_set cand;
    CHECK(jp_sites_checker_candidates(W, H, &p, &cand) == 0);
    unsigned char *seen = calloc((size_t)W * (size_t)H, 1);
    long n0 = 0, n1 = 0;
    for (int i = 0; i < cand.n; i++) {
        const jp_site *s = &cand.sites[i];
        CHECK(s->ci >= 0 && s->ci < W && s->cj >= 0 && s->cj < H);
        CHECK(s->x == (float)s->ci && s->y == (float)s->cj);
        CHECK(jp_checker_parity(s) == ((s->ci + s->cj) & 1));
        CHECK(!seen[(size_t)s->cj * W + s->ci]);   /* no duplicates */
        seen[(size_t)s->cj * W + s->ci] = 1;
        if (jp_checker_parity(s)) n1++; else n0++;
        double dx = (double)s->ci - gx, dy = (double)s->cj - gy;
        CHECK(dx * dx + dy * dy <= (double)R * (double)R + 1e-9);
    }
    CHECK(n0 + n1 == cand.n);
    /* disjoint-union: selecting each parity class returns exactly
     * that class, and the two selections partition the candidates */
    int *ord = malloc(sizeof(int) * (size_t)(cand.n ? cand.n : 1));
    jp_order_identity(ord, cand.n);
    jp_site_set s0, s1;
    CHECK(jp_sites_select(&cand, ord, 0, 0, &s0) == 0);
    CHECK(jp_sites_select(&cand, ord, 1, 0, &s1) == 0);
    CHECK(s0.n == n0 && s1.n == n1);
    CHECK(s0.n + s1.n == cand.n);
    float *a = sorted_locations(&s0), *b = sorted_locations(&s1);
    float *u = malloc(sizeof(float) * 2u * (size_t)(cand.n ? cand.n : 1));
    int i0 = 0, i1 = 0, iu = 0;
    while (i0 < s0.n && i1 < s1.n) {
        if (cmp_xy(&a[i0 * 2], &b[i1 * 2]) < 0) { memcpy(&u[iu * 2], &a[i0 * 2], 2 * sizeof(float)); i0++; }
        else { memcpy(&u[iu * 2], &b[i1 * 2], 2 * sizeof(float)); i1++; }
        iu++;
    }
    while (i0 < s0.n) { memcpy(&u[iu * 2], &a[i0 * 2], 2 * sizeof(float)); i0++; iu++; }
    while (i1 < s1.n) { memcpy(&u[iu * 2], &b[i1 * 2], 2 * sizeof(float)); i1++; iu++; }
    float *c = sorted_locations(&cand);
    CHECK(iu == cand.n);
    CHECK(memcmp(u, c, sizeof(float) * 2u * (size_t)cand.n) == 0);
    free(a); free(b); free(u); free(c);
    jp_site_set_free(&s0);
    jp_site_set_free(&s1);
    free(ord);
    free(seen);
    jp_site_set_free(&cand);
}

static void test_checker_candidates(void) {
    parity_fixture(64, 64, 30.0f, 32.0f, 32.0f);   /* smoke geometry */
    parity_fixture(63, 65, 200.0f, 31.0f, 32.0f);  /* odd dims, full cover */
    parity_fixture(64, 63, 12.0f, 0.0f, 0.0f);     /* corner gaze */
    /* full-cover odd-dimension case: every pixel is a candidate */
    jp_retina_params p = smoke_retina();
    p.R = 200.0f; p.gx = 31.0f; p.gy = 32.0f;
    jp_site_set cand;
    CHECK(jp_sites_checker_candidates(63, 65, &p, &cand) == 0);
    CHECK(cand.n == 63 * 65);
    jp_site_set_free(&cand);
}

/* ------------------------------------------------------------------ */
/* arrival orders against hand-computed sequences                      */
/* ------------------------------------------------------------------ */

static jp_site_set grid_set(int n, int cx, int cy) {
    jp_site_set set;
    jp_site_set_init(&set, n * n);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            jp_site s;
            s.x = (float)x; s.y = (float)y;
            s.ext_a = 1.0f; s.ext_b = 1.0f;
            s.ax = 1.0f; s.ay = 0.0f;
            s.ci = x; s.cj = y;
            (void)cx; (void)cy;
            jp_site_set_push(&set, &s);
        }
    return set;
}

static void test_square_spiral_sequence(void) {
    /* hand-computed walk on a 5x5 lattice centered (2,2): anchor,
     * then L, U, R2, D2, L3, U3, R4, D4, L5 segment ends */
    static const int expect[25][2] = {
        {2,2},{1,2},{1,1},{2,1},{3,1},{3,2},{3,3},{2,3},{1,3},{0,3},
        {0,2},{0,1},{0,0},{1,0},{2,0},{3,0},{4,0},{4,1},{4,2},{4,3},
        {4,4},{3,4},{2,4},{1,4},{0,4}
    };
    jp_site_set set = grid_set(5, 2, 2);
    int ord[25];
    CHECK(jp_order_square_spiral(&set, 2.0f, 2.0f, ord) == 0);
    for (int i = 0; i < 25; i++) {
        CHECK(set.sites[ord[i]].ci == expect[i][0]);
        CHECK(set.sites[ord[i]].cj == expect[i][1]);
    }
    /* parity classes under the same walk: parity 0 holds the
     * center and emits it first; parity 1 starts at (1,2) */
    jp_site_set sel;
    CHECK(jp_sites_select(&set, ord, 0, 0, &sel) == 0);
    CHECK(sel.n == 13);
    CHECK(sel.sites[0].ci == 2 && sel.sites[0].cj == 2);
    jp_site_set_free(&sel);
    CHECK(jp_sites_select(&set, ord, 1, 0, &sel) == 0);
    CHECK(sel.n == 12);
    CHECK(sel.sites[0].ci == 1 && sel.sites[0].cj == 2);
    jp_site_set_free(&sel);
    jp_site_set_free(&set);

    /* even-dimension grid: both orders are bijections */
    jp_site_set ev = grid_set(6, 3, 2);
    int o1[36], o2[36], seen[36] = { 0 };
    CHECK(jp_order_square_spiral(&ev, 2.5f, 2.0f, o1) == 0);
    for (int i = 0; i < 36; i++) { CHECK(o1[i] >= 0 && o1[i] < 36); seen[o1[i]]++; }
    for (int i = 0; i < 36; i++) CHECK(seen[i] == 1);
    memset(seen, 0, sizeof seen);
    CHECK(jp_order_lines_center_out(&ev, 2.5f, 2.0f, o2) == 0);
    for (int i = 0; i < 36; i++) seen[o2[i]]++;
    for (int i = 0; i < 36; i++) CHECK(seen[i] == 1);
    jp_site_set_free(&ev);
}

static void test_lines_sequence(void) {
    /* hand-computed center-out line sweep on 5x5, anchor (2,2):
     * center row first (center col, then left before right), then
     * the row above before the row below, outward */
    static const int expect[25][2] = {
        {2,2},{1,2},{3,2},{0,2},{4,2},
        {2,1},{1,1},{3,1},{0,1},{4,1},
        {2,3},{1,3},{3,3},{0,3},{4,3},
        {2,0},{1,0},{3,0},{0,0},{4,0},
        {2,4},{1,4},{3,4},{0,4},{4,4}
    };
    jp_site_set set = grid_set(5, 2, 2);
    int ord[25];
    CHECK(jp_order_lines_center_out(&set, 2.0f, 2.0f, ord) == 0);
    for (int i = 0; i < 25; i++) {
        CHECK(set.sites[ord[i]].ci == expect[i][0]);
        CHECK(set.sites[ord[i]].cj == expect[i][1]);
    }
    jp_site_set_free(&set);
}

/* The same eligible set under both orders: identical sets and
 * identical per-site sample values. */
static void test_same_set_both_orders(void) {
    float *img = gradient_image(TW, TH);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();
    jp_site_set cand;
    CHECK(jp_sites_checker_candidates(TW, TH, &p, &cand) == 0);
    int *o_sp = malloc(sizeof(int) * (size_t)cand.n);
    int *o_ln = malloc(sizeof(int) * (size_t)cand.n);
    CHECK(jp_order_square_spiral(&cand, p.gx, p.gy, o_sp) == 0);
    CHECK(jp_order_lines_center_out(&cand, p.gx, p.gy, o_ln) == 0);
    jp_site_set a, b;
    CHECK(jp_sites_select(&cand, o_sp, 0, 0, &a) == 0);
    CHECK(jp_sites_select(&cand, o_ln, 0, 0, &b) == 0);
    CHECK(a.n == b.n && a.n > 0);
    float *sa = sorted_locations(&a), *sb = sorted_locations(&b);
    CHECK(memcmp(sa, sb, sizeof(float) * 2u * (size_t)a.n) == 0);
    free(sa); free(sb);
    /* sample both selections; match values by coordinates */
    jp_retina_output oa, ob;
    CHECK(jp_retina_sample_sites(img, TW, TH, &cam, 1, &a, NULL, NULL, NULL, &oa) == 0);
    CHECK(jp_retina_sample_sites(img, TW, TH, &cam, 1, &b, NULL, NULL, NULL, &ob) == 0);
    CHECK(oa.N == ob.N);
    for (int i = 0; i < oa.N; i++) {
        int found = 0;
        for (int j = 0; j < ob.N; j++) {
            if (oa.sample_xy[i * 2] == ob.sample_xy[j * 2] &&
                oa.sample_xy[i * 2 + 1] == ob.sample_xy[j * 2 + 1]) {
                CHECK(memcmp(&oa.rgb[i * 3], &ob.rgb[j * 3], sizeof(float) * 3) == 0);
                found = 1;
                break;
            }
        }
        CHECK(found);
    }
    jp_retina_output_free(&oa);
    jp_retina_output_free(&ob);
    jp_site_set_free(&a);
    jp_site_set_free(&b);
    free(o_sp); free(o_ln);
    jp_site_set_free(&cand);
    free(img);
}

/* Fixed-lattice control on the polar set: same sites, permuted
 * arrival order, identical sample values per site. */
static void test_fixed_lattice_permutation(void) {
    float *img = gradient_image(TW, TH);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();
    jp_site_set sites;
    CHECK(jp_sites_polar(&p, 0, &sites) == 0);
    int *ord = malloc(sizeof(int) * (size_t)sites.n);
    CHECK(jp_order_center_out(&sites, p.gx, p.gy, ord) == 0);
    jp_retina_output idn, perm;
    CHECK(jp_retina_sample_sites(img, TW, TH, &cam, p.taps, &sites, NULL,
                                 NULL, NULL, &idn) == 0);
    CHECK(jp_retina_sample_sites(img, TW, TH, &cam, p.taps, &sites, ord,
                                 NULL, NULL, &perm) == 0);
    /* token storage is in site order in both outputs; only the
     * arrival order differs, and it must be a genuine permutation */
    CHECK(memcmp(idn.rgb, perm.rgb, sizeof(float) * 3u * (size_t)sites.n) == 0);
    CHECK(memcmp(idn.sample_xy, perm.sample_xy, sizeof(float) * 2u * (size_t)sites.n) == 0);
    int differs = 0, seen[129] = { 0 };
    for (int i = 0; i < sites.n; i++) {
        if (perm.order[i] != i) differs = 1;
        seen[perm.order[i]]++;
    }
    CHECK(differs);
    for (int i = 0; i < sites.n; i++) CHECK(seen[i] == 1);
    free(ord);
    jp_site_set_free(&sites);
    jp_retina_output_free(&idn);
    jp_retina_output_free(&perm);
    free(img);
}

/* ------------------------------------------------------------------ */
/* gaze edge cases, clipping, no wrap                                  */
/* ------------------------------------------------------------------ */

static void test_gaze_edges(void) {
    float *img = gradient_image(TW, TH);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);

    /* corner gaze: taps=1 values are the exact source pixels */
    jp_retina_params p = smoke_retina();
    p.gx = 0.0f; p.gy = 0.0f; p.taps = 1;
    jp_branch_spec spec = { JP_BRANCH_CHECKER, 0, 0, JP_ORDER_SQUARE_SPIRAL };
    jp_retina_output out;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, NULL, &out) == 0);
    CHECK(out.N > 0);
    for (int t = 0; t < out.N; t++) {
        int x = (int)out.sample_xy[t * 2], y = (int)out.sample_xy[t * 2 + 1];
        CHECK(x >= 0 && x < TW && y >= 0 && y < TH);
        CHECK(out.rgb[t * 3] == img[(size_t)y * TW + x]);
        CHECK(out.rgb[t * 3 + 1] == img[(size_t)TW * TH + (size_t)y * TW + x]);
    }
    jp_retina_output_free(&out);

    /* gaze outside the image, disk still overlapping the corner:
     * candidates are clipped to the image, never wrapped */
    p.gx = -5.0f; p.gy = 32.0f; p.taps = 3;
    jp_site_set cand;
    CHECK(jp_sites_checker_candidates(TW, TH, &p, &cand) == 0);
    CHECK(cand.n > 0);
    for (int i = 0; i < cand.n; i++)
        CHECK(cand.sites[i].ci >= 0 && cand.sites[i].ci < TW &&
              cand.sites[i].cj >= 0 && cand.sites[i].cj < TH);
    jp_site_set_free(&cand);
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, NULL, &out) == 0);
    for (int t = 0; t < out.N; t++)
        CHECK(out.sample_xy[t * 2] >= 0.0f && out.sample_xy[t * 2] < TW &&
              out.sample_xy[t * 2 + 1] >= 0.0f && out.sample_xy[t * 2 + 1] < TH);
    jp_retina_output_free(&out);

    /* gaze far outside: empty eligible set, orders and sampling
     * handle it without manufacturing samples */
    p.gx = -100.0f; p.gy = -100.0f; p.R = 10.0f;
    CHECK(jp_sites_checker_candidates(TW, TH, &p, &cand) == 0);
    CHECK(cand.n == 0);
    int dummy[1];
    CHECK(jp_order_square_spiral(&cand, p.gx, p.gy, dummy) == 0);
    CHECK(jp_order_lines_center_out(&cand, p.gx, p.gy, dummy) == 0);
    jp_site_set_free(&cand);
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, NULL, &out) == 0);
    CHECK(out.N == 0);
    jp_retina_output_free(&out);
    free(img);
}

/* ------------------------------------------------------------------ */
/* dual checker allocation 65+64 and the uniform partition             */
/* ------------------------------------------------------------------ */

static void test_dual_allocations(void) {
    float *img = gradient_image(TW, TH);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();

    /* anchor (32,32) has parity 0, so parity 0 takes the 65 side */
    jp_branch_spec s0 = { JP_BRANCH_CHECKER, 0, 65, JP_ORDER_SQUARE_SPIRAL };
    jp_branch_spec s1 = { JP_BRANCH_CHECKER, 1, 64, JP_ORDER_SQUARE_SPIRAL };
    jp_retina_output c0, c1;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &s0, NULL, &c0) == 0);
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &s1, NULL, &c1) == 0);
    CHECK(c0.N == 65 && c1.N == 64);
    /* the 65 side starts at the gaze center under the spiral walk */
    int first = c0.order[0];
    CHECK(c0.sample_xy[first * 2] == 32.0f && c0.sample_xy[first * 2 + 1] == 32.0f);
    /* disjoint, correct parities */
    for (int i = 0; i < c0.N; i++) {
        int x = (int)c0.sample_xy[i * 2], y = (int)c0.sample_xy[i * 2 + 1];
        CHECK(((x + y) & 1) == 0);
        for (int j = 0; j < c1.N; j++)
            CHECK(!(c1.sample_xy[j * 2] == c0.sample_xy[i * 2] &&
                    c1.sample_xy[j * 2 + 1] == c0.sample_xy[i * 2 + 1]));
    }
    for (int j = 0; j < c1.N; j++) {
        int x = (int)c1.sample_xy[j * 2], y = (int)c1.sample_xy[j * 2 + 1];
        CHECK(((x + y) & 1) == 1);
    }
    jp_retina_output_free(&c0);
    jp_retina_output_free(&c1);

    /* uniform balanced partition: counts differ by at most one,
     * disjoint, union is the uniform set */
    jp_site_set uni;
    CHECK(jp_sites_uniform(&p, &uni) == 0);
    jp_branch_spec u0 = { JP_BRANCH_UNIFORM_PART, 0, 0, JP_ORDER_CENTER_OUT };
    jp_branch_spec u1 = { JP_BRANCH_UNIFORM_PART, 1, 0, JP_ORDER_CENTER_OUT };
    jp_retina_output p0, p1;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &u0, NULL, &p0) == 0);
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &u1, NULL, &p1) == 0);
    CHECK(p0.N + p1.N == uni.n);
    CHECK(abs(p0.N - p1.N) <= 1);
    float *want = sorted_locations(&uni);
    float *got = malloc(sizeof(float) * 2u * (size_t)uni.n);
    for (int i = 0; i < p0.N; i++) { got[i * 2] = p0.sample_xy[i * 2]; got[i * 2 + 1] = p0.sample_xy[i * 2 + 1]; }
    for (int j = 0; j < p1.N; j++) { got[(p0.N + j) * 2] = p1.sample_xy[j * 2]; got[(p0.N + j) * 2 + 1] = p1.sample_xy[j * 2 + 1]; }
    qsort(got, (size_t)uni.n, sizeof(float) * 2, cmp_xy);
    CHECK(memcmp(want, got, sizeof(float) * 2u * (size_t)uni.n) == 0);
    free(want); free(got);
    jp_retina_output_free(&p0);
    jp_retina_output_free(&p1);
    jp_site_set_free(&uni);
    free(img);
}

/* ------------------------------------------------------------------ */
/* read ledger unit fixtures                                           */
/* ------------------------------------------------------------------ */

static void test_ledger_units(void) {
    jp_read_ledger l;
    CHECK(jp_ledger_init(&l, 64, 64) == 0);
    jp_ledger_tap(&l, 63.0f, 63.0f);       /* all 4 corners clamp to (63,63) */
    CHECK(l.quadrature_taps == 1);
    CHECK(l.source_refs == 4);
    CHECK(l.unique_pixels == 1);
    CHECK(jp_ledger_repeated_refs(&l) == 3);
    CHECK(jp_ledger_contains(&l, 63, 63));
    CHECK(!jp_ledger_contains(&l, 62, 63));
    jp_ledger_tap(&l, 10.5f, 10.5f);       /* 4 distinct fresh corners */
    CHECK(l.quadrature_taps == 2);
    CHECK(l.source_refs == 8);
    CHECK(l.unique_pixels == 5);
    jp_ledger_token(&l, 1, 2.5);
    jp_ledger_token(&l, 0, 9.0);           /* invalid: area not counted */
    CHECK(l.nominal_tokens == 2 && l.valid_tokens == 1);
    CHECK(l.footprint_area == 2.5);
    jp_read_ledger m;
    CHECK(jp_ledger_init(&m, 64, 64) == 0);
    jp_ledger_tap(&m, 63.0f, 63.0f);
    jp_ledger_tap(&m, 20.0f, 20.0f);
    CHECK(jp_ledger_overlap(&l, &m) == 1); /* only (63,63) shared */
    jp_ledger_free(&l);
    jp_ledger_free(&m);
}

/* ------------------------------------------------------------------ */
/* mixed S/C overlap and read accounting on a known scene              */
/* ------------------------------------------------------------------ */

static void test_mixed_overlap_known_scene(void) {
    jp_scene sc;
    jp_scene_generate(&sc, 20261216ull);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_camera_trajectory(&cam, 0);
    jp_frame fr;
    CHECK(jp_frame_alloc(&fr, TW, TH) == 0);
    jp_render(&sc, &cam, 0, &fr);

    jp_retina_params p = smoke_retina();
    jp_branch_spec sS = { JP_BRANCH_POLAR_SPLIT, 0, 0, JP_ORDER_IDENTITY };
    jp_branch_spec sC = { JP_BRANCH_CHECKER, 1, 64, JP_ORDER_SQUARE_SPIRAL };
    jp_read_ledger ledS, ledC;
    CHECK(jp_ledger_init(&ledS, TW, TH) == 0);
    CHECK(jp_ledger_init(&ledC, TW, TH) == 0);
    jp_retina_output oS, oC;
    CHECK(jp_retina_sample_branch(fr.rgb, TW, TH, &cam, &p, &sS, &ledS, &oS) == 0);
    CHECK(jp_retina_sample_branch(fr.rgb, TW, TH, &cam, &p, &sC, &ledC, &oC) == 0);
    CHECK(oS.N == 65 && oC.N == 64);
    /* ledger taps agree with the sampler's own read counts */
    CHECK(ledS.quadrature_taps == oS.pixel_reads);
    CHECK(ledC.quadrature_taps == oC.pixel_reads);
    CHECK(ledS.nominal_tokens == 65 && ledC.nominal_tokens == 64);
    /* overlap by brute force over every pixel of the image */
    long brute = 0;
    for (int y = 0; y < TH; y++)
        for (int x = 0; x < TW; x++)
            if (jp_ledger_contains(&ledS, x, y) && jp_ledger_contains(&ledC, x, y))
                brute++;
    long ov = jp_ledger_overlap(&ledS, &ledC);
    CHECK(ov == brute);
    CHECK(ov > 0);   /* mixed sets are not disjoint: measured, not assumed */
    CHECK(ov <= ledS.unique_pixels && ov <= ledC.unique_pixels);
    /* union accounting identity */
    long uni = ledS.unique_pixels + ledC.unique_pixels - ov;
    CHECK(uni <= TW * TH);
    jp_ledger_free(&ledS);
    jp_ledger_free(&ledC);
    jp_retina_output_free(&oS);
    jp_retina_output_free(&oC);
    jp_frame_free(&fr);
}

/* ------------------------------------------------------------------ */
/* RGB-only interface discipline                                       */
/* ------------------------------------------------------------------ */

static void test_rgb_only_interface(void) {
    float *img = gradient_image(TW, TH);
    jp_camera cam;
    jp_camera_init(&cam, TW, TH, 60.0f);
    jp_retina_params p = smoke_retina();
    jp_branch_spec spec = { JP_BRANCH_CHECKER, 0, 65, JP_ORDER_SQUARE_SPIRAL };

    jp_retina_output a, b;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, NULL, &a) == 0);
    /* a stand-in "truth" buffer exists in this process and changes
     * between the two calls; the sampler has no parameter that
     * could carry it, and its output must not move */
    float *fake_truth = malloc(sizeof(float) * TW * TH);
    for (int i = 0; i < TW * TH; i++) fake_truth[i] = 123.0f;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, NULL, &b) == 0);
    CHECK(out_equal(&a, &b));
    for (int i = 0; i < TW * TH; i++) fake_truth[i] = -7.0f;
    jp_retina_output c;
    CHECK(jp_retina_sample_branch(img, TW, TH, &cam, &p, &spec, NULL, &c) == 0);
    CHECK(out_equal(&a, &c));
    free(fake_truth);
    jp_retina_output_free(&a);
    jp_retina_output_free(&b);
    jp_retina_output_free(&c);
    free(img);
}

int main(void) {
    test_canonical_budget();
    test_checker_candidates();
    test_square_spiral_sequence();
    test_lines_sequence();
    test_same_set_both_orders();
    test_fixed_lattice_permutation();
    test_gaze_edges();
    test_dual_allocations();
    test_ledger_units();
    test_mixed_overlap_known_scene();
    test_rgb_only_interface();
    printf("G2D TESTS: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
