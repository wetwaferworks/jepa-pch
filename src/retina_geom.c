#include "retina_geom.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "types.h"

/* ------------------------------------------------------------------ */
/* site sets                                                           */
/* ------------------------------------------------------------------ */

int jp_site_set_init(jp_site_set *s, int cap) {
    s->sites = NULL;
    s->n = 0;
    s->cap = 0;
    if (cap <= 0) return 0;
    s->sites = malloc(sizeof(jp_site) * (size_t)cap);
    if (!s->sites) return -1;
    s->cap = cap;
    return 0;
}

void jp_site_set_free(jp_site_set *s) {
    free(s->sites);
    s->sites = NULL;
    s->n = 0;
    s->cap = 0;
}

int jp_site_set_push(jp_site_set *s, const jp_site *site) {
    if (s->n == s->cap) {
        int ncap = s->cap ? s->cap * 2 : 64;
        jp_site *ns = realloc(s->sites, sizeof(jp_site) * (size_t)ncap);
        if (!ns) return -1;
        s->sites = ns;
        s->cap = ncap;
    }
    s->sites[s->n++] = *site;
    return 0;
}

/* ------------------------------------------------------------------ */
/* sampling core (moved from retina.c; arithmetic unchanged)           */
/* ------------------------------------------------------------------ */

/* Bilinear read at continuous pixel-center coordinates (x,y).
 * Returns 0 if the position is outside the image entirely. */
static int bilinear(const float *img, int W, int H, int channel,
                    float x, float y, float *out) {
    if (x < 0.0f || y < 0.0f || x > (float)(W - 1) || y > (float)(H - 1)) return 0;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = x0 + 1, y1 = y0 + 1;
    if (x1 > W - 1) x1 = W - 1;
    if (y1 > H - 1) y1 = H - 1;
    float fx = x - (float)x0, fy = y - (float)y0;
    const float *plane = img + (size_t)channel * (size_t)W * (size_t)H;
    float v00 = plane[(size_t)y0 * W + x0], v10 = plane[(size_t)y0 * W + x1];
    float v01 = plane[(size_t)y1 * W + x0], v11 = plane[(size_t)y1 * W + x1];
    *out = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
    return 1;
}

/* Average one token's footprint by fixed quadrature over the cell
 * spanned by (ext_a along axis a, ext_b along the perpendicular
 * axis b = (-ay, ax)). Out-of-bounds taps are skipped, never
 * wrapped or clamped. *reads counts taps actually read; a non-NULL
 * ledger observes exactly those taps. */
static int sample_cell(const float *img, int W, int H,
                       float cx, float cy, float adirx, float adiry,
                       float ext_a, float ext_b, int taps,
                       float rgb_out[3], long *reads, jp_read_ledger *ledger) {
    float bdirx = -adiry, bdiry = adirx;
    double acc[3] = { 0, 0, 0 };
    int used = 0;
    for (int a = 0; a < taps; a++) {
        float fa = taps == 1 ? 0.0f : ((float)a / (float)(taps - 1) - 0.5f) * ext_a;
        for (int b = 0; b < taps; b++) {
            float fb = taps == 1 ? 0.0f : ((float)b / (float)(taps - 1) - 0.5f) * ext_b;
            float x = cx + adirx * fa + bdirx * fb;
            float y = cy + adiry * fa + bdiry * fb;
            float v[3];
            int ok = 1;
            for (int c = 0; c < 3; c++)
                if (!bilinear(img, W, H, c, x, y, &v[c])) { ok = 0; break; }
            if (!ok) continue;
            used++;
            (*reads)++;
            if (ledger) jp_ledger_tap(ledger, x, y);
            for (int c = 0; c < 3; c++) acc[c] += v[c];
        }
    }
    if (used == 0) return 0;
    for (int c = 0; c < 3; c++) rgb_out[c] = (float)(acc[c] / used);
    return 1;
}

static int out_alloc(jp_retina_output *o, int N) {
    o->N = N;
    o->sample_xy = malloc(sizeof(float) * 2u * (size_t)N);
    o->footprint = malloc(sizeof(float) * 2u * (size_t)N);
    o->rgb = malloc(sizeof(float) * 3u * (size_t)N);
    o->valid = malloc((size_t)N);
    o->ray = malloc(sizeof(float) * 3u * (size_t)N);
    o->order = malloc(sizeof(int) * (size_t)N);
    o->pixel_reads = 0;
    o->n_valid = 0;
    if (!o->sample_xy || !o->footprint || !o->rgb || !o->valid || !o->ray || !o->order) {
        jp_retina_output_free(o);
        return -1;
    }
    return 0;
}

int jp_retina_sample_sites(const float *rgb, int W, int H, const jp_camera *cam,
                           int taps, const jp_site_set *set, const int *order,
                           jp_read_ledger *ledger, long *tok_reads,
                           jp_retina_output *out) {
    int N = set->n;
    if (out_alloc(out, N) != 0) return -1;
    long reads = 0;
    int nvalid = 0;
    for (int t = 0; t < N; t++) {
        const jp_site *s = &set->sites[t];
        out->sample_xy[t * 2] = s->x;
        out->sample_xy[t * 2 + 1] = s->y;
        out->footprint[t * 2] = s->ext_a;
        out->footprint[t * 2 + 1] = s->ext_b;
        float v3[3] = { 0, 0, 0 };
        int center_in = (s->x >= 0.0f && s->y >= 0.0f &&
                         s->x <= (float)(W - 1) && s->y <= (float)(H - 1));
        long before = reads;
        int got = sample_cell(rgb, W, H, s->x, s->y, s->ax, s->ay,
                              s->ext_a, s->ext_b, taps, v3, &reads, ledger);
        int valid = (center_in && got) ? 1 : 0;
        if (tok_reads) tok_reads[t] = reads - before;
        out->valid[t] = (unsigned char)valid;
        out->rgb[t * 3] = v3[0];
        out->rgb[t * 3 + 1] = v3[1];
        out->rgb[t * 3 + 2] = v3[2];
        jp_vec3 d = jp_camera_ray_dir_cam(cam, s->x, s->y);
        out->ray[t * 3] = d.x;
        out->ray[t * 3 + 1] = d.y;
        out->ray[t * 3 + 2] = d.z;
        if (ledger) jp_ledger_token(ledger, valid, jp_site_footprint_area(s));
        if (valid) nvalid++;
    }
    out->pixel_reads = reads;
    out->n_valid = nvalid;
    if (order) memcpy(out->order, order, sizeof(int) * (size_t)N);
    else for (int t = 0; t < N; t++) out->order[t] = t;
    return 0;
}

/* ------------------------------------------------------------------ */
/* footprint                                                           */
/* ------------------------------------------------------------------ */

double jp_site_footprint_area(const jp_site *s) {
    return (double)s->ext_a * (double)s->ext_b;
}

/* ------------------------------------------------------------------ */
/* sample location builders                                            */
/* ------------------------------------------------------------------ */

/* Footprint axis for a site at offset (dx, dy) from the gaze: the
 * radial unit vector, with the legacy fallback (1, 0) at the
 * center. Identical to the per-token computation the legacy
 * sampler performed inside its sampling loop. */
static void radial_axis(float dx, float dy, float *ax, float *ay) {
    float r = sqrtf(dx * dx + dy * dy);
    *ax = r > 1e-9f ? dx / r : 1.0f;
    *ay = r > 1e-9f ? dy / r : 0.0f;
}

int jp_sites_polar(const jp_retina_params *p, int dir, jp_site_set *out) {
    if (jp_site_set_init(out, 1 + p->Nr * p->Na) != 0) return -1;
    jp_site s;
    float r_edge1 = p->R * powf(1.0f / (float)p->Nr, p->gamma);
    s.x = p->gx;
    s.y = p->gy;
    s.ext_a = r_edge1;
    s.ext_b = r_edge1;
    radial_axis(0.0f, 0.0f, &s.ax, &s.ay);
    s.ci = -1;
    s.cj = -1;
    if (jp_site_set_push(out, &s) != 0) return -1;
    for (int i = 0; i < p->Nr; i++) {
        float ui = ((float)i + 0.5f) / (float)p->Nr;
        float r_i = p->R * powf(ui, p->gamma);
        float r_lo = p->R * powf((float)i / (float)p->Nr, p->gamma);
        float r_hi = p->R * powf((float)(i + 1) / (float)p->Nr, p->gamma);
        float phase = dir == 0 ? 0.0f : (float)dir * (float)i * (float)JP_PI / (float)p->Na;
        for (int k = 0; k < p->Na; k++) {
            float phi = 2.0f * (float)JP_PI * ((float)k + 0.5f) / (float)p->Na + phase;
            s.x = p->gx + r_i * cosf(phi);
            s.y = p->gy + r_i * sinf(phi);
            s.ext_a = r_hi - r_lo;
            s.ext_b = r_i * 2.0f * (float)JP_PI / (float)p->Na;
            radial_axis(s.x - p->gx, s.y - p->gy, &s.ax, &s.ay);
            s.ci = i;
            s.cj = k;
            if (jp_site_set_push(out, &s) != 0) return -1;
        }
    }
    return 0;
}

int jp_sites_uniform(const jp_retina_params *p, jp_site_set *out) {
    /* Cartesian grid over the same disk support as the polar
     * modes: step chosen so the in-disk count approximates the
     * polar token count. Moved unchanged from the legacy uniform
     * construction. */
    int target = 1 + p->Nr * p->Na;
    int M = (int)ceil(sqrt((double)target * 4.0 / JP_PI));
    if (M < 2) M = 2;
    float step = 2.0f * p->R / (float)(M - 1);
    if (jp_site_set_init(out, M * M) != 0) return -1;
    for (int gy = 0; gy < M; gy++) {
        for (int gx = 0; gx < M; gx++) {
            float x = p->gx - p->R + step * (float)gx;
            float y = p->gy - p->R + step * (float)gy;
            float dx = x - p->gx, dy = y - p->gy;
            if (dx * dx + dy * dy > p->R * p->R) continue;
            jp_site s;
            s.x = x;
            s.y = y;
            s.ext_a = step;
            s.ext_b = step;
            radial_axis(dx, dy, &s.ax, &s.ay);
            s.ci = gx;
            s.cj = gy;
            if (jp_site_set_push(out, &s) != 0) return -1;
        }
    }
    return 0;
}

int jp_sites_checker_candidates(int W, int H, const jp_retina_params *p,
                                jp_site_set *out) {
    if (jp_site_set_init(out, 256) != 0) return -1;
    double R2 = (double)p->R * (double)p->R;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            double dx = (double)x - (double)p->gx;
            double dy = (double)y - (double)p->gy;
            if (dx * dx + dy * dy > R2) continue;
            jp_site s;
            s.x = (float)x;
            s.y = (float)y;
            s.ext_a = 1.0f;   /* the pixel cell */
            s.ext_b = 1.0f;
            s.ax = 1.0f;
            s.ay = 0.0f;
            s.ci = x;
            s.cj = y;
            if (jp_site_set_push(out, &s) != 0) return -1;
        }
    }
    return 0;
}

int jp_checker_parity(const jp_site *s) {
    return (s->ci + s->cj) & 1;
}

/* ------------------------------------------------------------------ */
/* arrival orders                                                      */
/* ------------------------------------------------------------------ */

void jp_order_identity(int *ord, int n) {
    for (int i = 0; i < n; i++) ord[i] = i;
}

/* Stable merge sort of indices by a key callback: deterministic
 * for equal keys (earlier construction index first), though every
 * order below defines a total tie-break of its own. */
typedef int (*jp_key_cmp)(const void *ctx, const jp_site *a, int ia,
                          const jp_site *b, int ib);

static void idx_msort(int *ord, int *tmp, int lo, int hi,
                      const jp_site_set *set, jp_key_cmp cmp, const void *ctx) {
    if (hi - lo <= 1) return;
    int mid = lo + (hi - lo) / 2;
    idx_msort(ord, tmp, lo, mid, set, cmp, ctx);
    idx_msort(ord, tmp, mid, hi, set, cmp, ctx);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (cmp(ctx, &set->sites[ord[i]], ord[i], &set->sites[ord[j]], ord[j]) <= 0)
            tmp[k++] = ord[i++];
        else
            tmp[k++] = ord[j++];
    }
    while (i < mid) tmp[k++] = ord[i++];
    while (j < hi) tmp[k++] = ord[j++];
    for (i = lo; i < hi; i++) ord[i] = tmp[i];
}

static int sort_by(const jp_site_set *set, int *ord, jp_key_cmp cmp, const void *ctx) {
    int n = set->n;
    jp_order_identity(ord, n);
    if (n <= 1) return 0;
    int *tmp = malloc(sizeof(int) * (size_t)n);
    if (!tmp) return -1;
    idx_msort(ord, tmp, 0, n, set, cmp, ctx);
    free(tmp);
    return 0;
}

struct anchor_ctx { float gx, gy; int ax, ay; };

static int cmp_center_out(const void *vctx, const jp_site *a, int ia,
                          const jp_site *b, int ib) {
    const struct anchor_ctx *c = vctx;
    (void)ia; (void)ib;
    double da = ((double)a->x - c->gx) * ((double)a->x - c->gx) +
                ((double)a->y - c->gy) * ((double)a->y - c->gy);
    double db = ((double)b->x - c->gx) * ((double)b->x - c->gx) +
                ((double)b->y - c->gy) * ((double)b->y - c->gy);
    if (da != db) return da < db ? -1 : 1;
    if (a->y != b->y) return a->y < b->y ? -1 : 1;
    if (a->x != b->x) return a->x < b->x ? -1 : 1;
    return 0;
}

int jp_order_center_out(const jp_site_set *set, float gx, float gy, int *ord) {
    struct anchor_ctx c = { gx, gy, 0, 0 };
    return sort_by(set, ord, cmp_center_out, &c);
}

static int cmp_lines(const void *vctx, const jp_site *a, int ia,
                     const jp_site *b, int ib) {
    const struct anchor_ctx *c = vctx;
    (void)ia; (void)ib;
    int ra = abs(a->cj - c->ay), rb = abs(b->cj - c->ay);
    if (ra != rb) return ra < rb ? -1 : 1;
    if (a->cj != b->cj) return a->cj < b->cj ? -1 : 1;
    int ca = abs(a->ci - c->ax), cb = abs(b->ci - c->ax);
    if (ca != cb) return ca < cb ? -1 : 1;
    if (a->ci != b->ci) return a->ci < b->ci ? -1 : 1;
    return 0;
}

int jp_order_lines_center_out(const jp_site_set *set, float gx, float gy, int *ord) {
    struct anchor_ctx c = { gx, gy, (int)lroundf(gx), (int)lroundf(gy) };
    return sort_by(set, ord, cmp_lines, &c);
}

int jp_order_square_spiral(const jp_site_set *set, float gx, float gy, int *ord) {
    int n = set->n;
    jp_order_identity(ord, n);
    if (n <= 1) return 0;
    int ax = (int)lroundf(gx), ay = (int)lroundf(gy);
    int M = 0;
    for (int i = 0; i < n; i++) {
        int dx = abs(set->sites[i].ci - ax), dy = abs(set->sites[i].cj - ay);
        int m = dx > dy ? dx : dy;
        if (m > M) M = m;
    }
    int side = 2 * M + 1;
    long total = (long)side * (long)side;
    long *step = malloc(sizeof(long) * (size_t)total);
    if (!step) return -1;
    for (long i = 0; i < total; i++) step[i] = -1;
    /* walk: anchor first, then left, up, right, down with segment
     * lengths 1,1,2,2,3,3,... (up is decreasing y, image coords) */
    static const int DX[4] = { -1, 0, 1, 0 };
    static const int DY[4] = { 0, -1, 0, 1 };
    int x = 0, y = 0, di = 0, len = 1;
    long s = 0, recorded = 0;
    step[M * side + M] = s;
    recorded = 1;
    while (recorded < total) {
        for (int rep = 0; rep < 2 && recorded < total; rep++) {
            for (int k = 0; k < len; k++) {
                x += DX[di];
                y += DY[di];
                s++;
                if (x >= -M && x <= M && y >= -M && y <= M) {
                    step[(y + M) * side + (x + M)] = s;
                    recorded++;
                }
            }
            di = (di + 1) & 3;
        }
        len++;
    }
    /* rank sites by their walk step; sort indices by rank */
    long *rank = malloc(sizeof(long) * (size_t)n);
    if (!rank) { free(step); return -1; }
    for (int i = 0; i < n; i++) {
        int dx = set->sites[i].ci - ax, dy = set->sites[i].cj - ay;
        rank[i] = step[(dy + M) * side + (dx + M)];
    }
    /* simple deterministic selection-free sort: insertion by rank
     * via the shared merge sort machinery is overkill; use qsort-
     * free approach: stable merge on (rank, index). */
    int *tmp = malloc(sizeof(int) * (size_t)n);
    if (!tmp) { free(step); free(rank); return -1; }
    /* merge sort by rank using tmp as scratch */
    for (int width = 1; width < n; width *= 2) {
        for (int lo = 0; lo < n; lo += 2 * width) {
            int mid = lo + width < n ? lo + width : n;
            int hi = lo + 2 * width < n ? lo + 2 * width : n;
            int i = lo, j = mid, k = lo;
            while (i < mid && j < hi) {
                if (rank[ord[i]] <= rank[ord[j]]) tmp[k++] = ord[i++];
                else tmp[k++] = ord[j++];
            }
            while (i < mid) tmp[k++] = ord[i++];
            while (j < hi) tmp[k++] = ord[j++];
            for (i = lo; i < hi; i++) ord[i] = tmp[i];
        }
    }
    free(tmp);
    free(rank);
    free(step);
    return 0;
}

void jp_order_spiral_legacy(const jp_site_set *set, int Nr, int Na, int dir,
                            int *ord) {
    int pos = 0;
    ord[pos++] = 0;
    for (int i = 0; i < Nr; i++) {
        for (int sIdx = 0; sIdx < Na; sIdx++) {
            int want_sector = ((sIdx + dir * i) % Na + Na) % Na;
            for (int t = 1; t < set->n; t++) {
                if (set->sites[t].ci == i && set->sites[t].cj == want_sector) {
                    ord[pos++] = t;
                    break;
                }
            }
        }
    }
}

int jp_order_apply(jp_order_kind kind, const jp_site_set *set,
                   float gx, float gy, int *ord) {
    switch (kind) {
        case JP_ORDER_IDENTITY: jp_order_identity(ord, set->n); return 0;
        case JP_ORDER_CENTER_OUT: return jp_order_center_out(set, gx, gy, ord);
        case JP_ORDER_SQUARE_SPIRAL: return jp_order_square_spiral(set, gx, gy, ord);
        case JP_ORDER_LINES_CENTER_OUT: return jp_order_lines_center_out(set, gx, gy, ord);
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* selection                                                           */
/* ------------------------------------------------------------------ */

int jp_sites_select(const jp_site_set *in, const int *ord, int parity,
                    int budget, jp_site_set *out) {
    if (jp_site_set_init(out, in->n) != 0) return -1;
    int taken = 0;
    for (int pos = 0; pos < in->n; pos++) {
        if (budget > 0 && taken >= budget) break;
        const jp_site *s = &in->sites[ord[pos]];
        if (parity >= 0 && jp_checker_parity(s) != parity) continue;
        if (jp_site_set_push(out, s) != 0) return -1;
        taken++;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* dual-condition branches                                             */
/* ------------------------------------------------------------------ */

int jp_retina_sample_branch(const float *rgb, int W, int H, const jp_camera *cam,
                            const jp_retina_params *p, const jp_branch_spec *spec,
                            jp_read_ledger *ledger, jp_retina_output *out) {
    jp_site_set set;
    if (jp_site_set_init(&set, 0) != 0) return -1;
    int rc = -1;
    int *ord = NULL;

    if (spec->kind == JP_BRANCH_POLAR_SPLIT) {
        jp_site_set full;
        if (jp_sites_polar(p, 0, &full) != 0) return -1;
        int wantL = (spec->part == 0);
        for (int t = 0; t < full.n; t++) {
            const jp_site *s = &full.sites[t];
            int toL = (t == 0) || (((s->ci + s->cj) % 2) == 0);
            if (toL == wantL) {
                if (jp_site_set_push(&set, s) != 0) { jp_site_set_free(&full); goto done; }
            }
        }
        jp_site_set_free(&full);
        if (spec->budget > 0 && set.n > spec->budget) set.n = spec->budget;
        ord = malloc(sizeof(int) * (size_t)(set.n ? set.n : 1));
        if (!ord) goto done;
        if (jp_order_apply(spec->order, &set, p->gx, p->gy, ord) != 0) goto done;
        rc = jp_retina_sample_sites(rgb, W, H, cam, p->taps, &set, ord, ledger, NULL, out);
    } else if (spec->kind == JP_BRANCH_CHECKER) {
        jp_site_set cand;
        if (jp_sites_checker_candidates(W, H, p, &cand) != 0) return -1;
        int *cord = malloc(sizeof(int) * (size_t)(cand.n ? cand.n : 1));
        if (!cord) { jp_site_set_free(&cand); goto done; }
        if (jp_order_apply(spec->order, &cand, p->gx, p->gy, cord) != 0) {
            free(cord);
            jp_site_set_free(&cand);
            goto done;
        }
        rc = jp_sites_select(&cand, cord, spec->part, spec->budget, &set);
        free(cord);
        jp_site_set_free(&cand);
        if (rc != 0) goto done;
        ord = malloc(sizeof(int) * (size_t)(set.n ? set.n : 1));
        if (!ord) goto done;
        if (jp_order_apply(spec->order, &set, p->gx, p->gy, ord) != 0) goto done;
        rc = jp_retina_sample_sites(rgb, W, H, cam, p->taps, &set, ord, ledger, NULL, out);
    } else if (spec->kind == JP_BRANCH_UNIFORM_PART) {
        jp_site_set full;
        if (jp_sites_uniform(p, &full) != 0) return -1;
        int *cord = malloc(sizeof(int) * (size_t)(full.n ? full.n : 1));
        if (!cord) { jp_site_set_free(&full); goto done; }
        if (jp_order_center_out(&full, p->gx, p->gy, cord) != 0) {
            free(cord);
            jp_site_set_free(&full);
            goto done;
        }
        for (int pos = 0; pos < full.n; pos++) {
            if ((pos & 1) != (spec->part & 1)) continue;
            if (jp_site_set_push(&set, &full.sites[cord[pos]]) != 0) {
                free(cord);
                jp_site_set_free(&full);
                goto done;
            }
        }
        free(cord);
        jp_site_set_free(&full);
        if (spec->budget > 0 && set.n > spec->budget) set.n = spec->budget;
        /* the subset is already in center-out arrival sequence */
        rc = jp_retina_sample_sites(rgb, W, H, cam, p->taps, &set, NULL, ledger, NULL, out);
    }

done:
    free(ord);
    jp_site_set_free(&set);
    return rc;
}
