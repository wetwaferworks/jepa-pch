#include "retina.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "types.h"

const char *jp_retina_mode_name(jp_retina_mode mode) {
    switch (mode) {
        case JP_RETINA_UNIFORM:             return "uniform";
        case JP_RETINA_RADIAL:              return "radial";
        case JP_RETINA_SPIRAL_CW:           return "spiral_cw";
        case JP_RETINA_SPIRAL_CCW:          return "spiral_ccw";
        case JP_RETINA_COMPLEMENTARY_SPLIT: return "complementary_split";
    }
    return "unknown";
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

void jp_retina_output_free(jp_retina_output *o) {
    free(o->sample_xy);
    free(o->footprint);
    free(o->rgb);
    free(o->valid);
    free(o->ray);
    free(o->order);
    memset(o, 0, sizeof *o);
}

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

/* Average one token's footprint by fixed quadrature. Taps are placed
 * in the local (radial, tangential) frame at fractions -1/2, 0, +1/2
 * of the cell extents (for taps=3). Out-of-bounds taps are skipped,
 * never wrapped or clamped. *reads counts taps actually read. */
static int sample_cell(const float *img, int W, int H,
                       float cx, float cy, float rdirx, float rdiry,
                       float ext_r, float ext_t, int taps,
                       float rgb_out[3], long *reads) {
    float tdirx = -rdiry, tdiry = rdirx;
    double acc[3] = { 0, 0, 0 };
    int used = 0;
    for (int a = 0; a < taps; a++) {
        float fr = taps == 1 ? 0.0f : ((float)a / (float)(taps - 1) - 0.5f) * ext_r;
        for (int b = 0; b < taps; b++) {
            float ft = taps == 1 ? 0.0f : ((float)b / (float)(taps - 1) - 0.5f) * ext_t;
            float x = cx + rdirx * fr + tdirx * ft;
            float y = cy + rdiry * fr + tdiry * ft;
            float v[3];
            int ok = 1;
            for (int c = 0; c < 3; c++)
                if (!bilinear(img, W, H, c, x, y, &v[c])) { ok = 0; break; }
            if (!ok) continue;
            used++;
            (*reads)++;
            for (int c = 0; c < 3; c++) acc[c] += v[c];
        }
    }
    if (used == 0) return 0;
    for (int c = 0; c < 3; c++) rgb_out[c] = (float)(acc[c] / used);
    return 1;
}

static void fill_ray(const jp_camera *cam, float x, float y, float *ray3) {
    jp_vec3 d = jp_camera_ray_dir_cam(cam, x, y);
    ray3[0] = d.x;
    ray3[1] = d.y;
    ray3[2] = d.z;
}

/* Build the canonical polar token geometry. Returns token count.
 * Token 0 is the explicit center sample at the gaze point; tokens
 * 1..Nr*Na follow in (annulus, sector) construction order. dir is
 * the spiral twist direction: 0 radial, +1 CCW, -1 CW. */
static int polar_geometry(const jp_retina_params *p, int dir,
                          float *xy, float *fp, int *annulus, int *sector) {
    int n = 0;
    xy[0] = p->gx;
    xy[1] = p->gy;
    float r_edge1 = p->R * powf(1.0f / (float)p->Nr, p->gamma);
    fp[0] = r_edge1;
    fp[1] = r_edge1;
    annulus[0] = -1;
    sector[0] = -1;
    n = 1;
    for (int i = 0; i < p->Nr; i++) {
        float ui = ((float)i + 0.5f) / (float)p->Nr;
        float r_i = p->R * powf(ui, p->gamma);
        float r_lo = p->R * powf((float)i / (float)p->Nr, p->gamma);
        float r_hi = p->R * powf((float)(i + 1) / (float)p->Nr, p->gamma);
        float phase = dir == 0 ? 0.0f : (float)dir * (float)i * (float)JP_PI / (float)p->Na;
        for (int k = 0; k < p->Na; k++) {
            float phi = 2.0f * (float)JP_PI * ((float)k + 0.5f) / (float)p->Na + phase;
            xy[n * 2]     = p->gx + r_i * cosf(phi);
            xy[n * 2 + 1] = p->gy + r_i * sinf(phi);
            fp[n * 2]     = r_hi - r_lo;
            fp[n * 2 + 1] = r_i * 2.0f * (float)JP_PI / (float)p->Na;
            annulus[n] = i;
            sector[n] = k;
            n++;
        }
    }
    return n;
}

static int sample_tokens(const float *img, int W, int H, const jp_camera *cam,
                         const jp_retina_params *p,
                         const float *xy, const float *fp, int N,
                         jp_retina_output *out, long *tok_reads) {
    if (out_alloc(out, N) != 0) return -1;
    memcpy(out->sample_xy, xy, sizeof(float) * 2u * (size_t)N);
    memcpy(out->footprint, fp, sizeof(float) * 2u * (size_t)N);
    long reads = 0;
    int nvalid = 0;
    for (int t = 0; t < N; t++) {
        float x = xy[t * 2], y = xy[t * 2 + 1];
        float dx = x - p->gx, dy = y - p->gy;
        float r = sqrtf(dx * dx + dy * dy);
        float rdx = r > 1e-9f ? dx / r : 1.0f;
        float rdy = r > 1e-9f ? dy / r : 0.0f;
        float rgb[3] = { 0, 0, 0 };
        int center_in = (x >= 0.0f && y >= 0.0f && x <= (float)(W - 1) && y <= (float)(H - 1));
        long before = reads;
        int got = sample_cell(img, W, H, x, y, rdx, rdy,
                              fp[t * 2], fp[t * 2 + 1], p->taps, rgb, &reads);
        int valid = (center_in && got) ? 1 : 0;
        if (tok_reads) tok_reads[t] = reads - before;
        out->valid[t] = (unsigned char)valid;
        out->rgb[t * 3] = rgb[0];
        out->rgb[t * 3 + 1] = rgb[1];
        out->rgb[t * 3 + 2] = rgb[2];
        fill_ray(cam, x, y, &out->ray[t * 3]);
        if (valid) nvalid++;
    }
    out->pixel_reads = reads;
    out->n_valid = nvalid;
    for (int t = 0; t < N; t++) out->order[t] = t;
    return 0;
}

/* Spiral scan order over polar tokens: token 0 (center) first, then
 * annulus-major with the starting sector rotated by dir*i steps in
 * annulus i. Fills out->order as a permutation of token indices. */
static void spiral_order(jp_retina_output *out, const int *annulus, const int *sector,
                         int Nr, int Na, int dir) {
    int pos = 0;
    out->order[pos++] = 0;
    for (int i = 0; i < Nr; i++) {
        for (int s = 0; s < Na; s++) {
            int want_sector = ((s + dir * i) % Na + Na) % Na;
            for (int t = 1; t < out->N; t++) {
                if (annulus[t] == i && sector[t] == want_sector) {
                    out->order[pos++] = t;
                    break;
                }
            }
        }
    }
}

int jp_retina_sample(const float *rgb, int W, int H, const jp_camera *cam,
                     const jp_retina_params *p, jp_retina_mode mode,
                     jp_retina_output *out) {
    if (mode == JP_RETINA_UNIFORM) {
        /* Cartesian grid over the same disk support as the polar
         * modes: step chosen so the in-disk count approximates the
         * polar token count. Actual counts are reported, and any
         * support difference is visible in the coverage stats. */
        int target = 1 + p->Nr * p->Na;
        int M = (int)ceil(sqrt((double)target * 4.0 / JP_PI));
        if (M < 2) M = 2;
        float step = 2.0f * p->R / (float)(M - 1);
        int cap = M * M;
        float *xy = malloc(sizeof(float) * 2u * (size_t)cap);
        float *fp = malloc(sizeof(float) * 2u * (size_t)cap);
        if (!xy || !fp) { free(xy); free(fp); return -1; }
        int n = 0;
        for (int gy = 0; gy < M; gy++) {
            for (int gx = 0; gx < M; gx++) {
                float x = p->gx - p->R + step * (float)gx;
                float y = p->gy - p->R + step * (float)gy;
                float dx = x - p->gx, dy = y - p->gy;
                if (dx * dx + dy * dy > p->R * p->R) continue;
                xy[n * 2] = x;
                xy[n * 2 + 1] = y;
                fp[n * 2] = step;
                fp[n * 2 + 1] = step;
                n++;
            }
        }
        int rc = sample_tokens(rgb, W, H, cam, p, xy, fp, n, out, NULL);
        free(xy);
        free(fp);
        return rc;
    }

    int dir = 0;
    if (mode == JP_RETINA_SPIRAL_CW) dir = -1;
    if (mode == JP_RETINA_SPIRAL_CCW) dir = 1;
    int N = 1 + p->Nr * p->Na;
    float *xy = malloc(sizeof(float) * 2u * (size_t)N);
    float *fp = malloc(sizeof(float) * 2u * (size_t)N);
    int *ann = malloc(sizeof(int) * (size_t)N);
    int *sec = malloc(sizeof(int) * (size_t)N);
    if (!xy || !fp || !ann || !sec) {
        free(xy); free(fp); free(ann); free(sec);
        return -1;
    }
    polar_geometry(p, dir, xy, fp, ann, sec);
    int rc = sample_tokens(rgb, W, H, cam, p, xy, fp, N, out, NULL);
    if (rc == 0 && dir != 0) spiral_order(out, ann, sec, p->Nr, p->Na, dir);
    free(xy);
    free(fp);
    free(ann);
    free(sec);
    return rc;
}

int jp_retina_sample_split(const float *rgb, int W, int H, const jp_camera *cam,
                           const jp_retina_params *p,
                           jp_retina_output *outL, jp_retina_output *outR) {
    int N = 1 + p->Nr * p->Na;
    float *xy = malloc(sizeof(float) * 2u * (size_t)N);
    float *fp = malloc(sizeof(float) * 2u * (size_t)N);
    int *ann = malloc(sizeof(int) * (size_t)N);
    int *sec = malloc(sizeof(int) * (size_t)N);
    if (!xy || !fp || !ann || !sec) {
        free(xy); free(fp); free(ann); free(sec);
        return -1;
    }
    polar_geometry(p, 0, xy, fp, ann, sec);
    jp_retina_output full;
    long *tok_reads = malloc(sizeof(long) * (size_t)N);
    if (!tok_reads) { free(xy); free(fp); free(ann); free(sec); return -1; }
    int rc = sample_tokens(rgb, W, H, cam, p, xy, fp, N, &full, tok_reads);
    free(xy);
    free(fp);
    if (rc != 0) { free(ann); free(sec); free(tok_reads); return -1; }

    int nL = 0, nR = 0;
    for (int t = 0; t < N; t++) {
        int toL = (t == 0) || (((ann[t] + sec[t]) % 2) == 0);
        if (toL) nL++; else nR++;
    }
    if (out_alloc(outL, nL) != 0 || out_alloc(outR, nR) != 0) {
        jp_retina_output_free(&full);
        free(ann); free(sec); free(tok_reads);
        return -1;
    }
    int iL = 0, iR = 0;
    for (int t = 0; t < N; t++) {
        int toL = (t == 0) || (((ann[t] + sec[t]) % 2) == 0);
        jp_retina_output *dst = toL ? outL : outR;
        int di = toL ? iL++ : iR++;
        memcpy(&dst->sample_xy[di * 2], &full.sample_xy[t * 2], sizeof(float) * 2);
        memcpy(&dst->footprint[di * 2], &full.footprint[t * 2], sizeof(float) * 2);
        memcpy(&dst->rgb[di * 3], &full.rgb[t * 3], sizeof(float) * 3);
        memcpy(&dst->ray[di * 3], &full.ray[t * 3], sizeof(float) * 3);
        dst->valid[di] = full.valid[t];
        dst->pixel_reads += tok_reads[t];
        if (full.valid[t]) dst->n_valid++;
    }
    free(tok_reads);
    for (int t = 0; t < nL; t++) outL->order[t] = t;
    for (int t = 0; t < nR; t++) outR->order[t] = t;
    jp_retina_output_free(&full);
    free(ann);
    free(sec);
    return 0;
}
