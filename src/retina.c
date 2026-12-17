#include "retina.h"

#include <stdlib.h>
#include <string.h>
#include "retina_geom.h"
#include "types.h"

/* The legacy entry points, reimplemented on the G2D geometry
 * layer (retina_geom.c): location builders, the shared sampling
 * core and the legacy spiral order now live there as independent
 * functions. The arithmetic is unchanged, so outputs for the
 * legacy modes are bit-identical to the pre-refactor sampler;
 * the G2D-0 prep report records the byte-identity proof. */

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

void jp_retina_output_free(jp_retina_output *o) {
    free(o->sample_xy);
    free(o->footprint);
    free(o->rgb);
    free(o->valid);
    free(o->ray);
    free(o->order);
    memset(o, 0, sizeof *o);
}

/* Allocation helper for the split halves below (the shared core
 * has its own; the halves are assembled by copying, not sampled). */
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

int jp_retina_sample(const float *rgb, int W, int H, const jp_camera *cam,
                     const jp_retina_params *p, jp_retina_mode mode,
                     jp_retina_output *out) {
    jp_site_set set;
    if (jp_site_set_init(&set, 0) != 0) return -1;
    int rc;
    if (mode == JP_RETINA_UNIFORM) {
        rc = jp_sites_uniform(p, &set);
        if (rc == 0)
            rc = jp_retina_sample_sites(rgb, W, H, cam, p->taps, &set, NULL,
                                        NULL, NULL, out);
        jp_site_set_free(&set);
        return rc;
    }

    int dir = 0;
    if (mode == JP_RETINA_SPIRAL_CW) dir = -1;
    if (mode == JP_RETINA_SPIRAL_CCW) dir = 1;
    rc = jp_sites_polar(p, dir, &set);
    if (rc != 0) { jp_site_set_free(&set); return -1; }
    int *ord = NULL;
    if (dir != 0) {
        ord = malloc(sizeof(int) * (size_t)set.n);
        if (!ord) { jp_site_set_free(&set); return -1; }
        jp_order_spiral_legacy(&set, p->Nr, p->Na, dir, ord);
    }
    rc = jp_retina_sample_sites(rgb, W, H, cam, p->taps, &set, ord,
                                NULL, NULL, out);
    free(ord);
    jp_site_set_free(&set);
    return rc;
}

int jp_retina_sample_split(const float *rgb, int W, int H, const jp_camera *cam,
                           const jp_retina_params *p,
                           jp_retina_output *outL, jp_retina_output *outR) {
    jp_site_set set;
    if (jp_sites_polar(p, 0, &set) != 0) return -1;
    int N = set.n;
    long *tok_reads = malloc(sizeof(long) * (size_t)N);
    if (!tok_reads) { jp_site_set_free(&set); return -1; }
    jp_retina_output full;
    int rc = jp_retina_sample_sites(rgb, W, H, cam, p->taps, &set, NULL,
                                    NULL, tok_reads, &full);
    if (rc != 0) { jp_site_set_free(&set); free(tok_reads); return -1; }

    /* Membership rule (unchanged): token 0 (center) goes to L;
     * token t >= 1 goes by the parity of its (annulus + sector),
     * read back from the site cells: even to L, odd to R. */
    int nL = 0, nR = 0;
    for (int t = 0; t < N; t++) {
        int toL = (t == 0) || (((set.sites[t].ci + set.sites[t].cj) % 2) == 0);
        if (toL) nL++; else nR++;
    }
    if (out_alloc(outL, nL) != 0 || out_alloc(outR, nR) != 0) {
        jp_retina_output_free(&full);
        jp_site_set_free(&set);
        free(tok_reads);
        return -1;
    }
    int iL = 0, iR = 0;
    for (int t = 0; t < N; t++) {
        int toL = (t == 0) || (((set.sites[t].ci + set.sites[t].cj) % 2) == 0);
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
    jp_site_set_free(&set);
    free(tok_reads);
    for (int t = 0; t < nL; t++) outL->order[t] = t;
    for (int t = 0; t < nR; t++) outR->order[t] = t;
    jp_retina_output_free(&full);
    return 0;
}
