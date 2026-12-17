/* g2d.c ... see g2d.h. */
#include "g2d.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "camera.h"
#include "readledger.h"
#include "retina.h"
#include "sha256.h"

/* ---- branch specifications ------------------------------------ */

int jp_g2d_branch_parse(const char *id, jp_g2d_branch_spec *spec) {
    if (!id || !spec) return -1;
    memset(spec, 0, sizeof *spec);
    spec->order = JP_ORDER_SQUARE_SPIRAL;
    if (strcmp(id, "S-L") == 0) { spec->kind = JP_G2D_S_SPLIT; spec->part = 0; }
    else if (strcmp(id, "S-R") == 0) { spec->kind = JP_G2D_S_SPLIT; spec->part = 1; }
    else if (strcmp(id, "C-0") == 0) { spec->kind = JP_G2D_C_PARITY; spec->part = 0; }
    else if (strcmp(id, "C-1") == 0) { spec->kind = JP_G2D_C_PARITY; spec->part = 1; }
    else if (strcmp(id, "C-1L") == 0) {
        spec->kind = JP_G2D_C_PARITY; spec->part = 1;
        spec->order = JP_ORDER_LINES_CENTER_OUT;
    }
    else if (strcmp(id, "U-0") == 0) { spec->kind = JP_G2D_U_PART; spec->part = 0; }
    else if (strcmp(id, "U-1") == 0) { spec->kind = JP_G2D_U_PART; spec->part = 1; }
    else if (strcmp(id, "S-F") == 0) { spec->kind = JP_G2D_S_FULL; spec->part = 0; }
    else if (strcmp(id, "C-F") == 0) { spec->kind = JP_G2D_C_FULL; spec->part = 0; }
    else if (strcmp(id, "U-F") == 0) { spec->kind = JP_G2D_U_FULL; spec->part = 0; }
    else return -1;
    return 0;
}

void jp_g2d_branch_id(const jp_g2d_branch_spec *spec, char buf[8]) {
    switch (spec->kind) {
    case JP_G2D_S_SPLIT:  snprintf(buf, 8, "S-%c", spec->part ? 'R' : 'L'); break;
    case JP_G2D_C_PARITY:
        if (spec->order == JP_ORDER_LINES_CENTER_OUT)
            snprintf(buf, 8, "C-%dL", spec->part);
        else
            snprintf(buf, 8, "C-%d", spec->part);
        break;
    case JP_G2D_U_PART:   snprintf(buf, 8, "U-%d", spec->part); break;
    case JP_G2D_S_FULL:   snprintf(buf, 8, "S-F"); break;
    case JP_G2D_C_FULL:   snprintf(buf, 8, "C-F"); break;
    case JP_G2D_U_FULL:   snprintf(buf, 8, "U-F"); break;
    }
}

int jp_g2d_branch_slot(const jp_g2d_branch_spec *spec) {
    switch (spec->kind) {
    case JP_G2D_S_SPLIT:  return spec->part ? 2 : 1;
    case JP_G2D_C_PARITY: return spec->part ? 4 : 3;
    case JP_G2D_U_PART:   return spec->part ? 6 : 5;
    case JP_G2D_S_FULL:   return 7;
    case JP_G2D_C_FULL:   return 8;
    case JP_G2D_U_FULL:   return 0;
    }
    return 0;
}

uint64_t jp_g2d_branch_seed(const jp_g2d_branch_spec *spec,
                            unsigned long seed) {
    int slot = jp_g2d_branch_slot(spec);
    if (slot == 0) return (uint64_t)seed;
    return (uint64_t)seed + 100000ull * (uint64_t)slot;
}

int jp_g2d_branch_is_single(const jp_g2d_branch_spec *spec) {
    return spec->kind == JP_G2D_S_FULL || spec->kind == JP_G2D_C_FULL ||
           spec->kind == JP_G2D_U_FULL;
}

static int canonical_tokens(const jp_config *cfg) {
    int nr = jp_config_get_int(cfg, "retina_nr", 8);
    int na = jp_config_get_int(cfg, "retina_na", 16);
    return nr * na + 1;
}

int jp_g2d_branch_budget(const jp_config *cfg,
                         const jp_g2d_branch_spec *spec) {
    int ncanon = canonical_tokens(cfg);
    switch (spec->kind) {
    case JP_G2D_S_SPLIT:  return spec->part ? ncanon / 2 : (ncanon + 1) / 2;
    case JP_G2D_C_PARITY: return spec->part ? ncanon / 2 : (ncanon + 1) / 2;
    case JP_G2D_U_PART:   return 0;  /* natural partition; measured */
    case JP_G2D_S_FULL:   return ncanon;
    case JP_G2D_C_FULL:   return ncanon;
    case JP_G2D_U_FULL:   return 0;  /* natural uniform set; measured */
    }
    return 0;
}

/* ---- sampling core --------------------------------------------- */

static void retina_params(const jp_config *cfg, const jp_dataset_params *dp,
                          jp_retina_params *rp) {
    rp->Nr = jp_config_get_int(cfg, "retina_nr", 8);
    rp->Na = jp_config_get_int(cfg, "retina_na", 16);
    rp->gamma = (float)jp_config_get_double(cfg, "retina_gamma", 2.0);
    rp->R = (float)jp_config_get_double(cfg, "retina_radius", 30.0);
    rp->gx = (float)jp_config_get_double(cfg, "gaze_x", dp->width * 0.5);
    rp->gy = (float)jp_config_get_double(cfg, "gaze_y", dp->height * 0.5);
    rp->taps = jp_config_get_int(cfg, "retina_taps", 3);
}

/* Sample one frame with a branch spec. Fills out (caller frees
 * with jp_retina_output_free) and, when led is non-NULL, the
 * frame's read ledger. Returns 0 on success. */
static int sample_branch_frame(const float *rgb, int W, int H,
                               const jp_camera *cam,
                               const jp_retina_params *rp,
                               const jp_g2d_branch_spec *spec,
                               jp_read_ledger *led, jp_retina_output *out) {
    memset(out, 0, sizeof *out);
    switch (spec->kind) {
    case JP_G2D_S_SPLIT: {
        jp_branch_spec bs = { JP_BRANCH_POLAR_SPLIT, spec->part, 0,
                              JP_ORDER_IDENTITY };
        return jp_retina_sample_branch(rgb, W, H, cam, rp, &bs, led, out);
    }
    case JP_G2D_C_PARITY: {
        /* budget recomputed from the params (canonical count) */
        int ncanon = rp->Nr * rp->Na + 1;
        int budget = spec->part ? ncanon / 2 : (ncanon + 1) / 2;
        jp_branch_spec bs = { JP_BRANCH_CHECKER, spec->part, budget,
                              spec->order };
        return jp_retina_sample_branch(rgb, W, H, cam, rp, &bs, led, out);
    }
    case JP_G2D_U_PART: {
        jp_branch_spec bs = { JP_BRANCH_UNIFORM_PART, spec->part, 0,
                              JP_ORDER_IDENTITY };
        return jp_retina_sample_branch(rgb, W, H, cam, rp, &bs, led, out);
    }
    case JP_G2D_S_FULL: {
        jp_site_set set;
        if (jp_site_set_init(&set, 0) != 0) return -1;
        int rc = jp_sites_polar(rp, 0, &set);
        if (rc == 0)
            rc = jp_retina_sample_sites(rgb, W, H, cam, rp->taps, &set, NULL,
                                        led, NULL, out);
        jp_site_set_free(&set);
        return rc;
    }
    case JP_G2D_C_FULL: {
        int ncanon = rp->Nr * rp->Na + 1;
        jp_site_set cand, sel;
        if (jp_site_set_init(&cand, 0) != 0) return -1;
        if (jp_site_set_init(&sel, 0) != 0) { jp_site_set_free(&cand); return -1; }
        int rc = jp_sites_checker_candidates(W, H, rp, &cand);
        int *ord = NULL;
        if (rc == 0) {
            ord = malloc(sizeof(int) * (size_t)(cand.n > 0 ? cand.n : 1));
            if (!ord) rc = -1;
        }
        if (rc == 0) rc = jp_order_square_spiral(&cand, rp->gx, rp->gy, ord);
        if (rc == 0) rc = jp_sites_select(&cand, ord, 0, ncanon, &sel);
        if (rc == 0)
            rc = jp_retina_sample_sites(rgb, W, H, cam, rp->taps, &sel, NULL,
                                        led, NULL, out);
        free(ord);
        jp_site_set_free(&cand);
        jp_site_set_free(&sel);
        return rc;
    }
    case JP_G2D_U_FULL: {
        jp_site_set set;
        if (jp_site_set_init(&set, 0) != 0) return -1;
        int rc = jp_sites_uniform(rp, &set);
        if (rc == 0)
            rc = jp_retina_sample_sites(rgb, W, H, cam, rp->taps, &set, NULL,
                                        led, NULL, out);
        jp_site_set_free(&set);
        return rc;
    }
    }
    return -1;
}

/* ---- split loading --------------------------------------------- */

typedef struct {
    double nominal, valid, taps, refs, unique, repeated, footprint, overlap;
    long frames;
} budget_acc;

static void budget_acc_add(budget_acc *a, const jp_retina_output *out,
                           const jp_read_ledger *led, double overlap) {
    a->nominal += out->N;
    a->valid += out->n_valid;
    a->taps += (double)out->pixel_reads;
    if (led) {
        a->refs += (double)led->source_refs;
        a->unique += (double)led->unique_pixels;
        a->repeated += (double)jp_ledger_repeated_refs(led);
        a->footprint += led->footprint_area;
    }
    a->overlap += overlap;
    a->frames++;
}

static void budget_acc_finish(const budget_acc *a, jp_g2d_budget *b) {
    double n = a->frames ? (double)a->frames : 1.0;
    b->nominal_tokens = a->nominal / n;
    b->valid_tokens = a->valid / n;
    b->taps = a->taps / n;
    b->source_refs = a->refs / n;
    b->unique_pixels = a->unique / n;
    b->repeated_refs = a->repeated / n;
    b->footprint_area = a->footprint / n;
    b->overlap_unique = a->overlap / n;
}

/* Read one packet.bin and sample every frame with one or two
 * branch specs (spec_r NULL for a single load). Mirrors
 * run_common.c's packet discipline: pixels come from the packet
 * files only. */
static int load_scene(const char *path, const jp_dataset_params *dp,
                      const jp_retina_params *rp,
                      const jp_g2d_branch_spec *spec_l,
                      const jp_g2d_branch_spec *spec_r,
                      jp_g2d_branch_data *dl, jp_g2d_branch_data *dr,
                      int s, budget_acc *al, budget_acc *ar) {
    char *buf;
    size_t len;
    if (jp_run_read_file(path, &buf, &len) != 0) return -1;
    const uint32_t *hdr = (const uint32_t *)buf;
    if (len < 24 || hdr[0] != 0x4A504B31u) { free(buf); return -1; }
    uint32_t T = hdr[2], H = hdr[3], W = hdr[4], flags = hdr[5];
    if ((int)T != dp->frames || (int)H != dp->height || (int)W != dp->width ||
        !(flags & JP_PKT_FLAG_RGB)) {
        free(buf);
        return -1;
    }
    const float *rgb_all = (const float *)(buf + 24);
    size_t need = 24 + sizeof(float) * 3u * (size_t)T * H * W;
    if (len < need) { free(buf); return -1; }

    jp_g2d_branch_data *datas[2] = { dl, dr };
    const jp_g2d_branch_spec *specs[2] = { spec_l, spec_r };
    budget_acc *accs[2] = { al, ar };
    int nb = spec_r ? 2 : 1;

    jp_camera cam;
    for (uint32_t t = 0; t < T; t++) {
        jp_camera_init(&cam, (int)W, (int)H, dp->fov_deg);
        jp_camera_trajectory(&cam, (int)t);
        const float *frame_rgb = rgb_all + (size_t)t * 3u * H * W;
        jp_retina_output outs[2];
        jp_read_ledger leds[2];
        int led_ok[2] = { 0, 0 };
        for (int b = 0; b < nb; b++) {
            memset(&outs[b], 0, sizeof outs[b]);
            if (jp_ledger_init(&leds[b], (int)W, (int)H) == 0) led_ok[b] = 1;
            if (sample_branch_frame(frame_rgb, (int)W, (int)H, &cam, rp,
                                    specs[b], led_ok[b] ? &leds[b] : NULL,
                                    &outs[b]) != 0) {
                for (int j = 0; j < nb; j++) {
                    jp_retina_output_free(&outs[j]);
                    if (led_ok[j]) jp_ledger_free(&leds[j]);
                }
                free(buf);
                return -1;
            }
        }
        double overlap = 0.0;
        if (nb == 2 && led_ok[0] && led_ok[1])
            overlap = (double)jp_ledger_overlap(&leds[0], &leds[1]);
        for (int b = 0; b < nb; b++) {
            jp_split_data *sd = &datas[b]->sd;
            if (s == 0 && t == 0) {
                sd->N = outs[b].N;
                size_t total = (size_t)sd->n_scenes * sd->T;
                sd->rgb = malloc(sizeof(float) * total * (size_t)sd->N * 3);
                sd->xy = malloc(sizeof(float) * total * (size_t)sd->N * 2);
                sd->ray = malloc(sizeof(float) * total * (size_t)sd->N * 3);
                sd->valid = malloc(total * (size_t)sd->N);
                datas[b]->fp_area =
                    malloc(sizeof(float) * total * (size_t)sd->N);
                size_t nfr = (size_t)sd->n_scenes * sd->T;
                datas[b]->frame_taps = calloc(nfr, sizeof(long));
                datas[b]->frame_refs = calloc(nfr, sizeof(long));
                datas[b]->frame_unique = calloc(nfr, sizeof(long));
                if (!sd->rgb || !sd->xy || !sd->ray || !sd->valid ||
                    !datas[b]->fp_area || !datas[b]->frame_taps ||
                    !datas[b]->frame_refs || !datas[b]->frame_unique) {
                    for (int j = 0; j < nb; j++) {
                        jp_retina_output_free(&outs[j]);
                        if (led_ok[j]) jp_ledger_free(&leds[j]);
                    }
                    free(buf);
                    return -1;
                }
            }
            if (outs[b].N != sd->N) {
                for (int j = 0; j < nb; j++) {
                    jp_retina_output_free(&outs[j]);
                    if (led_ok[j]) jp_ledger_free(&leds[j]);
                }
                free(buf);
                return -1;
            }
            size_t base = ((size_t)s * sd->T + t) * (size_t)sd->N;
            memcpy(sd->rgb + base * 3, outs[b].rgb,
                   sizeof(float) * (size_t)sd->N * 3);
            memcpy(sd->xy + base * 2, outs[b].sample_xy,
                   sizeof(float) * (size_t)sd->N * 2);
            memcpy(sd->ray + base * 3, outs[b].ray,
                   sizeof(float) * (size_t)sd->N * 3);
            memcpy(sd->valid + base, outs[b].valid, (size_t)sd->N);
            for (int n = 0; n < sd->N; n++)
                datas[b]->fp_area[base + n] =
                    outs[b].footprint[(size_t)n * 2] *
                    outs[b].footprint[(size_t)n * 2 + 1];
            size_t fr = (size_t)s * sd->T + t;
            if (led_ok[b]) {
                datas[b]->frame_taps[fr] = leds[b].quadrature_taps;
                datas[b]->frame_refs[fr] = leds[b].source_refs;
                datas[b]->frame_unique[fr] = leds[b].unique_pixels;
            } else {
                datas[b]->frame_taps[fr] = outs[b].pixel_reads;
            }
            budget_acc_add(accs[b], &outs[b], led_ok[b] ? &leds[b] : NULL,
                           overlap);
            jp_retina_output_free(&outs[b]);
            if (led_ok[b]) jp_ledger_free(&leds[b]);
        }
    }
    free(buf);
    return 0;
}

static int load_impl(const jp_config *cfg, const jp_dataset_params *dp,
                     const char *dataset_dir, int split,
                     const jp_g2d_branch_spec *spec_l,
                     const jp_g2d_branch_spec *spec_r,
                     jp_g2d_branch_data *dl, jp_g2d_branch_data *dr) {
    jp_retina_params rp;
    retina_params(cfg, dp, &rp);
    jp_g2d_branch_data *datas[2] = { dl, dr };
    const jp_g2d_branch_spec *specs[2] = { spec_l, spec_r };
    int nb = spec_r ? 2 : 1;
    budget_acc accs[2];
    memset(accs, 0, sizeof accs);
    for (int b = 0; b < nb; b++) {
        memset(datas[b], 0, sizeof *datas[b]);
        jp_split_data *sd = &datas[b]->sd;
        sd->W = dp->width;
        sd->H = dp->height;
        sd->T = dp->frames;
        sd->n_scenes = dp->split_counts[split];
        sd->split = split;
        sd->taps = rp.taps;
        (void)specs;
    }
    for (int s = 0; s < dl->sd.n_scenes; s++) {
        char path[1200];
        snprintf(path, sizeof path, "%s/%s/scene_%06d/input/packet.bin",
                 dataset_dir, JP_SPLIT_NAMES[split], s);
        if (load_scene(path, dp, &rp, spec_l, spec_r, dl, dr, s,
                       &accs[0], &accs[1]) != 0) {
            jp_g2d_branch_data_free(dl);
            if (dr) jp_g2d_branch_data_free(dr);
            return -1;
        }
    }
    for (int b = 0; b < nb; b++) {
        jp_split_data *sd = &datas[b]->sd;
        sd->valid_tokens_mean = accs[b].frames
            ? accs[b].valid / (double)accs[b].frames : 0.0;
        sd->pixel_reads_mean = accs[b].frames
            ? accs[b].taps / (double)accs[b].frames : 0.0;
        budget_acc_finish(&accs[b], &datas[b]->budget);
    }
    return 0;
}

int jp_g2d_load_branch(const jp_config *cfg, const jp_dataset_params *dp,
                       const char *dataset_dir, int split,
                       const jp_g2d_branch_spec *spec,
                       jp_g2d_branch_data *out) {
    return load_impl(cfg, dp, dataset_dir, split, spec, NULL, out, NULL);
}

int jp_g2d_load_pair(const jp_config *cfg, const jp_dataset_params *dp,
                     const char *dataset_dir, int split,
                     const jp_g2d_branch_spec *spec_l,
                     const jp_g2d_branch_spec *spec_r,
                     jp_g2d_branch_data *out_l, jp_g2d_branch_data *out_r) {
    return load_impl(cfg, dp, dataset_dir, split, spec_l, spec_r,
                     out_l, out_r);
}

void jp_g2d_branch_data_free(jp_g2d_branch_data *bd) {
    if (!bd) return;
    jp_run_split_free(&bd->sd);
    free(bd->fp_area);
    free(bd->frame_taps);
    free(bd->frame_refs);
    free(bd->frame_unique);
    memset(bd, 0, sizeof *bd);
}

/* ---- frame records ---------------------------------------------- */

int jp_g2d_event_alloc(jp_g2d_event *ev, int n_tokens, int Q, int D) {
    memset(ev, 0, sizeof *ev);
    ev->token_count = (uint32_t)n_tokens;
    ev->latent_dim = (uint32_t)D;
    ev->n_queries = (uint32_t)Q;
    ev->proposal = malloc(sizeof(float) * (size_t)Q * D);
    ev->context = malloc(sizeof(float) * (size_t)Q * D);
    ev->uv = malloc(sizeof(float) * (size_t)n_tokens * 2);
    ev->footprint = malloc(sizeof(float) * (size_t)n_tokens);
    ev->valid = malloc((size_t)n_tokens);
    if (!ev->proposal || !ev->context || !ev->uv || !ev->footprint ||
        !ev->valid) {
        jp_g2d_event_free(ev);
        return -1;
    }
    return 0;
}

void jp_g2d_event_free(jp_g2d_event *ev) {
    if (!ev) return;
    free(ev->proposal);
    free(ev->context);
    free(ev->uv);
    free(ev->footprint);
    free(ev->valid);
    memset(ev, 0, sizeof *ev);
}

int jp_g2d_event_copy(jp_g2d_event *dst, const jp_g2d_event *src) {
    int N = (int)src->token_count, Q = (int)src->n_queries,
        D = (int)src->latent_dim;
    if (jp_g2d_event_alloc(dst, N, Q, D) != 0) return -1;
    /* alloc zeroed the scalars; restore every scalar from src */
    dst->scene_id = src->scene_id;
    dst->frame_id = src->frame_id;
    dst->target_frame = src->target_frame;
    dst->timestamp_ticks = src->timestamp_ticks;
    dst->view_id = src->view_id;
    dst->geometry_id = src->geometry_id;
    dst->branch_id = src->branch_id;
    dst->model_version = src->model_version;
    dst->valid_tokens = src->valid_tokens;
    dst->taps = src->taps;
    dst->source_refs = src->source_refs;
    dst->unique_pixels = src->unique_pixels;
    memcpy(dst->proposal, src->proposal, sizeof(float) * (size_t)Q * D);
    memcpy(dst->context, src->context, sizeof(float) * (size_t)Q * D);
    memcpy(dst->uv, src->uv, sizeof(float) * (size_t)N * 2);
    memcpy(dst->footprint, src->footprint, sizeof(float) * (size_t)N);
    memcpy(dst->valid, src->valid, (size_t)N);
    memcpy(dst->hash, src->hash, sizeof dst->hash);
    return 0;
}

static int floats_finite(const float *x, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!isfinite(x[i])) return 0;
    return 1;
}

int jp_g2d_event_validate(const jp_g2d_event *ev) {
    if (!ev) return -1;
    if (ev->token_count == 0 || ev->latent_dim == 0 || ev->n_queries == 0)
        return -2;
    if (!ev->proposal || !ev->context || !ev->uv || !ev->footprint ||
        !ev->valid)
        return -3;
    size_t qd = (size_t)ev->n_queries * ev->latent_dim;
    if (!floats_finite(ev->proposal, qd) || !floats_finite(ev->context, qd))
        return -4;
    if (!floats_finite(ev->uv, (size_t)ev->token_count * 2) ||
        !floats_finite(ev->footprint, ev->token_count))
        return -5;
    if (ev->valid_tokens > ev->token_count) return -6;
    return 0;
}

static void hash_event(const jp_g2d_event *ev, char hex[65]) {
    jp_sha256 c;
    jp_sha256_init(&c);
    uint32_t magic = JP_G2D_EVENT_MAGIC;
    jp_sha256_update(&c, &magic, sizeof magic);
    jp_sha256_update(&c, &ev->scene_id, sizeof ev->scene_id);
    jp_sha256_update(&c, &ev->frame_id, sizeof ev->frame_id);
    jp_sha256_update(&c, &ev->target_frame, sizeof ev->target_frame);
    jp_sha256_update(&c, &ev->timestamp_ticks, sizeof ev->timestamp_ticks);
    jp_sha256_update(&c, &ev->view_id, sizeof ev->view_id);
    jp_sha256_update(&c, &ev->geometry_id, sizeof ev->geometry_id);
    jp_sha256_update(&c, &ev->branch_id, sizeof ev->branch_id);
    jp_sha256_update(&c, &ev->model_version, sizeof ev->model_version);
    jp_sha256_update(&c, &ev->token_count, sizeof ev->token_count);
    jp_sha256_update(&c, &ev->latent_dim, sizeof ev->latent_dim);
    jp_sha256_update(&c, &ev->n_queries, sizeof ev->n_queries);
    jp_sha256_update(&c, &ev->valid_tokens, sizeof ev->valid_tokens);
    jp_sha256_update(&c, &ev->taps, sizeof ev->taps);
    jp_sha256_update(&c, &ev->source_refs, sizeof ev->source_refs);
    jp_sha256_update(&c, &ev->unique_pixels, sizeof ev->unique_pixels);
    size_t qd = (size_t)ev->n_queries * ev->latent_dim;
    jp_sha256_update(&c, ev->proposal, sizeof(float) * qd);
    jp_sha256_update(&c, ev->context, sizeof(float) * qd);
    jp_sha256_update(&c, ev->uv, sizeof(float) * (size_t)ev->token_count * 2);
    jp_sha256_update(&c, ev->footprint, sizeof(float) * ev->token_count);
    jp_sha256_update(&c, ev->valid, ev->token_count);
    uint8_t digest[32];
    jp_sha256_final(&c, digest);
    static const char hexd[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        hex[2 * i] = hexd[digest[i] >> 4];
        hex[2 * i + 1] = hexd[digest[i] & 15];
    }
    hex[64] = '\0';
}

int jp_g2d_event_commit(jp_g2d_event *ev) {
    if (jp_g2d_event_validate(ev) != 0) return -1;
    hash_event(ev, ev->hash);
    return 0;
}

int jp_g2d_event_verify(const jp_g2d_event *ev) {
    if (jp_g2d_event_validate(ev) != 0) return 0;
    char hex[65];
    hash_event(ev, hex);
    return strcmp(hex, ev->hash) == 0;
}

/* ---- histories --------------------------------------------------- */

int jp_g2d_history_init(jp_g2d_history *h, int capacity) {
    memset(h, 0, sizeof *h);
    if (capacity <= 0) return -1;
    h->capacity = capacity;
    h->slots = calloc((size_t)capacity, sizeof(jp_g2d_event));
    if (!h->slots) return -1;
    h->scene_id = UINT64_MAX;
    h->last_frame = -1;
    return 0;
}

void jp_g2d_history_reset(jp_g2d_history *h) {
    if (!h || !h->slots) return;
    for (int i = 0; i < h->capacity; i++) jp_g2d_event_free(&h->slots[i]);
    h->count = 0;
    h->scene_id = UINT64_MAX;
    h->last_frame = -1;
    h->model_version = 0;
    h->latent_dim = h->n_queries = h->token_count = 0;
}

void jp_g2d_history_free(jp_g2d_history *h) {
    if (!h) return;
    jp_g2d_history_reset(h);
    free(h->slots);
    memset(h, 0, sizeof *h);
}

/* Storage layout: records sit oldest-first in slots[0..count);
 * the newest record is slots[count-1]. When the ring is full the
 * front record is dropped (K <= 8 in this campaign, so the shift
 * is trivially cheap) and the new record lands at the end. Age
 * addressing is therefore slots[count-1-age]. */
int jp_g2d_history_append(jp_g2d_history *h, const jp_g2d_event *ev) {
    if (!h || !h->slots) return JP_G2D_HIST_ERR_EVENT;
    if (jp_g2d_event_validate(ev) != 0) return JP_G2D_HIST_ERR_EVENT;
    if (h->count > 0 || h->scene_id != UINT64_MAX) {
        if (ev->scene_id != h->scene_id) return JP_G2D_HIST_ERR_SCENE;
        if (ev->model_version != h->model_version)
            return JP_G2D_HIST_ERR_VERSION;
        if (ev->latent_dim != h->latent_dim ||
            ev->n_queries != h->n_queries ||
            ev->token_count != h->token_count)
            return JP_G2D_HIST_ERR_DIMS;
        if ((int32_t)ev->frame_id <= h->last_frame)
            return JP_G2D_HIST_ERR_ORDER;
    }
    if (h->count == h->capacity) {
        jp_g2d_event_free(&h->slots[0]);
        memmove(&h->slots[0], &h->slots[1],
                sizeof(jp_g2d_event) * (size_t)(h->capacity - 1));
        memset(&h->slots[h->capacity - 1], 0, sizeof(jp_g2d_event));
        h->count--;
    }
    jp_g2d_event *dst = &h->slots[h->count];
    if (jp_g2d_event_copy(dst, ev) != 0) return JP_G2D_HIST_ERR_EVENT;
    if (h->count == 0 && h->scene_id == UINT64_MAX) {
        h->scene_id = ev->scene_id;
        h->model_version = ev->model_version;
        h->latent_dim = ev->latent_dim;
        h->n_queries = ev->n_queries;
        h->token_count = ev->token_count;
    }
    h->count++;
    h->last_frame = (int32_t)ev->frame_id;
    return JP_G2D_HIST_OK;
}

const jp_g2d_event *jp_g2d_history_get(const jp_g2d_history *h, int age) {
    if (!h || age < 0 || age >= h->count) return NULL;
    return &h->slots[h->count - 1 - age];
}
