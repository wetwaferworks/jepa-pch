/* run_common.c ... see run_common.h. */
#define _POSIX_C_SOURCE 200809L /* popen/pclose for the git probe */
#include "run_common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "camera.h"
#include "encoder.h"
#include "predictor.h"   /* JP_QUERY_META */
#include "positional.h"
#include "render.h"
#include "scene.h"
#include "sha256.h"

int jp_run_mkdir_p(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0775);
            *p = '/';
        }
    }
    mkdir(tmp, 0775);
    struct stat st;
    return (stat(tmp, &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : -1;
}

int jp_run_read_file(const char *path, char **buf_out, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return -1; }
    char *buf = malloc((size_t)n + 1);
    if (!buf) { fclose(f); return -1; }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    buf[n] = '\0';
    *buf_out = buf;
    if (len_out) *len_out = (size_t)n;
    return 0;
}

int jp_run_write_file(const char *path, const void *buf, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    if (len > 0 && fwrite(buf, 1, len, f) != len) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

int jp_run_copy_file(const char *src, const char *dst) {
    char *buf;
    size_t len;
    if (jp_run_read_file(src, &buf, &len) != 0) return -1;
    int rc = jp_run_write_file(dst, buf, len);
    free(buf);
    return rc;
}

void jp_run_git_commit(char out[65]) {
    strcpy(out, "unknown");
    FILE *p = popen("git rev-parse HEAD 2>/dev/null", "r");
    if (!p) return;
    char buf[128];
    if (fgets(buf, sizeof buf, p)) {
        size_t n = strlen(buf);
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = '\0';
        if (n == 40) {
            memcpy(out, buf, 41);
        }
    }
    pclose(p);
}

int jp_manifest_get_str(const char *path, const char *key, char *out, size_t out_sz) {
    char *buf;
    if (jp_run_read_file(path, &buf, NULL) != 0) return -1;
    char pat[160];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *hit = strstr(buf, pat);
    if (!hit) { free(buf); return -1; }
    const char *colon = strchr(hit + strlen(pat), ':');
    if (!colon) { free(buf); return -1; }
    const char *q1 = strchr(colon, '"');
    if (!q1) { free(buf); return -1; }
    const char *q2 = strchr(q1 + 1, '"');
    if (!q2) { free(buf); return -1; }
    size_t n = (size_t)(q2 - q1 - 1);
    if (n >= out_sz) n = out_sz - 1;
    memcpy(out, q1 + 1, n);
    out[n] = '\0';
    free(buf);
    return 0;
}

int jp_manifest_get_ll(const char *path, const char *key, long long *out) {
    char *buf;
    if (jp_run_read_file(path, &buf, NULL) != 0) return -1;
    char pat[160];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *hit = strstr(buf, pat);
    if (!hit) { free(buf); return -1; }
    const char *colon = strchr(hit + strlen(pat), ':');
    if (!colon) { free(buf); return -1; }
    char *end = NULL;
    long long v = strtoll(colon + 1, &end, 10);
    if (end == colon + 1) { free(buf); return -1; }
    *out = v;
    free(buf);
    return 0;
}

int jp_run_dataset_dir(const char *config_path, char *out, size_t out_sz) {
    const char *base = strrchr(config_path, '/');
    base = base ? base + 1 : config_path;
    char stem[128];
    snprintf(stem, sizeof stem, "%s", base);
    char *dot = strrchr(stem, '.');
    if (dot) *dot = '\0';
    int n = snprintf(out, out_sz, "data/manifests/%s", stem);
    return (n < 0 || (size_t)n >= out_sz) ? -1 : 0;
}

int jp_run_ensure_dataset(const jp_config *cfg, const char *config_path,
                          const char *dir) {
    char mpath[1200];
    snprintf(mpath, sizeof mpath, "%s/manifest.json", dir);
    struct stat st;
    if (stat(mpath, &st) == 0) return 0;
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, cfg);
    return jp_dataset_generate(&dp, config_path, dir);
}

/* Read one packet.bin and sample every frame with the retina. */
static int load_scene_packet(const char *path, const jp_dataset_params *dp,
                             const jp_retina_params *rp, jp_retina_mode mode,
                             jp_split_data *sd, int s,
                             double *valid_sum, double *reads_sum) {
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

    jp_camera cam;
    for (uint32_t t = 0; t < T; t++) {
        jp_camera_init(&cam, (int)W, (int)H, dp->fov_deg);
        jp_camera_trajectory(&cam, (int)t);
        jp_retina_output out;
        memset(&out, 0, sizeof out);
        const float *frame_rgb = rgb_all + (size_t)t * 3u * H * W;
        if (jp_retina_sample(frame_rgb, (int)W, (int)H, &cam, rp, mode, &out) != 0) {
            free(buf);
            return -1;
        }
        if (s == 0 && t == 0) {
            sd->N = out.N;
            size_t total = (size_t)sd->n_scenes * sd->T;
            sd->rgb = malloc(sizeof(float) * total * (size_t)out.N * 3);
            sd->xy = malloc(sizeof(float) * total * (size_t)out.N * 2);
            sd->ray = malloc(sizeof(float) * total * (size_t)out.N * 3);
            sd->valid = malloc(total * (size_t)out.N);
            if (!sd->rgb || !sd->xy || !sd->ray || !sd->valid) {
                jp_retina_output_free(&out);
                free(buf);
                return -1;
            }
        }
        if (out.N != sd->N) { jp_retina_output_free(&out); free(buf); return -1; }
        size_t base = ((size_t)s * sd->T + t) * (size_t)sd->N;
        memcpy(sd->rgb + base * 3, out.rgb, sizeof(float) * (size_t)out.N * 3);
        memcpy(sd->xy + base * 2, out.sample_xy, sizeof(float) * (size_t)out.N * 2);
        memcpy(sd->ray + base * 3, out.ray, sizeof(float) * (size_t)out.N * 3);
        memcpy(sd->valid + base, out.valid, (size_t)out.N);
        *valid_sum += out.n_valid;
        *reads_sum += (double)out.pixel_reads;
        jp_retina_output_free(&out);
    }
    free(buf);
    return 0;
}

int jp_run_load_split(const jp_config *cfg, const jp_dataset_params *dp,
                      const char *dataset_dir, int split,
                      jp_retina_mode mode, jp_split_data *out) {
    memset(out, 0, sizeof *out);
    out->W = dp->width;
    out->H = dp->height;
    out->T = dp->frames;
    out->n_scenes = dp->split_counts[split];
    out->split = split;
    out->taps = jp_config_get_int(cfg, "retina_taps", 3);

    jp_retina_params rp;
    rp.Nr = jp_config_get_int(cfg, "retina_nr", 8);
    rp.Na = jp_config_get_int(cfg, "retina_na", 16);
    rp.gamma = (float)jp_config_get_double(cfg, "retina_gamma", 2.0);
    rp.R = (float)jp_config_get_double(cfg, "retina_radius", 30.0);
    rp.gx = (float)jp_config_get_double(cfg, "gaze_x", dp->width * 0.5);
    rp.gy = (float)jp_config_get_double(cfg, "gaze_y", dp->height * 0.5);
    rp.taps = out->taps;

    double valid_sum = 0.0, reads_sum = 0.0;
    for (int s = 0; s < out->n_scenes; s++) {
        char path[1200];
        snprintf(path, sizeof path, "%s/%s/scene_%06d/input/packet.bin",
                 dataset_dir, JP_SPLIT_NAMES[split], s);
        if (load_scene_packet(path, dp, &rp, mode, out, s,
                              &valid_sum, &reads_sum) != 0) {
            jp_run_split_free(out);
            return -1;
        }
    }
    double frames_total = (double)out->n_scenes * out->T;
    out->valid_tokens_mean = valid_sum / frames_total;
    out->pixel_reads_mean = reads_sum / frames_total;
    return 0;
}

/* G3: one packet sampled into the two complementary halves. */
static int load_scene_packet_halves(const char *path,
                                    const jp_dataset_params *dp,
                                    const jp_retina_params *rp,
                                    jp_split_data *sdL, jp_split_data *sdR,
                                    int s, double valid_sum[2],
                                    double reads_sum[2]) {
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

    jp_camera cam;
    for (uint32_t t = 0; t < T; t++) {
        jp_camera_init(&cam, (int)W, (int)H, dp->fov_deg);
        jp_camera_trajectory(&cam, (int)t);
        jp_retina_output outL, outR;
        memset(&outL, 0, sizeof outL);
        memset(&outR, 0, sizeof outR);
        const float *frame_rgb = rgb_all + (size_t)t * 3u * H * W;
        if (jp_retina_sample_split(frame_rgb, (int)W, (int)H, &cam, rp,
                                   &outL, &outR) != 0) {
            free(buf);
            return -1;
        }
        jp_split_data *sds[2] = { sdL, sdR };
        jp_retina_output *outs[2] = { &outL, &outR };
        int bad = 0;
        for (int h = 0; h < 2 && !bad; h++) {
            jp_split_data *sd = sds[h];
            jp_retina_output *out = outs[h];
            if (s == 0 && t == 0) {
                sd->N = out->N;
                size_t total = (size_t)sd->n_scenes * sd->T;
                sd->rgb = malloc(sizeof(float) * total * (size_t)out->N * 3);
                sd->xy = malloc(sizeof(float) * total * (size_t)out->N * 2);
                sd->ray = malloc(sizeof(float) * total * (size_t)out->N * 3);
                sd->valid = malloc(total * (size_t)out->N);
                if (!sd->rgb || !sd->xy || !sd->ray || !sd->valid) bad = 1;
            }
            if (!bad && out->N != sd->N) bad = 1;
            if (!bad) {
                size_t base = ((size_t)s * sd->T + t) * (size_t)sd->N;
                memcpy(sd->rgb + base * 3, out->rgb,
                       sizeof(float) * (size_t)out->N * 3);
                memcpy(sd->xy + base * 2, out->sample_xy,
                       sizeof(float) * (size_t)out->N * 2);
                memcpy(sd->ray + base * 3, out->ray,
                       sizeof(float) * (size_t)out->N * 3);
                memcpy(sd->valid + base, out->valid, (size_t)out->N);
                valid_sum[h] += out->n_valid;
                reads_sum[h] += (double)out->pixel_reads;
            }
        }
        jp_retina_output_free(&outL);
        jp_retina_output_free(&outR);
        if (bad) { free(buf); return -1; }
    }
    free(buf);
    return 0;
}

int jp_run_load_split_halves(const jp_config *cfg,
                             const jp_dataset_params *dp,
                             const char *dataset_dir, int split,
                             jp_split_data *outL, jp_split_data *outR) {
    jp_split_data *outs[2] = { outL, outR };
    for (int h = 0; h < 2; h++) {
        memset(outs[h], 0, sizeof *outs[h]);
        outs[h]->W = dp->width;
        outs[h]->H = dp->height;
        outs[h]->T = dp->frames;
        outs[h]->n_scenes = dp->split_counts[split];
        outs[h]->split = split;
        outs[h]->taps = jp_config_get_int(cfg, "retina_taps", 3);
    }
    jp_retina_params rp;
    rp.Nr = jp_config_get_int(cfg, "retina_nr", 8);
    rp.Na = jp_config_get_int(cfg, "retina_na", 16);
    rp.gamma = (float)jp_config_get_double(cfg, "retina_gamma", 2.0);
    rp.R = (float)jp_config_get_double(cfg, "retina_radius", 30.0);
    rp.gx = (float)jp_config_get_double(cfg, "gaze_x", dp->width * 0.5);
    rp.gy = (float)jp_config_get_double(cfg, "gaze_y", dp->height * 0.5);
    rp.taps = outL->taps;

    double valid_sum[2] = { 0.0, 0.0 }, reads_sum[2] = { 0.0, 0.0 };
    for (int s = 0; s < outL->n_scenes; s++) {
        char path[1200];
        snprintf(path, sizeof path, "%s/%s/scene_%06d/input/packet.bin",
                 dataset_dir, JP_SPLIT_NAMES[split], s);
        if (load_scene_packet_halves(path, dp, &rp, outL, outR, s,
                                     valid_sum, reads_sum) != 0) {
            jp_run_split_free(outL);
            jp_run_split_free(outR);
            return -1;
        }
    }
    double frames_total = (double)outL->n_scenes * outL->T;
    outL->valid_tokens_mean = valid_sum[0] / frames_total;
    outL->pixel_reads_mean = reads_sum[0] / frames_total;
    outR->valid_tokens_mean = valid_sum[1] / frames_total;
    outR->pixel_reads_mean = reads_sum[1] / frames_total;
    return 0;
}

void jp_run_split_free(jp_split_data *sd) {
    free(sd->rgb); free(sd->xy); free(sd->ray); free(sd->valid);
    memset(sd, 0, sizeof *sd);
}

int jp_run_load_truth(const jp_dataset_params *dp, const char *dataset_dir,
                      int split, jp_truth_data *out) {
    memset(out, 0, sizeof *out);
    out->W = dp->width;
    out->H = dp->height;
    out->T = dp->frames;
    out->n_scenes = dp->split_counts[split];
    size_t per_scene = (size_t)out->T * out->H * out->W;
    out->depth = malloc(sizeof(float) * per_scene * (size_t)out->n_scenes);
    out->ids = malloc(per_scene * (size_t)out->n_scenes);
    if (!out->depth || !out->ids) { jp_run_truth_free(out); return -1; }
    for (int s = 0; s < out->n_scenes; s++) {
        char path[1200];
        snprintf(path, sizeof path, "%s/%s/scene_%06d/eval/truth.bin",
                 dataset_dir, JP_SPLIT_NAMES[split], s);
        char *buf;
        size_t len;
        if (jp_run_read_file(path, &buf, &len) != 0) { jp_run_truth_free(out); return -1; }
        const uint32_t *hdr = (const uint32_t *)buf;
        if (len < 20 || hdr[0] != 0x4A475431u /* "JGT1" */ ||
            (int)hdr[2] != dp->frames || (int)hdr[3] != dp->height ||
            (int)hdr[4] != dp->width) {
            free(buf);
            jp_run_truth_free(out);
            return -1;
        }
        size_t need = 20 + sizeof(float) * per_scene + per_scene;
        if (len < need) { free(buf); jp_run_truth_free(out); return -1; }
        memcpy(out->depth + per_scene * (size_t)s, buf + 20,
               sizeof(float) * per_scene);
        memcpy(out->ids + per_scene * (size_t)s, buf + 20 + sizeof(float) * per_scene,
               per_scene);
        free(buf);
    }
    return 0;
}

void jp_run_truth_free(jp_truth_data *td) {
    free(td->depth); free(td->ids);
    memset(td, 0, sizeof *td);
}

int jp_query_grid_build(jp_query_grid *grid, int Q) {
    memset(grid, 0, sizeof *grid);
    int g = (int)lround(sqrt((double)Q));
    if (g < 1 || g * g != Q) return -1;
    grid->Q = Q;
    grid->g = g;
    grid->center_norm = malloc(sizeof(float) * (size_t)Q * 2);
    grid->center_px = malloc(sizeof(float) * (size_t)Q * 2);
    if (!grid->center_norm || !grid->center_px) { jp_query_grid_free(grid); return -1; }
    /* Pixel centers are filled by jp_query_grid_meta (needs W/H);
     * normalized centers are size independent. */
    for (int cy = 0; cy < g; cy++)
        for (int cx = 0; cx < g; cx++) {
            int q = cy * g + cx;
            grid->center_norm[(size_t)q * 2 + 0] = ((float)cx + 0.5f) / (float)g;
            grid->center_norm[(size_t)q * 2 + 1] = ((float)cy + 0.5f) / (float)g;
        }
    return 0;
}

void jp_query_grid_free(jp_query_grid *grid) {
    free(grid->center_norm); free(grid->center_px);
    memset(grid, 0, sizeof *grid);
}

void jp_query_grid_meta(const jp_query_grid *grid, const jp_config *cfg,
                        const jp_dataset_params *dp, int target_frame,
                        float *meta_out) {
    (void)cfg;
    int W = dp->width, H = dp->height;
    jp_camera cam;
    jp_camera_init(&cam, W, H, dp->fov_deg);
    jp_camera_trajectory(&cam, target_frame);
    float time_norm = dp->frames > 1
        ? (float)target_frame / (float)(dp->frames - 1) : 0.0f;
    for (int q = 0; q < grid->Q; q++) {
        float xn = grid->center_norm[(size_t)q * 2 + 0];
        float yn = grid->center_norm[(size_t)q * 2 + 1];
        float px = xn * (float)W, py = yn * (float)H;
        jp_vec3 ray = jp_camera_ray_dir_cam(&cam, px, py);
        float *m = meta_out + (size_t)q * JP_QUERY_META;
        jp_positional_encode(xn, yn, ray.x, ray.y, ray.z, m);
        m[JP_POS_FEATURES] = time_norm;
    }
}

void jp_pool_targets(const float *tok_latents, const float *xy_px,
                     const unsigned char *valid, int N, int D,
                     const jp_query_grid *grid, int W, int H,
                     float *target, unsigned char *mask) {
    int g = grid->g;
    int *count = calloc((size_t)grid->Q, sizeof(int));
    memset(target, 0, sizeof(float) * (size_t)grid->Q * D);
    memset(mask, 0, (size_t)grid->Q);
    if (!count) return;
    float cw = (float)W / (float)g, ch = (float)H / (float)g;
    for (int i = 0; i < N; i++) {
        if (!valid[i]) continue;
        int cx = (int)(xy_px[(size_t)i * 2 + 0] / cw);
        int cy = (int)(xy_px[(size_t)i * 2 + 1] / ch);
        if (cx < 0) cx = 0;
        if (cy < 0) cy = 0;
        if (cx >= g) cx = g - 1;
        if (cy >= g) cy = g - 1;
        int q = cy * g + cx;
        const float *z = tok_latents + (size_t)i * D;
        float *tq = target + (size_t)q * D;
        for (int d = 0; d < D; d++) tq[d] += z[d];
        count[q]++;
    }
    for (int q = 0; q < grid->Q; q++) {
        if (count[q] == 0) continue;
        mask[q] = 1;
        float *tq = target + (size_t)q * D;
        for (int d = 0; d < D; d++) tq[d] /= (float)count[q];
    }
    free(count);
}

void jp_run_xy_normalized(const jp_split_data *sd, int s, int t, float *xy_out) {
    const float *xy = jp_split_xy(sd, s, t);
    for (int i = 0; i < sd->N; i++) {
        xy_out[(size_t)i * 2 + 0] = xy[(size_t)i * 2 + 0] / (float)sd->W;
        xy_out[(size_t)i * 2 + 1] = xy[(size_t)i * 2 + 1] / (float)sd->H;
    }
}

int jp_run_pair_predict(jp_encoder *enc, jp_predictor *pred,
                        jp_encoder *teacher_enc,
                        const jp_split_data *sd, int s, int t_ctx, int t_tgt,
                        const jp_query_grid *grid, const jp_config *cfg,
                        const jp_dataset_params *dp, int D,
                        float *ctx_lat_out, float *pred_out,
                        float *target_out, unsigned char *mask_out) {
    int N = sd->N;
    int rc = 0;
    float *xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    float *meta = malloc(sizeof(float) * (size_t)grid->Q * JP_QUERY_META);
    float *ctx_scratch = NULL;
    float *ctx_lat = ctx_lat_out;
    if (!ctx_lat) {
        ctx_scratch = malloc(sizeof(float) * (size_t)N * D);
        ctx_lat = ctx_scratch;
    }
    if (!xy_norm || !meta || !ctx_lat) {
        free(xy_norm); free(meta); free(ctx_scratch);
        return -1;
    }
    jp_run_xy_normalized(sd, s, t_ctx, xy_norm);
    rc |= jp_encoder_forward(enc, jp_split_rgb(sd, s, t_ctx), xy_norm,
                             jp_split_ray(sd, s, t_ctx),
                             jp_split_valid(sd, s, t_ctx), N, ctx_lat);
    if (pred_out) {
        jp_query_grid_meta(grid, cfg, dp, t_tgt, meta);
        rc |= jp_predictor_forward(pred, ctx_lat, jp_split_valid(sd, s, t_ctx),
                                   N, meta, grid->Q, pred_out);
    }
    if (target_out) {
        float *tgt_lat = malloc(sizeof(float) * (size_t)N * D);
        if (!tgt_lat) {
            rc = -1;
        } else {
            jp_run_xy_normalized(sd, s, t_tgt, xy_norm);
            rc |= jp_encoder_forward(teacher_enc, jp_split_rgb(sd, s, t_tgt),
                                     xy_norm, jp_split_ray(sd, s, t_tgt),
                                     jp_split_valid(sd, s, t_tgt), N, tgt_lat);
            jp_pool_targets(tgt_lat, jp_split_xy(sd, s, t_tgt),
                            jp_split_valid(sd, s, t_tgt), N, D, grid,
                            sd->W, sd->H, target_out, mask_out);
            free(tgt_lat);
        }
    }
    free(xy_norm);
    free(meta);
    free(ctx_scratch);
    return rc;
}

/* ---------------- checkpoint ---------------- */
static int wr(FILE *f, const void *p, size_t n) {
    return (n == 0 || fwrite(p, 1, n, f) == n) ? 0 : -1;
}
static int rd(FILE *f, void *p, size_t n) {
    return (n == 0 || fread(p, 1, n, f) == n) ? 0 : -1;
}
static float *rd_alloc(FILE *f, long n, int *ok) {
    if (n <= 0) return NULL;
    float *a = malloc(sizeof(float) * (size_t)n);
    if (!a || rd(f, a, sizeof(float) * (size_t)n) != 0) {
        free(a);
        *ok = 0;
        return NULL;
    }
    return a;
}

int jp_checkpoint_save(const char *path, const jp_checkpoint *ck) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int rc = 0;
    uint32_t version = 1;
    uint32_t flags = 0;
    if (ck->pred_n > 0) flags |= 1u;
    if (ck->has_optim) flags |= 2u;
    if (ck->constant) flags |= 4u;
    rc |= wr(f, "JCK1", 4);
    rc |= wr(f, &version, 4);
    rc |= wr(f, &flags, 4);
    rc |= wr(f, ck->arm, 8);
    rc |= wr(f, &ck->training_seed, 8);
    int64_t step = (int64_t)ck->step;
    rc |= wr(f, &step, 8);
    int32_t dm = ck->d_model, nq = ck->n_queries;
    rc |= wr(f, &dm, 4);
    rc |= wr(f, &nq, 4);
    int64_t en = ck->enc_n, pn = ck->pred_n;
    rc |= wr(f, &en, 8);
    rc |= wr(f, &pn, 8);
    rc |= wr(f, ck->enc_w, sizeof(float) * (size_t)ck->enc_n);
    if (ck->pred_n > 0) rc |= wr(f, ck->pred_w, sizeof(float) * (size_t)ck->pred_n);
    rc |= wr(f, ck->teacher_w, sizeof(float) * (size_t)ck->enc_n);
    if (ck->has_optim) {
        rc |= wr(f, ck->enc_m, sizeof(float) * (size_t)ck->enc_n);
        rc |= wr(f, ck->enc_v, sizeof(float) * (size_t)ck->enc_n);
        if (ck->pred_n > 0) {
            rc |= wr(f, ck->pred_m, sizeof(float) * (size_t)ck->pred_n);
            rc |= wr(f, ck->pred_v, sizeof(float) * (size_t)ck->pred_n);
        }
    }
    if (ck->constant) rc |= wr(f, ck->constant, sizeof(float) * (size_t)ck->d_model);
    rc |= wr(f, ck->rng_state, 32);
    int64_t so = (int64_t)ck->sampler_offset;
    rc |= wr(f, &so, 8);
    fclose(f);
    return rc;
}

int jp_checkpoint_load(const char *path, jp_checkpoint *ck) {
    memset(ck, 0, sizeof *ck);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int ok = 1;
    char magic[4];
    uint32_t version = 0, flags = 0;
    ok &= rd(f, magic, 4) == 0 && memcmp(magic, "JCK1", 4) == 0;
    ok &= rd(f, &version, 4) == 0 && version == 1;
    ok &= rd(f, &flags, 4) == 0;
    ok &= rd(f, ck->arm, 8) == 0;
    ck->arm[7] = '\0';
    ok &= rd(f, &ck->training_seed, 8) == 0;
    int64_t step = 0;
    ok &= rd(f, &step, 8) == 0;
    ck->step = (long)step;
    int32_t dm = 0, nq = 0;
    ok &= rd(f, &dm, 4) == 0;
    ok &= rd(f, &nq, 4) == 0;
    ck->d_model = dm;
    ck->n_queries = nq;
    int64_t en = 0, pn = 0;
    ok &= rd(f, &en, 8) == 0;
    ok &= rd(f, &pn, 8) == 0;
    ck->enc_n = (long)en;
    ck->pred_n = (long)pn;
    if (!ok || en <= 0 || pn < 0) { fclose(f); return -1; }
    ck->enc_w = rd_alloc(f, ck->enc_n, &ok);
    if (flags & 1u) ck->pred_w = rd_alloc(f, ck->pred_n, &ok);
    ck->teacher_w = rd_alloc(f, ck->enc_n, &ok);
    ck->has_optim = (flags & 2u) ? 1 : 0;
    if (ck->has_optim) {
        ck->enc_m = rd_alloc(f, ck->enc_n, &ok);
        ck->enc_v = rd_alloc(f, ck->enc_n, &ok);
        if (flags & 1u) {
            ck->pred_m = rd_alloc(f, ck->pred_n, &ok);
            ck->pred_v = rd_alloc(f, ck->pred_n, &ok);
        }
    }
    if (flags & 4u) ck->constant = rd_alloc(f, ck->d_model, &ok);
    ok &= rd(f, ck->rng_state, 32) == 0;
    int64_t so = 0;
    ok &= rd(f, &so, 8) == 0;
    ck->sampler_offset = (long)so;
    fclose(f);
    if (!ok) { jp_checkpoint_free(ck); return -1; }
    return 0;
}

void jp_checkpoint_free(jp_checkpoint *ck) {
    free(ck->enc_w); free(ck->pred_w); free(ck->teacher_w);
    free(ck->enc_m); free(ck->enc_v); free(ck->pred_m); free(ck->pred_v);
    free(ck->constant);
    memset(ck, 0, sizeof *ck);
}
