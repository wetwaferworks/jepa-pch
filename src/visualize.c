#include "visualize.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "camera.h"
#include "dataset.h"
#include "imageio.h"
#include "render.h"
#include "retina.h"
#include "scene.h"
#include "types.h"

static void mkdir_if(const char *path) {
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
}

/* Coverage: a pixel counts as covered when its center lies within
 * the ellipse of some valid token footprint (semi-axes = half the
 * radial/angular extents, approximated axis-aligned using the
 * token's radial direction). Returns covered pixel count and fills
 * cov (H*W floats in {0,1}) if non-NULL. */
static int coverage_count(const jp_retina_output *o, const jp_retina_params *p,
                          int W, int H, float *cov) {
    if (cov) memset(cov, 0, sizeof(float) * (size_t)W * (size_t)H);
    int count = 0;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            float px = x + 0.5f, py = y + 0.5f;
            int covered = 0;
            for (int t = 0; t < o->N && !covered; t++) {
                if (!o->valid[t]) continue;
                float cx = o->sample_xy[t * 2], cy = o->sample_xy[t * 2 + 1];
                float dx = px - cx, dy = py - cy;
                float dxg = o->sample_xy[t * 2] - p->gx, dyg = o->sample_xy[t * 2 + 1] - p->gy;
                float r = sqrtf(dxg * dxg + dyg * dyg);
                float rx = r > 1e-9f ? dxg / r : 1.0f;
                float ry = r > 1e-9f ? dyg / r : 0.0f;
                float lr = dx * rx + dy * ry;
                float lt = -dx * ry + dy * rx;
                float hr = o->footprint[t * 2] * 0.5f + 0.5f;
                float ht = o->footprint[t * 2 + 1] * 0.5f + 0.5f;
                if ((lr * lr) / (hr * hr) + (lt * lt) / (ht * ht) <= 1.0f) covered = 1;
            }
            if (cov) cov[(size_t)y * W + x] = covered ? 1.0f : 0.0f;
            count += covered;
        }
    }
    return count;
}

int jp_visualize_run(const jp_config *cfg, const char *out_dir) {
    int W = jp_config_get_int(cfg, "width", 64);
    int H = jp_config_get_int(cfg, "height", 64);
    float fov = (float)jp_config_get_double(cfg, "fov_deg", 60.0);
    uint64_t split_seed = (uint64_t)strtoull(
        jp_config_get(cfg, "scene_split_seed", "20261216"), NULL, 10);

    jp_retina_params rp;
    rp.Nr = jp_config_get_int(cfg, "retina_nr", 8);
    rp.Na = jp_config_get_int(cfg, "retina_na", 16);
    rp.gamma = (float)jp_config_get_double(cfg, "retina_gamma", 2.0);
    rp.R = (float)jp_config_get_double(cfg, "retina_radius", 30.0);
    rp.gx = (float)jp_config_get_double(cfg, "gaze_x", W * 0.5);
    rp.gy = (float)jp_config_get_double(cfg, "gaze_y", H * 0.5);
    rp.taps = jp_config_get_int(cfg, "retina_taps", 3);

    mkdir_if(out_dir);

    jp_scene sc;
    jp_scene_generate(&sc, split_seed); /* first train scene */
    jp_camera cam;
    jp_camera_init(&cam, W, H, fov);
    jp_camera_trajectory(&cam, 0);
    jp_frame fr;
    if (jp_frame_alloc(&fr, W, H) != 0) return -1;
    jp_render(&sc, &cam, 0, &fr);

    char path[1100];
    snprintf(path, sizeof path, "%s/scene_frame0.ppm", out_dir);
    jp_write_ppm_planar(path, fr.rgb, W, H);

    float *gray = malloc(sizeof(float) * (size_t)W * (size_t)H);
    if (!gray) { jp_frame_free(&fr); return -1; }
    for (int i = 0; i < W * H; i++) {
        float d = fr.depth[i];
        gray[i] = d >= JP_FAR_PLANE ? 0.0f : 1.0f - (d - JP_NEAR_PLANE) / (10.0f - JP_NEAR_PLANE);
        if (gray[i] < 0.0f) gray[i] = 0.0f;
    }
    snprintf(path, sizeof path, "%s/scene_depth.pgm", out_dir);
    jp_write_pgm(path, gray, W, H);
    for (int i = 0; i < W * H; i++) gray[i] = fr.ids[i] == JP_ID_BACKGROUND ? 0.0f
                                       : fr.ids[i] == JP_ID_GROUND ? 0.35f
                                       : 0.45f + 0.11f * (float)fr.ids[i];
    snprintf(path, sizeof path, "%s/scene_ids.pgm", out_dir);
    jp_write_pgm(path, gray, W, H);

    char stats_path[1100];
    snprintf(stats_path, sizeof stats_path, "%s/stats.txt", out_dir);
    FILE *sf = fopen(stats_path, "w");
    if (!sf) { free(gray); jp_frame_free(&fr); return -1; }
    fprintf(sf, "JEPA-PCH retina visualization (smoke config)\n");
    fprintf(sf, "scene seed %llu, frame 0, image %dx%d, fov %.1f deg\n",
            (unsigned long long)split_seed, W, H, (double)fov);
    fprintf(sf, "retina: Nr %d, Na %d, R %.1f px, gamma %.2f, gaze (%.1f, %.1f), taps %d\n",
            rp.Nr, rp.Na, (double)rp.R, (double)rp.gamma, (double)rp.gx, (double)rp.gy, rp.taps);

    const jp_retina_mode modes[4] = {
        JP_RETINA_UNIFORM, JP_RETINA_RADIAL, JP_RETINA_SPIRAL_CW, JP_RETINA_SPIRAL_CCW
    };
    float *cov = malloc(sizeof(float) * (size_t)W * (size_t)H);
    float *view = malloc(sizeof(float) * 3u * (size_t)W * (size_t)H);
    float *mask = malloc(sizeof(float) * (size_t)W * (size_t)H);
    if (!cov || !view || !mask) {
        fclose(sf);
        free(gray); free(cov); free(view); free(mask);
        jp_frame_free(&fr);
        return -1;
    }
    for (int m = 0; m < 4; m++) {
        jp_retina_output out;
        if (jp_retina_sample(fr.rgb, W, H, &cam, &rp, modes[m], &out) != 0) {
            fclose(sf);
            free(gray); free(cov); free(view); free(mask);
            jp_frame_free(&fr);
            return -1;
        }
        const char *name = jp_retina_mode_name(modes[m]);
        int covered = coverage_count(&out, &rp, W, H, cov);
        /* Retina view: black background, tokens as filled disks of
         * radius ~ half the smaller footprint extent. */
        memset(view, 0, sizeof(float) * 3u * (size_t)W * (size_t)H);
        memset(mask, 0, sizeof(float) * (size_t)W * (size_t)H);
        for (int t = 0; t < out.N; t++) {
            if (!out.valid[t]) continue;
            float cx = out.sample_xy[t * 2], cy = out.sample_xy[t * 2 + 1];
            float rad = 0.5f * (out.footprint[t * 2] < out.footprint[t * 2 + 1]
                                ? out.footprint[t * 2] : out.footprint[t * 2 + 1]);
            if (rad < 1.0f) rad = 1.0f;
            int x0 = (int)(cx - rad), x1 = (int)(cx + rad);
            int y0 = (int)(cy - rad), y1 = (int)(cy + rad);
            for (int y = y0; y <= y1; y++) {
                if (y < 0 || y >= H) continue;
                for (int x = x0; x <= x1; x++) {
                    if (x < 0 || x >= W) continue;
                    float dx = x + 0.5f - cx, dy = y + 0.5f - cy;
                    if (dx * dx + dy * dy > rad * rad) continue;
                    size_t pix = (size_t)y * (size_t)W + (size_t)x;
                    view[pix * 3] = out.rgb[t * 3];
                    view[pix * 3 + 1] = out.rgb[t * 3 + 1];
                    view[pix * 3 + 2] = out.rgb[t * 3 + 2];
                }
            }
            int mx = (int)cx, my = (int)cy;
            if (mx >= 0 && mx < W && my >= 0 && my < H) mask[(size_t)my * W + mx] = 1.0f;
        }
        snprintf(path, sizeof path, "%s/retina_view_%s.ppm", out_dir, name);
        jp_write_ppm(path, view, W, H);
        snprintf(path, sizeof path, "%s/coverage_%s.pgm", out_dir, name);
        jp_write_pgm(path, cov, W, H);
        snprintf(path, sizeof path, "%s/mask_%s.pgm", out_dir, name);
        jp_write_pgm(path, mask, W, H);
        fprintf(sf, "mode %-10s tokens %4d valid %4d pixel_reads %6ld coverage %5.1f%% of image\n",
                name, out.N, out.n_valid, out.pixel_reads,
                100.0 * (double)covered / (double)(W * H));
        jp_retina_output_free(&out);
    }

    /* Complementary split coverage: L and R painted in one image. */
    {
        jp_retina_output L, R;
        if (jp_retina_sample_split(fr.rgb, W, H, &cam, &rp, &L, &R) == 0) {
            memset(view, 0, sizeof(float) * 3u * (size_t)W * (size_t)H);
            const jp_retina_output *halves[2] = { &L, &R };
            for (int h = 0; h < 2; h++) {
                const jp_retina_output *o = halves[h];
                for (int t = 0; t < o->N; t++) {
                    if (!o->valid[t]) continue;
                    int mx = (int)o->sample_xy[t * 2], my = (int)o->sample_xy[t * 2 + 1];
                    if (mx < 0 || mx >= W || my < 0 || my >= H) continue;
                    size_t pix = (size_t)my * (size_t)W + (size_t)mx;
                    view[pix * 3]     = h == 0 ? 1.0f : 0.2f;
                    view[pix * 3 + 1] = 0.2f;
                    view[pix * 3 + 2] = h == 0 ? 0.2f : 1.0f;
                }
            }
            snprintf(path, sizeof path, "%s/split_map.ppm", out_dir);
            jp_write_ppm(path, view, W, H);
            fprintf(sf, "mode %-10s tokens %4d (L %d + R %d) valid %4d (L %d + R %d) pixel_reads %6ld\n",
                    "split", L.N + R.N, L.N, R.N, L.n_valid + R.n_valid,
                    L.n_valid, R.n_valid, L.pixel_reads + R.pixel_reads);
            jp_retina_output_free(&L);
            jp_retina_output_free(&R);
        }
    }

    fclose(sf);
    free(gray); free(cov); free(view); free(mask);
    jp_frame_free(&fr);
    return 0;
}
