#include "dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "camera.h"
#include "imageio.h"
#include "jsonw.h"
#include "render.h"
#include "scene.h"
#include "sha256.h"

const char *const JP_SPLIT_NAMES[3] = { "train", "val", "test" };

void jp_dataset_params_from_config(jp_dataset_params *dp, const jp_config *cfg) {
    dp->width = jp_config_get_int(cfg, "width", 64);
    dp->height = jp_config_get_int(cfg, "height", 64);
    dp->frames = jp_config_get_int(cfg, "frames", 8);
    dp->fov_deg = (float)jp_config_get_double(cfg, "fov_deg", 60.0);
    dp->scene_split_seed = (uint64_t)strtoull(
        jp_config_get(cfg, "scene_split_seed", "20261216"), NULL, 10);
    dp->split_counts[JP_SPLIT_TRAIN] = jp_config_get_int(cfg, "train_scenes", 64);
    dp->split_counts[JP_SPLIT_VAL] = jp_config_get_int(cfg, "val_scenes", 16);
    dp->split_counts[JP_SPLIT_TEST] = jp_config_get_int(cfg, "test_scenes", 16);
}

uint64_t jp_dataset_scene_seed(const jp_dataset_params *dp, int split, int index) {
    return dp->scene_split_seed + (uint64_t)split * 1000003ull + (uint64_t)index;
}

static int mkdir_p(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0775);
            *p = '/';
        }
    }
    return mkdir(tmp, 0775) == 0 || 1; /* final component: tolerate EEXIST */
}

static void write_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }

/* Scene state as JSON with sorted keys (evaluation side only). */
static int write_scene_json(const char *path, const jp_scene *sc) {
    jp_jw w;
    jp_jw_init(&w);
    jp_jw_obj_begin(&w);
    jp_jw_key_arr_begin(&w, "bg_horizon");
    jp_jw_double(&w, sc->bg_horizon.x); jp_jw_double(&w, sc->bg_horizon.y); jp_jw_double(&w, sc->bg_horizon.z);
    jp_jw_arr_end(&w);
    jp_jw_key_arr_begin(&w, "bg_zenith");
    jp_jw_double(&w, sc->bg_zenith.x); jp_jw_double(&w, sc->bg_zenith.y); jp_jw_double(&w, sc->bg_zenith.z);
    jp_jw_arr_end(&w);
    jp_jw_key_int(&w, "family", sc->family);
    jp_jw_key_str(&w, "generator_version", JP_GENERATOR_VERSION);
    jp_jw_key_arr_begin(&w, "ground_color");
    jp_jw_double(&w, sc->ground_color.x); jp_jw_double(&w, sc->ground_color.y); jp_jw_double(&w, sc->ground_color.z);
    jp_jw_arr_end(&w);
    jp_jw_key_double(&w, "ground_y", sc->ground_y);
    jp_jw_key_arr_begin(&w, "light_dir");
    jp_jw_double(&w, sc->light_dir.x); jp_jw_double(&w, sc->light_dir.y); jp_jw_double(&w, sc->light_dir.z);
    jp_jw_arr_end(&w);
    jp_jw_key_arr_begin(&w, "objects");
    for (int i = 0; i < sc->n_objects; i++) {
        const jp_object *o = &sc->objects[i];
        jp_jw_obj_begin(&w);
        jp_jw_key_arr_begin(&w, "center");
        jp_jw_double(&w, o->center.x); jp_jw_double(&w, o->center.y); jp_jw_double(&w, o->center.z);
        jp_jw_arr_end(&w);
        jp_jw_key_arr_begin(&w, "color");
        jp_jw_double(&w, o->color.x); jp_jw_double(&w, o->color.y); jp_jw_double(&w, o->color.z);
        jp_jw_arr_end(&w);
        jp_jw_key_arr_begin(&w, "half");
        jp_jw_double(&w, o->half.x); jp_jw_double(&w, o->half.y); jp_jw_double(&w, o->half.z);
        jp_jw_arr_end(&w);
        jp_jw_key_int(&w, "id", i + 1);
        jp_jw_key_double(&w, "radius", o->radius);
        jp_jw_key_str(&w, "type", o->type == JP_OBJ_SPHERE ? "sphere" : "box");
        jp_jw_key_arr_begin(&w, "velocity");
        jp_jw_double(&w, o->velocity.x); jp_jw_double(&w, o->velocity.y); jp_jw_double(&w, o->velocity.z);
        jp_jw_arr_end(&w);
        jp_jw_obj_end(&w);
    }
    jp_jw_arr_end(&w);
    jp_jw_key_int(&w, "seed", (long long)sc->seed);
    jp_jw_obj_end(&w);
    if (w.error) { jp_jw_free(&w); return -1; }
    FILE *f = fopen(path, "wb");
    if (!f) { jp_jw_free(&w); return -1; }
    fwrite(w.buf, 1, w.len, f);
    fputc('\n', f);
    fclose(f);
    jp_jw_free(&w);
    return 0;
}

int jp_dataset_generate(const jp_dataset_params *dp, const char *config_path,
                        const char *out_dir) {
    char config_hash[65] = "";
    if (config_path) jp_sha256_file_hex(config_path, config_hash);

    /* Per-split manifest fragments are accumulated in memory. */
    jp_jw mw;
    jp_jw_init(&mw);
    jp_jw_obj_begin(&mw);
    jp_jw_key_str(&mw, "config_sha256", config_hash);
    jp_jw_key_str(&mw, "generator_version", JP_GENERATOR_VERSION);
    jp_jw_key_str(&mw, "project", "JEPA-PCH");
    jp_jw_key_int(&mw, "scene_split_seed", (long long)dp->scene_split_seed);
    jp_jw_key_int(&mw, "schema_version", 1);
    /* "splits" is an array, not an object keyed by split name: the
     * JSON writer enforces sorted keys inside objects, and the split
     * names in enum order (train, val, test) are not sorted. Each
     * array element is {name, scenes} with sorted keys. */
    jp_jw_key_arr_begin(&mw, "splits");

    int W = dp->width, H = dp->height, T = dp->frames;
    for (int split = 0; split < 3; split++) {
        jp_jw_obj_begin(&mw);
        jp_jw_key_str(&mw, "name", JP_SPLIT_NAMES[split]);
        jp_jw_key_arr_begin(&mw, "scenes");
        for (int idx = 0; idx < dp->split_counts[split]; idx++) {
            uint64_t seed = jp_dataset_scene_seed(dp, split, idx);
            jp_scene sc;
            jp_scene_generate(&sc, seed);

            char scene_dir[1024], sub[1200];
            snprintf(scene_dir, sizeof scene_dir, "%s/%s/scene_%06d",
                     out_dir, JP_SPLIT_NAMES[split], idx);
            snprintf(sub, sizeof sub, "%s/input", scene_dir);
            mkdir_p(sub);
            snprintf(sub, sizeof sub, "%s/eval", scene_dir);
            mkdir_p(sub);

            /* Render the sequence once; write both sides from it. */
            char pkt_path[1200], trt_path[1200], ppm_path[1200], json_path[1200];
            snprintf(pkt_path, sizeof pkt_path, "%s/input/packet.bin", scene_dir);
            snprintf(trt_path, sizeof trt_path, "%s/eval/truth.bin", scene_dir);
            snprintf(ppm_path, sizeof ppm_path, "%s/input/frame_0.ppm", scene_dir);
            snprintf(json_path, sizeof json_path, "%s/eval/scene.json", scene_dir);

            /* The sequence is buffered in memory, then both files
             * are written in their fixed layouts. */
            FILE *pf, *tf;
            size_t npx = (size_t)W * (size_t)H;
            float *rgb_all = malloc(sizeof(float) * 3u * npx * (size_t)T);
            float *dep_all = malloc(sizeof(float) * npx * (size_t)T);
            unsigned char *id_all = malloc(npx * (size_t)T);
            float *K_all = malloc(sizeof(float) * 9u * (size_t)T);
            float *pose_all = malloc(sizeof(float) * 16u * (size_t)T);
            if (!rgb_all || !dep_all || !id_all || !K_all || !pose_all) {
                free(rgb_all); free(dep_all); free(id_all); free(K_all); free(pose_all);
                jp_jw_free(&mw);
                return -1;
            }
            jp_frame fr;
            if (jp_frame_alloc(&fr, W, H) != 0) {
                free(rgb_all); free(dep_all); free(id_all); free(K_all); free(pose_all);
                jp_jw_free(&mw);
                return -1;
            }
            for (int t = 0; t < T; t++) {
                jp_camera cam;
                jp_camera_init(&cam, W, H, dp->fov_deg);
                jp_camera_trajectory(&cam, t);
                jp_render(&sc, &cam, t, &fr);
                memcpy(rgb_all + (size_t)t * 3u * npx, fr.rgb, sizeof(float) * 3u * npx);
                memcpy(dep_all + (size_t)t * npx, fr.depth, sizeof(float) * npx);
                memcpy(id_all + (size_t)t * npx, fr.ids, npx);
                float *K = K_all + (size_t)t * 9u;
                K[0] = cam.fx; K[1] = 0; K[2] = cam.cx;
                K[3] = 0; K[4] = cam.fy; K[5] = cam.cy;
                K[6] = 0; K[7] = 0; K[8] = 1;
                float *P = pose_all + (size_t)t * 16u;
                P[0] = cam.R[0]; P[1] = cam.R[1]; P[2] = cam.R[2]; P[3] = cam.t.x;
                P[4] = cam.R[3]; P[5] = cam.R[4]; P[6] = cam.R[5]; P[7] = cam.t.y;
                P[8] = cam.R[6]; P[9] = cam.R[7]; P[10] = cam.R[8]; P[11] = cam.t.z;
                P[12] = 0; P[13] = 0; P[14] = 0; P[15] = 1;
                if (t == 0) jp_write_ppm_planar(ppm_path, fr.rgb, W, H);
            }
            jp_frame_free(&fr);

            pf = fopen(pkt_path, "wb");
            write_u32(pf, 0x4A504B31u); /* "JPK1" */
            write_u32(pf, 1u);
            write_u32(pf, (uint32_t)T);
            write_u32(pf, (uint32_t)H);
            write_u32(pf, (uint32_t)W);
            write_u32(pf, JP_PKT_INPUT_FLAGS);
            fwrite(rgb_all, sizeof(float), 3u * npx * (size_t)T, pf);
            fwrite(K_all, sizeof(float), 9u * (size_t)T, pf);
            fwrite(pose_all, sizeof(float), 16u * (size_t)T, pf);
            {
                float *times = malloc(sizeof(float) * (size_t)T);
                for (int t = 0; t < T; t++) times[t] = T > 1 ? (float)t / (float)(T - 1) : 0.0f;
                fwrite(times, sizeof(float), (size_t)T, pf);
                free(times);
            }
            fclose(pf);

            tf = fopen(trt_path, "wb");
            write_u32(tf, 0x4A475431u); /* "JGT1" */
            write_u32(tf, 1u);
            write_u32(tf, (uint32_t)T);
            write_u32(tf, (uint32_t)H);
            write_u32(tf, (uint32_t)W);
            fwrite(dep_all, sizeof(float), npx * (size_t)T, tf);
            fwrite(id_all, 1, npx * (size_t)T, tf);
            fclose(tf);

            free(rgb_all); free(dep_all); free(id_all); free(K_all); free(pose_all);

            if (write_scene_json(json_path, &sc) != 0) {
                jp_jw_free(&mw);
                return -1;
            }

            char pkt_hash[65], trt_hash[65];
            jp_sha256_file_hex(pkt_path, pkt_hash);
            jp_sha256_file_hex(trt_path, trt_hash);

            char scene_id[64];
            snprintf(scene_id, sizeof scene_id, "%s-%06d", JP_SPLIT_NAMES[split], idx);
            jp_jw_obj_begin(&mw);
            jp_jw_key_int(&mw, "family", sc.family);
            jp_jw_key_str(&mw, "packet_sha256", pkt_hash);
            jp_jw_key_str(&mw, "scene_id", scene_id);
            jp_jw_key_int(&mw, "seed", (long long)seed);
            jp_jw_key_str(&mw, "truth_sha256", trt_hash);
            jp_jw_obj_end(&mw);
        }
        jp_jw_arr_end(&mw);
        jp_jw_obj_end(&mw);
    }
    jp_jw_arr_end(&mw);
    jp_jw_obj_end(&mw);
    if (mw.error) { jp_jw_free(&mw); return -1; }

    char mpath[1200];
    snprintf(mpath, sizeof mpath, "%s/manifest.json", out_dir);
    mkdir_p(out_dir);
    FILE *mf = fopen(mpath, "wb");
    if (!mf) { jp_jw_free(&mw); return -1; }
    fwrite(mw.buf, 1, mw.len, mf);
    fputc('\n', mf);
    fclose(mf);
    jp_jw_free(&mw);
    return 0;
}
