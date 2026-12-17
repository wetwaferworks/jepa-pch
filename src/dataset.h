/* dataset.h ... dataset generation and on-disk formats (brief
 * section 4 and 11). Splits are partitioned by scene seed blocks
 * BEFORE any rendering: split bases are scene_split_seed + split *
 * 1000003, and family = seed / 100000, so scene families are
 * disjoint across splits by construction.
 *
 * Per scene, two artifacts are written under
 *   <out>/<split>/scene_%06d/
 *     input/packet.bin   encoder side ONLY (format below)
 *     input/frame_0.ppm  human evidence render (frame 0)
 *     eval/truth.bin     evaluation side ONLY (format below)
 *     eval/scene.json    exact scene state (sorted keys)
 *
 * packet.bin ("JPK1"): u32 magic, u32 version, u32 T, u32 H, u32 W,
 * u32 field_flags, then the flagged arrays in flag order:
 *   bit0 RGB   f32 [T][3][H][W] in [0,1]
 *   bit1 K     f32 [T][9]  (fx,0,cx, 0,fy,cy, 0,0,1 per frame)
 *   bit2 POSE  f32 [T][16] (R row major + translation, 4x4)
 *   bit3 TIME  f32 [T]     normalized frame time in [0,1]
 * Bits 8 (DEPTH), 9 (IDS) and 10 (STATE) are reserved for ground
 * truth and are NEVER set in a packet; the leakage test parses the
 * header and asserts exactly that.
 *
 * truth.bin ("JGT1"): u32 magic, u32 version, u32 T, u32 H, u32 W,
 * then depth f32 [T][H][W], then ids u8 [T][H][W].
 *
 * The dataset manifest (manifest.json at <out>) records, with sorted
 * keys, the config hash, generator version, and per-scene seed,
 * family and SHA-256 of packet and truth files. "splits" is an
 * array of {name, scenes} objects (split names in enum order are
 * not sorted, so they cannot be object keys under the writer's
 * sorted-key rule). */
#ifndef JEPA_DATASET_H
#define JEPA_DATASET_H

#include <stdint.h>
#include "config.h"

#define JP_PKT_FLAG_RGB   (1u << 0)
#define JP_PKT_FLAG_K     (1u << 1)
#define JP_PKT_FLAG_POSE  (1u << 2)
#define JP_PKT_FLAG_TIME  (1u << 3)
#define JP_PKT_FLAG_DEPTH (1u << 8)
#define JP_PKT_FLAG_IDS   (1u << 9)
#define JP_PKT_FLAG_STATE (1u << 10)
#define JP_PKT_INPUT_FLAGS (JP_PKT_FLAG_RGB | JP_PKT_FLAG_K | JP_PKT_FLAG_POSE | JP_PKT_FLAG_TIME)

enum { JP_SPLIT_TRAIN = 0, JP_SPLIT_VAL = 1, JP_SPLIT_TEST = 2 };
extern const char *const JP_SPLIT_NAMES[3];

typedef struct {
    int      width, height, frames;
    float    fov_deg;
    uint64_t scene_split_seed;
    int      split_counts[3];
} jp_dataset_params;

void jp_dataset_params_from_config(jp_dataset_params *dp, const jp_config *cfg);
/* Scene seed for (split, index); splits own disjoint seed blocks. */
uint64_t jp_dataset_scene_seed(const jp_dataset_params *dp, int split, int index);
/* Generate the full dataset into out_dir. Returns 0 on success. */
int jp_dataset_generate(const jp_dataset_params *dp, const char *config_path,
                        const char *out_dir);

#endif /* JEPA_DATASET_H */
