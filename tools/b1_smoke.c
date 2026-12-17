/* b1_smoke.c ... B0/B1 learning smoke (stretch item of the G1 gate).
 *
 * This is NOT the G2 trainer: src/train.h and the CLI train
 * subcommand stay NOT RUN until G2. This program is a bounded
 * plumbing-and-learning check on the smoke split, per the brief's
 * arm definitions (section 2) and pilot defaults (section 6.1):
 *
 *   B0  constant/mean predictor: predicts the per-dimension mean of
 *       the target embeddings; its loss is the target variance.
 *   B1  single-hemisphere JEPA smoke: a tiny encoder (per-token
 *       linear + tanh, mean pool over valid tokens) and a small MLP
 *       predictor, trained to predict the NEXT frame's embedding
 *       from the current frame's, against an EMA target encoder
 *       (tau 0.99, stop-gradient). AdamW lr 3e-4, weight decay 0.05
 *       (matrices only), gradient clip 1.0.
 *
 * Inputs are the real sensor path: scenes of the smoke train/val
 * splits are generated from their split seeds, rendered, and
 * sampled by the radial retina (gaze at image center). Token
 * features are [r, g, b, x/W, y/H] over valid tokens only.
 *
 * Diagnostics: the B0 constant-predictor loss (target variance)
 * is measured twice, against the INITIAL target encoder (the
 * yardstick as training starts) and against the FINAL EMA target
 * encoder (the targets drift as the online encoder trains, so
 * both numbers are reported). A shuffled-pair control (context
 * from one scene, target from the next scene) tests temporal
 * specificity: a model that only shrank its embeddings scores the
 * same on shuffled pairs, a model that learned scene dynamics
 * scores much worse on them.
 *
 * PASS criteria (printed, exit code follows): all losses finite,
 * final train loss below the initial loss and below B0 measured
 * at init, shuffled-pair loss at least 1.5x the true-pair loss,
 * and target embeddings not collapsed (mean per-dimension std
 * above 1e-3, no dead dimensions).
 * Deterministic: fixed init seed, fixed scene order. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "types.h"
#include "config.h"
#include "dataset.h"
#include "scene.h"
#include "camera.h"
#include "render.h"
#include "retina.h"
#include "rng.h"

#define D      32   /* embedding width */
#define HID    64   /* predictor hidden width */
#define FIN    5    /* token feature width: rgb + xy */
#define MAXTOK 256  /* radial retina on smoke config: 129 */
#define TAU    0.99f
#define B1_SEED 777ull
/* Step budget: 300 steps were measured first and were NOT enough
 * (train loss 0.000425 vs B0 0.000368 at step 300, still falling;
 * gradients verified correct by finite differences). The target
 * embeddings live at std ~0.018 while the random predictor starts
 * at output std ~0.28, so most early steps only learn the output
 * scale. 2000 steps reach a clear verdict; the printed trajectory
 * shows the whole curve, including the sub-B0 crossing. */
#define STEPS  2000

typedef struct {
    float We[D * FIN], be[D];
    float W1[HID * D], b1[HID];
    float W2[D * HID], b2[D];
    float tWe[D * FIN], tbe[D];          /* EMA target encoder */
    float mWe[D * FIN], vWe[D * FIN];    /* AdamW state */
    float mbe[D], vbe[D];
    float mW1[HID * D], vW1[HID * D];
    float mb1[HID], vb1[HID];
    float mW2[D * HID], vW2[D * HID];
    float mb2[D], vb2[D];
    long  step;
} model;

typedef struct {
    float gWe[D * FIN], gbe[D];
    float gW1[HID * D], gb1[HID];
    float gW2[D * HID], gb2[D];
} grads;

/* Per-split precomputed token features. */
typedef struct {
    int    n_scenes, T;
    float *feat;    /* [scene][frame][MAXTOK][FIN], valid tokens compacted */
    int   *ntok;    /* [scene][frame] */
} split_data;

static void encode(const float *We, const float *be, const float *feat,
                   int n, float *z) {
    for (int d = 0; d < D; d++) z[d] = 0.0f;
    for (int i = 0; i < n; i++) {
        const float *x = feat + (size_t)i * FIN;
        for (int d = 0; d < D; d++) {
            float a = be[d];
            for (int k = 0; k < FIN; k++) a += We[d * FIN + k] * x[k];
            z[d] += tanhf(a);
        }
    }
    for (int d = 0; d < D; d++) z[d] /= (float)n;
}

static void predict_fwd(const model *mo, const float *z, float *g, float *p) {
    for (int h = 0; h < HID; h++) {
        float u = mo->b1[h];
        for (int d = 0; d < D; d++) u += mo->W1[h * D + d] * z[d];
        g[h] = tanhf(u);
    }
    for (int d = 0; d < D; d++) {
        float s = mo->b2[d];
        for (int h = 0; h < HID; h++) s += mo->W2[d * HID + h] * g[h];
        p[d] = s;
    }
}

/* One (frame t -> t+1) pair: returns the loss; if gr is non-NULL,
 * accumulates gradients of the loss into gr. */
static float pair_loss_grad(const model *mo, const float *ft, int nt,
                            const float *ft1, int nt1, grads *gr) {
    float z[D], zt[D], g[HID], p[D];
    encode(mo->We, mo->be, ft, nt, z);
    encode(mo->tWe, mo->tbe, ft1, nt1, zt);
    predict_fwd(mo, z, g, p);
    float loss = 0.0f;
    for (int d = 0; d < D; d++) {
        float e = p[d] - zt[d];
        loss += e * e;
    }
    loss /= (float)D;
    if (!gr) return loss;

    float dp[D], dz[D];
    for (int d = 0; d < D; d++) dp[d] = 2.0f * (p[d] - zt[d]) / (float)D;
    float dg[HID], du[HID];
    for (int h = 0; h < HID; h++) dg[h] = 0.0f;
    for (int d = 0; d < D; d++) {
        gr->gb2[d] += dp[d];
        for (int h = 0; h < HID; h++) {
            gr->gW2[d * HID + h] += dp[d] * g[h];
            dg[h] += mo->W2[d * HID + h] * dp[d];
        }
    }
    for (int d = 0; d < D; d++) dz[d] = 0.0f;
    for (int h = 0; h < HID; h++) {
        du[h] = dg[h] * (1.0f - g[h] * g[h]);
        gr->gb1[h] += du[h];
        for (int d = 0; d < D; d++) {
            gr->gW1[h * D + d] += du[h] * z[d];
            dz[d] += mo->W1[h * D + d] * du[h];
        }
    }
    /* encoder: mean pool over valid tokens */
    for (int i = 0; i < nt; i++) {
        const float *x = ft + (size_t)i * FIN;
        for (int d = 0; d < D; d++) {
            float a = mo->be[d];
            for (int k = 0; k < FIN; k++) a += mo->We[d * FIN + k] * x[k];
            float hh = tanhf(a);
            float da = (dz[d] / (float)nt) * (1.0f - hh * hh);
            gr->gbe[d] += da;
            for (int k = 0; k < FIN; k++) gr->gWe[d * FIN + k] += da * x[k];
        }
    }
    return loss;
}

/* B0 yardstick for the model's CURRENT EMA target encoder over a
 * split: per-dimension target variance (the constant/mean
 * predictor's loss), plus std statistics. Returns the B0 loss. */
static float target_stats(const model *mo, const split_data *sd,
                          double *std_mean_out, double *std_min_out,
                          int *dead_out) {
    long npairs = (long)sd->n_scenes * (sd->T - 1);
    float *targets = malloc(sizeof(float) * (size_t)npairs * D);
    if (!targets) { *std_mean_out = *std_min_out = 0; *dead_out = D; return 0.0f; }
    long pi = 0;
    double mean[D] = { 0 };
    for (int s = 0; s < sd->n_scenes; s++) {
        for (int t = 0; t + 1 < sd->T; t++) {
            const float *ft1 = sd->feat + (((size_t)s * sd->T + t + 1) * MAXTOK) * FIN;
            int nt1 = sd->ntok[(size_t)s * sd->T + t + 1];
            if (nt1 == 0) continue;
            float *zt = targets + (size_t)pi * D;
            encode(mo->tWe, mo->tbe, ft1, nt1, zt);
            for (int d = 0; d < D; d++) mean[d] += zt[d];
            pi++;
        }
    }
    npairs = pi;
    for (int d = 0; d < D; d++) mean[d] /= (double)npairs;
    double b0 = 0.0, std_sum = 0.0, std_min = 1e30;
    int dead = 0;
    for (int d = 0; d < D; d++) {
        double var = 0.0;
        for (long i = 0; i < npairs; i++) {
            double e = targets[(size_t)i * D + d] - mean[d];
            var += e * e;
        }
        var /= (double)npairs;
        b0 += var;
        double sd = sqrt(var);
        std_sum += sd;
        if (sd < std_min) std_min = sd;
        if (sd < 1e-3) dead++;
    }
    free(targets);
    *std_mean_out = std_sum / D;
    *std_min_out = std_min;
    *dead_out = dead;
    return (float)(b0 / (double)D);
}

/* Loss on shuffled pairs: context frame t of scene s, target frame
 * t+1 of scene (s+1) mod n_scenes. Same target encoder, wrong
 * scene: the temporal-specificity control. */
static float split_loss_shuffled(const model *mo, const split_data *sd) {
    double total = 0.0;
    long pairs = 0;
    for (int s = 0; s < sd->n_scenes; s++) {
        int s2 = (s + 1) % sd->n_scenes;
        for (int t = 0; t + 1 < sd->T; t++) {
            const float *ft  = sd->feat + (((size_t)s * sd->T + t) * MAXTOK) * FIN;
            const float *ft1 = sd->feat + (((size_t)s2 * sd->T + t + 1) * MAXTOK) * FIN;
            int nt  = sd->ntok[(size_t)s * sd->T + t];
            int nt1 = sd->ntok[(size_t)s2 * sd->T + t + 1];
            if (nt == 0 || nt1 == 0) continue;
            total += pair_loss_grad(mo, ft, nt, ft1, nt1, NULL);
            pairs++;
        }
    }
    return pairs ? (float)(total / (double)pairs) : 0.0f;
}

static float split_loss(const model *mo, const split_data *sd) {
    double total = 0.0;
    long pairs = 0;
    for (int s = 0; s < sd->n_scenes; s++) {
        for (int t = 0; t + 1 < sd->T; t++) {
            const float *ft  = sd->feat + (((size_t)s * sd->T + t) * MAXTOK) * FIN;
            const float *ft1 = sd->feat + (((size_t)s * sd->T + t + 1) * MAXTOK) * FIN;
            int nt  = sd->ntok[(size_t)s * sd->T + t];
            int nt1 = sd->ntok[(size_t)s * sd->T + t + 1];
            if (nt == 0 || nt1 == 0) continue;
            total += pair_loss_grad(mo, ft, nt, ft1, nt1, NULL);
            pairs++;
        }
    }
    return pairs ? (float)(total / (double)pairs) : 0.0f;
}

static void adamw(float *w, const float *g, float *m, float *v, int n,
                  long step, int decay) {
    const float lr = 3e-4f, wd = 0.05f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (int i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1.0f - b1) * g[i];
        v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
        float mh = m[i] / bc1, vh = v[i] / bc2;
        float upd = mh / (sqrtf(vh) + eps);
        if (decay) upd += wd * w[i];
        w[i] -= lr * upd;
    }
}

static float gauss(jp_rng *r) {
    double u1 = jp_rng_uniform(r);
    double u2 = jp_rng_uniform(r);
    if (u1 < 1e-12) u1 = 1e-12;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * JP_PI * u2));
}

static void init_mat(jp_rng *r, float *w, int rows, int cols) {
    float scale = sqrtf(2.0f / (float)(rows + cols));
    for (int i = 0; i < rows * cols; i++) w[i] = gauss(r) * scale;
}

static int build_split(const jp_config *cfg, const jp_dataset_params *dp,
                       int split, split_data *sd) {
    int T = dp->frames, W = dp->width, H = dp->height;
    sd->n_scenes = dp->split_counts[split];
    sd->T = T;
    sd->feat = calloc((size_t)sd->n_scenes * T * MAXTOK * FIN, sizeof(float));
    sd->ntok = calloc((size_t)sd->n_scenes * T, sizeof(int));
    if (!sd->feat || !sd->ntok) return -1;
    jp_retina_params rp;
    rp.Nr = jp_config_get_int(cfg, "retina_nr", 8);
    rp.Na = jp_config_get_int(cfg, "retina_na", 16);
    rp.gamma = (float)jp_config_get_double(cfg, "retina_gamma", 2.0);
    rp.R = (float)jp_config_get_double(cfg, "retina_radius", 30.0);
    rp.gx = (float)jp_config_get_double(cfg, "gaze_x", W * 0.5);
    rp.gy = (float)jp_config_get_double(cfg, "gaze_y", H * 0.5);
    rp.taps = jp_config_get_int(cfg, "retina_taps", 3);
    jp_frame fr;
    if (jp_frame_alloc(&fr, W, H) != 0) return -1;
    for (int s = 0; s < sd->n_scenes; s++) {
        jp_scene sc;
        jp_scene_generate(&sc, jp_dataset_scene_seed(dp, split, s));
        for (int t = 0; t < T; t++) {
            jp_camera cam;
            jp_camera_init(&cam, W, H, dp->fov_deg);
            jp_camera_trajectory(&cam, t);
            jp_render(&sc, &cam, t, &fr);
            jp_retina_output out;
            memset(&out, 0, sizeof out);
            if (jp_retina_sample(fr.rgb, W, H, &cam, &rp,
                                 JP_RETINA_RADIAL, &out) != 0) {
                jp_frame_free(&fr);
                return -1;
            }
            float *dst = sd->feat + (((size_t)s * T + t) * MAXTOK) * FIN;
            int cnt = 0;
            for (int n = 0; n < out.N; n++) {
                if (!out.valid[n]) continue;
                dst[cnt * FIN + 0] = out.rgb[n * 3 + 0];
                dst[cnt * FIN + 1] = out.rgb[n * 3 + 1];
                dst[cnt * FIN + 2] = out.rgb[n * 3 + 2];
                dst[cnt * FIN + 3] = out.sample_xy[n * 2 + 0] / (float)W;
                dst[cnt * FIN + 4] = out.sample_xy[n * 2 + 1] / (float)H;
                cnt++;
            }
            sd->ntok[(size_t)s * T + t] = cnt;
            jp_retina_output_free(&out);
        }
    }
    jp_frame_free(&fr);
    return 0;
}

int main(int argc, char **argv) {
    const char *cfg_path = argc > 1 ? argv[1] : "configs/smoke.conf";
    jp_config cfg;
    if (jp_config_load(&cfg, cfg_path) != 0) {
        fprintf(stderr, "b1_smoke: cannot load %s\n", cfg_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);

    split_data train, val;
    if (build_split(&cfg, &dp, JP_SPLIT_TRAIN, &train) != 0 ||
        build_split(&cfg, &dp, JP_SPLIT_VAL, &val) != 0) {
        fprintf(stderr, "b1_smoke: split build failed\n");
        return 2;
    }
    printf("B1 smoke: config %s, train %d scenes, val %d scenes, "
           "T %d, D %d, HID %d, init seed %llu\n",
           cfg_path, train.n_scenes, val.n_scenes, train.T, D, HID,
           (unsigned long long)B1_SEED);
    printf("pilot defaults: AdamW lr 3e-4, wd 0.05 (matrices), "
           "clip 1.0, EMA tau 0.99, steps %d\n", STEPS);

    model *mo = calloc(1, sizeof(model));
    if (!mo) return 2;
    jp_rng rng;
    jp_rng_seed(&rng, B1_SEED);
    init_mat(&rng, mo->We, D, FIN);
    init_mat(&rng, mo->W1, HID, D);
    init_mat(&rng, mo->W2, D, HID);
    memcpy(mo->tWe, mo->We, sizeof mo->We);
    memcpy(mo->tbe, mo->be, sizeof mo->be);

    float init_loss = split_loss(mo, &train);
    double std0_mean, std0_min;
    int dead0;
    float b0_init = target_stats(mo, &train, &std0_mean, &std0_min, &dead0);
    printf("initial train loss: %.6f\n", init_loss);
    printf("B0 at init (target variance): %.6f, target std mean %.6f "
           "min %.6f, dead dims %d/%d\n", b0_init, std0_mean, std0_min,
           dead0, D);

    grads *gr = calloc(1, sizeof(grads));
    if (!gr) return 2;
    for (int step = 1; step <= STEPS; step++) {
        int s = (step - 1) % train.n_scenes;
        memset(gr, 0, sizeof *gr);
        float loss = 0.0f;
        int pairs = 0;
        for (int t = 0; t + 1 < train.T; t++) {
            const float *ft  = train.feat + (((size_t)s * train.T + t) * MAXTOK) * FIN;
            const float *ft1 = train.feat + (((size_t)s * train.T + t + 1) * MAXTOK) * FIN;
            int nt  = train.ntok[(size_t)s * train.T + t];
            int nt1 = train.ntok[(size_t)s * train.T + t + 1];
            if (nt == 0 || nt1 == 0) continue;
            loss += pair_loss_grad(mo, ft, nt, ft1, nt1, gr);
            pairs++;
        }
        if (pairs == 0) continue;
        float inv = 1.0f / (float)pairs;
        /* scale grads to the mean loss, then global-norm clip 1.0 */
        double norm2 = 0.0;
        float *garr[] = { gr->gWe, gr->gbe, gr->gW1, gr->gb1, gr->gW2, gr->gb2 };
        int    gsz[]  = { D * FIN, D, HID * D, HID, D * HID, D };
        for (int a = 0; a < 6; a++)
            for (int i = 0; i < gsz[a]; i++) {
                garr[a][i] *= inv;
                norm2 += (double)garr[a][i] * garr[a][i];
            }
        double norm = sqrt(norm2);
        if (norm > 1.0) {
            float sc = (float)(1.0 / norm);
            for (int a = 0; a < 6; a++)
                for (int i = 0; i < gsz[a]; i++) garr[a][i] *= sc;
        }
        mo->step = step;
        adamw(mo->We, gr->gWe, mo->mWe, mo->vWe, D * FIN, step, 1);
        adamw(mo->be, gr->gbe, mo->mbe, mo->vbe, D, step, 0);
        adamw(mo->W1, gr->gW1, mo->mW1, mo->vW1, HID * D, step, 1);
        adamw(mo->b1, gr->gb1, mo->mb1, mo->vb1, HID, step, 0);
        adamw(mo->W2, gr->gW2, mo->mW2, mo->vW2, D * HID, step, 1);
        adamw(mo->b2, gr->gb2, mo->mb2, mo->vb2, D, step, 0);
        for (int i = 0; i < D * FIN; i++)
            mo->tWe[i] = TAU * mo->tWe[i] + (1.0f - TAU) * mo->We[i];
        for (int i = 0; i < D; i++)
            mo->tbe[i] = TAU * mo->tbe[i] + (1.0f - TAU) * mo->be[i];
        if (step % 100 == 0)
            printf("step %4d: scene %2d pair loss %.6f, "
                   "train split loss %.6f\n",
                   step, s, loss * inv, split_loss(mo, &train));
    }

    float final_train = split_loss(mo, &train);
    float final_val = split_loss(mo, &val);
    float shuffled = split_loss_shuffled(mo, &train);

    double std_mean, std_min;
    int dead;
    float b0_final = target_stats(mo, &train, &std_mean, &std_min, &dead);

    int finite = isfinite(init_loss) && isfinite(final_train) &&
                 isfinite(final_val) && isfinite(b0_init) &&
                 isfinite(b0_final) && isfinite(shuffled);
    int pass = finite && final_train < init_loss &&
               final_train < b0_init &&
               shuffled > 1.5f * final_train &&
               std_mean > 1e-3 && dead == 0;
    printf("B0 at final EMA targets: %.6f (explained variance of B1 "
           "vs final targets: %.3f)\n",
           b0_final, 1.0 - (double)final_train / (double)b0_final);
    printf("B1 final train loss: %.6f   val loss: %.6f   "
           "shuffled-pair train loss: %.6f\n",
           final_train, final_val, shuffled);
    printf("target embedding std (final): mean %.6f, min %.6f, "
           "dead dims %d/%d\n", std_mean, std_min, dead, D);
    printf("B1 SMOKE: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
