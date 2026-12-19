/* probe3.c - G3 hemispheric probes (directive sections 7, 12).
 *
 * Per-source depth probes in the G2/G2.2 tradition: ridge
 * probes (jp_probe, lambda from config key
 * probe_ridge_lambda, default 1e-3) fitted on train pairs
 * only, MAE reported on the requested split, normalized by
 * the train label range. Features are [latent, cx, cy], the
 * frozen G2 layout. Labels come from evaluation-side truth
 * (jp_run_load_truth) and never touch the model.
 *
 * Sources (dual runs):
 *   PL/PR      trained hemisphere predictions
 *   CL/CR      trained hemisphere pooled context latents
 *   CONCAT     [PL ; PR]         MEAN  (PL + PR) / 2
 *   PROJ/ATTN  learned fusion of the trained predictions,
 *              fitted inside probe3 on train pairs only, and
 *              only when the mode is named in fusion_modes
 *              ("proj", "attn", or "proj,attn"); the fitting
 *              rule mirrors the H4 metacognate's: masked MSE
 *              against the mean of the masked hemisphere
 *              targets, AdamW, fixed budget (10 passes)
 *   RPL/RPR/RCL/RCR   matched never-trained hemisphere preds
 *              and pooled contexts (fresh dual, same seeds)
 *   RCONCAT/RMEAN     random controls for concat/mean
 *   RPROJ      untrained projection on trained preds (only
 *              when "proj" is in fusion_modes)
 *   META       query position only (center coords)
 * Solo runs: P, C, RP, RC, META.
 *
 * On the probe path each hemisphere's TSM is causal: pairs
 * are visited in (scene, frame) order, TSM state resets at
 * scene boundaries, and frame t's prediction reads only
 * entries pushed for frames < t (jp_dual_predict_pair).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dual.h"
#include "fusion.h"
#include "jsonw.h"
#include "nn.h"
#include "probe21.h"
#include "probes.h"
#include "run_common.h"

/* ---------------- growable rows for one source ---------------- */

typedef struct {
    float *X, *y;
    unsigned char *ok;
    int *scene;
    long n, cap;
    int w;
} rows3;

static int rows3_push(rows3 *r, const float *feat, float y, int ok, int scene) {
    if (r->n == r->cap) {
        long nc = r->cap ? r->cap * 2 : 8192;
        float *nX = realloc(r->X, sizeof(float) * (size_t)nc * (size_t)r->w);
        float *ny = realloc(r->y, sizeof(float) * (size_t)nc);
        unsigned char *no = realloc(r->ok, (size_t)nc);
        int *ns = realloc(r->scene, sizeof(int) * (size_t)nc);
        if (!nX || !ny || !no || !ns) return -1;
        r->X = nX; r->y = ny; r->ok = no; r->scene = ns; r->cap = nc;
    }
    memcpy(r->X + (size_t)r->n * (size_t)r->w, feat,
           sizeof(float) * (size_t)r->w);
    r->y[r->n] = y;
    r->ok[r->n] = ok ? 1 : 0;
    r->scene[r->n] = scene;
    r->n++;
    return 0;
}

static void rows3_free(rows3 *r) {
    free(r->X); free(r->y); free(r->ok); free(r->scene);
    memset(r, 0, sizeof *r);
}

/* ---------------- source table ---------------- */

enum {
    K_PL, K_PR, K_CL, K_CR, K_CONCAT, K_MEAN, K_PROJ, K_ATTN,
    K_RPL, K_RPR, K_RCL, K_RCR, K_RCONCAT, K_RMEAN, K_RPROJ,
    K_META, K_NSRC
};
/* JSON emission order (jp_jw requires sorted keys). */
static const int JSON_ORDER[K_NSRC] = {
    K_ATTN, K_CL, K_CONCAT, K_CR, K_MEAN, K_META, K_PL, K_PR,
    K_PROJ, K_RCL, K_RCONCAT, K_RCR, K_RMEAN, K_RPL, K_RPROJ, K_RPR
};
static const char *const SRC_NAME[K_NSRC] = {
    "PL", "PR", "CL", "CR", "CONCAT", "MEAN", "PROJ", "ATTN",
    "RPL", "RPR", "RCL", "RCR", "RCONCAT", "RMEAN", "RPROJ", "META"
};
/* Solo names for the shared kinds. */
static const char *solo_name(int kind) {
    switch (kind) {
    case K_PL: return "P";
    case K_CL: return "C";
    case K_RPL: return "RP";
    case K_RCL: return "RC";
    default: return SRC_NAME[kind];
    }
}

static int src_width(int kind, int D) {
    if (kind == K_META) return 0;
    if (kind == K_CONCAT || kind == K_RCONCAT) return 2 * D;
    return D;
}
static int src_active(int kind, int is_dual, int want_proj, int want_attn) {
    if (!is_dual) {
        return kind == K_PL || kind == K_CL || kind == K_RPL ||
               kind == K_RCL || kind == K_META;
    }
    if (kind == K_PROJ || kind == K_RPROJ) return want_proj;
    if (kind == K_ATTN) return want_attn;
    return 1;
}

/* ---------------- train-pair store (fusion fitting only) -------- */

typedef struct {
    int npairs, Q, D;
    float *predL, *predR, *targetL, *targetR;
    unsigned char *maskL, *maskR;
} pstore;

static void pstore_free(pstore *ps) {
    free(ps->predL); free(ps->predR);
    free(ps->targetL); free(ps->targetR);
    free(ps->maskL); free(ps->maskR);
    memset(ps, 0, sizeof *ps);
}

static int pstore_collect(jp_dual *du, const jp_split_data *sdL,
                          const jp_split_data *sdR, pstore *ps) {
    int S = sdL->n_scenes, T = sdL->T;
    ps->npairs = S * (T - 1);
    size_t pqd = (size_t)ps->npairs * (size_t)ps->Q * (size_t)ps->D;
    size_t pq = (size_t)ps->npairs * (size_t)ps->Q;
    ps->predL = malloc(sizeof(float) * pqd);
    ps->predR = malloc(sizeof(float) * pqd);
    ps->targetL = malloc(sizeof(float) * pqd);
    ps->targetR = malloc(sizeof(float) * pqd);
    ps->maskL = malloc(pq);
    ps->maskR = malloc(pq);
    if (!ps->predL || !ps->predR || !ps->targetL || !ps->targetR ||
        !ps->maskL || !ps->maskR)
        return -1;
    int pi = 0;
    for (int s = 0; s < S; s++) {
        jp_dual_reset_tsm(du);
        for (int t = 0; t + 1 < T; t++, pi++) {
            size_t base = (size_t)pi * (size_t)ps->Q * (size_t)ps->D;
            size_t mbase = (size_t)pi * (size_t)ps->Q;
            if (jp_dual_predict_pair(du, 0, s, t, ps->predL + base, NULL,
                                     ps->targetL + base,
                                     ps->maskL + mbase) != 0)
                return -1;
            if (jp_dual_predict_pair(du, 1, s, t, ps->predR + base, NULL,
                                     ps->targetR + base,
                                     ps->maskR + mbase) != 0)
                return -1;
        }
    }
    (void)sdR;
    return 0;
}

/* Fit a fusion on stored train pairs, mirroring dual.c's H4
 * rule: masked MSE against the mean of the masked hemisphere
 * targets, global-norm clipping at 1.0, AdamW lr 3e-4 wd 0.01,
 * fixed budget of full passes over the pairs. */
static jp_fusion *fit_fusion(const pstore *ps, jp_fusion_mode mode,
                             uint64_t seed, int passes) {
    int D = ps->D, Q = ps->Q;
    jp_fusion_config fc = { D, mode, seed };
    jp_fusion *f = jp_fusion_create(&fc);
    if (!f) return NULL;
    float *out = malloc(sizeof(float) * (size_t)Q * D);
    float *dout = malloc(sizeof(float) * (size_t)Q * D);
    if (!out || !dout) {
        free(out); free(dout);
        jp_fusion_destroy(f);
        return NULL;
    }
    long step = 0;
    int fail = 0;
    for (int pass = 0; pass < passes && !fail; pass++) {
        for (int pi = 0; pi < ps->npairs && !fail; pi++) {
            size_t base = (size_t)pi * (size_t)Q * (size_t)D;
            size_t mbase = (size_t)pi * (size_t)Q;
            long mc = 0;
            for (int q = 0; q < Q; q++)
                if (ps->maskL[mbase + q] || ps->maskR[mbase + q]) mc++;
            if (jp_fusion_forward(f, ps->predL + base, ps->predR + base,
                                  Q, out) != 0) { fail = 1; break; }
            if (mc == 0) continue;
            for (int q = 0; q < Q; q++) {
                int m = (ps->maskL[mbase + q] || ps->maskR[mbase + q]) ? 1 : 0;
                for (int d = 0; d < D; d++) {
                    size_t i = (size_t)q * D + d;
                    float sum = 0.0f;
                    int cnt = 0;
                    if (ps->maskL[mbase + q]) { sum += ps->targetL[base + i]; cnt++; }
                    if (ps->maskR[mbase + q]) { sum += ps->targetR[base + i]; cnt++; }
                    float tgt = cnt ? sum / (float)cnt : 0.0f;
                    dout[i] = m ? 2.0f * (out[i] - tgt) / (float)mc : 0.0f;
                }
            }
            jp_fusion_zero_grads(f);
            if (jp_fusion_backward(f, dout, NULL, NULL) != 0) { fail = 1; break; }
            long fn = jp_fusion_param_count(f);
            const float *fg[1] = { jp_fusion_grads(f) };
            long fgs[1] = { fn };
            double gn = jp_nn_grad_norm(fg, fgs, 1);
            if (gn > 1.0) {
                float *fm[1] = { jp_fusion_grads(f) };
                jp_nn_scale(fm, fgs, 1, (float)(1.0 / gn));
            }
            step++;
            jp_fusion_adamw_step(f, step, 3e-4f, 0.01f);
        }
    }
    free(out); free(dout);
    if (fail) { jp_fusion_destroy(f); return NULL; }
    return f;
}

/* ---------------- collection over one split ---------------- */

typedef struct {
    jp_dual *trained, *randm;
    const jp_fusion *fproj, *fattn, *frproj;
    const jp_query_grid *grid;
    int D, Q, is_dual;
    rows3 *fit_rows;    /* [K_NSRC], may be NULL */
    rows3 *eval_rows;   /* [K_NSRC], may be NULL */
} collect_ctx;

/* Collect rows for one split into dst ([K_NSRC] row sets).
 * Returns 0 on success. */
static int collect_split(collect_ctx *cc, const jp_split_data *sdL,
                         const jp_split_data *sdR, const jp_truth_data *td,
                         rows3 *dst) {
    int D = cc->D, Q = cc->Q;
    int S = sdL->n_scenes, T = sdL->T;
    if (jp_dual_set_data(cc->trained, 0, sdL) != 0) return -1;
    if (jp_dual_set_data(cc->randm, 0, sdL) != 0) return -1;
    if (cc->is_dual) {
        if (jp_dual_set_data(cc->trained, 1, sdR) != 0) return -1;
        if (jp_dual_set_data(cc->randm, 1, sdR) != 0) return -1;
    }
    float *ctx = malloc(sizeof(float) * (size_t)sdL->N * D);
    float *pred = malloc(sizeof(float) * (size_t)Q * D);
    float *tgt = malloc(sizeof(float) * (size_t)Q * D);
    unsigned char *msk = malloc((size_t)Q);
    float *pool = malloc(sizeof(float) * (size_t)Q * D);
    unsigned char *pmsk = malloc((size_t)Q);
    /* per-pair blocks for both models and both sides */
    float *P[2][2], *C[2][2];
    unsigned char *PM[2][2];
    for (int m = 0; m < 2; m++)
        for (int s2 = 0; s2 < 2; s2++) {
            P[m][s2] = malloc(sizeof(float) * (size_t)Q * D);
            C[m][s2] = malloc(sizeof(float) * (size_t)Q * D);
            PM[m][s2] = malloc((size_t)Q);
        }
    float *fusedP = malloc(sizeof(float) * (size_t)Q * D);
    float *fusedA = malloc(sizeof(float) * (size_t)Q * D);
    float *fusedRP = malloc(sizeof(float) * (size_t)Q * D);
    float *feat = malloc(sizeof(float) * (size_t)(2 * D + 2));
    int rc = -1;
    if (!ctx || !pred || !tgt || !msk || !pool || !pmsk ||
        !fusedP || !fusedA || !fusedRP || !feat)
        goto done;
    for (int m = 0; m < 2; m++)
        for (int s2 = 0; s2 < 2; s2++)
            if (!P[m][s2] || !C[m][s2] || !PM[m][s2]) goto done;

    for (int s = 0; s < S; s++) {
        jp_dual_reset_tsm(cc->trained);
        jp_dual_reset_tsm(cc->randm);
        for (int t = 0; t + 1 < T; t++) {
            jp_dual *models[2] = { cc->trained, cc->randm };
            for (int m = 0; m < 2; m++) {
                int sides = cc->is_dual ? 2 : 1;
                for (int side = 0; side < sides; side++) {
                    const jp_split_data *sd = side == 0 ? sdL : sdR;
                    if (jp_dual_predict_pair(models[m], side, s, t,
                                             P[m][side], ctx, tgt,
                                             msk) != 0)
                        goto done;
                    jp_pool_targets(ctx, jp_split_xy(sd, s, t),
                                    jp_split_valid(sd, s, t), sd->N, D,
                                    cc->grid, sd->W, sd->H,
                                    C[m][side], PM[m][side]);
                    (void)msk; (void)tgt;
                }
            }
            if (cc->is_dual) {
                if (cc->fproj &&
                    jp_fusion_forward((jp_fusion *)cc->fproj,
                                      P[0][0], P[0][1], Q, fusedP) != 0)
                    goto done;
                if (cc->fattn &&
                    jp_fusion_forward((jp_fusion *)cc->fattn,
                                      P[0][0], P[0][1], Q, fusedA) != 0)
                    goto done;
                if (cc->frproj &&
                    jp_fusion_forward((jp_fusion *)cc->frproj,
                                      P[0][0], P[0][1], Q, fusedRP) != 0)
                    goto done;
            }
            for (int q = 0; q < Q; q++) {
                float label = 0.0f;
                int lok = jp_probe21_cell_depth(td, s, t + 1, q,
                                                cc->grid->g, &label);
                for (int kind = 0; kind < K_NSRC; kind++) {
                    if (!src_active(kind, cc->is_dual,
                                    cc->fproj != NULL, cc->fattn != NULL))
                        continue;
                    const float *src = NULL;
                    int extra_ok = 1;
                    size_t qo = (size_t)q * D;
                    switch (kind) {
                    case K_PL: src = P[0][0] + qo; break;
                    case K_PR: src = P[0][1] + qo; break;
                    case K_CL: src = C[0][0] + qo; extra_ok = PM[0][0][q]; break;
                    case K_CR: src = C[0][1] + qo; extra_ok = PM[0][1][q]; break;
                    case K_RPL: src = P[1][0] + qo; break;
                    case K_RPR: src = P[1][1] + qo; break;
                    case K_RCL: src = C[1][0] + qo; extra_ok = PM[1][0][q]; break;
                    case K_RCR: src = C[1][1] + qo; extra_ok = PM[1][1][q]; break;
                    case K_PROJ: src = fusedP + qo; break;
                    case K_ATTN: src = fusedA + qo; break;
                    case K_RPROJ: src = fusedRP + qo; break;
                    case K_CONCAT:
                        memcpy(feat, P[0][0] + qo, sizeof(float) * D);
                        memcpy(feat + D, P[0][1] + qo, sizeof(float) * D);
                        src = feat;
                        break;
                    case K_RCONCAT:
                        memcpy(feat, P[1][0] + qo, sizeof(float) * D);
                        memcpy(feat + D, P[1][1] + qo, sizeof(float) * D);
                        src = feat;
                        break;
                    case K_MEAN:
                        for (int d = 0; d < D; d++)
                            feat[d] = 0.5f * (P[0][0][qo + d] + P[0][1][qo + d]);
                        src = feat;
                        break;
                    case K_RMEAN:
                        for (int d = 0; d < D; d++)
                            feat[d] = 0.5f * (P[1][0][qo + d] + P[1][1][qo + d]);
                        src = feat;
                        break;
                    case K_META: src = NULL; break;
                    default: src = NULL; break;
                    }
                    int bw = src_width(kind, D);
                    if (src && src != feat)
                        memcpy(feat, src, sizeof(float) * (size_t)bw);
                    feat[bw] = cc->grid->center_norm[(size_t)q * 2 + 0];
                    feat[bw + 1] = cc->grid->center_norm[(size_t)q * 2 + 1];
                    if (rows3_push(&dst[kind], feat, label,
                                   lok && extra_ok, s) != 0)
                        goto done;
                }
            }
        }
    }
    rc = 0;
done:
    free(ctx); free(pred); free(tgt); free(msk); free(pool); free(pmsk);
    for (int m = 0; m < 2; m++)
        for (int s2 = 0; s2 < 2; s2++) {
            free(P[m][s2]); free(C[m][s2]); free(PM[m][s2]);
        }
    free(fusedP); free(fusedA); free(fusedRP); free(feat);
    return rc;
}

/* ---------------- driver ---------------- */

int jp_probe3_run(const char *run_dir, const char *split_name,
                  const char *fusion_modes) {
    int want_proj = fusion_modes && strstr(fusion_modes, "proj") != NULL;
    int want_attn = fusion_modes && strstr(fusion_modes, "attn") != NULL;
    int eval_kind;
    if (strcmp(split_name, "train") == 0) eval_kind = JP_SPLIT_TRAIN;
    else if (strcmp(split_name, "val") == 0) eval_kind = JP_SPLIT_VAL;
    else if (strcmp(split_name, "test") == 0) eval_kind = JP_SPLIT_TEST;
    else {
        fprintf(stderr, "probe3: split must be train, val or test\n");
        return 2;
    }

    char mp[1200];
    snprintf(mp, sizeof mp, "%s/manifest.json", run_dir);
    char arm[32] = "", dataset_dir[1024] = "", sensor_mode[32] = "";
    long long mseed = 0, mD = 0, mtsm = 0, mcomm = 0, mmeta = 0;
    if (jp_manifest_get_str(mp, "arm", arm, sizeof arm) != 0 ||
        jp_manifest_get_str(mp, "dataset_dir", dataset_dir,
                            sizeof dataset_dir) != 0 ||
        jp_manifest_get_str(mp, "sensor_mode", sensor_mode,
                            sizeof sensor_mode) != 0 ||
        jp_manifest_get_ll(mp, "training_seed", &mseed) != 0 ||
        jp_manifest_get_ll(mp, "d_model", &mD) != 0 ||
        jp_manifest_get_ll(mp, "tsm", &mtsm) != 0 ||
        jp_manifest_get_ll(mp, "comm", &mcomm) != 0 ||
        jp_manifest_get_ll(mp, "meta", &mmeta) != 0) {
        fprintf(stderr, "probe3: cannot parse %s\n", mp);
        return 2;
    }
    int is_dual = strcmp(arm, "SOLO") != 0;
    int split_data = strcmp(sensor_mode, "complementary_split") == 0;
    if (!arm[0] || !dataset_dir[0] || mD <= 0 || mD > 128) {
        fprintf(stderr, "probe3: run manifest lacks arm/dataset_dir/d_model\n");
        return 2;
    }

    char cfg_path[1200];
    snprintf(cfg_path, sizeof cfg_path, "%s/config_snapshot.conf", run_dir);
    jp_config cfg;
    if (jp_config_load(&cfg, cfg_path) != 0) {
        fprintf(stderr, "probe3: cannot read %s\n", cfg_path);
        return 2;
    }
    jp_dataset_params dp;
    jp_dataset_params_from_config(&dp, &cfg);
    int D = (int)mD;
    int Q = jp_config_get_int(&cfg, "n_queries", 64);
    int enc_layers = jp_config_get_int(&cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(&cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(&cfg, "n_heads", 4);
    float tau = (float)jp_config_get_double(&cfg, "ema_tau", 0.99);
    int tsm_capacity = jp_config_get_int(&cfg, "g3_tsm_capacity", 8);
    double lambda = jp_config_get_double(&cfg, "probe_ridge_lambda", 1e-3);

    jp_query_grid grid;
    memset(&grid, 0, sizeof grid);
    if (jp_query_grid_build(&grid, Q) != 0) {
        fprintf(stderr, "probe3: grid build failed\n");
        return 1;
    }

    jp_split_data trL, trR, evL, evR;
    memset(&trL, 0, sizeof trL); memset(&trR, 0, sizeof trR);
    memset(&evL, 0, sizeof evL); memset(&evR, 0, sizeof evR);
    jp_retina_mode full_mode = strcmp(sensor_mode, "uniform") == 0
        ? JP_RETINA_UNIFORM : JP_RETINA_RADIAL;
    int ok;
    if (split_data) {
        ok = jp_run_load_split_halves(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                                      &trL, &trR) == 0 &&
             jp_run_load_split_halves(&cfg, &dp, dataset_dir, eval_kind,
                                      &evL, &evR) == 0;
    } else {
        ok = jp_run_load_split(&cfg, &dp, dataset_dir, JP_SPLIT_TRAIN,
                               full_mode, &trL) == 0 &&
             jp_run_load_split(&cfg, &dp, dataset_dir, eval_kind,
                               full_mode, &evL) == 0;
    }
    if (!ok) { fprintf(stderr, "probe3: cannot load splits\n"); return 1; }

    jp_truth_data tr_td, ev_td;
    memset(&tr_td, 0, sizeof tr_td);
    memset(&ev_td, 0, sizeof ev_td);
    if (jp_run_load_truth(&dp, dataset_dir, JP_SPLIT_TRAIN, &tr_td) != 0 ||
        jp_run_load_truth(&dp, dataset_dir, eval_kind, &ev_td) != 0) {
        fprintf(stderr, "probe3: cannot load truth\n");
        return 1;
    }

    jp_dual_config dc;
    memset(&dc, 0, sizeof dc);
    dc.cfg = &cfg;
    dc.dp = &dp;
    dc.n_hemi = is_dual ? 2 : 1;
    dc.use_tsm = (int)mtsm;
    dc.tsm_capacity = tsm_capacity;
    dc.use_comm = (int)mcomm;
    dc.use_meta = (int)mmeta;
    dc.seed = (unsigned long)mseed;
    dc.D = D;
    dc.Q = Q;
    dc.enc_layers = enc_layers;
    dc.pred_layers = pred_layers;
    dc.n_heads = n_heads;
    dc.tau = tau;

    jp_dual *trained = jp_dual_create(&dc);
    jp_dual *randm = jp_dual_create(&dc);
    if (!trained || !randm) {
        fprintf(stderr, "probe3: dual create failed\n");
        return 1;
    }
    if (jp_dual_attach(trained, &trL, split_data ? &trR : &trL) != 0 ||
        jp_dual_attach(randm, &trL, split_data ? &trR : &trL) != 0) {
        fprintf(stderr, "probe3: dual attach failed\n");
        return 1;
    }
    {
        char ck[1300], carm[16] = "";
        unsigned long cseed = 0;
        snprintf(ck, sizeof ck, "%s/checkpoint3.bin", run_dir);
        if (jp_dual_load_checkpoint(trained, ck, carm, sizeof carm,
                                    &cseed) != 0) {
            fprintf(stderr, "probe3: cannot load %s\n", ck);
            return 1;
        }
        if (strcmp(carm, arm) != 0 || cseed != (unsigned long)mseed) {
            fprintf(stderr, "probe3: checkpoint arm/seed mismatch\n");
            return 1;
        }
    }

    /* Probe fusions fitted on train pairs (dual runs, on
     * request only). */
    jp_fusion *fproj = NULL, *fattn = NULL, *frproj = NULL;
    if (is_dual && (want_proj || want_attn)) {
        pstore ps;
        memset(&ps, 0, sizeof ps);
        ps.Q = Q; ps.D = D;
        if (pstore_collect(trained, &trL, &trR, &ps) != 0) {
            fprintf(stderr, "probe3: train pair collection failed\n");
            return 1;
        }
        if (want_proj) {
            fproj = fit_fusion(&ps, JP_FUSION_PROJ,
                               (uint64_t)mseed + 424243ULL, 10);
            jp_fusion_config fc = { D, JP_FUSION_PROJ,
                                    (uint64_t)mseed + 424243ULL };
            frproj = jp_fusion_create(&fc);
        }
        if (want_attn)
            fattn = fit_fusion(&ps, JP_FUSION_ATTN,
                               (uint64_t)mseed + 515151ULL, 10);
        pstore_free(&ps);
        if ((want_proj && (!fproj || !frproj)) || (want_attn && !fattn)) {
            fprintf(stderr, "probe3: fusion fitting failed\n");
            return 1;
        }
    }

    rows3 fit[K_NSRC], ev[K_NSRC];
    memset(fit, 0, sizeof fit);
    memset(ev, 0, sizeof ev);
    for (int k = 0; k < K_NSRC; k++) {
        if (src_active(k, is_dual, want_proj, want_attn))
            fit[k].w = ev[k].w = src_width(k, D) + 2;
    }
    collect_ctx cc;
    memset(&cc, 0, sizeof cc);
    cc.trained = trained;
    cc.randm = randm;
    cc.fproj = fproj;
    cc.fattn = fattn;
    cc.frproj = frproj;
    cc.grid = &grid;
    cc.D = D;
    cc.Q = Q;
    cc.is_dual = is_dual;
    int rc = 1;
    if (collect_split(&cc, &trL, split_data ? &trR : &trL, &tr_td, fit) != 0) {
        fprintf(stderr, "probe3: train collection failed\n");
        goto out;
    }
    if (collect_split(&cc, &evL, split_data ? &evR : &evL, &ev_td, ev) != 0) {
        fprintf(stderr, "probe3: eval collection failed\n");
        goto out;
    }

    /* Train label range (normalization), from the META rows:
     * every source shares the same labels and validity. */
    float lmin = 0.0f, lmax = 0.0f;
    int first = 1;
    for (long i = 0; i < fit[K_META].n; i++) {
        if (!fit[K_META].ok[i]) continue;
        if (first || fit[K_META].y[i] < lmin) lmin = fit[K_META].y[i];
        if (first || fit[K_META].y[i] > lmax) lmax = fit[K_META].y[i];
        first = 0;
    }
    float label_range = lmax - lmin;

    char out_path[1300], csv_path[1300];
    snprintf(out_path, sizeof out_path, "%s/probe3_%s.json", run_dir, split_name);
    snprintf(csv_path, sizeof csv_path, "%s/probe3_%s_scenes.csv",
             run_dir, split_name);
    FILE *csv = fopen(csv_path, "wb");
    if (!csv) {
        fprintf(stderr, "probe3: cannot write %s\n", csv_path);
        goto out;
    }
    fprintf(csv, "scene,source,abs_err_sum,count\n");

    jp_jw w;
    jp_jw_init(&w);
    jp_jw_obj_begin(&w);
    jp_jw_key_str(&w, "arm", arm);
    jp_jw_key_str(&w, "run_dir", run_dir);
    jp_jw_key_obj_begin(&w, "sources");
    rc = 0;
    for (int oi = 0; oi < K_NSRC; oi++) {
        int kind = JSON_ORDER[oi];
        if (!src_active(kind, is_dual, want_proj, want_attn)) continue;
        const char *name = is_dual ? SRC_NAME[kind] : solo_name(kind);
        jp_probe_config pc = { fit[kind].w, 0, 0, (unsigned long)mseed };
        jp_probe *p = jp_probe_create(&pc);
        if (!p) { rc = 1; break; }
        if (jp_probe_fit(p, fit[kind].X, fit[kind].y, fit[kind].ok,
                         fit[kind].n, lambda) != 0) {
            jp_probe_destroy(p);
            rc = 1;
            break;
        }
        double sum = 0.0;
        long cnt = 0;
        int nscenes = evL.n_scenes;
        double *ssum = calloc((size_t)nscenes, sizeof(double));
        long *scnt = calloc((size_t)nscenes, sizeof(long));
        if (!ssum || !scnt) {
            free(ssum); free(scnt);
            jp_probe_destroy(p);
            rc = 1;
            break;
        }
        for (long i = 0; i < ev[kind].n; i++) {
            if (!ev[kind].ok[i]) continue;
            float pred = jp_probe_predict(p, ev[kind].X + (size_t)i * ev[kind].w);
            double ae = fabs((double)pred - (double)ev[kind].y[i]);
            sum += ae;
            cnt++;
            ssum[ev[kind].scene[i]] += ae;
            scnt[ev[kind].scene[i]]++;
        }
        for (int s = 0; s < nscenes; s++)
            if (scnt[s] > 0)
                fprintf(csv, "%d,%s,%.17g,%ld\n", s, name, ssum[s], scnt[s]);
        free(ssum); free(scnt);
        double mae = cnt ? sum / (double)cnt : 0.0;
        jp_jw_key_obj_begin(&w, name);
        jp_jw_key_double(&w, "depth_mae", mae);
        jp_jw_key_double(&w, "depth_mae_norm",
                         label_range > 0 ? mae / (double)label_range : 0.0);
        jp_jw_key_int(&w, "n_eval", cnt);
        jp_jw_obj_end(&w);
        jp_probe_destroy(p);
    }
    fclose(csv);
    jp_jw_key_str(&w, "split", split_name);
    jp_jw_key_int(&w, "training_seed", (long long)mseed);
    jp_jw_obj_end(&w);
    jp_jw_obj_end(&w);
    if (rc == 0 && !w.error) {
        if (jp_run_write_file(out_path, w.buf, w.len) != 0) rc = 1;
    } else rc = 1;
    jp_jw_free(&w);
    if (rc == 0) printf("probe3 results written to %s\n", out_path);

out:
    for (int k = 0; k < K_NSRC; k++) {
        rows3_free(&fit[k]);
        rows3_free(&ev[k]);
    }
    if (fproj) jp_fusion_destroy(fproj);
    if (fattn) jp_fusion_destroy(fattn);
    if (frproj) jp_fusion_destroy(frproj);
    jp_dual_destroy(trained);
    jp_dual_destroy(randm);
    jp_query_grid_free(&grid);
    jp_run_truth_free(&tr_td);
    jp_run_truth_free(&ev_td);
    jp_run_split_free(&trL);
    jp_run_split_free(&evL);
    if (split_data) {
        jp_run_split_free(&trR);
        jp_run_split_free(&evR);
    }
    return rc;
}
