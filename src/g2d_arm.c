/* g2d_arm.c ... see g2d_arm.h. */
#include "g2d_arm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "teacher.h"

static jp_g2d_branch_spec spec_of(jp_g2d_branch_kind kind, int part,
                                  jp_order_kind order) {
    jp_g2d_branch_spec s;
    s.kind = kind;
    s.part = part;
    s.order = order;
    return s;
}

int jp_g2d_arm_lookup(const char *arm, jp_g2d_arm_def *def) {
    memset(def, 0, sizeof *def);
    def->arm = arm;
    def->spec_l = spec_of(JP_G2D_S_SPLIT, 0, JP_ORDER_SQUARE_SPIRAL);
    def->spec_r = spec_of(JP_G2D_S_SPLIT, 1, JP_ORDER_SQUARE_SPIRAL);
    if (strcmp(arm, "D0") == 0) {
        def->is_single = 1; def->K = 1;
        def->spec_l = spec_of(JP_G2D_U_FULL, 0, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D1") == 0) {
        def->is_single = 1; def->K = 1;
        def->spec_l = spec_of(JP_G2D_S_FULL, 0, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D2") == 0) {
        def->is_single = 1; def->K = 1;
        def->spec_l = spec_of(JP_G2D_C_FULL, 0, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D3") == 0) {
        def->K = 1;
    } else if (strcmp(arm, "D4") == 0) {
        def->K = 1;
        def->spec_l = spec_of(JP_G2D_C_PARITY, 0, JP_ORDER_SQUARE_SPIRAL);
        def->spec_r = spec_of(JP_G2D_C_PARITY, 1, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D5") == 0) {
        def->K = 1;
        def->spec_r = spec_of(JP_G2D_C_PARITY, 1, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D6") == 0) {
        def->K = 4;
    } else if (strcmp(arm, "D7") == 0) {
        def->K = 4;
        def->spec_l = spec_of(JP_G2D_C_PARITY, 0, JP_ORDER_SQUARE_SPIRAL);
        def->spec_r = spec_of(JP_G2D_C_PARITY, 1, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D8") == 0) {
        def->K = 4;
        def->spec_r = spec_of(JP_G2D_C_PARITY, 1, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D9") == 0) {
        def->K = 4;
        def->spec_l = spec_of(JP_G2D_C_PARITY, 0, JP_ORDER_SQUARE_SPIRAL);
        def->spec_r = spec_of(JP_G2D_S_SPLIT, 1, JP_ORDER_SQUARE_SPIRAL);
    } else if (strcmp(arm, "D10") == 0) {
        def->K = 4;
        def->spec_l = spec_of(JP_G2D_U_PART, 0, JP_ORDER_SQUARE_SPIRAL);
        def->spec_r = spec_of(JP_G2D_U_PART, 1, JP_ORDER_SQUARE_SPIRAL);
    } else {
        return -1;
    }
    return 0;
}

int jp_g2d_branch_model_load(const char *run_dir, const jp_config *cfg,
                             int N, jp_g2d_branch_model *bm) {
    memset(bm, 0, sizeof *bm);
    char ckpt_path[1200];
    snprintf(ckpt_path, sizeof ckpt_path, "%s/checkpoint.bin", run_dir);
    if (jp_checkpoint_load(ckpt_path, &bm->ck) != 0) {
        fprintf(stderr, "g2d: cannot load branch checkpoint %s\n", ckpt_path);
        return -1;
    }
    int D = bm->ck.d_model, Q = bm->ck.n_queries;
    int enc_layers = jp_config_get_int(cfg, "encoder_layers", 2);
    int pred_layers = jp_config_get_int(cfg, "predictor_layers", 2);
    int n_heads = jp_config_get_int(cfg, "n_heads", 4);
    jp_encoder_config ecfg = { D, enc_layers, n_heads, N, 0 };
    bm->enc = jp_encoder_create(&ecfg);
    bm->teacher_enc = jp_encoder_create(&ecfg);
    jp_predictor_config pcfg = { D, pred_layers, n_heads, Q, N, 0 };
    bm->pred = jp_predictor_create(&pcfg);
    if (!bm->enc || !bm->teacher_enc || !bm->pred) {
        jp_g2d_branch_model_free(bm);
        return -1;
    }
    if (jp_encoder_set_weights(bm->enc, bm->ck.enc_w, bm->ck.enc_n) != 0 ||
        jp_encoder_set_weights(bm->teacher_enc, bm->ck.teacher_w,
                               bm->ck.enc_n) != 0 ||
        jp_predictor_set_weights(bm->pred, bm->ck.pred_w, bm->ck.pred_n) != 0) {
        fprintf(stderr, "g2d: branch checkpoint shape mismatch in %s\n",
                run_dir);
        jp_g2d_branch_model_free(bm);
        return -1;
    }
    bm->D = D;
    bm->Q = Q;
    bm->N = N;
    bm->step = bm->ck.step;
    /* teacher hash from the weights themselves (authoritative) */
    jp_teacher_config tcfg = { 0.99f, 0 };
    jp_teacher *t = jp_teacher_create(&tcfg);
    if (!t || jp_teacher_init_from(t, bm->ck.teacher_w, bm->ck.enc_n) != 0 ||
        jp_teacher_hash(t, bm->teacher_sha) != 0) {
        if (t) jp_teacher_destroy(t);
        jp_g2d_branch_model_free(bm);
        return -1;
    }
    jp_teacher_destroy(t);
    const char *rid = strrchr(run_dir, '/');
    snprintf(bm->run_id, sizeof bm->run_id, "%s", rid ? rid + 1 : run_dir);
    return 0;
}

void jp_g2d_branch_model_free(jp_g2d_branch_model *bm) {
    if (!bm) return;
    if (bm->enc) jp_encoder_destroy(bm->enc);
    if (bm->teacher_enc) jp_encoder_destroy(bm->teacher_enc);
    if (bm->pred) jp_predictor_destroy(bm->pred);
    jp_checkpoint_free(&bm->ck);
    memset(bm, 0, sizeof *bm);
}

int jp_g2d_scene_cache_build(jp_g2d_branch_model *bm,
                             const jp_split_data *sd, int s,
                             const jp_query_grid *grid,
                             const jp_config *cfg,
                             const jp_dataset_params *dp,
                             jp_g2d_scene_cache *sc) {
    memset(sc, 0, sizeof *sc);
    int T = sd->T, N = sd->N, Q = bm->Q, D = bm->D;
    sc->T = T; sc->N = N; sc->Q = Q; sc->D = D;
    sc->ctx_lat = malloc(sizeof(float) * (size_t)T * N * D);
    sc->ctx_pool = malloc(sizeof(float) * (size_t)T * Q * D);
    sc->tgt = malloc(sizeof(float) * (size_t)T * Q * D);
    sc->tgt_mask = malloc((size_t)T * Q);
    sc->prop = malloc(sizeof(float) * (size_t)T * T * Q * D);
    float *xy_norm = malloc(sizeof(float) * (size_t)N * 2);
    float *tgt_lat = malloc(sizeof(float) * (size_t)N * D);
    float *meta = malloc(sizeof(float) * (size_t)Q * JP_QUERY_META);
    unsigned char *pmask = malloc((size_t)Q);
    if (!sc->ctx_lat || !sc->ctx_pool || !sc->tgt || !sc->tgt_mask ||
        !sc->prop || !xy_norm || !tgt_lat || !meta || !pmask) {
        free(xy_norm); free(tgt_lat); free(meta); free(pmask);
        jp_g2d_scene_cache_free(sc);
        return -1;
    }
    for (int t = 0; t < T; t++) {
        jp_run_xy_normalized(sd, s, t, xy_norm);
        const float *rgb = jp_split_rgb(sd, s, t);
        const float *ray = jp_split_ray(sd, s, t);
        const unsigned char *valid = jp_split_valid(sd, s, t);
        if (jp_encoder_forward(bm->enc, rgb, xy_norm, ray, valid, N,
                               sc->ctx_lat + (size_t)t * N * D) != 0)
            goto fail;
        jp_pool_targets(sc->ctx_lat + (size_t)t * N * D,
                        jp_split_xy(sd, s, t), valid, N, D, grid, sd->W,
                        sd->H, sc->ctx_pool + (size_t)t * Q * D, pmask);
        if (jp_encoder_forward(bm->teacher_enc, rgb, xy_norm, ray, valid, N,
                               tgt_lat) != 0)
            goto fail;
        jp_pool_targets(tgt_lat, jp_split_xy(sd, s, t), valid, N, D, grid,
                        sd->W, sd->H, sc->tgt + (size_t)t * Q * D,
                        sc->tgt_mask + (size_t)t * Q);
    }
    for (int tc = 0; tc < T; tc++)
        for (int tt = tc + 1; tt < T; tt++) {
            jp_query_grid_meta(grid, cfg, dp, tt, meta);
            if (jp_predictor_forward(bm->pred,
                                     sc->ctx_lat + (size_t)tc * N * D,
                                     jp_split_valid(sd, s, tc), N, meta, Q,
                                     sc->prop + ((size_t)tc * T + tt) * Q * D)
                != 0)
                goto fail;
        }
    free(xy_norm); free(tgt_lat); free(meta); free(pmask);
    return 0;
fail:
    free(xy_norm); free(tgt_lat); free(meta); free(pmask);
    jp_g2d_scene_cache_free(sc);
    return -1;
}

void jp_g2d_scene_cache_free(jp_g2d_scene_cache *sc) {
    if (!sc) return;
    free(sc->ctx_lat); free(sc->ctx_pool); free(sc->tgt);
    free(sc->tgt_mask); free(sc->prop);
    memset(sc, 0, sizeof *sc);
}

int jp_g2d_control_parse(const char *name, jp_g2d_control *ctrl) {
    struct { const char *n; jp_g2d_control c; } tab[] = {
        { "correct", JP_G2D_CTRL_CORRECT },
        { "shuffle", JP_G2D_CTRL_SHUFFLE },
        { "wrongscene", JP_G2D_CTRL_WRONGSCENE },
        { "drop-l", JP_G2D_CTRL_DROP_L },
        { "drop-r", JP_G2D_CTRL_DROP_R },
        { "zero-l", JP_G2D_CTRL_ZERO_L },
        { "zero-r", JP_G2D_CTRL_ZERO_R },
        { "swap", JP_G2D_CTRL_SWAP },
        { "replace-l", JP_G2D_CTRL_REPLACE_L },
        { "replace-r", JP_G2D_CTRL_REPLACE_R },
    };
    for (size_t i = 0; i < sizeof tab / sizeof tab[0]; i++)
        if (strcmp(name, tab[i].n) == 0) { *ctrl = tab[i].c; return 0; }
    return -1;
}

/* Fill one event from a scene cache + branch data. */
static int fill_event(jp_g2d_event *ev, jp_g2d_branch_model *bm,
                      const jp_g2d_branch_spec *spec,
                      jp_g2d_scene_cache *cache,
                      const jp_g2d_branch_data *data,
                      uint64_t scene_seed, int s, int t, int tau) {
    const jp_split_data *sd = &data->sd;
    int N = sd->N, Q = bm->Q, D = bm->D;
    if (jp_g2d_event_alloc(ev, N, Q, D) != 0) return -1;
    ev->scene_id = scene_seed;
    ev->frame_id = (uint32_t)t;
    ev->target_frame = (uint32_t)tau;
    ev->timestamp_ticks = (uint64_t)t;
    ev->view_id = 0;
    ev->geometry_id = (uint32_t)spec->kind;
    ev->branch_id = (uint32_t)jp_g2d_branch_slot(spec);
    ev->model_version = (uint32_t)bm->step;
    size_t fr = (size_t)s * sd->T + t;
    ev->taps = (uint64_t)data->frame_taps[fr];
    ev->source_refs = (uint64_t)data->frame_refs[fr];
    ev->unique_pixels = (uint64_t)data->frame_unique[fr];
    memcpy(ev->proposal,
           cache->prop + ((size_t)t * cache->T + tau) * Q * D,
           sizeof(float) * (size_t)Q * D);
    memcpy(ev->context, cache->ctx_pool + (size_t)t * Q * D,
           sizeof(float) * (size_t)Q * D);
    memcpy(ev->uv, jp_split_xy(sd, s, t), sizeof(float) * (size_t)N * 2);
    memcpy(ev->footprint, data->fp_area + fr * (size_t)N,
           sizeof(float) * (size_t)N);
    memcpy(ev->valid, jp_split_valid(sd, s, t), (size_t)N);
    uint32_t vc = 0;
    for (int n = 0; n < N; n++) if (ev->valid[n]) vc++;
    ev->valid_tokens = vc;
    return jp_g2d_event_commit(ev);
}

int jp_g2d_assemble(const jp_g2d_arm_def *def,
                    jp_g2d_branch_model *models[2],
                    jp_g2d_scene_cache *caches[2],
                    jp_g2d_scene_cache *wrong[2],
                    const jp_g2d_branch_data *datas[2],
                    const jp_g2d_branch_data *wrong_datas[2],
                    const jp_dataset_params *dp, int split, int s,
                    int s_wrong, int tau, jp_g2d_control ctrl,
                    const jp_query_grid *grid, const jp_config *cfg,
                    float *prop_out, unsigned char *valid_out,
                    float *meta_out) {
    int K = def->K;
    int Q = models[0]->Q, D = models[0]->D;
    jp_query_grid_meta(grid, cfg, dp, tau, meta_out);
    memset(prop_out, 0, sizeof(float) * (size_t)2 * K * Q * D);
    memset(valid_out, 0, (size_t)2 * K);
    uint64_t seed_s = jp_dataset_scene_seed(dp, split, s);
    const jp_g2d_branch_spec *specs[2] = { &def->spec_l, &def->spec_r };
    int nb = def->is_single ? 1 : 2;
    for (int b = 0; b < nb; b++) {
        jp_g2d_history hist, whist;
        if (jp_g2d_history_init(&hist, K) != 0) return -1;
        int use_wrong = ctrl == JP_G2D_CTRL_WRONGSCENE && wrong &&
                        wrong[b] && wrong_datas && wrong_datas[b];
        if (use_wrong && jp_g2d_history_init(&whist, K) != 0) {
            jp_g2d_history_free(&hist);
            return -1;
        }
        uint64_t seed_w = use_wrong
            ? jp_dataset_scene_seed(dp, split, s_wrong) : 0;
        int rc = 0;
        for (int t = 0; t < tau && rc == 0; t++) {
            jp_g2d_event ev;
            if (fill_event(&ev, models[b], specs[b], caches[b], datas[b],
                           seed_s, s, t, tau) != 0)
                rc = -1;
            else {
                if (jp_g2d_history_append(&hist, &ev) != JP_G2D_HIST_OK)
                    rc = -1;
                jp_g2d_event_free(&ev);
            }
            if (rc == 0 && use_wrong) {
                jp_g2d_event wev;
                if (fill_event(&wev, models[b], specs[b], wrong[b],
                               wrong_datas[b], seed_w, s_wrong, t, tau) != 0)
                    rc = -1;
                else {
                    if (jp_g2d_history_append(&whist, &wev) != JP_G2D_HIST_OK)
                        rc = -1;
                    jp_g2d_event_free(&wev);
                }
            }
        }
        if (rc == 0) {
            for (int a = 0; a < K; a++) {
                const jp_g2d_history *h = &hist;
                if (use_wrong && a >= 1) h = &whist;
                const jp_g2d_event *ev = jp_g2d_history_get(h, a);
                if (!ev) continue;
                memcpy(prop_out + ((size_t)b * K + a) * (size_t)Q * D,
                       ev->proposal, sizeof(float) * (size_t)Q * D);
                valid_out[b * K + a] = 1;
            }
        }
        jp_g2d_history_free(&hist);
        if (use_wrong) jp_g2d_history_free(&whist);
        if (rc != 0) return -1;
    }
    /* controls that act on the assembled input */
    size_t branch_floats = (size_t)K * Q * D;
    switch (ctrl) {
    case JP_G2D_CTRL_SHUFFLE:
        for (int b = 0; b < nb; b++) {
            int navail = 0;
            while (navail < K && valid_out[b * K + navail]) navail++;
            for (int a = 0; a < navail / 2; a++) {
                int a2 = navail - 1 - a;
                float *p1 = prop_out + ((size_t)b * K + a) * (size_t)Q * D;
                float *p2 = prop_out + ((size_t)b * K + a2) * (size_t)Q * D;
                for (int i = 0; i < Q * D; i++) {
                    float tmp = p1[i]; p1[i] = p2[i]; p2[i] = tmp;
                }
            }
        }
        break;
    case JP_G2D_CTRL_DROP_L:
        memset(prop_out, 0, sizeof(float) * branch_floats);
        memset(valid_out, 0, (size_t)K);
        break;
    case JP_G2D_CTRL_DROP_R:
        if (nb == 2) {
            memset(prop_out + branch_floats, 0, sizeof(float) * branch_floats);
            memset(valid_out + K, 0, (size_t)K);
        }
        break;
    case JP_G2D_CTRL_ZERO_L:
        memset(prop_out, 0, sizeof(float) * branch_floats);
        break;
    case JP_G2D_CTRL_ZERO_R:
        if (nb == 2)
            memset(prop_out + branch_floats, 0, sizeof(float) * branch_floats);
        break;
    case JP_G2D_CTRL_SWAP:
        if (nb == 2) {
            float *tmp = malloc(sizeof(float) * branch_floats);
            if (!tmp) return -1;
            memcpy(tmp, prop_out, sizeof(float) * branch_floats);
            memcpy(prop_out, prop_out + branch_floats,
                   sizeof(float) * branch_floats);
            memcpy(prop_out + branch_floats, tmp,
                   sizeof(float) * branch_floats);
            free(tmp);
            for (int a = 0; a < K; a++) {
                unsigned char t = valid_out[a];
                valid_out[a] = valid_out[K + a];
                valid_out[K + a] = t;
            }
        }
        break;
    case JP_G2D_CTRL_REPLACE_L:
        if (nb == 2) {
            memcpy(prop_out, prop_out + branch_floats,
                   sizeof(float) * branch_floats);
            memcpy(valid_out, valid_out + K, (size_t)K);
        }
        break;
    case JP_G2D_CTRL_REPLACE_R:
        if (nb == 2) {
            memcpy(prop_out + branch_floats, prop_out,
                   sizeof(float) * branch_floats);
            memcpy(valid_out + K, valid_out, (size_t)K);
        }
        break;
    default:
        break;
    }
    return 0;
}
