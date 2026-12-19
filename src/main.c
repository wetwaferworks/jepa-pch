/* main.c ... the jepa_pch CLI (brief section 11, translated to C).
 *
 *   jepa_pch dataset   --config configs/smoke.conf --out data/manifests/smoke
 *   jepa_pch visualize --config configs/smoke.conf --out results/smoke/retina
 *   jepa_pch train     --config ... --arm B1 --seed 101 --out results/smoke/B1-s101
 *   jepa_pch evaluate  --run results/smoke/B1-s101 --split val
 *
 * dataset and visualize are real from G0/G1. train and evaluate
 * are real from G2 (arms B0 and B1; later arms report NOT RUN
 * with a nonzero exit until their gates implement them). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "dataset.h"
#include "diag22.h"
#include "dual.h"
#include "evaluate.h"
#include "probe21.h"
#include "probe22.h"
#include "train.h"
#include "visualize.h"

static const char *arg_value(int argc, char **argv, const char *name, const char *fallback) {
    for (int i = 0; i + 1 < argc; i++)
        if (strcmp(argv[i], name) == 0) return argv[i + 1];
    return fallback;
}

static int usage(void) {
    fprintf(stderr,
        "usage:\n"
        "  jepa_pch dataset   --config <conf> --out <dir>\n"
        "  jepa_pch visualize --config <conf> --out <dir>\n"
        "  jepa_pch train     --config <conf> --arm <B0|B1|...> --seed <n> --out <dir>   [gate G2]\n"
        "  jepa_pch evaluate  --run <dir> --split <train|val|test>                        [gate G2]\n"
        "  jepa_pch probe21   --run <dir> --split <train|val|test>                        [gate G2.1]\n"
        "  jepa_pch train22   --config <conf> --arm B1 --seed <n> --out <dir>\n"
        "                     --snap-root <dir> --snap-steps <k,k,...>                    [gate G2.2]\n"
        "  jepa_pch probe22   --run <dir> --split <train|val|test> [--ref <dir>]         [gate G2.2]\n"
        "  jepa_pch diag22    --run <dir> [--drift-vs <dir>]                              [gate G2.2]\n"
        "  jepa_pch boot22    --csv <file> --trained <src> --random <src>\n"
        "                     --mode <depth|identity> --range <depth range>               [gate G2.2]\n"
        "  jepa_pch train3    --config <conf> --arm <SOLO|H1|H2|H3|H4> --seed <n> --out <dir>\n"
        "                     [--snap-root <dir> --snap-steps <k,k,...>] [--retina uniform] [gate G3]\n"
        "  jepa_pch probe3    --run <dir> --split <train|val|test> [--fusion proj,attn]   [gate G3]\n");
    return 2;
}

int main(int argc, char **argv) {
    if (argc < 2) return usage();
    const char *cmd = argv[1];

    if (strcmp(cmd, "dataset") == 0 || strcmp(cmd, "visualize") == 0) {
        const char *cfg_path = arg_value(argc, argv, "--config", "configs/smoke.conf");
        const char *out = arg_value(argc, argv, "--out", NULL);
        if (!out) return usage();
        jp_config cfg;
        if (jp_config_load(&cfg, cfg_path) != 0) {
            fprintf(stderr, "error: cannot read config %s\n", cfg_path);
            return 2;
        }
        if (strcmp(cmd, "dataset") == 0) {
            jp_dataset_params dp;
            jp_dataset_params_from_config(&dp, &cfg);
            if (jp_dataset_generate(&dp, cfg_path, out) != 0) {
                fprintf(stderr, "error: dataset generation failed\n");
                return 1;
            }
            printf("dataset written to %s (train %d, val %d, test %d scenes)\n",
                   out, dp.split_counts[0], dp.split_counts[1], dp.split_counts[2]);
            return 0;
        }
        if (jp_visualize_run(&cfg, out) != 0) {
            fprintf(stderr, "error: visualize failed\n");
            return 1;
        }
        printf("visualization written to %s\n", out);
        return 0;
    }

    if (strcmp(cmd, "train") == 0) {
        const char *cfg_path = arg_value(argc, argv, "--config", "configs/smoke.conf");
        const char *arm = arg_value(argc, argv, "--arm", NULL);
        const char *seed_s = arg_value(argc, argv, "--seed", NULL);
        const char *out = arg_value(argc, argv, "--out", NULL);
        if (!arm || !seed_s || !out) return usage();
        return jp_train_run(cfg_path, arm, strtoul(seed_s, NULL, 10), out);
    }
    if (strcmp(cmd, "evaluate") == 0) {
        const char *run = arg_value(argc, argv, "--run", NULL);
        const char *split = arg_value(argc, argv, "--split", "val");
        if (!run) return usage();
        return jp_evaluate_run(run, split);
    }
    if (strcmp(cmd, "probe21") == 0) {
        const char *run = arg_value(argc, argv, "--run", NULL);
        const char *split = arg_value(argc, argv, "--split", "val");
        if (!run) return usage();
        return jp_probe21_run(run, split);
    }
    if (strcmp(cmd, "train22") == 0) {
        const char *cfg_path = arg_value(argc, argv, "--config", "configs/smoke.conf");
        const char *arm = arg_value(argc, argv, "--arm", NULL);
        const char *seed_s = arg_value(argc, argv, "--seed", NULL);
        const char *out = arg_value(argc, argv, "--out", NULL);
        const char *snap_root = arg_value(argc, argv, "--snap-root", NULL);
        const char *snap_steps = arg_value(argc, argv, "--snap-steps", NULL);
        const char *resume = arg_value(argc, argv, "--resume", NULL);
        if (!arm || !seed_s || !out || !snap_root || !snap_steps) return usage();
        long steps[32];
        int n = 0;
        char buf[512];
        snprintf(buf, sizeof buf, "%s", snap_steps);
        for (char *tok = strtok(buf, ","); tok && n < 32;
             tok = strtok(NULL, ","))
            steps[n++] = strtol(tok, NULL, 10);
        if (n == 0) return usage();
        jp_train_set_snapshot_plan(steps, n, snap_root);
        jp_train_set_resume_dir(resume);
        return jp_train_run(cfg_path, arm, strtoul(seed_s, NULL, 10), out);
    }
    if (strcmp(cmd, "probe22") == 0) {
        const char *run = arg_value(argc, argv, "--run", NULL);
        const char *split = arg_value(argc, argv, "--split", "val");
        const char *ref = arg_value(argc, argv, "--ref", NULL);
        if (!run) return usage();
        return jp_probe22_run(run, split, ref);
    }
    if (strcmp(cmd, "diag22") == 0) {
        const char *run = arg_value(argc, argv, "--run", NULL);
        const char *drift = arg_value(argc, argv, "--drift-vs", NULL);
        const char *out_name = arg_value(argc, argv, "--out-name", "diag22.json");
        if (!run) return usage();
        return jp_diag22_run(run, drift, out_name);
    }
    if (strcmp(cmd, "train3") == 0) {
        const char *cfg_path = arg_value(argc, argv, "--config", "configs/smoke.conf");
        const char *arm = arg_value(argc, argv, "--arm", NULL);
        const char *seed_s = arg_value(argc, argv, "--seed", NULL);
        const char *out = arg_value(argc, argv, "--out", NULL);
        const char *snap_root = arg_value(argc, argv, "--snap-root", NULL);
        const char *snap_steps = arg_value(argc, argv, "--snap-steps", NULL);
        const char *retina = arg_value(argc, argv, "--retina", NULL);
        if (!arm || !seed_s || !out) return usage();
        if (snap_root && snap_steps) {
            long steps[32];
            int n = 0;
            char buf[512];
            snprintf(buf, sizeof buf, "%s", snap_steps);
            for (char *tok = strtok(buf, ","); tok && n < 32;
                 tok = strtok(NULL, ","))
                steps[n++] = strtol(tok, NULL, 10);
            if (n == 0) return usage();
            jp_train3_set_snapshot_plan(steps, n, snap_root);
        }
        if (retina) jp_train3_set_retina_override(retina);
        return jp_train3_run(cfg_path, arm, strtoul(seed_s, NULL, 10), out);
    }
    if (strcmp(cmd, "probe3") == 0) {
        const char *run = arg_value(argc, argv, "--run", NULL);
        const char *split = arg_value(argc, argv, "--split", "val");
        const char *fusion = arg_value(argc, argv, "--fusion", NULL);
        if (!run) return usage();
        return jp_probe3_run(run, split, fusion);
    }
    if (strcmp(cmd, "boot22") == 0) {
        const char *csv = arg_value(argc, argv, "--csv", NULL);
        const char *trained = arg_value(argc, argv, "--trained", NULL);
        const char *random = arg_value(argc, argv, "--random", NULL);
        const char *mode_s = arg_value(argc, argv, "--mode", "depth");
        const char *range_s = arg_value(argc, argv, "--range", NULL);
        const char *draws_s = arg_value(argc, argv, "--draws", "2000");
        const char *seed_s = arg_value(argc, argv, "--seed", "20261217");
        if (!csv || !trained || !random) return usage();
        int mode = strcmp(mode_s, "identity") == 0 ? 1 : 0;
        /* Depth statistics are computed on raw MAE differences
         * divided by the split's depth range (normalization). */
        double range = range_s ? strtod(range_s, NULL) : 1.0;
        return jp_boot22_run(csv, trained, random, mode, range,
                             strtol(draws_s, NULL, 10),
                             strtoul(seed_s, NULL, 10));
    }

    return usage();
}
