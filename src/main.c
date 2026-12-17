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
#include "evaluate.h"
#include "probe21.h"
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
        "  jepa_pch probe21   --run <dir> --split <train|val|test>                        [gate G2.1]\n");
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

    return usage();
}
