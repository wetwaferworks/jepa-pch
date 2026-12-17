/* boot22.c ... scene-grouped paired bootstrap (gate G2.2,
 * protocol freeze section 3). Reads a probe22 per-scene CSV,
 * resamples scenes with replacement, applies the same resample
 * to both sources (paired), and reports the percentile 95
 * percent interval of the mean per-scene difference. Scenes are
 * the resampling unit; tokens and frames never enter as
 * independent observations. Deterministic: the resampling RNG
 * is jp_rng seeded by the caller (frozen seed 20261217). */
#include "diag22.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rng.h"

#define BOOT_MAX_SCENES 4096

typedef struct {
    double dsum[BOOT_MAX_SCENES];
    long dn[BOOT_MAX_SCENES];
    long ic[BOOT_MAX_SCENES];
    long in[BOOT_MAX_SCENES];
    int nscenes;
} src_scenes;

static int load_source(const char *path, const char *name, src_scenes *out) {
    memset(out, 0, sizeof *out);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char line[512];
    int found = 0;
    if (!fgets(line, sizeof line, f)) { fclose(f); return -1; } /* header */
    while (fgets(line, sizeof line, f)) {
        char src[32];
        int scene;
        double ds;
        long dn, ic, in;
        if (sscanf(line, "%31[^,],%d,%lf,%ld,%ld,%ld",
                   src, &scene, &ds, &dn, &ic, &in) != 6)
            continue;
        if (strcmp(src, name) != 0) continue;
        if (scene < 0 || scene >= BOOT_MAX_SCENES) { fclose(f); return -1; }
        out->dsum[scene] = ds;
        out->dn[scene] = dn;
        out->ic[scene] = ic;
        out->in[scene] = in;
        if (scene + 1 > out->nscenes) out->nscenes = scene + 1;
        found = 1;
    }
    fclose(f);
    return found ? 0 : -1;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int jp_boot22_run(const char *csv_path, const char *trained,
                  const char *random, int mode, double range, long draws,
                  unsigned long seed) {
    if (mode == 0 && range <= 0.0) {
        fprintf(stderr, "boot22: depth mode needs a positive --range\n");
        return 2;
    }
    src_scenes tr, ra;
    if (load_source(csv_path, trained, &tr) != 0 ||
        load_source(csv_path, random, &ra) != 0) {
        fprintf(stderr, "boot22: source not found in %s\n", csv_path);
        return 2;
    }
    int nsc = tr.nscenes < ra.nscenes ? tr.nscenes : ra.nscenes;
    double *diff = malloc(sizeof(double) * (size_t)nsc);
    if (!diff) return 1;
    int m = 0;
    for (int s = 0; s < nsc; s++) {
        if (mode == 0) {
            if (tr.dn[s] <= 0 || ra.dn[s] <= 0) continue;
            double mt = tr.dsum[s] / (double)tr.dn[s];
            double mr = ra.dsum[s] / (double)ra.dn[s];
            diff[m++] = (mr - mt) / range;   /* positive favors trained */
        } else {
            if (tr.in[s] <= 0 || ra.in[s] <= 0) continue;
            double at = (double)tr.ic[s] / (double)tr.in[s];
            double ar = (double)ra.ic[s] / (double)ra.in[s];
            diff[m++] = at - ar;   /* positive favors trained */
        }
    }
    if (m <= 0) {
        fprintf(stderr, "boot22: no paired scenes\n");
        return 1;
    }
    double obs = 0.0, lo = 0.0, hi = 0.0, bmean = 0.0;
    if (jp_boot22_stats(diff, m, draws, seed, &obs, &lo, &hi, &bmean) != 0)
        return 1;
    printf("boot22 %s: %s vs %s over %d scenes, %ld draws, seed %lu: "
           "observed %.6f, bootstrap mean %.6f, 95%% CI [%.6f, %.6f]\n",
           mode == 0 ? "depth (random - trained MAE)" : "identity (trained - random acc)",
           trained, random, m, draws, seed, obs, bmean, lo, hi);
    free(diff);
    return 0;
}

int jp_boot22_stats(const double *diff, int m, long draws,
                    unsigned long seed, double *obs_out, double *lo_out,
                    double *hi_out, double *bmean_out) {
    if (m <= 0 || draws <= 0) return -1;
    double obs = 0.0;
    for (int i = 0; i < m; i++) obs += diff[i];
    obs /= (double)m;
    double *stats = malloc(sizeof(double) * (size_t)draws);
    if (!stats) return -1;
    jp_rng rng;
    jp_rng_seed(&rng, (uint64_t)seed);
    for (long b = 0; b < draws; b++) {
        double s = 0.0;
        for (int i = 0; i < m; i++)
            s += diff[jp_rng_int(&rng, m)];
        stats[b] = s / (double)m;
    }
    qsort(stats, (size_t)draws, sizeof(double), cmp_double);
    double bmean = 0.0;
    for (long b = 0; b < draws; b++) bmean += stats[b];
    bmean /= (double)draws;
    if (obs_out) *obs_out = obs;
    if (lo_out) *lo_out = stats[(long)(0.025 * (double)(draws - 1))];
    if (hi_out) *hi_out = stats[(long)(0.975 * (double)(draws - 1))];
    if (bmean_out) *bmean_out = bmean;
    free(stats);
    return 0;
}
