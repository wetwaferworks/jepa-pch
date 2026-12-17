/* probes.c ... linear ridge probe on frozen features (brief 9).
 * Features are standardized with the fitting split's statistics;
 * the normal equations are solved in double precision by Gaussian
 * elimination with partial pivoting. The probe is fitted and
 * applied by the evaluation driver only; nothing here can reach
 * back into the model it measures. */
#include "probes.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct jp_probe {
    jp_probe_config cfg;
    int fitted;
    float *w;          /* [d_in] weights on standardized features */
    float *fmean;      /* [d_in] */
    float *fscale;     /* [d_in] */
    float y_mean;
};

jp_probe *jp_probe_create(const jp_probe_config *cfg) {
    jp_probe *p = calloc(1, sizeof *p);
    if (!p || !cfg || cfg->d_in <= 0) { free(p); return NULL; }
    p->cfg = *cfg;
    p->w = calloc((size_t)cfg->d_in, sizeof(float));
    p->fmean = calloc((size_t)cfg->d_in, sizeof(float));
    p->fscale = malloc(sizeof(float) * (size_t)cfg->d_in);
    if (!p->w || !p->fmean || !p->fscale) { jp_probe_destroy(p); return NULL; }
    for (int i = 0; i < cfg->d_in; i++) p->fscale[i] = 1.0f;
    return p;
}

void jp_probe_destroy(jp_probe *p) {
    if (!p) return;
    free(p->w); free(p->fmean); free(p->fscale);
    free(p);
}

int jp_probe_fit(jp_probe *p, const float *X, const float *y,
                 const unsigned char *mask, long n, double lambda) {
    int D = p->cfg.d_in;
    long m = 0;
    for (long i = 0; i < n; i++) if (!mask || mask[i]) m++;
    if (m <= 0) return -1;

    double *mean = calloc((size_t)D, sizeof(double));
    double *A = calloc((size_t)D * D, sizeof(double));
    double *b = calloc((size_t)D, sizeof(double));
    double *sol = calloc((size_t)D, sizeof(double));
    if (!mean || !A || !b || !sol) {
        free(mean); free(A); free(b); free(sol);
        return -1;
    }
    double ymean = 0.0;
    for (long i = 0; i < n; i++) {
        if (mask && !mask[i]) continue;
        ymean += y[i];
        for (int d = 0; d < D; d++) mean[d] += X[(size_t)i * D + d];
    }
    ymean /= (double)m;
    for (int d = 0; d < D; d++) mean[d] /= (double)m;
    double *var = calloc((size_t)D, sizeof(double));
    if (!var) { free(mean); free(A); free(b); free(sol); return -1; }
    for (long i = 0; i < n; i++) {
        if (mask && !mask[i]) continue;
        for (int d = 0; d < D; d++) {
            double e = X[(size_t)i * D + d] - mean[d];
            var[d] += e * e;
        }
    }
    for (int d = 0; d < D; d++) {
        var[d] = sqrt(var[d] / (double)m);
        if (var[d] < 1e-8) var[d] = 1.0; /* constant feature: scale 1, weight will be ~0 */
        p->fmean[d] = (float)mean[d];
        p->fscale[d] = (float)var[d];
    }
    for (long i = 0; i < n; i++) {
        if (mask && !mask[i]) continue;
        double yc = y[i] - ymean;
        for (int a = 0; a < D; a++) {
            double xa = (X[(size_t)i * D + a] - mean[a]) / var[a];
            b[a] += xa * yc;
            for (int c = 0; c < D; c++)
                A[(size_t)a * D + c] += xa * (X[(size_t)i * D + c] - mean[c]) / var[c];
        }
    }
    for (int a = 0; a < D; a++) A[(size_t)a * D + a] += lambda * (double)m;

    /* Gaussian elimination with partial pivoting. */
    for (int col = 0; col < D; col++) {
        int piv = col;
        double best = fabs(A[(size_t)col * D + col]);
        for (int r = col + 1; r < D; r++) {
            double v = fabs(A[(size_t)r * D + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-12) { A[(size_t)col * D + col] = 1e-12; piv = col; }
        if (piv != col) {
            for (int c = 0; c < D; c++) {
                double tmp = A[(size_t)col * D + c];
                A[(size_t)col * D + c] = A[(size_t)piv * D + c];
                A[(size_t)piv * D + c] = tmp;
            }
            double tmp = b[col]; b[col] = b[piv]; b[piv] = tmp;
        }
        double diag = A[(size_t)col * D + col];
        for (int r = col + 1; r < D; r++) {
            double f = A[(size_t)r * D + col] / diag;
            if (f == 0.0) continue;
            for (int c = col; c < D; c++) A[(size_t)r * D + c] -= f * A[(size_t)col * D + c];
            b[r] -= f * b[col];
        }
    }
    for (int r = D - 1; r >= 0; r--) {
        double s = b[r];
        for (int c = r + 1; c < D; c++) s -= A[(size_t)r * D + c] * sol[c];
        sol[r] = s / A[(size_t)r * D + r];
    }
    for (int d = 0; d < D; d++) p->w[d] = (float)sol[d];
    p->y_mean = (float)ymean;
    p->fitted = 1;
    free(mean); free(var); free(A); free(b); free(sol);
    return 0;
}

float jp_probe_predict(const jp_probe *p, const float *x) {
    if (!p->fitted) return 0.0f;
    double s = p->y_mean;
    for (int d = 0; d < p->cfg.d_in; d++)
        s += p->w[d] * ((x[d] - p->fmean[d]) / p->fscale[d]);
    return (float)s;
}
