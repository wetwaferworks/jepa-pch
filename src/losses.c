/* losses.c ... latent objective and non-collapse diagnostics
 * (brief sections 6.1 and 6.2). The diagnostics are reported
 * numerically by the training and evaluation drivers; a low loss
 * with a flat representation is a failed run, and these numbers
 * are how that is caught. */
#include "losses.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

float jp_loss_latent_mse(const float *z_hat, const float *z_target,
                         const unsigned char *mask, int Q, int D) {
    double total = 0.0;
    long counted = 0;
    for (int q = 0; q < Q; q++) {
        if (mask && !mask[q]) continue;
        const float *a = z_hat + (size_t)q * D;
        const float *b = z_target + (size_t)q * D;
        double s = 0.0;
        for (int d = 0; d < D; d++) {
            double e = (double)a[d] - b[d];
            s += e * e;
        }
        total += s;
        counted++;
    }
    if (counted == 0) return 0.0f;
    return (float)(total / (double)counted);
}

/* Eigenvalues of a symmetric DxD matrix by cyclic Jacobi sweeps.
 * Input is copied; eigenvalues land in evals (unsorted). */
static void jacobi_eigenvalues(const double *Ain, int D, double *evals) {
    double *A = malloc(sizeof(double) * (size_t)D * D);
    if (!A) {
        for (int i = 0; i < D; i++) evals[i] = 0.0;
        return;
    }
    memcpy(A, Ain, sizeof(double) * (size_t)D * D);
    for (int sweep = 0; sweep < 100; sweep++) {
        double off = 0.0;
        for (int p = 0; p < D; p++)
            for (int q = p + 1; q < D; q++)
                off += A[(size_t)p * D + q] * A[(size_t)p * D + q];
        if (off < 1e-24) break;
        for (int p = 0; p < D; p++) {
            for (int q = p + 1; q < D; q++) {
                double apq = A[(size_t)p * D + q];
                if (fabs(apq) < 1e-300) continue;
                double app = A[(size_t)p * D + p];
                double aqq = A[(size_t)q * D + q];
                double theta = 0.5 * atan2(2.0 * apq, aqq - app);
                double c = cos(theta), s = sin(theta);
                for (int k = 0; k < D; k++) {
                    double akp = A[(size_t)k * D + p];
                    double akq = A[(size_t)k * D + q];
                    A[(size_t)k * D + p] = c * akp + s * akq;
                    A[(size_t)k * D + q] = -s * akp + c * akq;
                }
                for (int k = 0; k < D; k++) {
                    double apk = A[(size_t)p * D + k];
                    double aqk = A[(size_t)q * D + k];
                    A[(size_t)p * D + k] = c * apk + s * aqk;
                    A[(size_t)q * D + k] = -s * apk + c * aqk;
                }
            }
        }
    }
    for (int i = 0; i < D; i++) evals[i] = A[(size_t)i * D + i];
    free(A);
}

void jp_collapse_diagnostics(const float *z, int B, int D,
                             const float *mean_target, jp_collapse_stats *out) {
    memset(out, 0, sizeof *out);
    if (B <= 0 || D <= 0) return;

    double *mean = calloc((size_t)D, sizeof(double));
    double *cov = calloc((size_t)D * D, sizeof(double));
    double *evals = malloc(sizeof(double) * (size_t)D);
    if (!mean || !cov || !evals) {
        free(mean); free(cov); free(evals);
        return;
    }
    for (int i = 0; i < B; i++)
        for (int d = 0; d < D; d++) mean[d] += z[(size_t)i * D + d];
    for (int d = 0; d < D; d++) mean[d] /= (double)B;

    /* Mean-predictor MSE: against the supplied mean if given (the
     * honest cross-split yardstick), else against this batch's own
     * mean (which is exactly the target variance). */
    double mse = 0.0;
    for (int i = 0; i < B; i++)
        for (int d = 0; d < D; d++) {
            double ref = mean_target ? (double)mean_target[d] : mean[d];
            double e = z[(size_t)i * D + d] - ref;
            mse += e * e;
        }
    out->mean_predictor_mse = (float)(mse / (double)B);

    double std_min = 1e30, std_sum = 0.0;
    for (int i = 0; i < B; i++)
        for (int a = 0; a < D; a++) {
            double ea = z[(size_t)i * D + a] - mean[a];
            for (int b = 0; b < D; b++)
                cov[(size_t)a * D + b] += ea * (z[(size_t)i * D + b] - mean[b]);
        }
    for (int a = 0; a < D; a++) {
        for (int b = 0; b < D; b++) cov[(size_t)a * D + b] /= (double)B;
        double sd = sqrt(cov[(size_t)a * D + a] > 0 ? cov[(size_t)a * D + a] : 0.0);
        std_sum += sd;
        if (sd < std_min) std_min = sd;
    }
    out->min_channel_std = (float)std_min;
    out->mean_channel_std = (float)(std_sum / (double)D);

    jacobi_eigenvalues(cov, D, evals);
    double trace = 0.0;
    for (int d = 0; d < D; d++) if (evals[d] > 0) trace += evals[d];
    if (trace > 0) {
        double ent = 0.0;
        for (int d = 0; d < D; d++) {
            if (evals[d] <= 0) continue;
            double p = evals[d] / trace;
            ent -= p * log(p);
        }
        out->effective_rank = (float)exp(ent);
    } else {
        out->effective_rank = 0.0f;
    }

    /* Mean pairwise distance over a deterministic sub-batch (all
     * pairs would be quadratic in the full row count). */
    int Bp = B < 512 ? B : 512;
    double dsum = 0.0;
    long npairs = 0;
    for (int i = 0; i < Bp; i++)
        for (int j = i + 1; j < Bp; j++) {
            double s = 0.0;
            for (int d = 0; d < D; d++) {
                double e = (double)z[(size_t)i * D + d] - z[(size_t)j * D + d];
                s += e * e;
            }
            dsum += sqrt(s);
            npairs++;
        }
    out->mean_pairwise_dist = npairs ? (float)(dsum / (double)npairs) : 0.0f;

    free(mean);
    free(cov);
    free(evals);
}
