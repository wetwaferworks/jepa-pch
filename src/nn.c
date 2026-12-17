/* nn.c ... see nn.h. Plain FP32 loops; determinism on a given
 * machine comes from fixed loop order, as with the renderer. */
#include "nn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "types.h"

float jp_nn_gauss(jp_rng *r) {
    double u1 = jp_rng_uniform(r);
    double u2 = jp_rng_uniform(r);
    if (u1 < 1e-12) u1 = 1e-12;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * JP_PI * u2));
}

void jp_nn_init_mat(jp_rng *r, float *w, int rows, int cols) {
    float scale = sqrtf(2.0f / (float)(rows + cols));
    for (long i = 0; i < (long)rows * cols; i++) w[i] = jp_nn_gauss(r) * scale;
}

void jp_nn_linear_fwd(const float *W, const float *b, const float *x,
                      int n, int in, int out, float *y) {
    for (int r = 0; r < n; r++) {
        const float *xr = x + (size_t)r * in;
        float *yr = y + (size_t)r * out;
        for (int o = 0; o < out; o++) {
            const float *Wo = W + (size_t)o * in;
            float s = b ? b[o] : 0.0f;
            for (int i = 0; i < in; i++) s += Wo[i] * xr[i];
            yr[o] = s;
        }
    }
}

void jp_nn_linear_bwd(const float *W, const float *x, const float *dy,
                      int n, int in, int out,
                      float *dW, float *db, float *dx) {
    if (dx) memset(dx, 0, sizeof(float) * (size_t)n * in);
    for (int r = 0; r < n; r++) {
        const float *xr = x + (size_t)r * in;
        const float *dyr = dy + (size_t)r * out;
        float *dxr = dx ? dx + (size_t)r * in : NULL;
        for (int o = 0; o < out; o++) {
            float d = dyr[o];
            if (db) db[o] += d;
            float *dWo = dW ? dW + (size_t)o * in : NULL;
            const float *Wo = W + (size_t)o * in;
            for (int i = 0; i < in; i++) {
                if (dWo) dWo[i] += d * xr[i];
                if (dxr) dxr[i] += d * Wo[i];
            }
        }
    }
}

void jp_nn_layernorm_fwd(const float *g, const float *b, const float *x,
                         int n, int d, float *y, float *mean, float *rstd) {
    const float eps = 1e-5f;
    for (int r = 0; r < n; r++) {
        const float *xr = x + (size_t)r * d;
        float *yr = y + (size_t)r * d;
        double mu = 0.0;
        for (int i = 0; i < d; i++) mu += xr[i];
        mu /= (double)d;
        double var = 0.0;
        for (int i = 0; i < d; i++) {
            double e = xr[i] - mu;
            var += e * e;
        }
        var /= (double)d;
        float rs = (float)(1.0 / sqrt(var + eps));
        mean[r] = (float)mu;
        rstd[r] = rs;
        for (int i = 0; i < d; i++)
            yr[i] = (xr[i] - (float)mu) * rs * g[i] + b[i];
    }
}

void jp_nn_layernorm_bwd(const float *g, const float *x, const float *dy,
                         const float *mean, const float *rstd,
                         int n, int d, float *dg, float *db, float *dx) {
    for (int r = 0; r < n; r++) {
        const float *xr = x + (size_t)r * d;
        const float *dyr = dy + (size_t)r * d;
        float *dxr = dx + (size_t)r * d;
        float mu = mean[r], rs = rstd[r];
        double s1 = 0.0, s2 = 0.0;
        for (int i = 0; i < d; i++) {
            float xhat = (xr[i] - mu) * rs;
            float dyv = dyr[i];
            if (dg) dg[i] += dyv * xhat;
            if (db) db[i] += dyv;
            s1 += (double)dyv * g[i];
            s2 += (double)dyv * g[i] * xhat;
        }
        double inv = 1.0 / (double)d;
        for (int i = 0; i < d; i++) {
            float xhat = (xr[i] - mu) * rs;
            double dxv = rs * inv * (d * (double)dyr[i] * g[i] - s1
                                     - (double)xhat * s2);
            dxr[i] = (float)dxv;
        }
    }
}

void jp_nn_gelu_fwd(const float *x, long n, float *y) {
    const float inv_sqrt2 = 0.70710678118654752440f;
    for (long i = 0; i < n; i++)
        y[i] = 0.5f * x[i] * (1.0f + erff(x[i] * inv_sqrt2));
}

void jp_nn_gelu_bwd(const float *x, const float *dy, long n, float *dx) {
    const float inv_sqrt2 = 0.70710678118654752440f;
    const float phi_scale = 0.39894228040143267794f; /* 1/sqrt(2 pi) */
    for (long i = 0; i < n; i++) {
        float cdf = 0.5f * (1.0f + erff(x[i] * inv_sqrt2));
        float pdf = phi_scale * expf(-0.5f * x[i] * x[i]);
        dx[i] = dy[i] * (cdf + x[i] * pdf);
    }
}

void jp_nn_softmax_rows(float *s, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        float *sr = s + (size_t)r * cols;
        float mx = sr[0];
        for (int c = 1; c < cols; c++) if (sr[c] > mx) mx = sr[c];
        double sum = 0.0;
        for (int c = 0; c < cols; c++) {
            sr[c] = expf(sr[c] - mx);
            sum += sr[c];
        }
        float inv = (float)(1.0 / sum);
        for (int c = 0; c < cols; c++) sr[c] *= inv;
    }
}

void jp_nn_attn_fwd(const float *Q, const float *K, const float *V,
                    const unsigned char *key_valid, int nq, int nk,
                    int D, int H, float *P, float *out) {
    int dh = D / H;
    float scale = 1.0f / sqrtf((float)dh);
    memset(out, 0, sizeof(float) * (size_t)nq * D);
    for (int h = 0; h < H; h++) {
        float *Ph = P + (size_t)h * nq * nk;
        for (int i = 0; i < nq; i++) {
            const float *qi = Q + (size_t)i * D + h * dh;
            float *Pi = Ph + (size_t)i * nk;
            for (int j = 0; j < nk; j++) {
                const float *kj = K + (size_t)j * D + h * dh;
                float s = 0.0f;
                for (int a = 0; a < dh; a++) s += qi[a] * kj[a];
                Pi[j] = (key_valid && !key_valid[j]) ? -1e30f : s * scale;
            }
        }
        jp_nn_softmax_rows(Ph, nq, nk);
        for (int i = 0; i < nq; i++) {
            const float *Pi = Ph + (size_t)i * nk;
            float *oi = out + (size_t)i * D + h * dh;
            for (int j = 0; j < nk; j++) {
                float p = Pi[j];
                if (p == 0.0f) continue;
                const float *vj = V + (size_t)j * D + h * dh;
                for (int a = 0; a < dh; a++) oi[a] += p * vj[a];
            }
        }
    }
}

void jp_nn_attn_bwd(const float *Q, const float *K, const float *V,
                    const float *P, const float *dout,
                    int nq, int nk, int D, int H,
                    float *dQ, float *dK, float *dV) {
    int dh = D / H;
    float scale = 1.0f / sqrtf((float)dh);
    float *dP = malloc(sizeof(float) * (size_t)nk);
    if (!dP) return;
    memset(dQ, 0, sizeof(float) * (size_t)nq * D);
    memset(dK, 0, sizeof(float) * (size_t)nk * D);
    memset(dV, 0, sizeof(float) * (size_t)nk * D);
    for (int h = 0; h < H; h++) {
        const float *Ph = P + (size_t)h * nq * nk;
        for (int i = 0; i < nq; i++) {
            const float *Pi = Ph + (size_t)i * nk;
            const float *doi = dout + (size_t)i * D + h * dh;
            /* dV and dP */
            for (int j = 0; j < nk; j++) {
                const float *vj = V + (size_t)j * D + h * dh;
                float *dvj = dV + (size_t)j * D + h * dh;
                float dp = 0.0f;
                for (int a = 0; a < dh; a++) {
                    dvj[a] += Pi[j] * doi[a];
                    dp += doi[a] * vj[a];
                }
                dP[j] = dp;
            }
            /* softmax jacobian: dS = P * (dP - sum(dP * P)) * scale */
            double dot = 0.0;
            for (int j = 0; j < nk; j++) dot += (double)dP[j] * Pi[j];
            float *dqi = dQ + (size_t)i * D + h * dh;
            const float *qi = Q + (size_t)i * D + h * dh;
            for (int j = 0; j < nk; j++) {
                float ds = Pi[j] * (dP[j] - (float)dot) * scale;
                if (ds == 0.0f) continue;
                const float *kj = K + (size_t)j * D + h * dh;
                float *dkj = dK + (size_t)j * D + h * dh;
                for (int a = 0; a < dh; a++) {
                    dqi[a] += ds * kj[a];
                    dkj[a] += ds * qi[a];
                }
            }
        }
    }
    free(dP);
}

void jp_nn_adamw(float *w, const float *g, float *m, float *v, long n,
                 long step, float lr, float wd, int decay) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (long i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1.0f - b1) * g[i];
        v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
        float mh = m[i] / bc1, vh = v[i] / bc2;
        float upd = mh / (sqrtf(vh) + eps);
        if (decay) upd += wd * w[i];
        w[i] -= lr * upd;
    }
}

void jp_nn_adamw_masked(float *w, const float *g, float *m, float *v,
                        const unsigned char *decay, long n,
                        long step, float lr, float wd) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (long i = 0; i < n; i++) {
        m[i] = b1 * m[i] + (1.0f - b1) * g[i];
        v[i] = b2 * v[i] + (1.0f - b2) * g[i] * g[i];
        float mh = m[i] / bc1, vh = v[i] / bc2;
        float upd = mh / (sqrtf(vh) + eps);
        if (decay[i]) upd += wd * w[i];
        w[i] -= lr * upd;
    }
}

double jp_nn_grad_norm(const float *const *arrs, const long *sizes, int n_arrs) {
    double s = 0.0;
    for (int a = 0; a < n_arrs; a++)
        for (long i = 0; i < sizes[a]; i++)
            s += (double)arrs[a][i] * arrs[a][i];
    return sqrt(s);
}

void jp_nn_scale(float *const *arrs, const long *sizes, int n_arrs, float s) {
    for (int a = 0; a < n_arrs; a++)
        for (long i = 0; i < sizes[a]; i++) arrs[a][i] *= s;
}
