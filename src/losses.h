/* losses.h ... latent objective and diagnostics. INTERFACE ONLY.
 * Gates: G2 onward (brief section 6). Contract:
 *   L_pred = masked_mean(||z_hat - z_target||^2)
 * Diagnostics (section 6.2): loss against a mean/constant
 * predictor, per-channel standard deviation, covariance effective
 * rank, pairwise sample distance distribution. A low loss with a
 * flat representation is a failed run; these diagnostics are how
 * collapse is caught, and they are reported numerically. */
#ifndef JEPA_LOSSES_H
#define JEPA_LOSSES_H

/* Masked mean squared error between predictions and targets.
 * z_hat, z_target: [Q][D]; mask: [Q] (1 = scored). */
float jp_loss_latent_mse(const float *z_hat, const float *z_target,
                         const unsigned char *mask, int Q, int D);

typedef struct {
    float mean_predictor_mse;  /* loss of predicting the mean target */
    float min_channel_std;
    float mean_channel_std;
    float effective_rank;
    float mean_pairwise_dist;
} jp_collapse_stats;

/* Compute non-collapse diagnostics over a batch of latents
 * z: [B][D] with B rows. */
void jp_collapse_diagnostics(const float *z, int B, int D,
                             const float *mean_target, jp_collapse_stats *out);

#endif /* JEPA_LOSSES_H */
