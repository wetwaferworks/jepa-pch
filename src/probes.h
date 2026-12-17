/* probes.h ... frozen evaluation probes (brief section 9).
 * INTERFACE ONLY. Gate: G2 (first signal check), main use G6.
 * Contract: probes are small supervised heads trained on frozen
 * representations with identical architecture, parameter count,
 * data and optimizer settings per arm. Their labels come only from
 * evaluation-side ground truth and never update the retina,
 * encoder, predictor or fusion. Endpoints: normalized depth MAE,
 * visible/occluded occupancy IoU on a canonical voxel grid,
 * relative depth order accuracy, calibration. */
#ifndef JEPA_PROBES_H
#define JEPA_PROBES_H

typedef struct jp_probe jp_probe;

typedef struct {
    int d_in;         /* frozen latent width */
    int d_hidden;
    int task;         /* 0 = depth, 1 = occupancy, 2 = depth order */
    unsigned long seed;
} jp_probe_config;

jp_probe *jp_probe_create(const jp_probe_config *cfg);
void jp_probe_destroy(jp_probe *p);

#endif /* JEPA_PROBES_H */
