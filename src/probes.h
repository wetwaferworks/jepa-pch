/* probes.h ... frozen evaluation probes (brief section 9).
 * Implemented at G2 as a linear ridge-regression probe: the
 * standard first-signal instrument. Contract: probes are small
 * supervised heads trained on frozen representations with
 * identical architecture, parameter count, data and optimizer
 * settings per arm. Their labels come only from evaluation-side
 * ground truth and never update the retina, encoder, predictor
 * or fusion. Endpoints: normalized depth MAE, visible/occluded
 * occupancy IoU on a canonical voxel grid, relative depth order
 * accuracy, calibration. (Occupancy/order heads are later gates;
 * task selects the label semantics, the fitted model is linear.) */
#ifndef JEPA_PROBES_H
#define JEPA_PROBES_H

typedef struct jp_probe jp_probe;

typedef struct {
    int d_in;         /* frozen feature width */
    int d_hidden;     /* reserved (the G2 probe is linear) */
    int task;         /* 0 = depth, 1 = occupancy, 2 = depth order */
    unsigned long seed;
} jp_probe_config;

jp_probe *jp_probe_create(const jp_probe_config *cfg);
void jp_probe_destroy(jp_probe *p);
/* Fit the ridge on rows X [n][d_in] with labels y [n]; mask (may
 * be NULL) selects fitted rows. Features are standardized with
 * training statistics stored in the probe. lambda is the ridge
 * penalty on standardized features. Returns 0 on success. */
int jp_probe_fit(jp_probe *p, const float *X, const float *y,
                 const unsigned char *mask, long n, double lambda);
float jp_probe_predict(const jp_probe *p, const float *x);

#endif /* JEPA_PROBES_H */
