/* visualize.h ... evidence images and coverage statistics
 * (brief section 10, G1). Renders one scene and writes scene, depth
 * and ID images plus, for each retina mode, a retina-view image
 * (each token painted as a disk at its center with its sampled
 * color), a coverage image and a validity mask image, and a text
 * summary with token counts, valid counts, pixel reads and coverage
 * fractions. All images are PPM/PGM (see imageio.h). */
#ifndef JEPA_VISUALIZE_H
#define JEPA_VISUALIZE_H

#include "config.h"

/* Returns 0 on success. Writes into out_dir (created if needed). */
int jp_visualize_run(const jp_config *cfg, const char *out_dir);

#endif /* JEPA_VISUALIZE_H */
