/* imageio.h ... dependency-free image output.
 * Substitution note: the brief asks for observation/retina PNGs
 * (section 10, G1). To keep the core free of third-party libraries we
 * write binary PPM (color) and PGM (gray), which carry the same pixel
 * evidence and open in any viewer. A stored-deflate PNG writer is a
 * possible later stretch, never a dependency. */
#ifndef JEPA_IMAGEIO_H
#define JEPA_IMAGEIO_H

/* rgb: H*W*3 floats in [0,1], interleaved (per-pixel RGB), y down. */
int jp_write_ppm(const char *path, const float *rgb, int W, int H);
/* rgb: planar [3][H][W] floats in [0,1] (the renderer's layout).
 * Callers holding jp_frame.rgb must use this one, not jp_write_ppm. */
int jp_write_ppm_planar(const char *path, const float *rgb, int W, int H);
/* gray: H*W floats in [0,1]. */
int jp_write_pgm(const char *path, const float *gray, int W, int H);
/* gray8: H*W bytes, written as binary PGM. */
int jp_write_pgm8(const char *path, const unsigned char *gray, int W, int H);

#endif /* JEPA_IMAGEIO_H */
