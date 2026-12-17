#include "imageio.h"

#include <stdio.h>
#include <stdlib.h>

static unsigned char to_byte(float v) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    return (unsigned char)(v * 255.0f + 0.5f);
}

int jp_write_ppm(const char *path, const float *rgb, int W, int H) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H; i++) {
        unsigned char px[3] = { to_byte(rgb[i*3]), to_byte(rgb[i*3+1]), to_byte(rgb[i*3+2]) };
        if (fwrite(px, 1, 3, f) != 3) { fclose(f); return -1; }
    }
    fclose(f);
    return 0;
}

int jp_write_ppm_planar(const char *path, const float *rgb, int W, int H) {
    float *tmp = malloc(sizeof(float) * 3u * (size_t)W * (size_t)H);
    if (!tmp) return -1;
    for (int i = 0; i < W * H; i++)
        for (int c = 0; c < 3; c++)
            tmp[i * 3 + c] = rgb[(size_t)c * (size_t)W * (size_t)H + (size_t)i];
    int rc = jp_write_ppm(path, tmp, W, H);
    free(tmp);
    return rc;
}

int jp_write_pgm(const char *path, const float *gray, int W, int H) {
    unsigned char *buf = malloc((size_t)W * (size_t)H);
    if (!buf) return -1;
    for (int i = 0; i < W * H; i++) buf[i] = to_byte(gray[i]);
    int rc = jp_write_pgm8(path, buf, W, H);
    free(buf);
    return rc;
}

int jp_write_pgm8(const char *path, const unsigned char *gray, int W, int H) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "P5\n%d %d\n255\n", W, H);
    if (fwrite(gray, 1, (size_t)W * (size_t)H, f) != (size_t)W * (size_t)H) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return 0;
}
