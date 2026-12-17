/* positional.c ... deterministic Fourier features (brief 5.3).
 * Layout of the 16 features:
 *   [0]  x_norm            [1]  y_norm
 *   [2]  sin(pi x)         [3]  cos(pi x)
 *   [4]  sin(2 pi x)       [5]  cos(2 pi x)
 *   [6]  sin(4 pi x)       [7]  cos(4 pi x)
 *   [8]  sin(pi y)         [9]  cos(pi y)
 *   [10] sin(2 pi y)       [11] cos(2 pi y)
 *   [12] sin(4 pi y)       [13] cos(4 pi y)
 *   [14] ray_x             [15] ray_y
 * ray_z is not stored: the ray is a unit vector facing forward
 * (ray_z > 0), so ray_z = sqrt(1 - ray_x^2 - ray_y^2) is implied.
 * No sequence-position term exists here by design (B3 control). */
#include "positional.h"

#include <math.h>

#include "types.h"

void jp_positional_encode(float x_norm, float y_norm,
                          float ray_x, float ray_y, float ray_z,
                          float out[JP_POS_FEATURES]) {
    (void)ray_z;
    const float pi = (float)JP_PI;
    out[0] = x_norm;
    out[1] = y_norm;
    out[2] = sinf(pi * x_norm);
    out[3] = cosf(pi * x_norm);
    out[4] = sinf(2.0f * pi * x_norm);
    out[5] = cosf(2.0f * pi * x_norm);
    out[6] = sinf(4.0f * pi * x_norm);
    out[7] = cosf(4.0f * pi * x_norm);
    out[8] = sinf(pi * y_norm);
    out[9] = cosf(pi * y_norm);
    out[10] = sinf(2.0f * pi * y_norm);
    out[11] = cosf(2.0f * pi * y_norm);
    out[12] = sinf(4.0f * pi * y_norm);
    out[13] = cosf(4.0f * pi * y_norm);
    out[14] = ray_x;
    out[15] = ray_y;
}
