/* rng.h ... seeded deterministic RNG (splitmix64 seeding + xoshiro256**).
 * House rule: never rand(). Every random draw in the project comes from
 * an explicitly seeded jp_rng so runs reproduce bit for bit on a given
 * machine. */
#ifndef JEPA_RNG_H
#define JEPA_RNG_H

#include <stdint.h>

typedef struct {
    uint64_t s[4];
} jp_rng;

void     jp_rng_seed(jp_rng *r, uint64_t seed);
uint64_t jp_rng_next(jp_rng *r);
uint32_t jp_rng_u32(jp_rng *r);
/* Uniform double in [0,1). */
double   jp_rng_uniform(jp_rng *r);
/* Uniform float in [lo,hi). */
float    jp_rng_range(jp_rng *r, float lo, float hi);
/* Integer in [0,n). */
int      jp_rng_int(jp_rng *r, int n);

#endif /* JEPA_RNG_H */
