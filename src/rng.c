#include "rng.h"

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

void jp_rng_seed(jp_rng *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
}

uint64_t jp_rng_next(jp_rng *r) {
    uint64_t *s = r->s;
    uint64_t result = rotl64(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

uint32_t jp_rng_u32(jp_rng *r) {
    return (uint32_t)(jp_rng_next(r) >> 32);
}

double jp_rng_uniform(jp_rng *r) {
    return (double)(jp_rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

float jp_rng_range(jp_rng *r, float lo, float hi) {
    return lo + (float)jp_rng_uniform(r) * (hi - lo);
}

int jp_rng_int(jp_rng *r, int n) {
    if (n <= 1) return 0;
    return (int)(jp_rng_next(r) % (uint64_t)n);
}
