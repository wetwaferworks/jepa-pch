#include "readledger.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static unsigned int hash_key(unsigned int k) {
    /* splitmix32 finalizer: cheap, well spread for dense pixel keys */
    k ^= k >> 16;
    k *= 0x7feb352du;
    k ^= k >> 15;
    k *= 0x846ca68bu;
    k ^= k >> 16;
    return k;
}

static int set_insert(jp_read_ledger *l, unsigned int key1) {
    if ((l->unique_pixels + 1) * 10 >= (long)l->slot_cap * 7) {
        int ncap = l->slot_cap * 2;
        unsigned int *ns = calloc((size_t)ncap, sizeof(unsigned int));
        if (!ns) return -1;
        for (int i = 0; i < l->slot_cap; i++) {
            unsigned int v = l->slots[i];
            if (!v) continue;
            unsigned int h = hash_key(v) & (unsigned int)(ncap - 1);
            while (ns[h]) h = (h + 1) & (unsigned int)(ncap - 1);
            ns[h] = v;
        }
        free(l->slots);
        l->slots = ns;
        l->slot_cap = ncap;
    }
    unsigned int h = hash_key(key1) & (unsigned int)(l->slot_cap - 1);
    while (l->slots[h]) {
        if (l->slots[h] == key1) return 0;   /* already present */
        h = (h + 1) & (unsigned int)(l->slot_cap - 1);
    }
    l->slots[h] = key1;
    l->unique_pixels++;
    return 0;
}

static int set_contains(const jp_read_ledger *l, unsigned int key1) {
    if (!l->slots) return 0;
    unsigned int h = hash_key(key1) & (unsigned int)(l->slot_cap - 1);
    while (l->slots[h]) {
        if (l->slots[h] == key1) return 1;
        h = (h + 1) & (unsigned int)(l->slot_cap - 1);
    }
    return 0;
}

int jp_ledger_init(jp_read_ledger *l, int W, int H) {
    memset(l, 0, sizeof *l);
    l->W = W;
    l->H = H;
    l->slot_cap = 1024;
    l->slots = calloc((size_t)l->slot_cap, sizeof(unsigned int));
    return l->slots ? 0 : -1;
}

void jp_ledger_free(jp_read_ledger *l) {
    free(l->slots);
    memset(l, 0, sizeof *l);
}

void jp_ledger_token(jp_read_ledger *l, int valid, double footprint_area) {
    l->nominal_tokens++;
    if (valid) {
        l->valid_tokens++;
        l->footprint_area += footprint_area;
    }
}

void jp_ledger_tap(jp_read_ledger *l, float x, float y) {
    /* Mirror of the sampler's bilinear corner computation
     * (retina_geom.c): floor, +1 corners clamped to the image edge.
     * Each of the four corners is one source-pixel reference. */
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = x0 + 1, y1 = y0 + 1;
    if (x1 > l->W - 1) x1 = l->W - 1;
    if (y1 > l->H - 1) y1 = l->H - 1;
    l->quadrature_taps++;
    l->source_refs += 4;
    unsigned int base = (unsigned int)l->W;
    set_insert(l, (unsigned int)y0 * base + (unsigned int)x0 + 1u);
    set_insert(l, (unsigned int)y0 * base + (unsigned int)x1 + 1u);
    set_insert(l, (unsigned int)y1 * base + (unsigned int)x0 + 1u);
    set_insert(l, (unsigned int)y1 * base + (unsigned int)x1 + 1u);
}

long jp_ledger_repeated_refs(const jp_read_ledger *l) {
    return l->source_refs - l->unique_pixels;
}

int jp_ledger_contains(const jp_read_ledger *l, int x, int y) {
    if (x < 0 || y < 0 || x >= l->W || y >= l->H) return 0;
    return set_contains(l, (unsigned int)y * (unsigned int)l->W + (unsigned int)x + 1u);
}

long jp_ledger_overlap(const jp_read_ledger *a, const jp_read_ledger *b) {
    if (a->W != b->W || a->H != b->H) return -1;
    /* iterate the smaller set, probe the larger */
    const jp_read_ledger *small = a->unique_pixels <= b->unique_pixels ? a : b;
    const jp_read_ledger *large = small == a ? b : a;
    long n = 0;
    for (int i = 0; i < small->slot_cap; i++) {
        unsigned int v = small->slots[i];
        if (v && set_contains(large, v)) n++;
    }
    return n;
}
