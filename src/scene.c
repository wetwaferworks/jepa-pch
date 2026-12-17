#include "scene.h"
#include "rng.h"

/* Saturated palette; the generator picks and jitters entries so color
 * is not a reliable proxy for shape or size (brief section 4). */
static const jp_vec3 PALETTE[8] = {
    { 0.85f, 0.20f, 0.20f }, { 0.20f, 0.70f, 0.25f },
    { 0.20f, 0.35f, 0.90f }, { 0.90f, 0.75f, 0.15f },
    { 0.80f, 0.30f, 0.80f }, { 0.15f, 0.75f, 0.75f },
    { 0.90f, 0.50f, 0.15f }, { 0.55f, 0.55f, 0.60f }
};

static float jitter(jp_rng *r, float v, float amt) {
    float out = v + jp_rng_range(r, -amt, amt);
    if (out < 0.05f) out = 0.05f;
    if (out > 1.0f) out = 1.0f;
    return out;
}

void jp_scene_generate(jp_scene *sc, uint64_t seed) {
    jp_rng rng;
    jp_rng_seed(&rng, seed ^ 0x5CEED5CEEDull);
    sc->seed = seed;
    sc->family = (int)(seed / 100000ull);
    sc->ground_y = -1.2f;

    sc->n_objects = 1 + jp_rng_int(&rng, JP_SCENE_MAX_OBJECTS);
    for (int i = 0; i < sc->n_objects; i++) {
        jp_object *o = &sc->objects[i];
        o->type = jp_rng_int(&rng, 2);
        float x = jp_rng_range(&rng, -2.6f, 2.6f);
        float z = jp_rng_range(&rng, 3.5f, 8.5f);
        jp_vec3 base = PALETTE[jp_rng_int(&rng, 8)];
        o->color = jp_v3(jitter(&rng, base.x, 0.08f),
                         jitter(&rng, base.y, 0.08f),
                         jitter(&rng, base.z, 0.08f));
        o->velocity = jp_v3(0, 0, 0);
        if (o->type == JP_OBJ_SPHERE) {
            o->radius = jp_rng_range(&rng, 0.4f, 1.1f);
            float y;
            if (jp_rng_int(&rng, 2)) y = sc->ground_y + o->radius;      /* resting */
            else                     y = jp_rng_range(&rng, -0.6f, 1.6f); /* floating */
            o->center = jp_v3(x, y, z);
            o->half = jp_v3(0, 0, 0);
        } else {
            o->half = jp_v3(jp_rng_range(&rng, 0.3f, 0.9f),
                            jp_rng_range(&rng, 0.3f, 0.9f),
                            jp_rng_range(&rng, 0.3f, 0.9f));
            float y;
            if (jp_rng_int(&rng, 2)) y = sc->ground_y + o->half.y;
            else                     y = jp_rng_range(&rng, -0.6f, 1.6f);
            o->center = jp_v3(x, y, z);
            o->radius = 0.0f;
        }
    }
    /* One object may drift slowly so sequences contain motion. */
    if (sc->n_objects > 0 && jp_rng_int(&rng, 2)) {
        sc->objects[0].velocity = jp_v3(jp_rng_range(&rng, -0.05f, 0.05f), 0.0f,
                                        jp_rng_range(&rng, -0.03f, 0.03f));
    }

    float g = jp_rng_range(&rng, 0.30f, 0.45f);
    sc->ground_color = jp_v3(g * 0.9f, g, g * 0.85f);
    sc->bg_horizon = jp_v3(jp_rng_range(&rng, 0.55f, 0.70f),
                           jp_rng_range(&rng, 0.62f, 0.75f),
                           jp_rng_range(&rng, 0.80f, 0.90f));
    sc->bg_zenith = jp_v3(sc->bg_horizon.x * 0.45f,
                          sc->bg_horizon.y * 0.50f,
                          jp_rng_range(&rng, 0.55f, 0.75f));
    jp_vec3 L = jp_v3(jp_rng_range(&rng, -0.6f, 0.2f),
                      jp_rng_range(&rng, 0.6f, 1.1f),
                      jp_rng_range(&rng, -1.0f, -0.5f));
    sc->light_dir = jp_vnorm(L);
}

jp_vec3 jp_scene_object_center(const jp_scene *sc, int i, int frame) {
    const jp_object *o = &sc->objects[i];
    return jp_vadd(o->center, jp_vscale(o->velocity, (float)frame));
}
