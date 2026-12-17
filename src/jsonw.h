/* jsonw.h ... minimal hand-rolled JSON writer for manifests.
 * The brief (section 7) requires metadata serialized with sorted keys.
 * This writer enforces it mechanically: within an object, keys must be
 * emitted in nondecreasing lexicographic order or the writer records an
 * error. Arrays preserve insertion order. Output goes to a growable
 * in-memory buffer that the caller writes to disk. */
#ifndef JEPA_JSONW_H
#define JEPA_JSONW_H

#include <stddef.h>

#define JP_JW_MAX_DEPTH 16

typedef struct {
    char  *buf;
    size_t len, cap;
    int    error;
    int    depth;
    int    need_comma[JP_JW_MAX_DEPTH];
    char   last_key[JP_JW_MAX_DEPTH][128];
    int    in_object[JP_JW_MAX_DEPTH];
} jp_jw;

void jp_jw_init(jp_jw *w);
void jp_jw_free(jp_jw *w);
void jp_jw_obj_begin(jp_jw *w);
void jp_jw_obj_end(jp_jw *w);
void jp_jw_arr_begin(jp_jw *w);
void jp_jw_arr_end(jp_jw *w);
/* Object members (call only directly inside an object). */
void jp_jw_key_str(jp_jw *w, const char *key, const char *val);
void jp_jw_key_int(jp_jw *w, const char *key, long long val);
void jp_jw_key_double(jp_jw *w, const char *key, double val);
void jp_jw_key_bool(jp_jw *w, const char *key, int val);
void jp_jw_key_null(jp_jw *w, const char *key);
void jp_jw_key_obj_begin(jp_jw *w, const char *key);
void jp_jw_key_arr_begin(jp_jw *w, const char *key);
/* Bare array elements (call only directly inside an array). */
void jp_jw_str(jp_jw *w, const char *val);
void jp_jw_int(jp_jw *w, long long val);
void jp_jw_double(jp_jw *w, double val);

#endif /* JEPA_JSONW_H */
