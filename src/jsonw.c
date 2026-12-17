#include "jsonw.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void jw_grow(jp_jw *w, size_t need) {
    if (w->len + need + 1 <= w->cap) return;
    size_t ncap = w->cap ? w->cap : 1024;
    while (ncap < w->len + need + 1) ncap *= 2;
    char *nb = realloc(w->buf, ncap);
    if (!nb) { w->error = 1; return; }
    w->buf = nb;
    w->cap = ncap;
}

static void jw_puts(jp_jw *w, const char *s) {
    size_t n = strlen(s);
    jw_grow(w, n);
    if (w->error) return;
    memcpy(w->buf + w->len, s, n);
    w->len += n;
    w->buf[w->len] = '\0';
}

static void jw_putc(jp_jw *w, char c) {
    char tmp[2] = { c, '\0' };
    jw_puts(w, tmp);
}

static void jw_escaped(jp_jw *w, const char *s) {
    jw_putc(w, '"');
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') { jw_putc(w, '\\'); jw_putc(w, (char)c); }
        else if (c == '\n') jw_puts(w, "\\n");
        else if (c == '\r') jw_puts(w, "\\r");
        else if (c == '\t') jw_puts(w, "\\t");
        else if (c < 0x20) {
            char tmp[8];
            snprintf(tmp, sizeof tmp, "\\u%04x", c);
            jw_puts(w, tmp);
        } else jw_putc(w, (char)c);
    }
    jw_putc(w, '"');
}

void jp_jw_init(jp_jw *w) {
    memset(w, 0, sizeof *w);
}

void jp_jw_free(jp_jw *w) {
    free(w->buf);
    w->buf = NULL;
    w->len = w->cap = 0;
}

/* Separator logic for a value written at the current depth. */
static void jw_before_value(jp_jw *w) {
    if (w->depth <= 0) return;
    int d = w->depth - 1;
    if (w->need_comma[d]) jw_putc(w, ',');
    w->need_comma[d] = 1;
}

static void jw_before_key(jp_jw *w, const char *key) {
    if (w->depth <= 0 || !w->in_object[w->depth - 1]) { w->error = 1; return; }
    int d = w->depth - 1;
    if (w->last_key[d][0] && strcmp(key, w->last_key[d]) < 0) {
        /* Sorted-keys rule violated (brief section 7). */
        w->error = 1;
        return;
    }
    snprintf(w->last_key[d], sizeof w->last_key[d], "%s", key);
    if (w->need_comma[d]) jw_putc(w, ',');
    w->need_comma[d] = 1;
    jw_escaped(w, key);
    jw_putc(w, ':');
}

static void jw_push(jp_jw *w, int is_object) {
    if (w->depth >= JP_JW_MAX_DEPTH) { w->error = 1; return; }
    w->in_object[w->depth] = is_object;
    w->need_comma[w->depth] = 0;
    w->last_key[w->depth][0] = '\0';
    w->depth++;
}

void jp_jw_obj_begin(jp_jw *w) { jw_before_value(w); jw_putc(w, '{'); jw_push(w, 1); }
void jp_jw_arr_begin(jp_jw *w) { jw_before_value(w); jw_putc(w, '['); jw_push(w, 0); }

void jp_jw_obj_end(jp_jw *w) {
    if (w->depth <= 0) { w->error = 1; return; }
    w->depth--;
    jw_putc(w, '}');
}

void jp_jw_arr_end(jp_jw *w) {
    if (w->depth <= 0) { w->error = 1; return; }
    w->depth--;
    jw_putc(w, ']');
}

void jp_jw_key_str(jp_jw *w, const char *key, const char *val) {
    jw_before_key(w, key);
    jw_escaped(w, val);
}

void jp_jw_key_int(jp_jw *w, const char *key, long long val) {
    char tmp[32];
    snprintf(tmp, sizeof tmp, "%lld", val);
    jw_before_key(w, key);
    jw_puts(w, tmp);
}

void jp_jw_key_double(jp_jw *w, const char *key, double val) {
    char tmp[40];
    snprintf(tmp, sizeof tmp, "%.17g", val);
    jw_before_key(w, key);
    jw_puts(w, tmp);
}

void jp_jw_key_bool(jp_jw *w, const char *key, int val) {
    jw_before_key(w, key);
    jw_puts(w, val ? "true" : "false");
}

void jp_jw_key_null(jp_jw *w, const char *key) {
    jw_before_key(w, key);
    jw_puts(w, "null");
}

void jp_jw_key_obj_begin(jp_jw *w, const char *key) {
    jw_before_key(w, key);
    jw_putc(w, '{');
    jw_push(w, 1);
}

void jp_jw_key_arr_begin(jp_jw *w, const char *key) {
    jw_before_key(w, key);
    jw_putc(w, '[');
    jw_push(w, 0);
}

void jp_jw_str(jp_jw *w, const char *val) { jw_before_value(w); jw_escaped(w, val); }

void jp_jw_int(jp_jw *w, long long val) {
    char tmp[32];
    snprintf(tmp, sizeof tmp, "%lld", val);
    jw_before_value(w);
    jw_puts(w, tmp);
}

void jp_jw_double(jp_jw *w, double val) {
    char tmp[40];
    snprintf(tmp, sizeof tmp, "%.17g", val);
    jw_before_value(w);
    jw_puts(w, tmp);
}
