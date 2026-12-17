#include "config.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void trim(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len-1] == ' ' || s[len-1] == '\t' || s[len-1] == '\r' || s[len-1] == '\n'))
        s[--len] = '\0';
    size_t i = 0;
    while (s[i] == ' ' || s[i] == '\t') i++;
    if (i > 0) memmove(s, s + i, strlen(s + i) + 1);
}

int jp_config_load(jp_config *cfg, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    cfg->n = 0;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        char *hash = strchr(line, '#');
        if (hash) *hash = '\0';
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char *key = line;
        char *val = eq + 1;
        trim(key);
        trim(val);
        if (key[0] == '\0' || cfg->n >= JP_CONFIG_MAX_ENTRIES) continue;
        size_t kl = strlen(key);
        if (kl >= JP_CONFIG_KEY_LEN) kl = JP_CONFIG_KEY_LEN - 1;
        memcpy(cfg->keys[cfg->n], key, kl);
        cfg->keys[cfg->n][kl] = '\0';
        size_t vl = strlen(val);
        if (vl >= JP_CONFIG_VAL_LEN) vl = JP_CONFIG_VAL_LEN - 1;
        memcpy(cfg->vals[cfg->n], val, vl);
        cfg->vals[cfg->n][vl] = '\0';
        cfg->n++;
    }
    fclose(f);
    return 0;
}

const char *jp_config_get(const jp_config *cfg, const char *key, const char *fallback) {
    for (int i = 0; i < cfg->n; i++)
        if (strcmp(cfg->keys[i], key) == 0) return cfg->vals[i];
    return fallback;
}

int jp_config_get_int(const jp_config *cfg, const char *key, int fallback) {
    const char *v = jp_config_get(cfg, key, NULL);
    return v ? atoi(v) : fallback;
}

double jp_config_get_double(const jp_config *cfg, const char *key, double fallback) {
    const char *v = jp_config_get(cfg, key, NULL);
    return v ? strtod(v, NULL) : fallback;
}
