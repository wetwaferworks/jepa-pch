/* config.h ... tiny hand-written key=value config parser.
 * Substitution note: the brief's TOML presets (section 3 and 11) are
 * replaced by flat key=value files (the .conf presets in configs/):
 * one "key = value"
 * per line, "#" starts a comment. No third-party parser. */
#ifndef JEPA_CONFIG_H
#define JEPA_CONFIG_H

#define JP_CONFIG_MAX_ENTRIES 128
#define JP_CONFIG_KEY_LEN 64
#define JP_CONFIG_VAL_LEN 256

typedef struct {
    int  n;
    char keys[JP_CONFIG_MAX_ENTRIES][JP_CONFIG_KEY_LEN];
    char vals[JP_CONFIG_MAX_ENTRIES][JP_CONFIG_VAL_LEN];
} jp_config;

/* Returns 0 on success. */
int         jp_config_load(jp_config *cfg, const char *path);
const char *jp_config_get(const jp_config *cfg, const char *key, const char *fallback);
int         jp_config_get_int(const jp_config *cfg, const char *key, int fallback);
double      jp_config_get_double(const jp_config *cfg, const char *key, double fallback);

#endif /* JEPA_CONFIG_H */
