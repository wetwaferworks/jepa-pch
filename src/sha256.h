/* sha256.h ... SHA-256 implemented in-house (FIPS 180-4).
 * Used for provenance hashes (brief section 7 and 11): reproducibility
 * evidence, not a claim of authentication or adversarial security. */
#ifndef JEPA_SHA256_H
#define JEPA_SHA256_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint32_t h[8];
    uint64_t total_len;
    uint8_t  block[64];
    size_t   block_len;
} jp_sha256;

void jp_sha256_init(jp_sha256 *c);
void jp_sha256_update(jp_sha256 *c, const void *data, size_t len);
void jp_sha256_final(jp_sha256 *c, uint8_t out[32]);
/* One-shot helpers. hex output is 64 chars + NUL. */
void jp_sha256_bytes(const void *data, size_t len, uint8_t out[32]);
void jp_sha256_hex(const void *data, size_t len, char hex[65]);
/* Hash a whole file; returns 0 on success. */
int  jp_sha256_file_hex(const char *path, char hex[65]);

#endif /* JEPA_SHA256_H */
