/* hypha.h - C ABI v0.1
 *
 * Rules for every host language binding:
 *   1. Every struct starts with a uint32 size field; pass sizeof(your struct).
 *   2. Every function returns an int32 code; 0 == HY_OK.
 *   3. No Rust type crosses this boundary. Ever.
 *   4. The runtime is not thread-safe across calls on the same handle; one
 *      handle per thread, or serialize externally.
 */
#ifndef HYPHA_H
#define HYPHA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HY_OK        0
#define HY_E_ARG    -1
#define HY_E_VERIFY -2
#define HY_E_TRAP   -3
#define HY_E_PANIC  -4

typedef struct HyRuntime HyRuntime;
typedef struct HyModule  HyModule;
typedef struct HyResult  HyResult;

typedef struct {
    uint32_t size;          /* = sizeof(HyConfig) */
    uint32_t arena_bytes;   /* advisory: expected arena size */
    uint32_t lanes;         /* default lanes per launch */
    uint32_t groups;
    uint32_t group_size;    /* 0 -> 256 */
    uint64_t step_limit;    /* 0 -> 10_000_000 instructions per lane */
} HyConfig;

typedef struct {
    uint32_t size;          /* = sizeof(HyResult) */
    uint64_t total_instrs;
    uint32_t traps;
    uint32_t ret0;          /* lane 0 return value */
    uint32_t log_len;
} HyResult;

uint32_t  hy_version(void);

HyRuntime* hy_create(const HyConfig* cfg);
void       hy_destroy(HyRuntime* rt);

/* Verify and load a module. Returns NULL on failure; see hy_last_error. */
HyModule*  hy_load(HyRuntime* rt, const uint8_t* bytes, size_t len);
void       hy_unload(HyModule* m);

/* Run func over the caller's arena. Returns NULL on failure (see hy_last_error),
 * otherwise a heap HyResult that the caller must release. */
HyResult*  hy_launch(HyRuntime* rt, HyModule* m, uint32_t func,
                     uint8_t* arena, size_t arena_len);
void       hy_result_free(HyResult* r);

const char* hy_last_error(const HyRuntime* rt);

/* Convenience: load + launch + free in one call. */
int32_t hy_run_once(const uint8_t* bytes, size_t len, uint32_t func,
                    uint32_t lanes, uint8_t* arena, size_t arena_len,
                    uint64_t* out_instrs);

#ifdef __cplusplus
}
#endif
#endif /* HYPHA_H */
