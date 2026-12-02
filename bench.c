// Zero-dependency host runner for hand-written gfx1151 AMDGPU ISA kernels.
// Dynamically loads libamdhip64.so via dlopen (no ROCm headers needed to build)
// and launches kernels.hsaco directly through hipModuleLoad / hipModuleLaunchKernel.
//
// Run modes:
//   ./bench [kernels.hsaco]          # Full GPU bandwidth + Q4 GEMV benchmark on Strix Halo
//   ./bench --smoke [kernels.hsaco]  # Tiny (~11 MiB) smoke test + CPU verification first
//   ./bench --cpu-test               # Verify Q4 packing / FP16 math / reference GEMV on CPU

#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void sort_doubles(double* a, int n) {
    for (int i = 1; i < n; i++) {
        double key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
}

// ---------------------------------------------------------------------------
// Minimal HIP dynamic ABI (stable across ROCm 5.x / 6.x / 7.x)
// ---------------------------------------------------------------------------
typedef int hipError_t;
typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hipStream_t;
typedef void* hipEvent_t;

#define HIP_SUCCESS 0
#define HIP_MEMCPY_H2D 1
#define HIP_MEMCPY_D2H 2
#define HIP_LAUNCH_PARAM_BUFFER_POINTER ((void*)0x01)
#define HIP_LAUNCH_PARAM_BUFFER_SIZE    ((void*)0x02)
#define HIP_LAUNCH_PARAM_END            ((void*)0x03)

typedef struct {
    hipError_t  (*init)(unsigned int);
    hipError_t  (*get_device_count)(int*);
    hipError_t  (*device_get_name)(char*, int, int);
    hipError_t  (*mem_get_info)(size_t*, size_t*);
    hipError_t  (*malloc)(void**, size_t);
    hipError_t  (*free)(void*);
    hipError_t  (*memcpy)(void*, const void*, size_t, int);
    hipError_t  (*device_sync)(void);
    hipError_t  (*module_load)(hipModule_t*, const char*);
    hipError_t  (*module_unload)(hipModule_t);
    hipError_t  (*module_get_func)(hipFunction_t*, hipModule_t, const char*);
    hipError_t  (*module_launch)(hipFunction_t,
                                 unsigned int, unsigned int, unsigned int,
                                 unsigned int, unsigned int, unsigned int,
                                 unsigned int, hipStream_t, void**, void**);
    hipError_t  (*event_create)(hipEvent_t*);
    hipError_t  (*event_destroy)(hipEvent_t);
    hipError_t  (*event_record)(hipEvent_t, hipStream_t);
    hipError_t  (*event_sync)(hipEvent_t);
    hipError_t  (*event_elapsed)(float*, hipEvent_t, hipEvent_t);
    const char* (*get_error_string)(hipError_t);
} HipApi;

static HipApi hip;

#define HIP_CHECK(call) do {                                                     \
    hipError_t _e = (call);                                                      \
    if (_e != HIP_SUCCESS) {                                                     \
        fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n",                      \
                _e, hip.get_error_string ? hip.get_error_string(_e) : "?",       \
                __FILE__, __LINE__, #call);                                      \
        exit(1);                                                                 \
    }                                                                            \
} while (0)

static int load_hip(void) {
    const char* paths[] = {
        "libamdhip64.so",
        "libamdhip64.so.7",
        "libamdhip64.so.6",
        "/opt/rocm/lib/libamdhip64.so",
        "/usr/lib/libamdhip64.so",
        "/usr/lib64/libamdhip64.so",
        NULL
    };
    void* lib = NULL;
    for (int i = 0; paths[i]; i++) {
        lib = dlopen(paths[i], RTLD_LAZY);
        if (lib) {
            printf("Loaded HIP runtime: %s\n", paths[i]);
            break;
        }
    }
    if (!lib) {
        fprintf(stderr, "Failed to dlopen libamdhip64.so (are you on a ROCm host or inside the gufo container?)\n");
        return -1;
    }

#define SYM(field, name) do {                                     \
    *(void**)(&hip.field) = dlsym(lib, name);                     \
    if (!hip.field) {                                             \
        fprintf(stderr, "Missing HIP symbol: %s\n", name);        \
        return -1;                                                \
    }                                                             \
} while (0)

    SYM(init,             "hipInit");
    SYM(get_device_count, "hipGetDeviceCount");
    SYM(device_get_name,  "hipDeviceGetName");
    SYM(mem_get_info,     "hipMemGetInfo");
    SYM(malloc,           "hipMalloc");
    SYM(free,             "hipFree");
    SYM(memcpy,           "hipMemcpy");
    SYM(device_sync,      "hipDeviceSynchronize");
    SYM(module_load,      "hipModuleLoad");
    SYM(module_unload,    "hipModuleUnload");
    SYM(module_get_func,  "hipModuleGetFunction");
    SYM(module_launch,    "hipModuleLaunchKernel");
    SYM(event_create,     "hipEventCreate");
    SYM(event_destroy,    "hipEventDestroy");
    SYM(event_record,     "hipEventRecord");
    SYM(event_sync,       "hipEventSynchronize");
    SYM(event_elapsed,    "hipEventElapsedTime");
    SYM(get_error_string, "hipGetErrorString");
#undef SYM
    return 0;
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 binary16 helpers (no compiler extension needed)
// ---------------------------------------------------------------------------
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal
            float v = (float)mant * (1.0f / 16777216.0f);
            if (sign) v = -v;
            return v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

// ---------------------------------------------------------------------------
// CPU reference for gemv_q4_split (exact match to kernels.s)
// ---------------------------------------------------------------------------
static void cpu_gemv_q4_split(const uint32_t* qs, const uint16_t* scales,
                              const float* x, float* y,
                              uint32_t M, uint32_t K) {
    const uint32_t nb = K / 32;
    for (uint32_t m = 0; m < M; m++) {
        double acc = 0.0;
        const uint32_t* q_row = qs + (size_t)m * nb * 4;
        const uint16_t* s_row = scales + (size_t)m * nb;
        for (uint32_t b = 0; b < nb; b++) {
            float sc = f16_to_f32(s_row[b]);
            double block_sum = 0.0;
            const uint32_t* qw = q_row + b * 4;
            const float* xb = x + b * 32;
            for (uint32_t w = 0; w < 4; w++) {
                uint32_t word = qw[w];
                for (uint32_t n = 0; n < 8; n++) {
                    int q = (int)((word >> (4 * n)) & 0xFu) - 8;
                    block_sum += (double)q * (double)xb[w * 8 + n];
                }
            }
            acc += (double)sc * block_sum;
        }
        y[m] = (float)acc;
    }
}

static void fill_q4_matrix(uint32_t* qs, uint16_t* scales,
                           uint32_t M, uint32_t K, uint32_t seed) {
    const size_t n_words  = (size_t)M * (K / 8);
    const size_t n_blocks = (size_t)M * (K / 32);
    for (size_t i = 0; i < n_words; i++) {
        qs[i] = xorshift32(&seed);
    }
    for (size_t i = 0; i < n_blocks; i++) {
        float sc = ((float)(xorshift32(&seed) & 0xFFu) - 128.0f) * (1.0f / 4096.0f);
        scales[i] = f32_to_f16(sc);
    }
}

static void repack_q4_groups(const uint32_t* qs, const uint16_t* scales,
                             uint8_t* packed, uint32_t M, uint32_t K) {
    const uint32_t groups_per_row = K / 2048; // 64 Q4 blocks = 2048 elems/group
    uint8_t* dst = packed;
    for (uint32_t m = 0; m < M; m++) {
        const uint32_t* q_row = qs     + (size_t)m * (K / 8);
        const uint16_t* s_row = scales + (size_t)m * (K / 32);
        for (uint32_t g = 0; g < groups_per_row; g++) {
            memcpy(dst,        q_row + (size_t)g * 256, 1024);
            memcpy(dst + 1024, s_row + (size_t)g * 64,   128);
            dst += 1152;
        }
    }
}

// Coalesced 1152 B group layout (exact 4.5 bpw, zero pad):
//   [0..511]    : block 2*l     (16 B) for l=0..31 -> 4 contiguous 128 B cache lines
//   [512..1023] : block 2*l + 1 (16 B) for l=0..31 -> 4 contiguous 128 B cache lines
//   [1024..1151]: scales (2*l, 2*l+1) (4 B) for l=0..31 -> 1 contiguous 128 B cache line
__attribute__((unused)) static void repack_q4_coal(const uint32_t* qs, const uint16_t* scales,
                           uint8_t* packed, uint32_t M, uint32_t K) {
    const uint32_t groups_per_row = K / 2048;
    uint8_t* dst = packed;
    for (uint32_t m = 0; m < M; m++) {
        const uint32_t* q_row = qs     + (size_t)m * (K / 8);
        const uint16_t* s_row = scales + (size_t)m * (K / 32);
        for (uint32_t g = 0; g < groups_per_row; g++) {
            const uint32_t* q_grp = q_row + (size_t)g * 256;
            for (uint32_t l = 0; l < 32; l++) {
                memcpy(dst + l * 16u,          q_grp + (2u * l)      * 4u, 16);
                memcpy(dst + 512u + l * 16u,   q_grp + (2u * l + 1u) * 4u, 16);
            }
            memcpy(dst + 1024, s_row + (size_t)g * 64, 128);
            dst += 1152;
        }
    }
}

// Row-packed 9 x 512 B layout (exact 4.500 bpw, zero pad, ZERO global_load_b32!):
//   For K=8192 (4 groups), each 4608 B row is:
//     [0..511]     : lane l holds 16 B = 4 x uint32 = (sc[g, 2l], sc[g, 2l+1]) for g=0..3
//     [512..4607]  : for g=0..3: [512B blk 2l for l=0..31][512B blk 2l+1 for l=0..31]
static void repack_q4_row9(const uint32_t* qs, const uint16_t* scales,
                           uint8_t* packed, uint32_t M, uint32_t K) {
    const uint32_t groups_per_row = K / 2048; // 4 for K=8192
    uint8_t* dst = packed;
    for (uint32_t m = 0; m < M; m++) {
        const uint32_t* q_row = qs     + (size_t)m * (K / 8);
        const uint16_t* s_row = scales + (size_t)m * (K / 32);
        // [0..511]: all 4 groups' fp16 scale pairs per lane -> 1 x global_load_b128!
        for (uint32_t l = 0; l < 32; l++) {
            uint16_t* sc_dst = (uint16_t*)(dst + l * 16u);
            for (uint32_t g = 0; g < groups_per_row; g++) {
                sc_dst[g * 2u + 0u] = s_row[g * 64u + 2u * l];
                sc_dst[g * 2u + 1u] = s_row[g * 64u + 2u * l + 1u];
            }
        }
        // [512..4607]: 8 x 512 B coalesced qs chunks -> 8 x global_load_b128!
        uint8_t* q_dst = dst + 512u;
        for (uint32_t g = 0; g < groups_per_row; g++) {
            const uint32_t* q_grp = q_row + (size_t)g * 256;
            for (uint32_t l = 0; l < 32; l++) {
                memcpy(q_dst + l * 16u,        q_grp + (2u * l)      * 4u, 16);
                memcpy(q_dst + 512u + l * 16u, q_grp + (2u * l + 1u) * 4u, 16);
            }
            q_dst += 1024u;
        }
        dst += 512u + (size_t)groups_per_row * 1024u;
    }
}

static int run_cpu_selftest(void) {
    const uint32_t M = 64, K = 8192;
    uint32_t* qs     = calloc((size_t)M * (K / 8), sizeof(uint32_t));
    uint16_t* scales = calloc((size_t)M * (K / 32), sizeof(uint16_t));
    uint8_t*  packed = calloc((size_t)M * (K / 2048) * 1152u, 1);
    uint8_t*  row9   = calloc((size_t)M * (K / 2048) * 1152u, 1);
    float*    x      = calloc(K, sizeof(float));
    float*    y_ref  = calloc(M, sizeof(float));
    float*    y_alt  = calloc(M, sizeof(float));

    fill_q4_matrix(qs, scales, M, K, 0x12345678u);
    repack_q4_groups(qs, scales, packed, M, K);
    repack_q4_row9(qs, scales, row9, M, K);
    uint32_t seed = 0xCAFEBABEu;
    for (uint32_t k = 0; k < K; k++) {
        x[k] = ((float)(xorshift32(&seed) & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    // Reference: direct (q - 8) * x from original split layout
    cpu_gemv_q4_split(qs, scales, x, y_ref, M, K);

    // Kernel identity check using repacked 1152 B [1024 B qs][128 B scales] groups
    const uint32_t groups_per_row = K / 2048;
    for (uint32_t m = 0; m < M; m++) {
        float acc = 0.0f;
        const uint8_t* p_row = packed + (size_t)m * groups_per_row * 1152u;
        for (uint32_t g = 0; g < groups_per_row; g++) {
            const uint32_t* q_grp = (const uint32_t*)(p_row + (size_t)g * 1152u);
            const uint16_t* s_grp = (const uint16_t*)(p_row + (size_t)g * 1152u + 1024u);
            for (uint32_t b = 0; b < 64; b++) {
                float dot_q = 0.0f, sum_x = 0.0f;
                for (uint32_t w = 0; w < 4; w++) {
                    uint32_t word = q_grp[b * 4 + w];
                    for (uint32_t n = 0; n < 8; n++) {
                        float qf = (float)((word >> (4 * n)) & 0xFu);
                        float xv = x[g * 2048 + b * 32 + w * 8 + n];
                        sum_x += xv;
                        dot_q = fmaf(qf, xv, dot_q);
                    }
                }
                float sc = f16_to_f32(s_grp[b]);
                acc = fmaf(sc, fmaf(-8.0f, sum_x, dot_q), acc);
            }
        }
        y_alt[m] = acc;
    }

    float max_err = 0.0f;
    for (uint32_t m = 0; m < M; m++) {
        float e = fabsf(y_ref[m] - y_alt[m]);
        if (e > max_err) max_err = e;
    }

    // Also verify row9 [512B all_scales][8x512B qs] exact bijection
    for (uint32_t m = 0; m < M; m++) {
        float acc = 0.0f;
        const uint8_t* r_row = row9 + (size_t)m * groups_per_row * 1152u;
        for (uint32_t g = 0; g < groups_per_row; g++) {
            const uint8_t* q_grp = r_row + 512u + (size_t)g * 1024u;
            for (uint32_t l = 0; l < 32; l++) {
                const uint16_t* sc_lane = (const uint16_t*)(r_row + l * 16u);
                for (uint32_t half = 0; half < 2; half++) {
                    const uint32_t* q_blk = (const uint32_t*)(q_grp + half * 512u + l * 16u);
                    float dot_q = 0.0f, sum_x = 0.0f;
                    uint32_t b = 2u * l + half;
                    for (uint32_t w = 0; w < 4; w++) {
                        uint32_t word = q_blk[w];
                        for (uint32_t n = 0; n < 8; n++) {
                            float qf = (float)((word >> (4 * n)) & 0xFu);
                            float xv = x[g * 2048 + b * 32 + w * 8 + n];
                            sum_x += xv;
                            dot_q = fmaf(qf, xv, dot_q);
                        }
                    }
                    float sc = f16_to_f32(sc_lane[g * 2u + half]);
                    acc = fmaf(sc, fmaf(-8.0f, sum_x, dot_q), acc);
                }
            }
        }
        float e = fabsf(y_ref[m] - acc);
        if (e > max_err) max_err = e;
    }

    printf("CPU Q4 identity + repack + row9 self-test (M=%u, K=%u): max_abs_err = %.3e [%s]\n",
           M, K, max_err, max_err < 1e-4f ? "PASS" : "FAIL");

    free(qs); free(scales); free(packed); free(row9); free(x); free(y_ref); free(y_alt);
    return max_err < 1e-4f ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Kernel argument structs (exact match to kernels.s)
// ---------------------------------------------------------------------------
typedef struct __attribute__((packed)) {
    uint64_t src;
    uint64_t dst;
    uint32_t iters;
    uint32_t stride_bytes;
} BwArgs;

typedef struct __attribute__((packed)) {
    uint64_t qs;
    uint64_t scales;
    uint64_t x;
    uint64_t y;
    uint32_t K;
    uint32_t M;
} GemvQ4Args;

typedef struct __attribute__((packed)) {
    uint64_t qs;
    uint64_t scales;
    uint64_t x;
    uint64_t y;
    uint32_t K;
    uint32_t M;
    uint32_t R;
} GemvQ4RArgs;

static void launch_kernel(hipFunction_t fn, uint32_t grid_x, uint32_t block_x,
                          void* args, size_t args_size) {
    void* config[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER, args,
        HIP_LAUNCH_PARAM_BUFFER_SIZE,    &args_size,
        HIP_LAUNCH_PARAM_END
    };
    HIP_CHECK(hip.module_launch(fn, grid_x, 1, 1, block_x, 1, 1, 0, NULL, NULL, config));
}

// ---------------------------------------------------------------------------
// Benchmark 1: Raw LPDDR5X read bandwidth (both cached and slc probes)
//   smoke=0: 500 MiB buffer (>> 32 MiB MALL), 10 individual passes each
//   smoke=1:  10 MiB buffer, 1 pass each
// ---------------------------------------------------------------------------
static double run_bw_probe(hipFunction_t fn_bw, const char* label,
                           const float* h_src, float* h_dst,
                           void* d_src, void* d_dst,
                           uint32_t num_wg, uint32_t block_x, uint32_t iters,
                           size_t total_bytes, int smoke, int contig) {
    const uint32_t grid_threads = num_wg * block_x;
    BwArgs args = {
        .src          = (uint64_t)(uintptr_t)d_src,
        .dst          = (uint64_t)(uintptr_t)d_dst,
        .iters        = iters,
        .stride_bytes = contig ? (block_x * 16u) : (grid_threads * 16u)
    };

    memset(h_dst, 0, (size_t)grid_threads * sizeof(float));
    HIP_CHECK(hip.memcpy(d_dst, h_dst, (size_t)grid_threads * sizeof(float), HIP_MEMCPY_H2D));
    launch_kernel(fn_bw, num_wg, block_x, &args, sizeof(args));
    HIP_CHECK(hip.device_sync());
    HIP_CHECK(hip.memcpy(h_dst, d_dst, (size_t)grid_threads * sizeof(float), HIP_MEMCPY_D2H));

    const uint32_t check_tids[2] = { 0, grid_threads / 2 };
    for (int c = 0; c < 2; c++) {
        uint32_t tid = check_tids[c];
        uint32_t wg  = tid / block_x;
        uint32_t lid = tid % block_x;
        double ref = 0.0;
        for (uint32_t step = 0; step < iters * 4; step++) {
            size_t base = contig
                ? (((size_t)wg * (iters * 4) + step) * block_x + lid) * 4
                : ((size_t)step * grid_threads + tid) * 4;
            ref += h_src[base] + h_src[base + 1] + h_src[base + 2] + h_src[base + 3];
        }
        double err = fabs((double)h_dst[tid] - ref);
        if (err > 1e-2) {
            fprintf(stderr, "%s mismatch at tid=%u: got %.4f expected %.4f\n",
                    label, tid, h_dst[tid], ref);
            exit(1);
        }
    }

    const int n_passes = smoke ? 1 : 10;
    double    gbps_samples[10] = {0};
    double    ms_samples[10]   = {0};

    hipEvent_t ev0, ev1;
    HIP_CHECK(hip.event_create(&ev0));
    HIP_CHECK(hip.event_create(&ev1));

    for (int s = 0; s < n_passes; s++) {
        HIP_CHECK(hip.event_record(ev0, NULL));
        launch_kernel(fn_bw, num_wg, block_x, &args, sizeof(args));
        HIP_CHECK(hip.event_record(ev1, NULL));
        HIP_CHECK(hip.event_sync(ev1));

        float ms = 0.0f;
        HIP_CHECK(hip.event_elapsed(&ms, ev0, ev1));
        double sec     = (double)ms / 1000.0;
        double gb_read = (double)total_bytes / 1e9;
        ms_samples[s]   = (double)ms;
        gbps_samples[s] = (sec > 0.0) ? (gb_read / sec) : 0.0;
    }

    sort_doubles(gbps_samples, n_passes);
    sort_doubles(ms_samples,   n_passes);
    double max_gbps = gbps_samples[n_passes - 1];
    double med_gbps = gbps_samples[n_passes / 2];

    int slow_passes = 0;
    for (int s = 0; s < n_passes; s++) {
        if (gbps_samples[s] < 0.70 * max_gbps) slow_passes++;
    }

    printf("  %-18s : max %5.1f GB/s (%.1f%% of 256) | med %5.1f GB/s | best %.2f ms | slow %d/%d [PASS]%s\n",
           label, max_gbps, (max_gbps / 256.0) * 100.0, med_gbps, ms_samples[0],
           slow_passes, n_passes, smoke ? " [smoke]" : "");

    HIP_CHECK(hip.event_destroy(ev0));
    HIP_CHECK(hip.event_destroy(ev1));
    return max_gbps;
}

static double bench_raw_bandwidth(hipFunction_t fn_bw, hipFunction_t fn_bw_slc,
                                  hipFunction_t fn_bw_cu_deep, hipFunction_t fn_bw_cu_8wcu,
                                  hipFunction_t fn_bw_wgp_4wcu, hipFunction_t fn_bw_wgp_2wcu,
                                  hipFunction_t fn_bw_wgp_1wcu, int smoke) {
    const uint32_t num_wg       = smoke ? 40 : 320;
    const uint32_t block_x      = 256;
    const uint32_t grid_threads = num_wg * block_x;
    const uint32_t iters        = smoke ? 16 : 100;
    const size_t   total_floats = (size_t)grid_threads * 4 * 4 * iters;
    const size_t   total_bytes  = total_floats * sizeof(float);

    const uint32_t num_wg_4w    = smoke ? 80 : 3200;
    const uint32_t block_x_4w   = 128;
    const uint32_t iters_4w     = smoke ? 16 : 20;
    const uint32_t max_threads  = (num_wg_4w * block_x_4w > grid_threads) ? (num_wg_4w * block_x_4w) : grid_threads;

    float* h_src = malloc(total_bytes);
    float* h_dst = malloc((size_t)max_threads * sizeof(float));
    if (!h_src || !h_dst) { fprintf(stderr, "Host OOM\n"); exit(1); }

    for (size_t i = 0; i < total_floats; i++) {
        h_src[i] = (float)((i & 7u) + 1u) * 0.25f;
    }

    void *d_src = NULL, *d_dst = NULL;
    HIP_CHECK(hip.malloc(&d_src, total_bytes));
    HIP_CHECK(hip.malloc(&d_dst, (size_t)max_threads * sizeof(float)));
    HIP_CHECK(hip.memcpy(d_src, h_src, total_bytes, HIP_MEMCPY_H2D));

    if (!smoke) {
        BwArgs warm = {
            .src          = (uint64_t)(uintptr_t)d_src,
            .dst          = (uint64_t)(uintptr_t)d_dst,
            .iters        = iters,
            .stride_bytes = grid_threads * 16u
        };
        double t0 = now_ms();
        int warm_iters = 0;
        do {
            launch_kernel(fn_bw, num_wg, block_x, &warm, sizeof(warm));
            HIP_CHECK(hip.device_sync());
            warm_iters++;
        } while (now_ms() - t0 < 400.0);
        printf("Clock warmup : %.0f ms (%d bw passes)\n", now_ms() - t0, warm_iters);
    }

    printf("\n=== 1. Raw LPDDR5X Read Ceiling (%.1f MiB, gfx1151 ASM%s) ===\n",
           (double)total_bytes / (1024.0 * 1024.0), smoke ? ", SMOKE" : "");
    double bw_cached  = run_bw_probe(fn_bw,         "bw_read_f32x4",     h_src, h_dst, d_src, d_dst,
                                     num_wg, block_x, iters, total_bytes, smoke, 0);
    double bw_slc     = run_bw_probe(fn_bw_slc,     "bw_read_f32x4_slc", h_src, h_dst, d_src, d_dst,
                                     num_wg, block_x, iters, total_bytes, smoke, 0);
    double bw_cu_deep = run_bw_probe(fn_bw_cu_deep, "bw_read_cu_deep",   h_src, h_dst, d_src, d_dst,
                                     num_wg, block_x, iters, total_bytes, smoke, 0);
    double bw_cu_8w   = run_bw_probe(fn_bw_cu_8wcu, "bw_read_cu_8wcu",   h_src, h_dst, d_src, d_dst,
                                     num_wg_4w, block_x_4w, iters_4w, total_bytes, smoke, 1);
    double bw_wgp_4w  = run_bw_probe(fn_bw_wgp_4wcu,"bw_read_wgp_4wcu",  h_src, h_dst, d_src, d_dst,
                                     num_wg_4w, block_x_4w, iters_4w, total_bytes, smoke, 1);
    double bw_wgp_2w  = run_bw_probe(fn_bw_wgp_2wcu,"bw_read_wgp_2wcu",  h_src, h_dst, d_src, d_dst,
                                     num_wg_4w * 2u, 64u, iters_4w, total_bytes, smoke, 1);
    double bw_wgp_1w  = run_bw_probe(fn_bw_wgp_1wcu,"bw_read_wgp_1wcu",  h_src, h_dst, d_src, d_dst,
                                     num_wg_4w * 4u, 32u, iters_4w, total_bytes, smoke, 1);
    double best_bw = bw_cached;
    if (bw_slc > best_bw)     best_bw = bw_slc;
    if (bw_cu_deep > best_bw) best_bw = bw_cu_deep;
    if (bw_cu_8w > best_bw)   best_bw = bw_cu_8w;
    if (bw_wgp_4w > best_bw)  best_bw = bw_wgp_4w;
    if (bw_wgp_2w > best_bw)  best_bw = bw_wgp_2w;
    if (bw_wgp_1w > best_bw)  best_bw = bw_wgp_1w;
    printf("  Official ceiling   : %.1f GB/s (max of cached, slc, cu_deep, cu_8wcu, wgp_4wcu, wgp_2wcu, wgp_1wcu)\n", best_bw);

    HIP_CHECK(hip.free(d_src));
    HIP_CHECK(hip.free(d_dst));
    free(h_src);
    free(h_dst);
    return best_bw;
}

typedef struct {
    const char*   name;
    hipFunction_t fn;
    uint32_t      rows_per_wg;
    uint32_t      block_x;
    uint32_t      rows_per_wave; // 0 -> 40B GemvQ4Args; >0 -> 44B GemvQ4RArgs (R or total_waves)
    uint32_t      fixed_grid_x;  // 0 -> grid_x = M / rows_per_wg; >0 -> persistent grid_x
    int           use_packed;    // 0 -> split (qs, scales); 1 -> repacked 1152 B groups
    float         max_abs_err;
    double        ms_samples[5];
    double        med_ms;
    double        min_ms;
    double        max_ms;
    double        med_gbps;
    double        med_pct_ceiling;
    double        max_gbps;
    double        max_pct_ceiling;
} VariantBench;

static uint32_t variant_grid_x(const VariantBench* v, uint32_t M) {
    return (v->fixed_grid_x > 0) ? v->fixed_grid_x : (M / v->rows_per_wg);
}

static void launch_gemv_variant(const VariantBench* v, uint32_t grid_x,
                                uint64_t qs, uint64_t scales,
                                uint64_t x, uint64_t y, uint32_t K, uint32_t M) {
    if (v->fixed_grid_x > 0) {
        uint32_t total_waves = grid_x * (v->block_x / 32u);
        uint32_t base = M / total_waves;
        uint32_t rem  = M % total_waves;
        GemvQ4RArgs a = { .qs = qs, .scales = scales, .x = x, .y = y, .K = K, .M = M,
                          .R = (base & 0xffffu) | (rem << 16) };
        launch_kernel(v->fn, grid_x, v->block_x, &a, sizeof(a));
    } else if (v->rows_per_wave > 0) {
        GemvQ4RArgs a = { .qs = qs, .scales = scales, .x = x, .y = y, .K = K, .M = M, .R = v->rows_per_wave };
        launch_kernel(v->fn, grid_x, v->block_x, &a, sizeof(a));
    } else {
        GemvQ4Args a = { .qs = qs, .scales = scales, .x = x, .y = y, .K = K, .M = M };
        launch_kernel(v->fn, grid_x, v->block_x, &a, sizeof(a));
    }
}

static float verify_gemv_variant(const VariantBench* v,
                                 void* d_qs_pool, void* d_sc_pool,
                                 void* d_pk_pool, void* d_coal_pool,
                                 void* d_x, void* d_y,
                                 const float* h_ref, float* h_y,
                                 uint32_t M, uint32_t K) {
    const uint32_t grid_x = variant_grid_x(v, M);
    memset(h_y, 0, (size_t)M * sizeof(float));
    HIP_CHECK(hip.memcpy(d_y, h_y, (size_t)M * sizeof(float), HIP_MEMCPY_H2D));

    uint64_t p0 = (v->use_packed == 2) ? (uint64_t)(uintptr_t)d_coal_pool
                : (v->use_packed == 1) ? (uint64_t)(uintptr_t)d_pk_pool
                                       : (uint64_t)(uintptr_t)d_qs_pool;
    uint64_t p1 = v->use_packed ? 0ull : (uint64_t)(uintptr_t)d_sc_pool;
    launch_gemv_variant(v, grid_x, p0, p1,
                        (uint64_t)(uintptr_t)d_x,
                        (uint64_t)(uintptr_t)d_y, K, M);
    HIP_CHECK(hip.device_sync());
    HIP_CHECK(hip.memcpy(h_y, d_y, (size_t)M * sizeof(float), HIP_MEMCPY_D2H));

    float max_abs = 0.0f;
    uint32_t worst_m = 0;
    for (uint32_t m = 0; m < M; m++) {
        float a = fabsf(h_y[m] - h_ref[m]);
        if (a > max_abs) { max_abs = a; worst_m = m; }
    }
    if (max_abs > 1e-5f) {
        fprintf(stderr, "%s verification FAILED at m=%u: max_abs=%.4e (got %.6f ref %.6f)\n",
                v->name, worst_m, max_abs, h_y[worst_m], h_ref[worst_m]);
        exit(1);
    }
    return max_abs;
}

static double time_gemv_round(const VariantBench* v,
                              void* d_qs_pool, void* d_sc_pool,
                              void* d_pk_pool, void* d_coal_pool,
                              void* d_x, void* d_y,
                              uint32_t M, uint32_t K, int n_mats, int sweeps,
                              size_t qs_bytes, size_t sc_bytes, size_t pk_bytes,
                              hipEvent_t ev0, hipEvent_t ev1) {
    const uint32_t grid_x = variant_grid_x(v, M);

    HIP_CHECK(hip.event_record(ev0, NULL));
    for (int s = 0; s < sweeps; s++) {
        for (int i = 0; i < n_mats; i++) {
            uint64_t p0 = (v->use_packed == 2) ? (uint64_t)((uintptr_t)d_coal_pool + pk_bytes * i)
                        : (v->use_packed == 1) ? (uint64_t)((uintptr_t)d_pk_pool + pk_bytes * i)
                                               : (uint64_t)((uintptr_t)d_qs_pool + qs_bytes * i);
            uint64_t p1 = v->use_packed
                              ? 0ull
                              : (uint64_t)((uintptr_t)d_sc_pool + sc_bytes * i);
            launch_gemv_variant(v, grid_x, p0, p1,
                                (uint64_t)(uintptr_t)d_x,
                                (uint64_t)(uintptr_t)d_y, K, M);
        }
    }
    HIP_CHECK(hip.event_record(ev1, NULL));
    HIP_CHECK(hip.event_sync(ev1));

    float ms = 0.0f;
    HIP_CHECK(hip.event_elapsed(&ms, ev0, ev1));
    return (double)ms / (sweeps * n_mats);
}

// ---------------------------------------------------------------------------
// Benchmark 2: Interleaved 5-round A/B of v0, v17b_r1 (237.7 GB/s control),
//   v19a/b/c (coalesced 1152B + cache policy), v20a/b/c (ZERO-LDS 4w/1w/2w)
//   smoke=1: M=512,  K=8192 (2.25 MiB)
//   smoke=0: M=8192, K=8192 x 12 rotating matrices (432 MiB pool, cold MALL)
// ---------------------------------------------------------------------------
static void bench_gemv_q4_ab(hipFunction_t fn_v0, hipFunction_t fn_v15,
                             hipFunction_t fn_v17b, hipFunction_t fn_v24a,
                             hipFunction_t fn_v28a, hipFunction_t fn_v30g,
                             hipFunction_t fn_v31b,
                             double ceiling_gbps, int smoke) {
    const uint32_t M        = smoke ? 512  : 8192;
    const uint32_t K        = 8192;
    const int      n_mats   = smoke ? 1 : 12;
    const int      n_rounds = smoke ? 1 : 5;
    const int      sweeps   = smoke ? 1 : 4; // 4 x 12 = 48 matvecs/round/variant
    const size_t   qs_bytes = (size_t)M * (K / 8)  * sizeof(uint32_t);
    const size_t   sc_bytes = (size_t)M * (K / 32) * sizeof(uint16_t);
    const size_t   w_bytes  = qs_bytes + sc_bytes; // original 4.5 bpw bytes
    const size_t   pk_bytes = (size_t)M * (K / 2048) * 1152u;

    uint32_t* h_qs0 = malloc(qs_bytes);
    uint16_t* h_sc0 = malloc(sc_bytes);
    uint8_t*  h_pk0 = malloc(pk_bytes);
    uint8_t*  h_cl0 = malloc(pk_bytes);
    float*    h_x   = malloc((size_t)K * sizeof(float));
    float*    h_y   = malloc((size_t)M * sizeof(float));
    float*    h_ref = malloc((size_t)M * sizeof(float));

    uint32_t seed = 0xA5A55A5Au;
    for (uint32_t k = 0; k < K; k++) {
        h_x[k] = ((float)(xorshift32(&seed) & 0xFFFFu) / 32768.0f) - 1.0f;
    }

    void *d_qs_pool = NULL, *d_sc_pool = NULL, *d_pk_pool = NULL, *d_coal_pool = NULL, *d_x = NULL, *d_y = NULL;
    HIP_CHECK(hip.malloc(&d_qs_pool,   qs_bytes * n_mats));
    HIP_CHECK(hip.malloc(&d_sc_pool,   sc_bytes * n_mats));
    HIP_CHECK(hip.malloc(&d_pk_pool,   pk_bytes * n_mats));
    HIP_CHECK(hip.malloc(&d_coal_pool, pk_bytes * n_mats));
    HIP_CHECK(hip.malloc(&d_x,         (size_t)K * sizeof(float)));
    HIP_CHECK(hip.malloc(&d_y,         (size_t)M * sizeof(float)));
    HIP_CHECK(hip.memcpy(d_x, h_x, (size_t)K * sizeof(float), HIP_MEMCPY_H2D));

    for (int i = 0; i < n_mats; i++) {
        fill_q4_matrix(h_qs0, h_sc0, M, K, 0x1000u + (uint32_t)i * 7919u);
        repack_q4_groups(h_qs0, h_sc0, h_pk0, M, K);
        repack_q4_row9(h_qs0, h_sc0, h_cl0, M, K);
        HIP_CHECK(hip.memcpy((char*)d_qs_pool   + qs_bytes * i, h_qs0, qs_bytes, HIP_MEMCPY_H2D));
        HIP_CHECK(hip.memcpy((char*)d_sc_pool   + sc_bytes * i, h_sc0, sc_bytes, HIP_MEMCPY_H2D));
        HIP_CHECK(hip.memcpy((char*)d_pk_pool   + pk_bytes * i, h_pk0, pk_bytes, HIP_MEMCPY_H2D));
        HIP_CHECK(hip.memcpy((char*)d_coal_pool + pk_bytes * i, h_cl0, pk_bytes, HIP_MEMCPY_H2D));
        if (i == 0) {
            cpu_gemv_q4_split(h_qs0, h_sc0, h_x, h_ref, M, K);
        }
    }

    VariantBench vars[7] = {
        { .name = "v0_baseline",     .fn = fn_v0,   .rows_per_wg = 4, .block_x = 128, .rows_per_wave = 0, .fixed_grid_x = 0, .use_packed = 0 },
        { .name = "v15_repack",      .fn = fn_v15,  .rows_per_wg = 8, .block_x = 128, .rows_per_wave = 2, .fixed_grid_x = 0, .use_packed = 1 },
        { .name = "v17b_r1_2048wg",  .fn = fn_v17b, .rows_per_wg = 4, .block_x = 128, .rows_per_wave = 1, .fixed_grid_x = 0, .use_packed = 1 },
        { .name = "v24a_9xb128",     .fn = fn_v24a, .rows_per_wg = 4, .block_x = 128, .rows_per_wave = 0, .fixed_grid_x = 0, .use_packed = 2 },
        { .name = "v28a_4w_cu8",     .fn = fn_v28a, .rows_per_wg = 4, .block_x = 128, .rows_per_wave = 0, .fixed_grid_x = 0, .use_packed = 2 },
        { .name = "v30g_8w_wgp8",    .fn = fn_v30g, .rows_per_wg = 8, .block_x = 256, .rows_per_wave = 0, .fixed_grid_x = 0, .use_packed = 2 },
        { .name = "v31b_4w_wgp4",    .fn = fn_v31b, .rows_per_wg = 4, .block_x = 128, .rows_per_wave = 0, .fixed_grid_x = 0, .use_packed = 2 },
    };
    const int n_vars = 7;

    // Correctness gate for every variant first
    for (int v = 0; v < n_vars; v++) {
        vars[v].max_abs_err = verify_gemv_variant(&vars[v], d_qs_pool, d_sc_pool,
                                                  d_pk_pool, d_coal_pool,
                                                  d_x, d_y, h_ref, h_y, M, K);
    }

    hipEvent_t ev0, ev1;
    HIP_CHECK(hip.event_create(&ev0));
    HIP_CHECK(hip.event_create(&ev1));

    // Warmup one sweep per variant
    for (int v = 0; v < n_vars; v++) {
        (void)time_gemv_round(&vars[v], d_qs_pool, d_sc_pool, d_pk_pool, d_coal_pool, d_x, d_y,
                              M, K, n_mats, 1, qs_bytes, sc_bytes, pk_bytes, ev0, ev1);
    }

    // Interleaved rounds
    for (int r = 0; r < n_rounds; r++) {
        for (int v = 0; v < n_vars; v++) {
            vars[v].ms_samples[r] = time_gemv_round(&vars[v], d_qs_pool, d_sc_pool,
                                                    d_pk_pool, d_coal_pool, d_x, d_y,
                                                    M, K, n_mats, sweeps,
                                                    qs_bytes, sc_bytes, pk_bytes, ev0, ev1);
        }
    }

    for (int v = 0; v < n_vars; v++) {
        sort_doubles(vars[v].ms_samples, n_rounds);
        vars[v].min_ms          = vars[v].ms_samples[0];
        vars[v].med_ms          = vars[v].ms_samples[n_rounds / 2];
        vars[v].max_ms          = vars[v].ms_samples[n_rounds - 1];
        vars[v].med_gbps        = (vars[v].med_ms > 0.0)
                                      ? (((double)w_bytes / 1e9) / (vars[v].med_ms / 1000.0))
                                      : 0.0;
        vars[v].med_pct_ceiling = (ceiling_gbps > 0.0)
                                      ? (vars[v].med_gbps / ceiling_gbps) * 100.0
                                      : 0.0;
        vars[v].max_gbps        = (vars[v].min_ms > 0.0)
                                      ? (((double)w_bytes / 1e9) / (vars[v].min_ms / 1000.0))
                                      : 0.0;
        vars[v].max_pct_ceiling = (ceiling_gbps > 0.0)
                                      ? (vars[v].max_gbps / ceiling_gbps) * 100.0
                                      : 0.0;
    }

    printf("\n=== 2. Q4_0 GEMV Interleaved A/B ([%u x %u] x %d = %.2f MiB, %d rounds%s) ===\n",
           M, K, n_mats, (double)(w_bytes * n_mats) / (1024.0 * 1024.0), n_rounds,
           smoke ? ", SMOKE" : "");
    printf("%-14s | %8s | %8s | %6s | %8s | %8s | %6s | %11s\n",
           "variant", "med ms", "med GB/s", "med%", "min ms", "max GB/s", "max%", "max_abs_err");
    printf("---------------+----------+----------+--------+----------+----------+--------+------------\n");
    for (int v = 0; v < n_vars; v++) {
        printf("%-14s | %8.4f | %8.1f | %5.1f%% | %8.4f | %8.1f | %5.1f%% | %11.3e\n",
               vars[v].name, vars[v].med_ms, vars[v].med_gbps, vars[v].med_pct_ceiling,
               vars[v].min_ms, vars[v].max_gbps, vars[v].max_pct_ceiling, vars[v].max_abs_err);
    }
    if (!smoke && vars[0].max_gbps > 0.0 && vars[1].max_gbps > 0.0) {
        int best = 2;
        for (int i = 3; i < n_vars; i++) {
            if (vars[i].max_gbps > vars[best].max_gbps) best = i;
        }
        printf("%s vs v15_repack (fast/min-ms): %.3fx (%.1f -> %.1f GB/s, %+.1f pp ceiling) | vs v0: %.2fx (implied ~%.1f tok/s @ 7 GB active)\n",
               vars[best].name, vars[best].max_gbps / vars[1].max_gbps,
               vars[1].max_gbps, vars[best].max_gbps,
               vars[best].max_pct_ceiling - vars[1].max_pct_ceiling,
               vars[best].max_gbps / vars[0].max_gbps, vars[best].max_gbps / 7.0);
    }

    HIP_CHECK(hip.event_destroy(ev0));
    HIP_CHECK(hip.event_destroy(ev1));
    HIP_CHECK(hip.free(d_qs_pool));
    HIP_CHECK(hip.free(d_sc_pool));
    HIP_CHECK(hip.free(d_pk_pool));
    HIP_CHECK(hip.free(d_coal_pool));
    HIP_CHECK(hip.free(d_x));
    HIP_CHECK(hip.free(d_y));
    free(h_qs0); free(h_sc0); free(h_pk0); free(h_cl0); free(h_x); free(h_y); free(h_ref);
}

int main(int argc, char** argv) {
    int smoke = 0;
    const char* hsaco_path = "./kernels.hsaco";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--cpu-test") == 0) {
            return run_cpu_selftest();
        } else if (strcmp(argv[i], "--smoke") == 0) {
            smoke = 1;
        } else {
            hsaco_path = argv[i];
        }
    }

    if (load_hip() != 0) return 1;

    HIP_CHECK(hip.init(0));
    int count = 0;
    HIP_CHECK(hip.get_device_count(&count));
    if (count <= 0) {
        fprintf(stderr, "No ROCm/HIP GPU found.\n");
        return 1;
    }

    char name[256] = {0};
    HIP_CHECK(hip.device_get_name(name, sizeof(name), 0));
    size_t mem_free = 0, mem_total = 0;
    HIP_CHECK(hip.mem_get_info(&mem_free, &mem_total));
    printf("GPU 0        : %s (%.1f / %.1f GiB free)%s\n",
           name, (double)mem_free / (1024.0 * 1024.0 * 1024.0),
           (double)mem_total / (1024.0 * 1024.0 * 1024.0),
           smoke ? " [SMOKE MODE]" : "");

    hipModule_t mod = NULL;
    HIP_CHECK(hip.module_load(&mod, hsaco_path));

    hipFunction_t fn_bw = NULL, fn_bw_slc = NULL, fn_bw_cu_deep = NULL, fn_bw_cu_8w = NULL, fn_bw_wgp_4w = NULL, fn_bw_wgp_2w = NULL, fn_bw_wgp_1w = NULL;
    hipFunction_t fn_v0 = NULL, fn_v15 = NULL, fn_v17b = NULL, fn_v24a = NULL;
    hipFunction_t fn_v28a = NULL, fn_v30g = NULL, fn_v31b = NULL;
    HIP_CHECK(hip.module_get_func(&fn_bw,         mod, "bw_read_f32x4"));
    HIP_CHECK(hip.module_get_func(&fn_bw_slc,     mod, "bw_read_f32x4_slc"));
    HIP_CHECK(hip.module_get_func(&fn_bw_cu_deep, mod, "bw_read_cu_deep"));
    HIP_CHECK(hip.module_get_func(&fn_bw_cu_8w,   mod, "bw_read_cu_8wcu"));
    HIP_CHECK(hip.module_get_func(&fn_bw_wgp_4w,  mod, "bw_read_wgp_4wcu"));
    HIP_CHECK(hip.module_get_func(&fn_bw_wgp_2w,  mod, "bw_read_wgp_2wcu"));
    HIP_CHECK(hip.module_get_func(&fn_bw_wgp_1w,  mod, "bw_read_wgp_1wcu"));
    HIP_CHECK(hip.module_get_func(&fn_v0,         mod, "gemv_q4_split"));
    HIP_CHECK(hip.module_get_func(&fn_v15,        mod, "gemv_q4_split_v15"));
    HIP_CHECK(hip.module_get_func(&fn_v17b,       mod, "gemv_q4_split_v17b"));
    HIP_CHECK(hip.module_get_func(&fn_v24a,       mod, "gemv_q4_split_v24a"));
    HIP_CHECK(hip.module_get_func(&fn_v28a,       mod, "gemv_q4_split_v28a"));
    HIP_CHECK(hip.module_get_func(&fn_v30g,       mod, "gemv_q4_split_v30g"));
    HIP_CHECK(hip.module_get_func(&fn_v31b,       mod, "gemv_q4_split_v31b"));

    double ceiling_gbps = bench_raw_bandwidth(fn_bw, fn_bw_slc, fn_bw_cu_deep, fn_bw_cu_8w, fn_bw_wgp_4w, fn_bw_wgp_2w, fn_bw_wgp_1w, smoke);
    bench_gemv_q4_ab(fn_v0, fn_v15, fn_v17b, fn_v24a, fn_v28a, fn_v30g, fn_v31b, ceiling_gbps, smoke);

    HIP_CHECK(hip.module_unload(mod));
    return 0;
}
