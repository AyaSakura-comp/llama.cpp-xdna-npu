#include "swpipe-decode-gfx1151.cuh"
#include "convert.cuh"
#include "vecdotq.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

bool ggml_cuda_gfx1151_swpipe_enabled() {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_SWPIPE");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!enabled) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    return GGML_CUDA_CC_IS_RDNA3_5(cc);
#else
    return false;
#endif
}

#if defined(GGML_USE_HIP)

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
#define GFX1151_SWPIPE_DEV 1
#else
#define GFX1151_SWPIPE_DEV 0
#endif

namespace swpipe1151 {

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32_u1 __attribute__((aligned(1)));
typedef uint16_t u16_u1 __attribute__((aligned(1)));

// Deduplicated active-expert descriptor built on GPU per MoE layer
struct MoeDedupTable {
    int32_t  U;                  // number of unique active experts (1 .. 64)
    int32_t  exp_id[64];         // expert index 0 .. n_experts-1
    uint32_t tok_mask[64];       // bit t is 1 iff token t selected exp_id[u]
    int8_t   orig_slot[64][8];   // original slot k (0..n_exp_used-1) for token t, or -1
    float    w_scale[64][8];     // router_weight * expert_scale for token t
};

// Top-16 global structural super-experts profiled across 5 multi-turn Agentic Workflows
// on Qwen4-35B-A3B (each selected on 60%–68.2% of all decode steps).
// Stored in a ~22.5 MiB Contiguous Interleaved [Gate_row | Up_row] GPU Arena inside
// Strix Halo's 32 MiB Infinity Cache (MALL) alongside 8.5 MiB FlashHead centroids.
struct HotExpertSpec {
    int16_t layer;
    int16_t expert;
};

static constexpr int kNumHotExperts = 16;
static constexpr HotExpertSpec kHotExpertSpecs[kNumHotExperts] = {
    {25,  51}, { 5,  67}, {26, 215}, { 4,  11},
    {16, 105}, { 3, 137}, {27,  43}, {25, 215},
    {33, 210}, {23, 149}, {24, 140}, {32, 150},
    {34, 233}, {17, 200}, {32, 157}, {29, 212},
};

struct HotExpertArena {
    std::mutex   mtx;
    bool         initialized = false;
    bool         disabled    = false;
    uint8_t *    d_arena     = nullptr;          // 16 * (2 * 704 KiB max) = 22.5 MiB max
    int16_t *    d_slot_map  = nullptr;          // [40 * 256] -> slot 0..15 or -1
    uint8_t      layer_packed[40] = {};
    const void * layer_w_up_ptr[40] = {};
};

static HotExpertArena g_hot_arena;
static constexpr size_t kArenaSlotStride = 2ULL * 704ULL * 1024ULL;

static __global__ void pack_interleaved_gu_k(
        uint8_t * __restrict__ dst_slot,
        const uint8_t * __restrict__ w_gate,
        const uint8_t * __restrict__ w_up,
        const int32_t exp_id,
        const size_t row_bytes,
        const size_t exp_bytes,
        const int32_t nrows) {
    const int row = blockIdx.x;
    if (row >= nrows) {
        return;
    }
    const uint8_t * src_g = w_gate + (size_t) exp_id * exp_bytes + (size_t) row * row_bytes;
    const uint8_t * src_u = w_up   + (size_t) exp_id * exp_bytes + (size_t) row * row_bytes;
    uint8_t * dst_g = dst_slot + (size_t) row * (2 * row_bytes);
    uint8_t * dst_u = dst_g + row_bytes;

    for (size_t off = threadIdx.x * 8; off < row_bytes; off += blockDim.x * 8) {
        *reinterpret_cast<uint2 *>(dst_g + off) = *reinterpret_cast<const uint2 *>(src_g + off);
        *reinterpret_cast<uint2 *>(dst_u + off) = *reinterpret_cast<const uint2 *>(src_u + off);
    }
}

static const int16_t * get_or_pack_hot_expert_layer(
        int layer_id,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        uint8_t ** out_arena_ptr,
        cudaStream_t stream) {
    *out_arena_ptr = nullptr;
    if (layer_id < 0 || layer_id >= 40) {
        return nullptr;
    }
    if (w_up->ne[0] != 2048 || w_up->ne[1] != 512 || w_up->ne[2] != 256) {
        return nullptr;
    }
    if (!w_up->buffer || ggml_backend_buffer_get_usage(w_up->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return nullptr;
    }

    static const bool use_arena = []() {
        const char * env = std::getenv("LLAMA_ENABLE_GFX1151_HOT_ARENA");
        return env && env[0] != '\0' && env[0] != '0';
    }();
    if (!use_arena || g_hot_arena.disabled) {
        return nullptr;
    }

    if (g_hot_arena.initialized && g_hot_arena.layer_packed[layer_id] &&
        g_hot_arena.layer_w_up_ptr[layer_id] == w_up->data) {
        *out_arena_ptr = g_hot_arena.d_arena;
        return g_hot_arena.d_slot_map + layer_id * 256;
    }

    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        if (g_hot_arena.initialized && g_hot_arena.layer_packed[layer_id] &&
            g_hot_arena.layer_w_up_ptr[layer_id] == w_up->data) {
            *out_arena_ptr = g_hot_arena.d_arena;
            return g_hot_arena.d_slot_map + layer_id * 256;
        }
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_hot_arena.mtx);
    if (!g_hot_arena.initialized) {
        const size_t arena_bytes = kNumHotExperts * kArenaSlotStride;
        const size_t map_bytes   = 40ULL * 256ULL * sizeof(int16_t);
        if (hipMalloc(reinterpret_cast<void **>(&g_hot_arena.d_arena), arena_bytes) != hipSuccess ||
            hipMalloc(reinterpret_cast<void **>(&g_hot_arena.d_slot_map), map_bytes) != hipSuccess) {
            if (g_hot_arena.d_arena)    (void) hipFree(g_hot_arena.d_arena);
            if (g_hot_arena.d_slot_map) (void) hipFree(g_hot_arena.d_slot_map);
            g_hot_arena.d_arena = nullptr;
            g_hot_arena.d_slot_map = nullptr;
            g_hot_arena.disabled = true;
            return nullptr;
        }
        int16_t host_map[40 * 256];
        std::fill(host_map, host_map + 40 * 256, int16_t(-1));
        for (int s = 0; s < kNumHotExperts; ++s) {
            host_map[kHotExpertSpecs[s].layer * 256 + kHotExpertSpecs[s].expert] = static_cast<int16_t>(s);
        }
        if (hipMemcpy(g_hot_arena.d_slot_map, host_map, map_bytes, hipMemcpyHostToDevice) != hipSuccess) {
            g_hot_arena.disabled = true;
            return nullptr;
        }
        g_hot_arena.initialized = true;
    }

    if (!g_hot_arena.layer_packed[layer_id] || g_hot_arena.layer_w_up_ptr[layer_id] != w_up->data) {
        const size_t row_bytes = w_up->nb[1];
        const size_t exp_bytes = w_up->nb[2];
        for (int s = 0; s < kNumHotExperts; ++s) {
            if (kHotExpertSpecs[s].layer == layer_id) {
                uint8_t * dst_slot = g_hot_arena.d_arena + (size_t) s * kArenaSlotStride;
                pack_interleaved_gu_k<<<dim3(512), dim3(64), 0, stream>>>(
                    dst_slot,
                    static_cast<const uint8_t *>(w_gate->data),
                    static_cast<const uint8_t *>(w_up->data),
                    kHotExpertSpecs[s].expert,
                    row_bytes,
                    exp_bytes,
                    512);
            }
        }
        g_hot_arena.layer_w_up_ptr[layer_id] = w_up->data;
        g_hot_arena.layer_packed[layer_id]   = 1;
    }

    *out_arena_ptr = g_hot_arena.d_arena;
    return g_hot_arena.d_slot_map + layer_id * 256;
}

#if GFX1151_SWPIPE_DEV

static __device__ __forceinline__ float w32_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor(v, mask, 32);
    }
    return v;
}

static __device__ __forceinline__ int w32_sum_i32(int v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor(v, mask, 32);
    }
    return v;
}

static __device__ __forceinline__ float w32_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor(v, mask, 32));
    }
    return v;
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

static __device__ __forceinline__ float2 half2_bits_to_float2(uint32_t bits) {
    return make_float2(fp16_bits_to_f32(static_cast<uint16_t>(bits & 0xFFFFu)),
                       fp16_bits_to_f32(static_cast<uint16_t>(bits >> 16)));
}

static __device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp2f(-x * 1.44269504088896340736f));
}

static __device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

static __device__ __forceinline__ u32x4 ld_u32x4(const void * p) {
    return *reinterpret_cast<const u32x4 *>(__builtin_assume_aligned(p, 16));
}

static __device__ __forceinline__ u32x2 ld_u32x2(const void * p) {
    return *reinterpret_cast<const u32x2 *>(__builtin_assume_aligned(p, 8));
}

static __device__ __forceinline__ uint32_t ld_u32(const void * p) {
    return *reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(p, 4));
}

static __device__ __forceinline__ uint16_t ld_u16(const void * p) {
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
}

static __device__ __forceinline__ uint32_t ld_u32_unaligned(const void * p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

// Non-temporal (slc dlc) cold-weight streaming loads: bypass 32 MiB MALL so
// HotExpertArena + residue-packed PooledK + GDN states stay resident at ~831 GB/s.
static __device__ __forceinline__ u32x4 ld_nt_u32x4(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(__builtin_assume_aligned(p, 16)));
}

static __device__ __forceinline__ u32x2 ld_nt_u32x2(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32x2 *>(__builtin_assume_aligned(p, 8)));
}

static __device__ __forceinline__ uint32_t ld_nt_u32(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(p, 4)));
}

static __device__ __forceinline__ uint32_t ld_nt_u32_unaligned(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32_u1 *>(p));
}

static __device__ __forceinline__ uint16_t ld_nt_u16_unaligned(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const u16_u1 *>(p));
}

static __device__ __forceinline__ uint8_t ld_nt_u8(const void * p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint8_t *>(p));
}

static __device__ __forceinline__ float4 ld_nt_f4(const void * p) {
    u32x4 r = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(__builtin_assume_aligned(p, 16)));
    float4 f;
    __builtin_memcpy(&f, &r, 16);
    return f;
}

static __device__ __forceinline__ float e8m0_to_f32_half_swpipe(uint8_t x) {
    const uint32_t bits = (x < 2) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1) << 23);
    float r;
    __builtin_memcpy(&r, &bits, 4);
    return r;
}

static __device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    uint32_t b = u << 16;
    float f;
    __builtin_memcpy(&f, &b, 4);
    return f;
}

static __device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    uint32_t b = u & 0xFFFF0000u;
    float f;
    __builtin_memcpy(&f, &b, 4);
    return f;
}

static __device__ __forceinline__ float4 ld_f4(const void * p) {
    return *reinterpret_cast<const float4 *>(__builtin_assume_aligned(p, 16));
}

// ============================================================================
// 100% Straight-Line Zero-Branch Native RDNA 3.5 Loaders & Unpackers
// - ZERO branches (`s_cbranch = 0`) inside any `load_*` block -> LLVM emits
//   contiguous `s_clause` VMEM bursts with pure `s_waitcnt vmcnt(N_nxt > 0)`!
// - 4 independent Wave32s per CTA (`wg = (32, 4)`, `LDS = 0`, `s_barrier = 0`)
//   unlocks all 64 Wave32s/WGP (bypassing the 32-workgroup/WGP slot ceiling)!
// ============================================================================

// --- Q8_0 (256 weights = 8 blocks = 272 bytes/Wave32 step) ---
struct RawLaneQ8_0 {
    int  v0, v1;
    half d;
};

struct RawYQ8_0 {
    int  u0, u1;
    half d8;
};

template <bool NT = true>
static __device__ __forceinline__ RawLaneQ8_0 load_q8_0_lane(const uint8_t * row_ptr, int k256, int lane) {
    const int blk = lane >> 2;
    const int iqs = 2 * (lane & 3);
    const block_q8_0 * bq = reinterpret_cast<const block_q8_0 *>(row_ptr) + k256 * 8 + blk;
    RawLaneQ8_0 r;
    if constexpr (NT) {
        r.v0 = static_cast<int>(ld_nt_u32_unaligned(bq->qs + 4 * (iqs + 0)));
        r.v1 = static_cast<int>(ld_nt_u32_unaligned(bq->qs + 4 * (iqs + 1)));
        const uint16_t db = ld_nt_u16_unaligned(&bq->d);
        __builtin_memcpy(&r.d, &db, 2);
    } else {
        r.v0 = get_int_b2(bq->qs, iqs + 0);
        r.v1 = get_int_b2(bq->qs, iqs + 1);
        r.d  = bq->d;
    }
    return r;
}

static __device__ __forceinline__ RawYQ8_0 load_y_q8_0_lane(const block_q8_1 * y_k256, int lane) {
    const block_q8_1 * yb = y_k256 + (lane >> 2);
    const int iqs = 2 * (lane & 3);
    RawYQ8_0 y;
    y.u0 = get_int_b4(yb->qs, iqs + 0);
    y.u1 = get_int_b4(yb->qs, iqs + 1);
    y.d8 = __low2half(yb->ds);
    return y;
}

static __device__ __forceinline__ float dot_q8_0_reg(const RawLaneQ8_0 & w, const RawYQ8_0 & y) {
    int sumi = __builtin_amdgcn_sudot4(true, w.v0, true, y.u0, 0,    false);
    sumi     = __builtin_amdgcn_sudot4(true, w.v1, true, y.u1, sumi, false);
    return __half2float(w.d) * __half2float(y.d8) * static_cast<float>(sumi);
}

// --- Native G=32 4-bit Dense Loaders & Unpackers (MXFP4 / Q4_0 / IQ4_NL) ---
// VDR=1 (256 weights = 8 blocks/Wave32 step, handles K=256 and K%256==0)
// VDR=2 (512 weights = 16 blocks = 272-288 bytes/Wave32 step, 2x DRAM burst & 50% fewer scales for K%512==0)
template <int VDR>
struct RawLaneQ4 {
    uint32_t v[VDR];
    uint16_t d_raw; // fp16 bits for Q4_0/IQ4_NL, or low-byte e8m0 exponent for MXFP4
};

template <int VDR>
struct RawYQ4 {
    int      u_lo[VDR];
    int      u_hi[VDR];
    uint32_t ds_raw; // half2 (d8, s8)
};

template <int VDR>
struct UnpackedQ4 {
    int   w_lo[VDR];
    int   w_hi[VDR];
    float d;
};

template <ggml_type QTYPE, int VDR, bool NT = true>
static __device__ __forceinline__ RawLaneQ4<VDR> load_q4_lane(const uint8_t * row_ptr, int k_step, int lane) {
    constexpr int blks_per_step = (VDR == 2) ? 16 : 8;
    const int blk = (VDR == 2) ? (lane >> 1) : (lane >> 2);
    const int iqs = (VDR == 2) ? (2 * (lane & 1)) : (lane & 3);
    RawLaneQ4<VDR> r;
    if constexpr (QTYPE == GGML_TYPE_MXFP4) {
        const block_mxfp4 * bq = reinterpret_cast<const block_mxfp4 *>(row_ptr) + k_step * blks_per_step + blk;
        if constexpr (NT) {
#pragma unroll
            for (int i = 0; i < VDR; ++i) {
                r.v[i] = ld_nt_u32_unaligned(bq->qs + 4 * (iqs + i));
            }
            r.d_raw = static_cast<uint16_t>(ld_nt_u8(&bq->e));
        } else {
#pragma unroll
            for (int i = 0; i < VDR; ++i) {
                r.v[i] = ld_u32_unaligned(bq->qs + 4 * (iqs + i));
            }
            r.d_raw = static_cast<uint16_t>(bq->e);
        }
    } else if constexpr (QTYPE == GGML_TYPE_Q4_0) {
        const block_q4_0 * bq = reinterpret_cast<const block_q4_0 *>(row_ptr) + k_step * blks_per_step + blk;
        if constexpr (NT) {
#pragma unroll
            for (int i = 0; i < VDR; ++i) {
                r.v[i] = ld_nt_u32_unaligned(bq->qs + 4 * (iqs + i));
            }
            r.d_raw = ld_nt_u16_unaligned(&bq->d);
        } else {
#pragma unroll
            for (int i = 0; i < VDR; ++i) {
                r.v[i] = static_cast<uint32_t>(get_int_b2(bq->qs, iqs + i));
            }
            r.d_raw = ld_u16(&bq->d);
        }
    } else {
        static_assert(QTYPE == GGML_TYPE_IQ4_NL, "unsupported Q4 type");
        const block_iq4_nl * bq = reinterpret_cast<const block_iq4_nl *>(row_ptr) + k_step * blks_per_step + blk;
        if constexpr (NT) {
#pragma unroll
            for (int i = 0; i < VDR; ++i) {
                r.v[i] = ld_nt_u32_unaligned(bq->qs + 4 * (iqs + i));
            }
            r.d_raw = ld_nt_u16_unaligned(&bq->d);
        } else {
#pragma unroll
            for (int i = 0; i < VDR; ++i) {
                r.v[i] = static_cast<uint32_t>(get_int_b2(bq->qs, iqs + i));
            }
            r.d_raw = ld_u16(&bq->d);
        }
    }
    return r;
}

template <int VDR>
static __device__ __forceinline__ RawYQ4<VDR> load_y_q4_lane(const block_q8_1 * y_step, int lane) {
    const int blk = (VDR == 2) ? (lane >> 1) : (lane >> 2);
    const int iqs = (VDR == 2) ? (2 * (lane & 1)) : (lane & 3);
    const block_q8_1 * yb = y_step + blk;
    RawYQ4<VDR> y;
#pragma unroll
    for (int i = 0; i < VDR; ++i) {
        y.u_lo[i] = get_int_b4(yb->qs, iqs + i + 0);
        y.u_hi[i] = get_int_b4(yb->qs, iqs + i + 4);
    }
    y.ds_raw = ld_u32(&yb->ds);
    return y;
}

template <ggml_type QTYPE, int VDR>
static __device__ __forceinline__ UnpackedQ4<VDR> unpack_q4_lane(const RawLaneQ4<VDR> & r) {
    UnpackedQ4<VDR> u;
    if constexpr (QTYPE == GGML_TYPE_MXFP4) {
#pragma unroll
        for (int i = 0; i < VDR; ++i) {
            const int2 p = get_int_from_table_16(static_cast<int>(r.v[i]), kvalues_mxfp4);
            u.w_lo[i] = p.x;
            u.w_hi[i] = p.y;
        }
        u.d = e8m0_to_f32_half_swpipe(static_cast<uint8_t>(r.d_raw));
    } else if constexpr (QTYPE == GGML_TYPE_Q4_0) {
#pragma unroll
        for (int i = 0; i < VDR; ++i) {
            u.w_lo[i] = static_cast<int>((r.v[i] >> 0) & 0x0F0F0F0Fu);
            u.w_hi[i] = static_cast<int>((r.v[i] >> 4) & 0x0F0F0F0Fu);
        }
        u.d = fp16_bits_to_f32(r.d_raw);
    } else {
        static_assert(QTYPE == GGML_TYPE_IQ4_NL, "unsupported Q4 type");
#pragma unroll
        for (int i = 0; i < VDR; ++i) {
            const int2 p = get_int_from_table_16(static_cast<int>(r.v[i]), kvalues_iq4nl);
            u.w_lo[i] = p.x;
            u.w_hi[i] = p.y;
        }
        u.d = fp16_bits_to_f32(r.d_raw);
    }
    return u;
}

template <ggml_type QTYPE, int VDR>
static __device__ __forceinline__ float dot_q4_reg(const UnpackedQ4<VDR> & w, const RawYQ4<VDR> & y) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < VDR; ++i) {
        sumi = __builtin_amdgcn_sudot4(true, w.w_lo[i], true, y.u_lo[i], sumi, false);
        sumi = __builtin_amdgcn_sudot4(true, w.w_hi[i], true, y.u_hi[i], sumi, false);
    }
    const float2 dsf = half2_bits_to_float2(y.ds_raw);
    if constexpr (QTYPE == GGML_TYPE_Q4_0) {
        constexpr float offset_scale = (VDR == 2) ? 4.0f : 2.0f;
        return w.d * (dsf.x * static_cast<float>(sumi) - offset_scale * dsf.y);
    } else {
        return w.d * dsf.x * static_cast<float>(sumi);
    }
}

// --- Compact 5-VGPR Q8_1 Activation Tile for K-quants (Q4_K / Q5_K) ---
struct RawYKQuant {
    int      u0, u1, u2, u3;
    uint32_t d8_packed; // lo16 = b0.d, hi16 = b1.d (saves 1 VGPR per token!)
};

static __device__ __forceinline__ RawYKQuant load_y_kquant_lane(const block_q8_1 * y_kbx, int sub) {
    const int bq8_off = 2 * (sub >> 2);
    const int col     = sub & 3;
    const block_q8_1 * b0 = y_kbx + bq8_off + 0;
    const block_q8_1 * b1 = y_kbx + bq8_off + 1;
    const int * q8_0 = reinterpret_cast<const int *>(b0->qs) + col;
    const int * q8_1 = reinterpret_cast<const int *>(b1->qs) + col;
    RawYKQuant y;
    y.u0        = q8_0[0];
    y.u1        = q8_0[4];
    y.u2        = q8_1[0];
    y.u3        = q8_1[4];
    y.d8_packed = static_cast<uint32_t>(ld_u16(&b0->ds)) | (static_cast<uint32_t>(ld_u16(&b1->ds)) << 16);
    return y;
}

// --- Q4_K (512 weights = 2 superblocks = 288 bytes/Wave32 step) ---
struct RawLaneQ4K {
    u32x4    hdr;
    uint32_t v0, v1;
};

template <bool NT = true>
static __device__ __forceinline__ RawLaneQ4K load_q4k_lane(const uint8_t * row_ptr, int kbx, int sub) {
    const uint8_t * bp = row_ptr + (size_t) kbx * sizeof(block_q4_K);
    const int bq8_off  = 2 * (sub >> 2);
    const int col      = sub & 3;
    RawLaneQ4K r;
    if constexpr (NT) {
        r.hdr = ld_nt_u32x4(bp);
        r.v0  = ld_nt_u32(bp + 16 + 16 * bq8_off + 4 * col);
        r.v1  = ld_nt_u32(bp + 32 + 16 * bq8_off + 4 * col);
    } else {
        r.hdr = ld_u32x4(bp);
        r.v0  = ld_u32(bp + 16 + 16 * bq8_off + 4 * col);
        r.v1  = ld_u32(bp + 32 + 16 * bq8_off + 4 * col);
    }
    return r;
}

struct UnpackedQ4K {
    int     v0_lo, v1_lo, v0_hi, v1_hi;
    uint8_t sc0, sc1, m0, m1;
    float2  dm;
};

static __device__ __forceinline__ UnpackedQ4K unpack_q4k_lane(const RawLaneQ4K & r, int sub) {
    const int j  = sub >> 2;
    const int jm = j & 1;
    const uint32_t s0 = jm ? (r.hdr[1] >> 16) : (r.hdr[1] & 0xFFFFu);
    const uint32_t s2 = jm ? (r.hdr[2] >> 16) : (r.hdr[2] & 0xFFFFu);
    const uint32_t s4 = jm ? (r.hdr[3] >> 16) : (r.hdr[3] & 0xFFFFu);
    const uint32_t hi = (j >= 2) ? 0xFFFFFFFFu : 0u;

    const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));

    UnpackedQ4K u;
    u.v0_lo = static_cast<int>(r.v0 & 0x0F0F0F0Fu);
    u.v1_lo = static_cast<int>(r.v1 & 0x0F0F0F0Fu);
    u.v0_hi = static_cast<int>((r.v0 >> 4) & 0x0F0F0F0Fu);
    u.v1_hi = static_cast<int>((r.v1 >> 4) & 0x0F0F0F0Fu);
    u.sc0   = static_cast<uint8_t>(aux0 & 0xFFu);
    u.sc1   = static_cast<uint8_t>((aux0 >> 8) & 0xFFu);
    u.m0    = static_cast<uint8_t>(aux1 & 0xFFu);
    u.m1    = static_cast<uint8_t>((aux1 >> 8) & 0xFFu);
    u.dm    = half2_bits_to_float2(r.hdr[0]);
    return u;
}

static __device__ __forceinline__ float dot_q4k_reg(const UnpackedQ4K & w, const RawYKQuant & y) {
    const float2 d8 = half2_bits_to_float2(y.d8_packed);
    const int dot1_0 = __builtin_amdgcn_sudot4(true, w.v1_lo, true, y.u1, __builtin_amdgcn_sudot4(true, w.v0_lo, true, y.u0, 0, false), false);
    const int dot2_0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u1, __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u0, 0, false), false);

    const int dot1_1 = __builtin_amdgcn_sudot4(true, w.v1_hi, true, y.u3, __builtin_amdgcn_sudot4(true, w.v0_hi, true, y.u2, 0, false), false);
    const int dot2_1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u3, __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u2, 0, false), false);

    const float sumf_d = d8.x * (dot1_0 * w.sc0) + d8.y * (dot1_1 * w.sc1);
    const float sumf_m = d8.x * (dot2_0 * w.m0)  + d8.y * (dot2_1 * w.m1);
    return w.dm.x * sumf_d - w.dm.y * sumf_m;
}

// --- Q5_K (512 weights = 2 superblocks = 352 bytes/Wave32 step) ---
struct RawLaneQ5K {
    u32x4    hdr;
    uint32_t vh0, vh1;
    uint32_t vl0, vl1;
};

template <bool NT = true>
static __device__ __forceinline__ RawLaneQ5K load_q5k_lane(const uint8_t * row_ptr, int kbx, int sub) {
    const uint8_t * bp = row_ptr + (size_t) kbx * sizeof(block_q5_K);
    const int bq8_off  = 2 * (sub >> 2);
    const int col      = sub & 3;
    RawLaneQ5K r;
    if constexpr (NT) {
        r.hdr = ld_nt_u32x4(bp);
        r.vh0 = ld_nt_u32(bp + 16 + 4 * col);
        r.vh1 = ld_nt_u32(bp + 32 + 4 * col);
        r.vl0 = ld_nt_u32(bp + 48 + 16 * bq8_off + 4 * col);
        r.vl1 = ld_nt_u32(bp + 64 + 16 * bq8_off + 4 * col);
    } else {
        r.hdr = ld_u32x4(bp);
        r.vh0 = ld_u32(bp + 16 + 4 * col);
        r.vh1 = ld_u32(bp + 32 + 4 * col);
        r.vl0 = ld_u32(bp + 48 + 16 * bq8_off + 4 * col);
        r.vl1 = ld_u32(bp + 64 + 16 * bq8_off + 4 * col);
    }
    return r;
}

struct UnpackedQ5K {
    int     v0_0, v1_0, v0_1, v1_1;
    uint8_t sc0, sc1, m0, m1;
    float2  dm;
};

static __device__ __forceinline__ UnpackedQ5K unpack_q5k_lane(const RawLaneQ5K & r, int sub) {
    const int bq8_off = 2 * (sub >> 2);
    const int j       = sub >> 2;
    const int jm      = j & 1;
    const uint32_t s0 = jm ? (r.hdr[1] >> 16) : (r.hdr[1] & 0xFFFFu);
    const uint32_t s2 = jm ? (r.hdr[2] >> 16) : (r.hdr[2] & 0xFFFFu);
    const uint32_t s4 = jm ? (r.hdr[3] >> 16) : (r.hdr[3] & 0xFFFFu);
    const uint32_t hi = (j >= 2) ? 0xFFFFFFFFu : 0u;

    const uint32_t aux0 = (((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    const uint32_t aux1 = (((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));

    const uint32_t vh0_s = r.vh0 >> bq8_off;
    const uint32_t vh1_s = r.vh1 >> bq8_off;

    UnpackedQ5K u;
    u.v0_0 = static_cast<int>((r.vl0 & 0x0F0F0F0Fu) | ((vh0_s << 4) & 0x10101010u));
    u.v1_0 = static_cast<int>((r.vl1 & 0x0F0F0F0Fu) | ((vh1_s << 4) & 0x10101010u));
    u.v0_1 = static_cast<int>(((r.vl0 >> 4) & 0x0F0F0F0Fu) | ((vh0_s << 3) & 0x10101010u));
    u.v1_1 = static_cast<int>(((r.vl1 >> 4) & 0x0F0F0F0Fu) | ((vh1_s << 3) & 0x10101010u));
    u.sc0  = static_cast<uint8_t>(aux0 & 0xFFu);
    u.sc1  = static_cast<uint8_t>((aux0 >> 8) & 0xFFu);
    u.m0   = static_cast<uint8_t>(aux1 & 0xFFu);
    u.m1   = static_cast<uint8_t>((aux1 >> 8) & 0xFFu);
    u.dm   = half2_bits_to_float2(r.hdr[0]);
    return u;
}

static __device__ __forceinline__ float dot_q5k_reg(const UnpackedQ5K & w, const RawYKQuant & y) {
    const float2 d8 = half2_bits_to_float2(y.d8_packed);
    const int dot1_0 = __builtin_amdgcn_sudot4(true, w.v0_0, true, y.u0, __builtin_amdgcn_sudot4(true, w.v1_0, true, y.u1, 0, false), false);
    const int dot2_0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u0, __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u1, 0, false), false);

    const int dot1_1 = __builtin_amdgcn_sudot4(true, w.v0_1, true, y.u2, __builtin_amdgcn_sudot4(true, w.v1_1, true, y.u3, 0, false), false);
    const int dot2_1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u2, __builtin_amdgcn_sudot4(true, 0x01010101, true, y.u3, 0, false), false);

    const float sumf_d = d8.x * (dot1_0 * w.sc0) + d8.y * (dot1_1 * w.sc1);
    const float sumf_m = d8.x * (dot2_0 * w.m0)  + d8.y * (dot2_1 * w.m1);
    return w.dm.x * sumf_d - w.dm.y * sumf_m;
}

// --- IQ4_XS (512 weights = 2 superblocks = 272 bytes/Wave32 step) ---
struct RawLaneIQ4XS {
    u32x2 hdr;
    u32x2 q01;
};

struct RawYIQ4XS {
    int  u0, u1, u2, u3;
    half d8;
};

template <bool NT = true>
static __device__ __forceinline__ RawLaneIQ4XS load_iq4xs_lane(const uint8_t * row_ptr, int kbx, int sub16) {
    const uint8_t * bp = row_ptr + (size_t) kbx * sizeof(block_iq4_xs);
    RawLaneIQ4XS r;
    if constexpr (NT) {
        r.hdr = ld_nt_u32x2(bp);
        r.q01 = ld_nt_u32x2(bp + 8 + 8 * sub16);
    } else {
        r.hdr = ld_u32x2(bp);
        r.q01 = ld_u32x2(bp + 8 + 8 * sub16);
    }
    return r;
}

static __device__ __forceinline__ RawYIQ4XS load_y_iq4xs_lane(const block_q8_1 * y_kbx, int sub16) {
    const block_q8_1 * yb = y_kbx + (sub16 >> 1);
    const int * q8 = reinterpret_cast<const int *>(yb->qs) + 2 * (sub16 & 1);
    RawYIQ4XS y;
    y.u0 = q8[0];
    y.u1 = q8[4];
    y.u2 = q8[1];
    y.u3 = q8[5];
    y.d8 = __low2half(yb->ds);
    return y;
}

struct UnpackedIQ4XS {
    int2  v0, v1;
    float d_scaled;
};

static __device__ __forceinline__ UnpackedIQ4XS unpack_iq4xs_lane(const RawLaneIQ4XS & r, int sub16) {
    const int sub_blk = sub16 >> 1;
    UnpackedIQ4XS u;
    u.v0 = get_int_from_table_16(static_cast<int>(r.q01[0]), kvalues_iq4nl);
    u.v1 = get_int_from_table_16(static_cast<int>(r.q01[1]), kvalues_iq4nl);

    const uint32_t scales_h   = r.hdr[0] >> 16;
    const uint32_t scales_l_b = (r.hdr[1] >> (8 * (sub_blk >> 1))) & 0xFFu;
    const int ls = static_cast<int>(((scales_l_b >> ((sub_blk & 1) * 4)) & 0x0Fu) |
                                    (((scales_h >> (2 * sub_blk)) & 0x03u) << 4));
    u.d_scaled = fp16_bits_to_f32(static_cast<uint16_t>(r.hdr[0] & 0xFFFFu)) * static_cast<float>(ls - 32);
    return u;
}

static __device__ __forceinline__ float dot_iq4xs_reg(const UnpackedIQ4XS & w, const RawYIQ4XS & y) {
    int sumi = __builtin_amdgcn_sudot4(true, w.v0.x, true, y.u0, 0,    false);
    sumi     = __builtin_amdgcn_sudot4(true, w.v0.y, true, y.u1, sumi, false);
    sumi     = __builtin_amdgcn_sudot4(true, w.v1.x, true, y.u2, sumi, false);
    sumi     = __builtin_amdgcn_sudot4(true, w.v1.y, true, y.u3, sumi, false);
    return w.d_scaled * __half2float(y.d8) * static_cast<float>(sumi);
}

// --- Q6_K (512 weights = 2 superblocks = 420 bytes/Wave32 step) ---
struct RawLaneQ6K {
    int    vl0, vl1;
    int    vh0, vh1;
    int8_t sc0, sc1;
    half   d;
};

struct RawYQ6K {
    int      u0, u1, u2, u3;
    uint32_t d8_packed;
};

template <bool NT = true>
static __device__ __forceinline__ RawLaneQ6K load_q6k_lane(const uint8_t * row_ptr, int kbx, int sub) {
    const block_q6_K * bq = reinterpret_cast<const block_q6_K *>(row_ptr) + kbx;
    const int iqs    = 2 * sub;
    const int qh_idx = 8 * (iqs / 16) + (iqs % 8);
    const int sc_off = 8 * (iqs / 16) + ((iqs % 16) / 4);
    RawLaneQ6K r;
    if constexpr (NT) {
        r.vl0 = static_cast<int>(ld_nt_u32_unaligned(bq->ql + 4 * (iqs + 0)));
        r.vl1 = static_cast<int>(ld_nt_u32_unaligned(bq->ql + 4 * (iqs + 1)));
        r.vh0 = static_cast<int>(ld_nt_u32_unaligned(bq->qh + 4 * (qh_idx + 0)));
        r.vh1 = static_cast<int>(ld_nt_u32_unaligned(bq->qh + 4 * (qh_idx + 1)));
        r.sc0 = static_cast<int8_t>(ld_nt_u8(&bq->scales[sc_off + 0]));
        r.sc1 = static_cast<int8_t>(ld_nt_u8(&bq->scales[sc_off + 4]));
        const uint16_t db = ld_nt_u16_unaligned(&bq->d);
        __builtin_memcpy(&r.d, &db, 2);
    } else {
        r.vl0 = get_int_b2(bq->ql, iqs + 0);
        r.vl1 = get_int_b2(bq->ql, iqs + 1);
        r.vh0 = get_int_b2(bq->qh, qh_idx + 0);
        r.vh1 = get_int_b2(bq->qh, qh_idx + 1);
        r.sc0 = bq->scales[sc_off + 0];
        r.sc1 = bq->scales[sc_off + 4];
        r.d   = bq->d;
    }
    return r;
}

static __device__ __forceinline__ RawYQ6K load_y_q6k_lane(const block_q8_1 * y_kbx, int sub) {
    const int iqs        = 2 * sub;
    const int bq8_offset = 4 * (iqs / 16) + ((iqs % 16) / 8);
    const int iqs8       = iqs % 8;
    const block_q8_1 * b0 = y_kbx + bq8_offset + 0;
    const block_q8_1 * b1 = y_kbx + bq8_offset + 2;
    RawYQ6K y;
    y.u0        = get_int_b4(b0->qs, iqs8 + 0);
    y.u1        = get_int_b4(b0->qs, iqs8 + 1);
    y.u2        = get_int_b4(b1->qs, iqs8 + 0);
    y.u3        = get_int_b4(b1->qs, iqs8 + 1);
    y.d8_packed = static_cast<uint32_t>(ld_u16(&b0->ds)) | (static_cast<uint32_t>(ld_u16(&b1->ds)) << 16);
    return y;
}

struct UnpackedQ6K {
    int   v0_0, v1_0, v0_1, v1_1;
    int   sc0, sc1;
    float d;
};

static __device__ __forceinline__ UnpackedQ6K unpack_q6k_lane(const RawLaneQ6K & r, int sub) {
    const int vh_shift = 2 * ((sub >> 2) & 1);
    const uint32_t vl0 = static_cast<uint32_t>(r.vl0);
    const uint32_t vl1 = static_cast<uint32_t>(r.vl1);
    const uint32_t vh0 = static_cast<uint32_t>(r.vh0) >> vh_shift;
    const uint32_t vh1 = static_cast<uint32_t>(r.vh1) >> vh_shift;

    UnpackedQ6K u;
    u.v0_0 = static_cast<int>((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u));
    u.v1_0 = static_cast<int>((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u));
    u.v0_1 = static_cast<int>(((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u));
    u.v1_1 = static_cast<int>(((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u));
    u.sc0  = static_cast<int>(r.sc0);
    u.sc1  = static_cast<int>(r.sc1);
    u.d    = __half2float(r.d);
    return u;
}

static __device__ __forceinline__ float dot_q6k_reg(const UnpackedQ6K & w, const RawYQ6K & y) {
    const float2 d8 = half2_bits_to_float2(y.d8_packed);
    int sumi0 = __builtin_amdgcn_sudot4(true, w.v0_0, true, y.u0, 0, false);
    sumi0     = __builtin_amdgcn_sudot4(true, 0xE0E0E0E0, true, y.u0, sumi0, false);
    sumi0     = __builtin_amdgcn_sudot4(true, w.v1_0, true, y.u1, sumi0, false);
    sumi0     = __builtin_amdgcn_sudot4(true, 0xE0E0E0E0, true, y.u1, sumi0, false);

    int sumi1 = __builtin_amdgcn_sudot4(true, w.v0_1, true, y.u2, 0, false);
    sumi1     = __builtin_amdgcn_sudot4(true, 0xE0E0E0E0, true, y.u2, sumi1, false);
    sumi1     = __builtin_amdgcn_sudot4(true, w.v1_1, true, y.u3, sumi1, false);
    sumi1     = __builtin_amdgcn_sudot4(true, 0xE0E0E0E0, true, y.u3, sumi1, false);

    return w.d * (d8.x * (sumi0 * w.sc0) + d8.y * (sumi1 * w.sc1));
}

#endif // GFX1151_SWPIPE_DEV

// ============================================================================
// Activation Quantizer + Optional Sigmoid Gate + O(1) Bitmask MoE Deduplicator
// ============================================================================

template <typename src_t>
__launch_bounds__(256, 4)
static __global__ void quantize_y_and_moe_dedup_k(
        const src_t * __restrict__ x,
        const float * __restrict__ sigmoid_gate,
        block_q8_1 * __restrict__ y_q8_1,
        const int32_t K,
        const int64_t stride_col_x,
        const int64_t stride_col_g,
        const int32_t T,
        const int32_t q_blocks_per_tok,
        MoeDedupTable * __restrict__ d_tab,
        const int32_t * __restrict__ ids,
        const int32_t n_exp_used,
        const int32_t ids_stride,
        const float * __restrict__ weights,
        const float * __restrict__ expert_scale,
        const int16_t * __restrict__ hot_slots) {
#if GFX1151_SWPIPE_DEV
    const int total_q_ctas = T * q_blocks_per_tok;
    if (blockIdx.x < total_q_ctas) {
        const int tok     = blockIdx.x / q_blocks_per_tok;
        const int blk0    = (blockIdx.x % q_blocks_per_tok) * 8;
        const int warp_id = threadIdx.x >> 5;
        const int lane    = threadIdx.x & 31;
        const int ib      = blk0 + warp_id;
        const int k       = ib * 32 + lane;
        if (k >= K) {
            return;
        }
        float xi = ggml_cuda_cast<float>(x[tok * stride_col_x + k]);
        if (sigmoid_gate) {
            const float g = sigmoid_gate[tok * stride_col_g + k];
            xi *= 1.0f / (1.0f + expf(-g));
        }
        const float amax = w32_max(fabsf(xi));
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));
        const int sum    = w32_sum_i32(static_cast<int>(q));

        block_q8_1 * out = &y_q8_1[tok * (K / 32) + ib];
        out->qs[lane] = q;
        if (lane == 0) {
            out->ds = make_half2(d, d * sum);
        }
        return;
    }

    if (!d_tab) {
        return;
    }
    __shared__ int32_t       s_pick_e[64];
    __shared__ float         s_pick_w[64];
    __shared__ uint8_t       s_pick_hot[64];
    __shared__ int8_t        s_rep_u[64];
    __shared__ int32_t       s_has_intra_dup;
    __shared__ float         s_esc;
    __shared__ MoeDedupTable s_tab;

    const int tid    = threadIdx.x;
    const int npicks = T * n_exp_used;
    if (tid == 0) {
        s_esc           = expert_scale ? expert_scale[0] : 1.0f;
        s_has_intra_dup = 0;
    }
    if (tid < npicks) {
        const int t     = tid / n_exp_used;
        const int slot  = tid % n_exp_used;
        const int32_t e = ids[slot + t * ids_stride];
        s_pick_e[tid]   = e;
        s_pick_w[tid]   = weights ? weights[tid] : 1.0f;
        s_pick_hot[tid] = (hot_slots != nullptr && e >= 0 && e < 256 && hot_slots[e] >= 0) ? 1u : 0u;
    }
    if (tid < 64) {
        s_tab.tok_mask[tid] = 0u;
#pragma unroll
        for (int tt = 0; tt < 8; ++tt) {
            s_tab.orig_slot[tid][tt] = -1;
            s_tab.w_scale[tid][tt]   = 0.0f;
        }
    }
    __syncthreads();

    int first_p = tid;
    if (tid < npicks) {
        const int     t0 = (tid / n_exp_used) * n_exp_used;
        const int32_t e  = s_pick_e[tid];
        for (int q = t0; q < tid; ++q) {
            if (s_pick_e[q] == e) {
                atomicOr(&s_has_intra_dup, 1);
            }
        }
        for (int q = 0; q < tid; ++q) {
            if (s_pick_e[q] == e) {
                first_p = q;
                break;
            }
        }
    }
    __syncthreads();

    if (s_has_intra_dup == 0) {
        __shared__ uint64_t s_hot_mask;
        __shared__ uint64_t s_cold_mask;
        if (tid == 0) s_hot_mask  = 0ULL;
        if (tid == 1) s_cold_mask = 0ULL;
        __syncthreads();
        const bool is_rep = (tid < npicks && first_p == tid);
        if (is_rep) {
            if (s_pick_hot[tid]) {
                atomicOr(&s_hot_mask, 1ULL << tid);
            } else {
                atomicOr(&s_cold_mask, 1ULL << tid);
            }
        }
        __syncthreads();
        const uint64_t hm    = s_hot_mask;
        const uint64_t cm    = s_cold_mask;
        const int      n_hot = __popcll(hm);
        if (tid == 0) {
            s_tab.U = n_hot + __popcll(cm);
        }
        if (is_rep) {
            const uint64_t lower = (1ULL << tid) - 1ULL;
            const int u = s_pick_hot[tid] ? __popcll(hm & lower) : (n_hot + __popcll(cm & lower));
            s_rep_u[tid]    = static_cast<int8_t>(u);
            s_tab.exp_id[u] = s_pick_e[tid];
        }
        __syncthreads();
        if (tid < npicks) {
            const int u    = s_rep_u[first_p];
            const int t    = tid / n_exp_used;
            const int slot = tid % n_exp_used;
            atomicOr(&s_tab.tok_mask[u], 1u << t);
            s_tab.orig_slot[u][t] = static_cast<int8_t>(slot);
            s_tab.w_scale[u][t]   = s_pick_w[tid] * s_esc;
        }
        __syncthreads();
    } else if (tid == 0) {
        int U = 0;
        const float esc = s_esc;
        for (int pass = 0; pass < 2; ++pass) {
            const uint8_t want_hot = (pass == 0) ? 1u : 0u;
            for (int p = 0; p < npicks; ++p) {
                if (s_pick_hot[p] != want_hot) {
                    continue;
                }
                const int     t    = p / n_exp_used;
                const int     slot = p % n_exp_used;
                const int32_t e    = s_pick_e[p];
                int found = -1;
                for (int u = 0; u < U; ++u) {
                    if (s_tab.exp_id[u] == e && !(s_tab.tok_mask[u] & (1u << t))) {
                        found = u;
                        break;
                    }
                }
                if (found < 0) {
                    found = U++;
                    s_tab.exp_id[found] = e;
                }
                s_tab.tok_mask[found]    |= (1u << t);
                s_tab.orig_slot[found][t] = static_cast<int8_t>(slot);
                s_tab.w_scale[found][t]   = s_pick_w[p] * esc;
            }
        }
        s_tab.U = U;
        __syncthreads();
    } else {
        __syncthreads();
    }

    const uint32_t * src_w = reinterpret_cast<const uint32_t *>(&s_tab);
    uint32_t *       dst_w = reinterpret_cast<uint32_t *>(d_tab);
    constexpr int nwords = sizeof(MoeDedupTable) / sizeof(uint32_t);
    for (int i = tid; i < nwords; i += 256) {
        dst_w[i] = src_w[i];
    }
#else
    GGML_UNUSED_VARS(x, sigmoid_gate, y_q8_1, K, stride_col_x, stride_col_g, T, q_blocks_per_tok,
                     d_tab, ids, n_exp_used, ids_stride, weights, expert_scale, hot_slots);
#endif
}

template <int MAX_T>
__launch_bounds__(256, 4)
static __global__ void quantize_glu_dedup_k(
        const float * __restrict__ glu_dedup_f32,
        const MoeDedupTable * __restrict__ d_tab,
        block_q8_1 * __restrict__ glu_dedup_q8_1,
        const int32_t N_inter,
        const int32_t T) {
#if GFX1151_SWPIPE_DEV
    const int u = blockIdx.y;
    if (u >= d_tab->U) {
        return;
    }
    const int warp_id = threadIdx.y;
    const int lane    = threadIdx.x;
    const int nblk_in = N_inter / 32;
    const int blk_x   = blockIdx.x * 8 + warp_id;
    if (blk_x >= nblk_in) {
        return;
    }
    const uint32_t tok_mask = d_tab->tok_mask[u];
    const int      col_elem = blk_x * 32 + lane;

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T && (tok_mask & (1u << t))) {
            const float xi   = glu_dedup_f32[((size_t) u * MAX_T + t) * N_inter + col_elem];
            const float amax = w32_max(fabsf(xi));
            const float d    = amax / 127.0f;
            const int8_t q   = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));
            const int sum    = w32_sum_i32(static_cast<int>(q));
            block_q8_1 * out = &glu_dedup_q8_1[((size_t) u * MAX_T + t) * nblk_in + blk_x];
            out->qs[lane] = q;
            if (lane == 0) {
                out->ds = make_half2(d, d * sum);
            }
        }
    }
#else
    GGML_UNUSED_VARS(glu_dedup_f32, d_tab, glu_dedup_q8_1, N_inter, T);
#endif
}

// ============================================================================
// MoE Stage 1: 4-Wave32 Zero-Barrier CTA (`wg=(32,4)`, `LDS=0`, `s_barrier=0`)
//              + 8-Stage `Gate <-> Up` Ping-Pong Register Software Pipeline
//              + 100% Branchless `EXACT_T` Load Clauses (`s_cbranch = 0` in loads!)
// ============================================================================

template <ggml_type type_gu, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void moe_gate_up_swiglu_4w_swpipe_k(
        const uint8_t * __restrict__ w_gate,
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ hot_arena,
        const int16_t * __restrict__ hot_slots,
        const block_q8_1 * __restrict__ y_q8_1,
        const MoeDedupTable * __restrict__ d_tab,
        float * __restrict__ glu_dedup_f32,
        float * __restrict__ glu_f32,
        const uint8_t * __restrict__ w_down_prefetch,
        const size_t down_exp_bytes,
        const int32_t K,
        const int32_t N_inter,
        const int32_t T,
        const size_t row_bytes_gu,
        const size_t exp_bytes_gu,
        const size_t stride_ch_glu_f32,
        const size_t stride_col_glu_f32) {
#if GFX1151_SWPIPE_DEV
    const int u   = blockIdx.y;
    const int U_a = d_tab->U;
    if (u >= U_a) {
        return;
    }
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N_inter) {
        return;
    }

    const int lane          = threadIdx.x;
    const int half_id       = lane >> 4;
    const int sub           = lane & 15;
    const int nblocks_y     = K / 32;
    const int k_pairs       = K / 512;
    const int32_t  exp_id   = d_tab->exp_id[u];
    const uint32_t tok_mask = d_tab->tok_mask[u];

    const uint8_t * gp;
    const uint8_t * up;
    const int16_t arena_slot = (hot_arena && hot_slots && exp_id >= 0 && exp_id < 256) ? hot_slots[exp_id] : int16_t(-1);
    if (arena_slot >= 0) {
        const uint8_t * slot_base = hot_arena + (size_t) arena_slot * kArenaSlotStride + (size_t) row * (2 * row_bytes_gu);
        gp = slot_base;
        up = slot_base + row_bytes_gu;
    } else {
        gp = w_gate + (size_t) exp_id * exp_bytes_gu + (size_t) row * row_bytes_gu;
        up = w_up   + (size_t) exp_id * exp_bytes_gu + (size_t) row * row_bytes_gu;
    }

    using RawWT = std::conditional_t<
        type_gu == GGML_TYPE_Q4_K, RawLaneQ4K,
        std::conditional_t<type_gu == GGML_TYPE_Q5_K, RawLaneQ5K, RawLaneIQ4XS>>;
    using RawYT = std::conditional_t<type_gu == GGML_TYPE_IQ4_XS, RawYIQ4XS, RawYKQuant>;

    auto load_w = [&](const uint8_t * ptr, int kp) __attribute__((always_inline)) {
        const int kbx = 2 * kp + half_id;
        if constexpr (type_gu == GGML_TYPE_Q4_K) {
            return load_q4k_lane<false>(ptr, kbx, sub);
        } else if constexpr (type_gu == GGML_TYPE_Q5_K) {
            return load_q5k_lane<false>(ptr, kbx, sub);
        } else {
            return load_iq4xs_lane<false>(ptr, kbx, sub);
        }
    };

    auto load_y_all = [&](int kp, RawYT (&yv)[MAX_T]) __attribute__((always_inline)) {
        const int kbx = 2 * kp + half_id;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            if constexpr (type_gu == GGML_TYPE_IQ4_XS) {
                yv[t] = load_y_iq4xs_lane(y_q8_1 + safe_t * nblocks_y + kbx * 8, sub);
            } else {
                yv[t] = load_y_kquant_lane(y_q8_1 + safe_t * nblocks_y + kbx * 8, sub);
            }
        }
    };

    auto accum_w = [&](const RawWT & rw, const RawYT (&yv)[MAX_T], float (&acc)[MAX_T]) __attribute__((always_inline)) {
        if constexpr (type_gu == GGML_TYPE_Q4_K) {
            const UnpackedQ4K uw = unpack_q4k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q4k_reg(uw, yv[t]);
                }
            }
        } else if constexpr (type_gu == GGML_TYPE_Q5_K) {
            const UnpackedQ5K uw = unpack_q5k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q5k_reg(uw, yv[t]);
                }
            }
        } else {
            const UnpackedIQ4XS uw = unpack_iq4xs_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_iq4xs_reg(uw, yv[t]);
                }
            }
        }
    };

    auto load_y_one = [&](int kp, int t) __attribute__((always_inline)) {
        const int kbx = 2 * kp + half_id;
        if constexpr (type_gu == GGML_TYPE_IQ4_XS) {
            return load_y_iq4xs_lane(y_q8_1 + t * nblocks_y + kbx * 8, sub);
        } else {
            return load_y_kquant_lane(y_q8_1 + t * nblocks_y + kbx * 8, sub);
        }
    };

    auto accum_w_stream = [&](const RawWT & rw, int kp, float (&acc)[MAX_T]) __attribute__((always_inline)) {
        if constexpr (type_gu == GGML_TYPE_Q4_K) {
            const UnpackedQ4K uw = unpack_q4k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q4k_reg(uw, load_y_one(kp, t));
                }
            }
        } else if constexpr (type_gu == GGML_TYPE_Q5_K) {
            const UnpackedQ5K uw = unpack_q5k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q5k_reg(uw, load_y_one(kp, t));
                }
            }
        } else {
            const UnpackedIQ4XS uw = unpack_iq4xs_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_iq4xs_reg(uw, load_y_one(kp, t));
                }
            }
        }
    };

    float acc_g[MAX_T] = {0.0f};
    float acc_u[MAX_T] = {0.0f};

    // 8-Stage Gate <-> Up Ping-Pong Software Pipeline (low VGPRs -> 64 waves/WGP!)
    // Kept single-path TEMPORAL: preserves HotExpertArena AND dynamic token-to-token
    // active-expert locality in 32 MiB MALL (zero spills across MAX_T=1..8).
    // For MAX_T > 4, stream y_q8_1 lazily only for active tok_mask bits to avoid
    // 80-VGPR y_cur[8]+y_nxt[8] register bloat (254 -> ~115 VGPRs, 5w -> 13w/SIMD)
    // and skip ~85% unused token activation loads.
    RawWT rg_cur = load_w(gp, 0);
    if constexpr (MAX_T > 4) {
        if (k_pairs == 4) {
#pragma unroll
            for (int kp = 0; kp < 3; ++kp) {
                RawWT ru_cur = load_w(up, kp);
                __builtin_amdgcn_sched_barrier(0);
                accum_w_stream(rg_cur, kp, acc_g);
                __builtin_amdgcn_sched_barrier(0);

                RawWT rg_nxt = load_w(gp, kp + 1);
                __builtin_amdgcn_sched_barrier(0);
                accum_w_stream(ru_cur, kp, acc_u);
                __builtin_amdgcn_sched_barrier(0);

                rg_cur = rg_nxt;
            }
            RawWT ru_last = load_w(up, 3);
            __builtin_amdgcn_sched_barrier(0);
            accum_w_stream(rg_cur, 3, acc_g);
            __builtin_amdgcn_sched_barrier(0);
            accum_w_stream(ru_last, 3, acc_u);
        } else {
#pragma unroll 2
            for (int kp = 0; kp < k_pairs - 1; ++kp) {
                RawWT ru_cur = load_w(up, kp);
                __builtin_amdgcn_sched_barrier(0);
                accum_w_stream(rg_cur, kp, acc_g);
                __builtin_amdgcn_sched_barrier(0);

                RawWT rg_nxt = load_w(gp, kp + 1);
                __builtin_amdgcn_sched_barrier(0);
                accum_w_stream(ru_cur, kp, acc_u);
                __builtin_amdgcn_sched_barrier(0);

                rg_cur = rg_nxt;
            }
            RawWT ru_last = load_w(up, k_pairs - 1);
            __builtin_amdgcn_sched_barrier(0);
            accum_w_stream(rg_cur, k_pairs - 1, acc_g);
            __builtin_amdgcn_sched_barrier(0);
            accum_w_stream(ru_last, k_pairs - 1, acc_u);
        }
    } else {
        RawYT y_cur[MAX_T];
        load_y_all(0, y_cur);

        if (k_pairs == 4) {
#pragma unroll
            for (int kp = 0; kp < 3; ++kp) {
                RawWT ru_cur = load_w(up, kp);
                __builtin_amdgcn_sched_barrier(0);
                accum_w(rg_cur, y_cur, acc_g);
                __builtin_amdgcn_sched_barrier(0);

                RawWT rg_nxt = load_w(gp, kp + 1);
                RawYT y_nxt[MAX_T];
                load_y_all(kp + 1, y_nxt);
                __builtin_amdgcn_sched_barrier(0);
                accum_w(ru_cur, y_cur, acc_u);
                __builtin_amdgcn_sched_barrier(0);

                rg_cur = rg_nxt;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    y_cur[t] = y_nxt[t];
                }
            }
            RawWT ru_last = load_w(up, 3);
            __builtin_amdgcn_sched_barrier(0);
            accum_w(rg_cur, y_cur, acc_g);
            __builtin_amdgcn_sched_barrier(0);
            accum_w(ru_last, y_cur, acc_u);
        } else {
#pragma unroll 2
            for (int kp = 0; kp < k_pairs - 1; ++kp) {
                RawWT ru_cur = load_w(up, kp);
                __builtin_amdgcn_sched_barrier(0);
                accum_w(rg_cur, y_cur, acc_g);
                __builtin_amdgcn_sched_barrier(0);

                RawWT rg_nxt = load_w(gp, kp + 1);
                RawYT y_nxt[MAX_T];
                load_y_all(kp + 1, y_nxt);
                __builtin_amdgcn_sched_barrier(0);
                accum_w(ru_cur, y_cur, acc_u);
                __builtin_amdgcn_sched_barrier(0);

                rg_cur = rg_nxt;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    y_cur[t] = y_nxt[t];
                }
            }
            RawWT ru_last = load_w(up, k_pairs - 1);
            __builtin_amdgcn_sched_barrier(0);
            accum_w(rg_cur, y_cur, acc_g);
            __builtin_amdgcn_sched_barrier(0);
            accum_w(ru_last, y_cur, acc_u);
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
            const float g_sum = w32_sum(acc_g[t]);
            const float u_sum = w32_sum(acc_u[t]);
            if (lane == 0) {
                const float val = fast_silu_f32(g_sum) * u_sum;
                if (glu_dedup_f32) {
                    glu_dedup_f32[((size_t) u * MAX_T + t) * N_inter + row] = val;
                }
                if (glu_f32) {
                    const int slot = d_tab->orig_slot[u][t];
                    glu_f32[(size_t) slot * stride_ch_glu_f32 + (size_t) t * stride_col_glu_f32 + row] = val;
                }
            }
        }
    }

    if (w_down_prefetch && u >= U_a - 2 && row < 16) {
        const uint8_t * dp = w_down_prefetch + (size_t) exp_id * down_exp_bytes + ((size_t) row * 32 + lane) * 64;
        __builtin_prefetch(dp, 0, 3);
    }
#else
    GGML_UNUSED_VARS(w_gate, w_up, hot_arena, hot_slots, y_q8_1, d_tab, glu_dedup_f32, glu_f32,
                     w_down_prefetch, down_exp_bytes, K, N_inter, T,
                     row_bytes_gu, exp_bytes_gu, stride_ch_glu_f32, stride_col_glu_f32);
#endif
}

// ============================================================================
// MoE Stage 2A: 4-Wave32 2-Row/Warp Deduplicated Down (`wg=(32,4)`, `LDS=0`, `s_barrier=0`)
// - 8 rows per CTA (`256` row-CTAs x `24` experts = `6,144` WGs, 64 waves/WGP!)
// - 100% branchless `load_y` + `rw1` prefetch -> overlaps Row 1 DRAM load with Row 0 dot!
// ============================================================================

template <ggml_type type_down, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void moe_down_dedup_4w2r_swpipe_k(
        const uint8_t * __restrict__ w_down,
        const block_q8_1 * __restrict__ glu_dedup_q8_1,
        const MoeDedupTable * __restrict__ d_tab,
        float * __restrict__ tmp_down,
        float * __restrict__ dst_unreduced,
        const int32_t N_inter,
        const int32_t N_out,
        const int32_t T,
        const size_t row_bytes_down,
        const size_t exp_bytes_down,
        const size_t stride_ch_unred,
        const size_t stride_col_unred) {
#if GFX1151_SWPIPE_DEV
    const int u = blockIdx.y;
    if (u >= d_tab->U) {
        return;
    }
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 2;
    if (row0 >= N_out) {
        return;
    }
    const bool has_r1  = (row0 + 1 < N_out);
    const int  safe_r1 = has_r1 ? (row0 + 1) : row0;

    const int lane      = threadIdx.x;
    const int half_id   = lane >> 4;
    const int sub       = lane & 15;
    const int nblk_in   = N_inter / 32;
    const int n_super   = N_inter / 256;
    const int n_pairs_k = (n_super + 1) / 2;

    const int32_t  exp_id   = d_tab->exp_id[u];
    const uint32_t tok_mask = d_tab->tok_mask[u];

    const uint8_t * rp0 = w_down + (size_t) exp_id * exp_bytes_down + (size_t) row0    * row_bytes_down;
    const uint8_t * rp1 = w_down + (size_t) exp_id * exp_bytes_down + (size_t) safe_r1 * row_bytes_down;

    using RawWT = std::conditional_t<
        type_down == GGML_TYPE_Q5_K, RawLaneQ5K,
        std::conditional_t<type_down == GGML_TYPE_Q4_K, RawLaneQ4K, RawLaneQ6K>>;
    using RawYT = std::conditional_t<type_down == GGML_TYPE_Q6_K, RawYQ6K, RawYKQuant>;

    auto load_w = [&](const uint8_t * rp, int kbx_clamped) __attribute__((always_inline)) {
        if constexpr (type_down == GGML_TYPE_Q5_K) {
            return load_q5k_lane(rp, kbx_clamped, sub);
        } else if constexpr (type_down == GGML_TYPE_Q4_K) {
            return load_q4k_lane(rp, kbx_clamped, sub);
        } else {
            return load_q6k_lane(rp, kbx_clamped, sub);
        }
    };

    auto load_y_all = [&](int kbx_clamped, RawYT (&yv)[MAX_T]) __attribute__((always_inline)) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            const block_q8_1 * yb = glu_dedup_q8_1 + ((size_t) u * MAX_T + safe_t) * nblk_in + kbx_clamped * 8;
            if constexpr (type_down == GGML_TYPE_Q6_K) {
                yv[t] = load_y_q6k_lane(yb, sub);
            } else {
                yv[t] = load_y_kquant_lane(yb, sub);
            }
        }
    };

    float acc0[MAX_T] = {0.0f};
    float acc1[MAX_T] = {0.0f};

    auto accum_row = [&](const RawWT & rw, const RawYT (&yv)[MAX_T], bool valid_k, float (&acc)[MAX_T]) __attribute__((always_inline)) {
        if (!valid_k) {
            return;
        }
        if constexpr (type_down == GGML_TYPE_Q5_K) {
            const UnpackedQ5K uw = unpack_q5k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q5k_reg(uw, yv[t]);
                }
            }
        } else if constexpr (type_down == GGML_TYPE_Q4_K) {
            const UnpackedQ4K uw = unpack_q4k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q4k_reg(uw, yv[t]);
                }
            }
        } else {
            const UnpackedQ6K uw = unpack_q6k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q6k_reg(uw, yv[t]);
                }
            }
        }
    };

    auto load_y_one = [&](int kbx_clamped, int t) __attribute__((always_inline)) {
        const block_q8_1 * yb = glu_dedup_q8_1 + ((size_t) u * MAX_T + t) * nblk_in + kbx_clamped * 8;
        if constexpr (type_down == GGML_TYPE_Q6_K) {
            return load_y_q6k_lane(yb, sub);
        } else {
            return load_y_kquant_lane(yb, sub);
        }
    };

    auto accum_row_stream = [&](const RawWT & rw, int kbx_clamped, bool valid_k, float (&acc)[MAX_T]) __attribute__((always_inline)) {
        if (!valid_k) {
            return;
        }
        if constexpr (type_down == GGML_TYPE_Q5_K) {
            const UnpackedQ5K uw = unpack_q5k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q5k_reg(uw, load_y_one(kbx_clamped, t));
                }
            }
        } else if constexpr (type_down == GGML_TYPE_Q4_K) {
            const UnpackedQ4K uw = unpack_q4k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q4k_reg(uw, load_y_one(kbx_clamped, t));
                }
            }
        } else {
            const UnpackedQ6K uw = unpack_q6k_lane(rw, sub);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
                    acc[t] += dot_q6k_reg(uw, load_y_one(kbx_clamped, t));
                }
            }
        }
    };

    if constexpr (MAX_T > 4) {
        if (n_pairs_k == 1) {
            const int  kbx0  = min(half_id, n_super - 1);
            const bool val_k = (half_id < n_super);
            const RawWT rw0  = load_w(rp0, kbx0);
            const RawWT rw1  = load_w(rp1, kbx0);
            __builtin_amdgcn_sched_barrier(0);
            accum_row_stream(rw0, kbx0, val_k, acc0);
            __builtin_amdgcn_sched_barrier(0);
            accum_row_stream(rw1, kbx0, val_k, acc1);
        } else {
            RawWT rw0_cur = load_w(rp0, min(half_id, n_super - 1));
#pragma unroll 2
            for (int kp = 0; kp < n_pairs_k - 1; ++kp) {
                const int  kbx_cur = min(2 * kp + half_id, n_super - 1);
                const bool vk_cur  = (2 * kp + half_id < n_super);
                RawWT rw1_cur = load_w(rp1, kbx_cur);
                __builtin_amdgcn_sched_barrier(0);
                accum_row_stream(rw0_cur, kbx_cur, vk_cur, acc0);
                __builtin_amdgcn_sched_barrier(0);

                const int kbx_nxt = min(2 * (kp + 1) + half_id, n_super - 1);
                RawWT rw0_nxt = load_w(rp0, kbx_nxt);
                __builtin_amdgcn_sched_barrier(0);
                accum_row_stream(rw1_cur, kbx_cur, vk_cur, acc1);
                __builtin_amdgcn_sched_barrier(0);

                rw0_cur = rw0_nxt;
            }
            const int  kbx_last = min(2 * (n_pairs_k - 1) + half_id, n_super - 1);
            const bool vk_last  = (2 * (n_pairs_k - 1) + half_id < n_super);
            RawWT rw1_last = load_w(rp1, kbx_last);
            __builtin_amdgcn_sched_barrier(0);
            accum_row_stream(rw0_cur, kbx_last, vk_last, acc0);
            __builtin_amdgcn_sched_barrier(0);
            accum_row_stream(rw1_last, kbx_last, vk_last, acc1);
        }
    } else if (n_pairs_k == 1) {
        const int  kbx0  = min(half_id, n_super - 1);
        const bool val_k = (half_id < n_super);
        const RawWT rw0  = load_w(rp0, kbx0);
        RawYT yv[MAX_T];
        load_y_all(kbx0, yv);
        const RawWT rw1  = load_w(rp1, kbx0);
        __builtin_amdgcn_sched_barrier(0);
        accum_row(rw0, yv, val_k, acc0);
        __builtin_amdgcn_sched_barrier(0);
        accum_row(rw1, yv, val_k, acc1);
    } else {
        RawWT rw0_cur = load_w(rp0, min(half_id, n_super - 1));
        RawYT yv_cur[MAX_T];
        load_y_all(min(half_id, n_super - 1), yv_cur);
#pragma unroll 2
        for (int kp = 0; kp < n_pairs_k - 1; ++kp) {
            const int  kbx_cur = min(2 * kp + half_id, n_super - 1);
            const bool vk_cur  = (2 * kp + half_id < n_super);
            RawWT rw1_cur = load_w(rp1, kbx_cur);
            __builtin_amdgcn_sched_barrier(0);
            accum_row(rw0_cur, yv_cur, vk_cur, acc0);
            __builtin_amdgcn_sched_barrier(0);

            const int kbx_nxt = min(2 * (kp + 1) + half_id, n_super - 1);
            RawWT rw0_nxt = load_w(rp0, kbx_nxt);
            RawYT yv_nxt[MAX_T];
            load_y_all(kbx_nxt, yv_nxt);
            __builtin_amdgcn_sched_barrier(0);
            accum_row(rw1_cur, yv_cur, vk_cur, acc1);
            __builtin_amdgcn_sched_barrier(0);

            rw0_cur = rw0_nxt;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                yv_cur[t] = yv_nxt[t];
            }
        }
        const int  kbx_last = min(2 * (n_pairs_k - 1) + half_id, n_super - 1);
        const bool vk_last  = (2 * (n_pairs_k - 1) + half_id < n_super);
        RawWT rw1_last = load_w(rp1, kbx_last);
        __builtin_amdgcn_sched_barrier(0);
        accum_row(rw0_cur, yv_cur, vk_last, acc0);
        __builtin_amdgcn_sched_barrier(0);
        accum_row(rw1_last, yv_cur, vk_last, acc1);
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if ((EXACT_T || t < T) && (tok_mask & (1u << t))) {
            const float s0 = w32_sum(acc0[t]);
            const float s1 = w32_sum(acc1[t]);
            if (lane == 0) {
                if (tmp_down) {
                    const float ws = d_tab->w_scale[u][t];
                    float * out_p  = tmp_down + ((size_t) u * MAX_T + t) * N_out + row0;
                    if (has_r1 && (row0 & 1) == 0 && (N_out & 1) == 0) {
                        *reinterpret_cast<float2 *>(out_p) = make_float2(s0 * ws, s1 * ws);
                    } else {
                        out_p[0] = s0 * ws;
                        if (has_r1) {
                            out_p[1] = s1 * ws;
                        }
                    }
                } else if (dst_unreduced) {
                    const int slot = d_tab->orig_slot[u][t];
                    float * out_u  = dst_unreduced + (size_t) slot * stride_ch_unred + (size_t) t * stride_col_unred + row0;
                    out_u[0] = s0;
                    if (has_r1) {
                        out_u[1] = s1;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_down, glu_dedup_q8_1, d_tab, tmp_down, dst_unreduced, N_inter, N_out, T,
                     row_bytes_down, exp_bytes_down, stride_ch_unred, stride_col_unred);
#endif
}

template <int MAX_T>
__launch_bounds__(256, 4)
static __global__ void moe_reduce_u_gl2_k(
        const float * __restrict__ tmp_down,
        const MoeDedupTable * __restrict__ d_tab,
        float * __restrict__ dst_reduced,
        const int32_t N_out,
        const size_t stride_col_red) {
#if GFX1151_SWPIPE_DEV
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int t   = blockIdx.y;
    if (col >= N_out) {
        return;
    }
    const int U_a = d_tab->U;
    const uint32_t bit_t = 1u << t;
    float sum = 0.0f;
    for (int u = 0; u < U_a; ++u) {
        if (d_tab->tok_mask[u] & bit_t) {
            sum += tmp_down[((size_t) u * MAX_T + t) * N_out + col];
        }
    }
    dst_reduced[(size_t) t * stride_col_red + col] = sum;
#else
    GGML_UNUSED_VARS(tmp_down, d_tab, dst_reduced, N_out, stride_col_red);
#endif
}

// ============================================================================
// Dense Q8_0 & Q5_K Decode Kernels:
// - `dense_*_4w_swpipe_k`: 4 independent Wave32s per CTA (`wg=(32,4)`, `LDS=0`,
//   `s_barrier=0` -> unlocks all 64 Wave32s/WGP!), 100% branchless `EXACT_T`
//   loads (`s_cbranch = 0` inside `load_it`!) + 2-stage register SW pipeline!
// - `dense_*_splitk_swpipe_k`: 4-Wave32 Split-K CTA for small-N / large-K (`hc_down`!).
// ============================================================================

template <bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_q8_0_4w_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) {
        return;
    }
    const int lane     = threadIdx.x;
    const int nblk_y   = K / 32;
    const int n_chunks = K / 256;

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    struct StepPack {
        RawLaneQ8_0 u, g;
        RawYQ8_0    y[MAX_T];
    };

    auto load_it = [&](int it) __attribute__((always_inline)) {
        StepPack s;
        s.u = load_q8_0_lane(up_row, it, lane);
        if constexpr (HAS_GATE) {
            s.g = load_q8_0_lane(g_row, it, lane);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            s.y[t] = load_y_q8_0_lane(y_q8_1 + safe_t * nblk_y + it * 8, lane);
        }
        return s;
    };

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    auto compute_it = [&](const StepPack & s) __attribute__((always_inline)) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] += dot_q8_0_reg(s.u, s.y[t]);
                if constexpr (HAS_GATE) {
                    acc_g[t] += dot_q8_0_reg(s.g, s.y[t]);
                }
            }
        }
    };

    StepPack cur = load_it(0);
    if (n_chunks == 1) {
        compute_it(cur);
    } else if (n_chunks == 8) {
#pragma unroll
        for (int it = 0; it < 7; ++it) {
            StepPack nxt = load_it(it + 1);
            __builtin_amdgcn_sched_barrier(0);
            compute_it(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_it(cur);
    } else {
#pragma unroll 4
        for (int it = 0; it < n_chunks - 1; ++it) {
            StepPack nxt = load_it(it + 1);
            __builtin_amdgcn_sched_barrier(0);
            compute_it(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_it(cur);
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            float res = w32_sum(acc_u[t]);
            if constexpr (HAS_GATE) {
                res *= fast_silu_f32(w32_sum(acc_g[t]));
            }
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

template <int WARPS_PER_ROW, bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(32 * WARPS_PER_ROW)
static __global__ void dense_q8_0_splitk_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x;
    if (row >= N) {
        return;
    }
    __shared__ float s_red_u[WARPS_PER_ROW][MAX_T];
    __shared__ float s_red_g[HAS_GATE ? WARPS_PER_ROW : 1][MAX_T];

    const int w_sub    = threadIdx.y;
    const int lane     = threadIdx.x;
    const int nblk_y   = K / 32;
    const int n_chunks = K / 256;
    const int iters    = (n_chunks - w_sub + WARPS_PER_ROW - 1) / WARPS_PER_ROW;

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    if (iters > 0) {
        struct StepPack {
            RawLaneQ8_0 u, g;
            RawYQ8_0    y[MAX_T];
        };
        auto load_k = [&](int k_idx) __attribute__((always_inline)) {
            StepPack s;
            s.u = load_q8_0_lane(up_row, k_idx, lane);
            if constexpr (HAS_GATE) {
                s.g = load_q8_0_lane(g_row, k_idx, lane);
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const int safe_t = EXACT_T ? t : min(t, T - 1);
                s.y[t] = load_y_q8_0_lane(y_q8_1 + safe_t * nblk_y + k_idx * 8, lane);
            }
            return s;
        };
        auto compute_k = [&](const StepPack & s) __attribute__((always_inline)) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc_u[t] += dot_q8_0_reg(s.u, s.y[t]);
                    if constexpr (HAS_GATE) {
                        acc_g[t] += dot_q8_0_reg(s.g, s.y[t]);
                    }
                }
            }
        };

        StepPack cur = load_k(w_sub);
#pragma unroll 4
        for (int it = 0; it < iters - 1; ++it) {
            StepPack nxt = load_k(w_sub + (it + 1) * WARPS_PER_ROW);
            __builtin_amdgcn_sched_barrier(0);
            compute_k(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_k(cur);

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] = w32_sum(acc_u[t]);
                if constexpr (HAS_GATE) {
                    acc_g[t] = w32_sum(acc_g[t]);
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_red_u[w_sub][t] = acc_u[t];
            if constexpr (HAS_GATE) {
                s_red_g[w_sub][t] = acc_g[t];
            }
        }
    }
    __syncthreads();

    if (w_sub == 0 && lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                float sum_u = 0.0f, sum_g = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_ROW; ++w) {
                    sum_u += s_red_u[w][t];
                    if constexpr (HAS_GATE) {
                        sum_g += s_red_g[w][t];
                    }
                }
                float res = sum_u;
                if constexpr (HAS_GATE) {
                    res *= fast_silu_f32(sum_g);
                }
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

template <bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_q5_K_4w_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) {
        return;
    }
    const int lane    = threadIdx.x;
    const int half_id = lane >> 4;
    const int sub     = lane & 15;
    const int nblk_y  = K / 32;
    const int n_super = K / 256;
    const int n_pairs = (n_super + 1) / 2;

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    struct StepPack {
        RawLaneQ5K u, g;
        RawYKQuant y[MAX_T];
    };

    auto load_kp = [&](int kp) __attribute__((always_inline)) {
        const int kbx = min(2 * kp + half_id, n_super - 1);
        StepPack s;
        s.u = load_q5k_lane(up_row, kbx, sub);
        if constexpr (HAS_GATE) {
            s.g = load_q5k_lane(g_row, kbx, sub);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            s.y[t] = load_y_kquant_lane(y_q8_1 + safe_t * nblk_y + kbx * 8, sub);
        }
        return s;
    };

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    auto compute_kp = [&](const StepPack & s, int kp) __attribute__((always_inline)) {
        if (2 * kp + half_id >= n_super) {
            return;
        }
        const UnpackedQ5K uw = unpack_q5k_lane(s.u, sub);
        UnpackedQ5K gw;
        if constexpr (HAS_GATE) {
            gw = unpack_q5k_lane(s.g, sub);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] += dot_q5k_reg(uw, s.y[t]);
                if constexpr (HAS_GATE) {
                    acc_g[t] += dot_q5k_reg(gw, s.y[t]);
                }
            }
        }
    };

    StepPack cur = load_kp(0);
#pragma unroll 4
    for (int kp = 0; kp < n_pairs - 1; ++kp) {
        StepPack nxt = load_kp(kp + 1);
        __builtin_amdgcn_sched_barrier(0);
        compute_kp(cur, kp);
        __builtin_amdgcn_sched_barrier(0);
        cur = nxt;
    }
    compute_kp(cur, n_pairs - 1);

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            float res = w32_sum(acc_u[t]);
            if constexpr (HAS_GATE) {
                res *= fast_silu_f32(w32_sum(acc_g[t]));
            }
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

template <int WARPS_PER_ROW, bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(32 * WARPS_PER_ROW)
static __global__ void dense_q5_K_splitk_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x;
    if (row >= N) {
        return;
    }
    __shared__ float s_red_u[WARPS_PER_ROW][MAX_T];
    __shared__ float s_red_g[HAS_GATE ? WARPS_PER_ROW : 1][MAX_T];

    const int w_sub   = threadIdx.y;
    const int lane    = threadIdx.x;
    const int half_id = lane >> 4;
    const int sub     = lane & 15;
    const int nblk_y  = K / 32;
    const int n_super = K / 256;
    const int n_pairs = (n_super + 1) / 2;
    const int iters   = (n_pairs - w_sub + WARPS_PER_ROW - 1) / WARPS_PER_ROW;

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    if (iters > 0) {
        struct StepPack {
            RawLaneQ5K u, g;
            RawYKQuant y[MAX_T];
        };
        auto load_kp = [&](int kp) __attribute__((always_inline)) {
            const int kbx = min(2 * kp + half_id, n_super - 1);
            StepPack s;
            s.u = load_q5k_lane(up_row, kbx, sub);
            if constexpr (HAS_GATE) {
                s.g = load_q5k_lane(g_row, kbx, sub);
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const int safe_t = EXACT_T ? t : min(t, T - 1);
                s.y[t] = load_y_kquant_lane(y_q8_1 + safe_t * nblk_y + kbx * 8, sub);
            }
            return s;
        };
        auto compute_kp = [&](const StepPack & s, int kp) __attribute__((always_inline)) {
            if (2 * kp + half_id >= n_super) {
                return;
            }
            const UnpackedQ5K uw = unpack_q5k_lane(s.u, sub);
            UnpackedQ5K gw;
            if constexpr (HAS_GATE) {
                gw = unpack_q5k_lane(s.g, sub);
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc_u[t] += dot_q5k_reg(uw, s.y[t]);
                    if constexpr (HAS_GATE) {
                        acc_g[t] += dot_q5k_reg(gw, s.y[t]);
                    }
                }
            }
        };

        StepPack cur = load_kp(w_sub);
#pragma unroll 4
        for (int it = 0; it < iters - 1; ++it) {
            StepPack nxt = load_kp(w_sub + (it + 1) * WARPS_PER_ROW);
            __builtin_amdgcn_sched_barrier(0);
            compute_kp(cur, w_sub + it * WARPS_PER_ROW);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_kp(cur, w_sub + (iters - 1) * WARPS_PER_ROW);

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] = w32_sum(acc_u[t]);
                if constexpr (HAS_GATE) {
                    acc_g[t] = w32_sum(acc_g[t]);
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_red_u[w_sub][t] = acc_u[t];
            if constexpr (HAS_GATE) {
                s_red_g[w_sub][t] = acc_g[t];
            }
        }
    }
    __syncthreads();

    if (w_sub == 0 && lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                float sum_u = 0.0f, sum_g = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_ROW; ++w) {
                    sum_u += s_red_u[w][t];
                    if constexpr (HAS_GATE) {
                        sum_g += s_red_g[w][t];
                    }
                }
                float res = sum_u;
                if constexpr (HAS_GATE) {
                    res *= fast_silu_f32(sum_g);
                }
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

template <ggml_type QTYPE, int VDR, bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_q4_4w_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) {
        return;
    }
    constexpr int blks_per_step = (VDR == 2) ? 16 : 8;
    const int lane     = threadIdx.x;
    const int nblk_y   = K / 32;
    const int n_chunks = K / (VDR * 256);

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    if constexpr (HAS_GATE) {
        if constexpr (MAX_T > 4) {
            // Stream L0-resident y_q8_1 on the fly to eliminate 80-VGPR y_cur[8]+y_nxt[8] bloat
            auto accum_stream = [&](const RawLaneQ4<VDR> & rw, int it, float (&acc)[MAX_T]) __attribute__((always_inline)) {
                const UnpackedQ4<VDR> wu = unpack_q4_lane<QTYPE, VDR>(rw);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        const RawYQ4<VDR> yv = load_y_q4_lane<VDR>(y_q8_1 + t * nblk_y + it * blks_per_step, lane);
                        acc[t] += dot_q4_reg<QTYPE, VDR>(wu, yv);
                    }
                }
            };
            RawLaneQ4<VDR> u_cur = load_q4_lane<QTYPE, VDR>(up_row, 0, lane);
            if (n_chunks == 4) {
#pragma unroll
                for (int it = 0; it < 3; ++it) {
                    RawLaneQ4<VDR> g_cur = load_q4_lane<QTYPE, VDR>(g_row, it, lane);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_stream(u_cur, it, acc_u);
                    __builtin_amdgcn_sched_barrier(0);

                    RawLaneQ4<VDR> u_nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_stream(g_cur, it, acc_g);
                    __builtin_amdgcn_sched_barrier(0);

                    u_cur = u_nxt;
                }
                RawLaneQ4<VDR> g_last = load_q4_lane<QTYPE, VDR>(g_row, 3, lane);
                __builtin_amdgcn_sched_barrier(0);
                accum_stream(u_cur, 3, acc_u);
                __builtin_amdgcn_sched_barrier(0);
                accum_stream(g_last, 3, acc_g);
            } else {
#pragma unroll 2
                for (int it = 0; it < n_chunks - 1; ++it) {
                    RawLaneQ4<VDR> g_cur = load_q4_lane<QTYPE, VDR>(g_row, it, lane);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_stream(u_cur, it, acc_u);
                    __builtin_amdgcn_sched_barrier(0);

                    RawLaneQ4<VDR> u_nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                    __builtin_amdgcn_sched_barrier(0);
                    accum_stream(g_cur, it, acc_g);
                    __builtin_amdgcn_sched_barrier(0);

                    u_cur = u_nxt;
                }
                RawLaneQ4<VDR> g_last = load_q4_lane<QTYPE, VDR>(g_row, n_chunks - 1, lane);
                __builtin_amdgcn_sched_barrier(0);
                accum_stream(u_cur, n_chunks - 1, acc_u);
                __builtin_amdgcn_sched_barrier(0);
                accum_stream(g_last, n_chunks - 1, acc_g);
            }
        } else {
        // Gate <-> Up Ping-Pong SW-Pipeline: halves live weight VGPRs (168 -> ~88 VGPR at M=3 -> 16w/SIMD!)
        auto load_y_it = [&](int it, RawYQ4<VDR> (&yv)[MAX_T]) __attribute__((always_inline)) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const int safe_t = EXACT_T ? t : min(t, T - 1);
                yv[t] = load_y_q4_lane<VDR>(y_q8_1 + safe_t * nblk_y + it * blks_per_step, lane);
            }
        };
        auto accum_one = [&](const RawLaneQ4<VDR> & rw, const RawYQ4<VDR> (&yv)[MAX_T], float (&acc)[MAX_T]) __attribute__((always_inline)) {
            const UnpackedQ4<VDR> wu = unpack_q4_lane<QTYPE, VDR>(rw);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc[t] += dot_q4_reg<QTYPE, VDR>(wu, yv[t]);
                }
            }
        };

        RawLaneQ4<VDR> u_cur = load_q4_lane<QTYPE, VDR>(up_row, 0, lane);
        RawYQ4<VDR>    y_cur[MAX_T];
        load_y_it(0, y_cur);

        if (n_chunks == 4) {
#pragma unroll
            for (int it = 0; it < 3; ++it) {
                RawLaneQ4<VDR> g_cur = load_q4_lane<QTYPE, VDR>(g_row, it, lane);
                __builtin_amdgcn_sched_barrier(0);
                accum_one(u_cur, y_cur, acc_u);
                __builtin_amdgcn_sched_barrier(0);

                RawLaneQ4<VDR> u_nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                RawYQ4<VDR>    y_nxt[MAX_T];
                load_y_it(it + 1, y_nxt);
                __builtin_amdgcn_sched_barrier(0);
                accum_one(g_cur, y_cur, acc_g);
                __builtin_amdgcn_sched_barrier(0);

                u_cur = u_nxt;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    y_cur[t] = y_nxt[t];
                }
            }
            RawLaneQ4<VDR> g_last = load_q4_lane<QTYPE, VDR>(g_row, 3, lane);
            __builtin_amdgcn_sched_barrier(0);
            accum_one(u_cur, y_cur, acc_u);
            __builtin_amdgcn_sched_barrier(0);
            accum_one(g_last, y_cur, acc_g);
        } else {
#pragma unroll 2
            for (int it = 0; it < n_chunks - 1; ++it) {
                RawLaneQ4<VDR> g_cur = load_q4_lane<QTYPE, VDR>(g_row, it, lane);
                __builtin_amdgcn_sched_barrier(0);
                accum_one(u_cur, y_cur, acc_u);
                __builtin_amdgcn_sched_barrier(0);

                RawLaneQ4<VDR> u_nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                RawYQ4<VDR>    y_nxt[MAX_T];
                load_y_it(it + 1, y_nxt);
                __builtin_amdgcn_sched_barrier(0);
                accum_one(g_cur, y_cur, acc_g);
                __builtin_amdgcn_sched_barrier(0);

                u_cur = u_nxt;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    y_cur[t] = y_nxt[t];
                }
            }
            RawLaneQ4<VDR> g_last = load_q4_lane<QTYPE, VDR>(g_row, n_chunks - 1, lane);
            __builtin_amdgcn_sched_barrier(0);
            accum_one(u_cur, y_cur, acc_u);
            __builtin_amdgcn_sched_barrier(0);
            accum_one(g_last, y_cur, acc_g);
        }
        }
    } else if constexpr (MAX_T > 4) {
        // Weight-only SW-pipeline + L0-resident y stream: cuts 191 -> ~92 VGPRs at T=8
        auto compute_stream = [&](const RawLaneQ4<VDR> & u, int it) __attribute__((always_inline)) {
            const UnpackedQ4<VDR> uw = unpack_q4_lane<QTYPE, VDR>(u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    const RawYQ4<VDR> yv = load_y_q4_lane<VDR>(y_q8_1 + t * nblk_y + it * blks_per_step, lane);
                    acc_u[t] += dot_q4_reg<QTYPE, VDR>(uw, yv);
                }
            }
        };
        RawLaneQ4<VDR> cur = load_q4_lane<QTYPE, VDR>(up_row, 0, lane);
        if (n_chunks == 1) {
            compute_stream(cur, 0);
        } else if (n_chunks == 4) {
#pragma unroll
            for (int it = 0; it < 3; ++it) {
                RawLaneQ4<VDR> nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                __builtin_amdgcn_sched_barrier(0);
                compute_stream(cur, it);
                __builtin_amdgcn_sched_barrier(0);
                cur = nxt;
            }
            compute_stream(cur, 3);
        } else if (n_chunks == 8) {
#pragma unroll
            for (int it = 0; it < 7; ++it) {
                RawLaneQ4<VDR> nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                __builtin_amdgcn_sched_barrier(0);
                compute_stream(cur, it);
                __builtin_amdgcn_sched_barrier(0);
                cur = nxt;
            }
            compute_stream(cur, 7);
        } else {
#pragma unroll 4
            for (int it = 0; it < n_chunks - 1; ++it) {
                RawLaneQ4<VDR> nxt = load_q4_lane<QTYPE, VDR>(up_row, it + 1, lane);
                __builtin_amdgcn_sched_barrier(0);
                compute_stream(cur, it);
                __builtin_amdgcn_sched_barrier(0);
                cur = nxt;
            }
            compute_stream(cur, n_chunks - 1);
        }
    } else {
        struct StepPack {
            RawLaneQ4<VDR> u;
            RawYQ4<VDR>    y[MAX_T];
        };

        auto load_it = [&](int it) __attribute__((always_inline)) {
            StepPack s;
            s.u = load_q4_lane<QTYPE, VDR>(up_row, it, lane);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const int safe_t = EXACT_T ? t : min(t, T - 1);
                s.y[t] = load_y_q4_lane<VDR>(y_q8_1 + safe_t * nblk_y + it * blks_per_step, lane);
            }
            return s;
        };

        auto compute_it = [&](const StepPack & s) __attribute__((always_inline)) {
            const UnpackedQ4<VDR> uw = unpack_q4_lane<QTYPE, VDR>(s.u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc_u[t] += dot_q4_reg<QTYPE, VDR>(uw, s.y[t]);
                }
            }
        };

        StepPack cur = load_it(0);
        if (n_chunks == 1) {
            compute_it(cur);
        } else if (n_chunks == 4) {
#pragma unroll
            for (int it = 0; it < 3; ++it) {
                StepPack nxt = load_it(it + 1);
                __builtin_amdgcn_sched_barrier(0);
                compute_it(cur);
                __builtin_amdgcn_sched_barrier(0);
                cur = nxt;
            }
            compute_it(cur);
        } else if (n_chunks == 8) {
#pragma unroll
            for (int it = 0; it < 7; ++it) {
                StepPack nxt = load_it(it + 1);
                __builtin_amdgcn_sched_barrier(0);
                compute_it(cur);
                __builtin_amdgcn_sched_barrier(0);
                cur = nxt;
            }
            compute_it(cur);
        } else {
#pragma unroll 4
            for (int it = 0; it < n_chunks - 1; ++it) {
                StepPack nxt = load_it(it + 1);
                __builtin_amdgcn_sched_barrier(0);
                compute_it(cur);
                __builtin_amdgcn_sched_barrier(0);
                cur = nxt;
            }
            compute_it(cur);
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            float res = w32_sum(acc_u[t]);
            if constexpr (HAS_GATE) {
                res *= fast_silu_f32(w32_sum(acc_g[t]));
            }
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

// 2-Row-per-Wave SW-Pipelined Q4 GEMV for K == 512 (e.g. shexp_down, 40 calls/step):
// Overlaps Row 1 DRAM NT fetch with Row 0 LUT unpack + sudot4 and doubles contiguous burst (272B -> 544B/wave).
template <ggml_type QTYPE, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_q4_4w2r_k512_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 2;
    if (row0 >= N) {
        return;
    }
    const bool has_r1  = (row0 + 1 < N);
    const int  safe_r1 = has_r1 ? (row0 + 1) : row0;
    const int  lane    = threadIdx.x;
    constexpr int nblk_y = 16; // 512 / 32

    const uint8_t * rp0 = w_up + (size_t) row0    * row_bytes;
    const uint8_t * rp1 = w_up + (size_t) safe_r1 * row_bytes;

    const RawLaneQ4<2> w0 = load_q4_lane<QTYPE, 2>(rp0, 0, lane);
    RawYQ4<2> yv[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        const int safe_t = EXACT_T ? t : min(t, T - 1);
        yv[t] = load_y_q4_lane<2>(y_q8_1 + safe_t * nblk_y, lane);
    }
    const RawLaneQ4<2> w1 = load_q4_lane<QTYPE, 2>(rp1, 0, lane);
    __builtin_amdgcn_sched_barrier(0);

    const UnpackedQ4<2> u0 = unpack_q4_lane<QTYPE, 2>(w0);
    float acc0[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc0[t] = (EXACT_T || t < T) ? dot_q4_reg<QTYPE, 2>(u0, yv[t]) : 0.0f;
    }
    __builtin_amdgcn_sched_barrier(0);

    const UnpackedQ4<2> u1 = unpack_q4_lane<QTYPE, 2>(w1);
    float acc1[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        acc1[t] = (EXACT_T || t < T) ? dot_q4_reg<QTYPE, 2>(u1, yv[t]) : 0.0f;
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            const float s0 = w32_sum(acc0[t]) * out_scale;
            const float s1 = w32_sum(acc1[t]) * out_scale;
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + row0] = s0;
                if (has_r1) {
                    dst[(size_t) t * stride_col_dst + row0 + 1] = s1;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, y_q8_1, dst, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

// Sparse-row 4-wave NT SW-pipelined Q4 GEMV (GGML_OP_MUL_MAT_ROWS, e.g. MTP FlashHead Stage 2):
// evaluates only ids[0..n_ids-1] rows of MXFP4/Q4 shadow output.weight (half DRAM vs Q8_0!).
template <ggml_type QTYPE, int VDR, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_q4_rows_4w_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const block_q8_1 * __restrict__ y_q8_1,
        const int32_t * __restrict__ row_ids,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t n_ids,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst) {
#if GFX1151_SWPIPE_DEV
    const int idx = blockIdx.x * 4 + threadIdx.y;
    if (idx >= n_ids) {
        return;
    }
    const int row = row_ids[idx];
    constexpr int blks_per_step = (VDR == 2) ? 16 : 8;
    const int lane     = threadIdx.x;
    const int nblk_y   = K / 32;
    const int n_chunks = K / (VDR * 256);

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;

    struct StepPack {
        RawLaneQ4<VDR> u;
        RawYQ4<VDR>    y[MAX_T];
    };
    auto load_it = [&](int it) __attribute__((always_inline)) {
        StepPack s;
        s.u = load_q4_lane<QTYPE, VDR, true>(up_row, it, lane);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            s.y[t] = load_y_q4_lane<VDR>(y_q8_1 + safe_t * nblk_y + it * blks_per_step, lane);
        }
        return s;
    };
    float acc_u[MAX_T] = {0.0f};
    auto compute_it = [&](const StepPack & s) __attribute__((always_inline)) {
        const UnpackedQ4<VDR> uw = unpack_q4_lane<QTYPE, VDR>(s.u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] += dot_q4_reg<QTYPE, VDR>(uw, s.y[t]);
            }
        }
    };

    StepPack cur = load_it(0);
    if (n_chunks == 4) {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            StepPack nxt = load_it(it + 1);
            __builtin_amdgcn_sched_barrier(0);
            compute_it(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_it(cur);
    } else {
#pragma unroll 4
        for (int it = 0; it < n_chunks - 1; ++it) {
            StepPack nxt = load_it(it + 1);
            __builtin_amdgcn_sched_barrier(0);
            compute_it(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_it(cur);
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            const float res = w32_sum(acc_u[t]);
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + idx] = res;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, y_q8_1, row_ids, dst, K, n_ids, T, row_bytes, stride_col_dst);
#endif
}

template <ggml_type QTYPE, int VDR, int WARPS_PER_ROW, bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(32 * WARPS_PER_ROW)
static __global__ void dense_q4_splitk_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x;
    if (row >= N) {
        return;
    }
    __shared__ float s_red_u[WARPS_PER_ROW][MAX_T];
    __shared__ float s_red_g[HAS_GATE ? WARPS_PER_ROW : 1][MAX_T];

    constexpr int blks_per_step = (VDR == 2) ? 16 : 8;
    const int w_sub    = threadIdx.y;
    const int lane     = threadIdx.x;
    const int nblk_y   = K / 32;
    const int n_chunks = K / (VDR * 256);
    const int iters    = (n_chunks - w_sub + WARPS_PER_ROW - 1) / WARPS_PER_ROW;

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    if (iters > 0) {
        struct StepPack {
            RawLaneQ4<VDR> u, g;
            RawYQ4<VDR>    y[MAX_T];
        };
        auto load_k = [&](int k_idx) __attribute__((always_inline)) {
            StepPack s;
            s.u = load_q4_lane<QTYPE, VDR>(up_row, k_idx, lane);
            if constexpr (HAS_GATE) {
                s.g = load_q4_lane<QTYPE, VDR>(g_row, k_idx, lane);
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const int safe_t = EXACT_T ? t : min(t, T - 1);
                s.y[t] = load_y_q4_lane<VDR>(y_q8_1 + safe_t * nblk_y + k_idx * blks_per_step, lane);
            }
            return s;
        };
        auto compute_k = [&](const StepPack & s) __attribute__((always_inline)) {
            const UnpackedQ4<VDR> uw = unpack_q4_lane<QTYPE, VDR>(s.u);
            UnpackedQ4<VDR> gw;
            if constexpr (HAS_GATE) {
                gw = unpack_q4_lane<QTYPE, VDR>(s.g);
            }
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc_u[t] += dot_q4_reg<QTYPE, VDR>(uw, s.y[t]);
                    if constexpr (HAS_GATE) {
                        acc_g[t] += dot_q4_reg<QTYPE, VDR>(gw, s.y[t]);
                    }
                }
            }
        };

        StepPack cur = load_k(w_sub);
#pragma unroll 4
        for (int it = 0; it < iters - 1; ++it) {
            StepPack nxt = load_k(w_sub + (it + 1) * WARPS_PER_ROW);
            __builtin_amdgcn_sched_barrier(0);
            compute_k(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_k(cur);

#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] = w32_sum(acc_u[t]);
                if constexpr (HAS_GATE) {
                    acc_g[t] = w32_sum(acc_g[t]);
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_red_u[w_sub][t] = acc_u[t];
            if constexpr (HAS_GATE) {
                s_red_g[w_sub][t] = acc_g[t];
            }
        }
    }
    __syncthreads();

    if (w_sub == 0 && lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                float sum_u = 0.0f, sum_g = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_ROW; ++w) {
                    sum_u += s_red_u[w][t];
                    if constexpr (HAS_GATE) {
                        sum_g += s_red_g[w][t];
                    }
                }
                float res = sum_u;
                if constexpr (HAS_GATE) {
                    res *= fast_silu_f32(sum_g);
                }
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

template <bool HAS_GATE, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_q6_K_4w_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const uint8_t * __restrict__ w_gate,
        const block_q8_1 * __restrict__ y_q8_1,
        float * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t row_bytes,
        const size_t stride_col_dst,
        const float out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) {
        return;
    }
    const int lane    = threadIdx.x;
    const int half_id = lane >> 4;
    const int sub     = lane & 15;
    const int nblk_y  = K / 32;
    const int n_super = K / 256;
    const int n_pairs = (n_super + 1) / 2;

    const uint8_t * up_row = w_up + (size_t) row * row_bytes;
    const uint8_t * g_row  = HAS_GATE ? (w_gate + (size_t) row * row_bytes) : nullptr;

    struct StepPack {
        RawLaneQ6K u, g;
        RawYQ6K    y[MAX_T];
    };

    auto load_kp = [&](int kp) __attribute__((always_inline)) {
        const int kbx = min(2 * kp + half_id, n_super - 1);
        StepPack s;
        s.u = load_q6k_lane(up_row, kbx, sub);
        if constexpr (HAS_GATE) {
            s.g = load_q6k_lane(g_row, kbx, sub);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            s.y[t] = load_y_q6k_lane(y_q8_1 + safe_t * nblk_y + kbx * 8, sub);
        }
        return s;
    };

    float acc_u[MAX_T] = {0.0f};
    float acc_g[MAX_T] = {0.0f};

    auto compute_kp = [&](const StepPack & s, int kp) __attribute__((always_inline)) {
        if (2 * kp + half_id >= n_super) {
            return;
        }
        const UnpackedQ6K uw = unpack_q6k_lane(s.u, sub);
        UnpackedQ6K gw;
        if constexpr (HAS_GATE) {
            gw = unpack_q6k_lane(s.g, sub);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc_u[t] += dot_q6k_reg(uw, s.y[t]);
                if constexpr (HAS_GATE) {
                    acc_g[t] += dot_q6k_reg(gw, s.y[t]);
                }
            }
        }
    };

    StepPack cur = load_kp(0);
#pragma unroll 4
    for (int kp = 0; kp < n_pairs - 1; ++kp) {
        StepPack nxt = load_kp(kp + 1);
        __builtin_amdgcn_sched_barrier(0);
        compute_kp(cur, kp);
        __builtin_amdgcn_sched_barrier(0);
        cur = nxt;
    }
    compute_kp(cur, n_pairs - 1);

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            float res = w32_sum(acc_u[t]);
            if constexpr (HAS_GATE) {
                res *= fast_silu_f32(w32_sum(acc_g[t]));
            }
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, w_gate, y_q8_1, dst, K, N, T, row_bytes, stride_col_dst, out_scale);
#endif
}

// ============================================================================
// Native gfx1151 K=256 Register-Resident Inline Q8_1 + DP4A (Optional SiLU)
//   1) dense_k256_inline_8r_swpipe_k: 8 rows/wave standalone [SiLU ->] MUL_MAT
//   2) hc_up_pre_gated_swpipe_k:      8 rows/wave (2 embd x 4 streams) fused
//                                     [SiLU ->] MUL_MAT(w_up) -> RESHAPE -> DSV4_HC_PRE
// Supports Q8_0, Q4_0, MXFP4, IQ4_NL; amortizes SiLU + inline Q8_1 across 8 rows.
// ============================================================================
#if GFX1151_SWPIPE_DEV
static __device__ __forceinline__ int pack_i8x4_swpipe(int q0, int q1, int q2, int q3) {
    return (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
}

template <ggml_type QTYPE, bool APPLY_SILU>
static __device__ __forceinline__ void quantize_k256_lane_reg(
        const float * __restrict__ xp,
        int lane,
        int & out_u0,
        int & out_u1,
        uint32_t & out_ds_raw) {
    const int blk = lane >> 2;
    const int sub = lane & 3;
    float4 a0, a1;
    if constexpr (QTYPE == GGML_TYPE_Q8_0) {
        const float * bp = xp + blk * 32 + sub * 8;
        a0 = ld_f4(bp + 0);
        a1 = ld_f4(bp + 4);
    } else {
        const float * bp = xp + blk * 32 + sub * 4;
        a0 = ld_f4(bp + 0);
        a1 = ld_f4(bp + 16);
    }
    if constexpr (APPLY_SILU) {
        a0.x = fast_silu_f32(a0.x); a0.y = fast_silu_f32(a0.y);
        a0.z = fast_silu_f32(a0.z); a0.w = fast_silu_f32(a0.w);
        a1.x = fast_silu_f32(a1.x); a1.y = fast_silu_f32(a1.y);
        a1.z = fast_silu_f32(a1.z); a1.w = fast_silu_f32(a1.w);
    }
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w))),
        fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    const float d     = amax / 127.0f;
    const float inv_d = (amax == 0.0f) ? 0.0f : (1.0f / d);
    const int q0 = static_cast<int>(static_cast<int8_t>(roundf(a0.x * inv_d)));
    const int q1 = static_cast<int>(static_cast<int8_t>(roundf(a0.y * inv_d)));
    const int q2 = static_cast<int>(static_cast<int8_t>(roundf(a0.z * inv_d)));
    const int q3 = static_cast<int>(static_cast<int8_t>(roundf(a0.w * inv_d)));
    const int q4 = static_cast<int>(static_cast<int8_t>(roundf(a1.x * inv_d)));
    const int q5 = static_cast<int>(static_cast<int8_t>(roundf(a1.y * inv_d)));
    const int q6 = static_cast<int>(static_cast<int8_t>(roundf(a1.z * inv_d)));
    const int q7 = static_cast<int>(static_cast<int8_t>(roundf(a1.w * inv_d)));
    out_u0 = pack_i8x4_swpipe(q0, q1, q2, q3);
    out_u1 = pack_i8x4_swpipe(q4, q5, q6, q7);
    float s = 0.0f;
    if constexpr (QTYPE == GGML_TYPE_Q4_0) {
        int qsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
        qsum += __shfl_xor(qsum, 1, 32);
        qsum += __shfl_xor(qsum, 2, 32);
        s = d * static_cast<float>(qsum);
    }
    const half2 hds = make_half2(__float2half(d), __float2half(s));
    __builtin_memcpy(&out_ds_raw, &hds, 4);
}
#endif

template <ggml_type QTYPE, bool APPLY_SILU, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_k256_inline_8r_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const float   * __restrict__ x_f32,
        float         * __restrict__ dst,
        const int32_t N,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_x,
        const size_t  stride_col_dst,
        const float   out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * 8;
    if (row0 >= N) {
        return;
    }
    const int lane   = threadIdx.x;
    const int n_rows = min(8, N - row0);

    auto load_row = [&](int r) __attribute__((always_inline)) {
        const uint8_t * rp = w_up + (size_t) (row0 + r) * row_bytes;
        if constexpr (QTYPE == GGML_TYPE_Q8_0) {
            return load_q8_0_lane(rp, 0, lane);
        } else {
            return load_q4_lane<QTYPE, 1>(rp, 0, lane);
        }
    };

    // Overlap first weight row DRAM latency with activation load + SiLU + register Q8_1
    auto w_cur = load_row(0);

    int      yu0[MAX_T];
    int      yu1[MAX_T];
    uint32_t yds[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        const int safe_t = EXACT_T ? t : min(t, T - 1);
        quantize_k256_lane_reg<QTYPE, APPLY_SILU>(
            x_f32 + (size_t) safe_t * stride_col_x, lane, yu0[t], yu1[t], yds[t]);
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= n_rows) {
            break;
        }
        decltype(w_cur) w_nxt;
        if (r + 1 < n_rows) {
            w_nxt = load_row(r + 1);
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (QTYPE == GGML_TYPE_Q8_0) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    RawYQ8_0 y;
                    y.u0 = yu0[t];
                    y.u1 = yu1[t];
                    half2 hds;
                    __builtin_memcpy(&hds, &yds[t], 4);
                    y.d8 = __low2half(hds);
                    const float res = w32_sum(dot_q8_0_reg(w_cur, y));
                    if (lane == 0) {
                        dst[(size_t) t * stride_col_dst + row0 + r] = res * out_scale;
                    }
                }
            }
        } else {
            const UnpackedQ4<1> wu = unpack_q4_lane<QTYPE, 1>(w_cur);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    RawYQ4<1> y;
                    y.u_lo[0] = yu0[t];
                    y.u_hi[0] = yu1[t];
                    y.ds_raw  = yds[t];
                    const float res = w32_sum(dot_q4_reg<QTYPE, 1>(wu, y));
                    if (lane == 0) {
                        dst[(size_t) t * stride_col_dst + row0 + r] = res * out_scale;
                    }
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        if (r + 1 < n_rows) {
            w_cur = w_nxt;
        }
    }
#else
    GGML_UNUSED_VARS(w_up, x_f32, dst, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
#endif
}

// Roofline-optimal HC Up-Projection + Gated Stream Mix (K=256, 80 calls/step):
// - 512 CTAs x 4 independent waves = 2,048 waves (LDS=0, s_barrier=0 -> 64 waves/WGP, >278 KiB MLP!)
// - Upfront 4-stream NT weight burst (w0..w3 issued back-to-back -> 4x MLP per wave!)
// - Register-resident quantize_k256 with single-instruction hardware fast_silu_f32 (v_exp_f32)
//   executes completely overlapped with the 4-stream DRAM flight (~797 cycles)!
template <ggml_type QTYPE, bool APPLY_SILU, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void hc_up_pre_gated_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const float   * __restrict__ lo_f32,
        const float   * __restrict__ xn_3d,
        float         * __restrict__ dst,
        const int32_t n_embd,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_lo,
        const size_t  sx1,
        const size_t  sx2,
        const size_t  sd1,
        const float   scale) {
#if GFX1151_SWPIPE_DEV
    const int e = blockIdx.x * 4 + threadIdx.y;
    if (e >= n_embd) {
        return;
    }
    const int lane = threadIdx.x;

    auto load_rc = [&](int c) __attribute__((always_inline)) {
        const uint8_t * rp = w_up + (size_t) (c * n_embd + e) * row_bytes;
        if constexpr (QTYPE == GGML_TYPE_Q8_0) {
            return load_q8_0_lane<true>(rp, 0, lane);
        } else {
            return load_q4_lane<QTYPE, 1, true>(rp, 0, lane);
        }
    };

    auto w_cur = load_rc(0);

    int      yu0[MAX_T];
    int      yu1[MAX_T];
    uint32_t yds[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        const int safe_t = EXACT_T ? t : min(t, T - 1);
        quantize_k256_lane_reg<QTYPE, APPLY_SILU>(
            lo_f32 + (size_t) safe_t * stride_col_lo, lane, yu0[t], yu1[t], yds[t]);
    }

    float gate_val[4][MAX_T];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        decltype(w_cur) w_nxt;
        if (c + 1 < 4) {
            w_nxt = load_rc(c + 1);
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (QTYPE == GGML_TYPE_Q8_0) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    RawYQ8_0 y;
                    y.u0 = yu0[t];
                    y.u1 = yu1[t];
                    half2 hds;
                    __builtin_memcpy(&hds, &yds[t], 4);
                    y.d8 = __low2half(hds);
                    gate_val[c][t] = w32_sum(dot_q8_0_reg(w_cur, y));
                }
            }
        } else {
            const UnpackedQ4<1> wu = unpack_q4_lane<QTYPE, 1>(w_cur);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    RawYQ4<1> y;
                    y.u_lo[0] = yu0[t];
                    y.u_hi[0] = yu1[t];
                    y.ds_raw  = yds[t];
                    gate_val[c][t] = w32_sum(dot_q4_reg<QTYPE, 1>(wu, y));
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        if (c + 1 < 4) {
            w_cur = w_nxt;
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float * xb = xn_3d + (size_t) t * sx2 + e;
                const float x0 = xb[0];
                const float x1 = xb[sx1];
                const float x2 = xb[2 * sx1];
                const float x3 = xb[3 * sx1];
                const float g0 = fast_sigmoid_f32(gate_val[0][t]);
                const float g1 = fast_sigmoid_f32(gate_val[1][t]);
                const float g2 = fast_sigmoid_f32(gate_val[2][t]);
                const float g3 = fast_sigmoid_f32(gate_val[3][t]);
                dst[(size_t) t * sd1 + e] = scale * fmaf(x0, g0, fmaf(x1, g1, fmaf(x2, g2, x3 * g3)));
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_up, lo_f32, xn_3d, dst, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
#endif
}

// Cooperative-LDS HC Up-Projection + Gated Stream Mix for T = 2..8:
// - 4 waves/CTA cooperatively quantize lo_f32[0..T-1] ONCE into 1.5-3 KiB bank-conflict-free LDS
// - Each wave processes 2 embd columns (256 CTAs = 1024 waves -> 8x fewer SiLU+Q8_1 passes!)
// - Fuses stream accumulation directly into sum[MAX_T], dropping gate_val[4][MAX_T] (-24 VGPRs)
template <ggml_type QTYPE, bool APPLY_SILU, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void hc_up_pre_gated_lds_swpipe_k(
        const uint8_t * __restrict__ w_up,
        const float   * __restrict__ lo_f32,
        const float   * __restrict__ xn_3d,
        float         * __restrict__ dst,
        const int32_t n_embd,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_lo,
        const size_t  sx1,
        const size_t  sx2,
        const size_t  sd1,
        const float   scale) {
#if GFX1151_SWPIPE_DEV
    __shared__ int      sm_u0[MAX_T][32];
    __shared__ int      sm_u1[MAX_T][32];
    __shared__ uint32_t sm_ds[MAX_T][32];

    const int lane   = threadIdx.x;
    const int wave   = threadIdx.y;
    const int e0     = (blockIdx.x * 4 + wave) * 2;
    const int n_t    = EXACT_T ? MAX_T : T;

    auto load_rc = [&](int e, int c) __attribute__((always_inline)) {
        const uint8_t * rp = w_up + (size_t) (c * n_embd + e) * row_bytes;
        if constexpr (QTYPE == GGML_TYPE_Q8_0) {
            return load_q8_0_lane<true>(rp, 0, lane);
        } else {
            return load_q4_lane<QTYPE, 1, true>(rp, 0, lane);
        }
    };

    const bool has_e0 = (e0 < n_embd);
    const bool has_e1 = (e0 + 1 < n_embd);

    // Issue first weight fetch before LDS quantize to overlap DRAM latency with SiLU+Q8_1
    auto w_cur = load_rc(has_e0 ? e0 : 0, 0);

    for (int t = wave; t < n_t; t += 4) {
        int u0, u1;
        uint32_t ds;
        quantize_k256_lane_reg<QTYPE, APPLY_SILU>(lo_f32 + (size_t) t * stride_col_lo, lane, u0, u1, ds);
        sm_u0[t][lane] = u0;
        sm_u1[t][lane] = u1;
        sm_ds[t][lane] = ds;
    }
    __syncthreads();

    if (!has_e0) {
        return;
    }

    auto run_one_e = [&](int e, decltype(w_cur) & w0, bool prefetch_next_e, int next_e) __attribute__((always_inline)) {
        float sum[MAX_T] = {0.0f};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            decltype(w_cur) w_nxt;
            if (c + 1 < 4) {
                w_nxt = load_rc(e, c + 1);
            } else if (prefetch_next_e) {
                w_nxt = load_rc(next_e, 0);
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (QTYPE == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        RawYQ8_0 y;
                        y.u0 = sm_u0[t][lane];
                        y.u1 = sm_u1[t][lane];
                        half2 hds;
                        __builtin_memcpy(&hds, &sm_ds[t][lane], 4);
                        y.d8 = __low2half(hds);
                        const float gv = w32_sum(dot_q8_0_reg(w0, y));
                        if (lane == 0) {
                            const float xc = xn_3d[(size_t) t * sx2 + (size_t) c * sx1 + e];
                            sum[t] = fmaf(xc, fast_sigmoid_f32(gv), sum[t]);
                        }
                    }
                }
            } else {
                const UnpackedQ4<1> wu = unpack_q4_lane<QTYPE, 1>(w0);
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        RawYQ4<1> y;
                        y.u_lo[0] = sm_u0[t][lane];
                        y.u_hi[0] = sm_u1[t][lane];
                        y.ds_raw  = sm_ds[t][lane];
                        const float gv = w32_sum(dot_q4_reg<QTYPE, 1>(wu, y));
                        if (lane == 0) {
                            const float xc = xn_3d[(size_t) t * sx2 + (size_t) c * sx1 + e];
                            sum[t] = fmaf(xc, fast_sigmoid_f32(gv), sum[t]);
                        }
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            if (c + 1 < 4 || prefetch_next_e) {
                w0 = w_nxt;
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    dst[(size_t) t * sd1 + e] = scale * sum[t];
                }
            }
        }
    };

    run_one_e(e0, w_cur, has_e1, e0 + 1);
    if (has_e1) {
        run_one_e(e0 + 1, w_cur, false, 0);
    }
#else
    GGML_UNUSED_VARS(w_up, lo_f32, xn_3d, dst, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
#endif
}

// ============================================================================
// Native gfx1151 Multi-Row-per-Wave F32 and BF16 Dense GEMV
// (Amortizes activation X L1 loads across 2-4 weight rows -> saturates DRAM)
// ============================================================================
template <int ROWS_PER_WAVE, int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_f32_nr_4w_k(
        const uint8_t * __restrict__ w_ptr,
        const float   * __restrict__ x_f32,
        float         * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_x,
        const size_t  stride_col_dst,
        const float   out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row0 = (blockIdx.x * 4 + threadIdx.y) * ROWS_PER_WAVE;
    if (row0 >= N) {
        return;
    }
    const int lane     = threadIdx.x;
    const int n_chunks = K / 128;

    float acc[ROWS_PER_WAVE][MAX_T];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    auto load_f32_chunk = [&](int it, float4 (&wv)[ROWS_PER_WAVE], float4 (&xv)[MAX_T]) __attribute__((always_inline)) {
        const size_t off_b = ((size_t) it * 32 + lane) * 16;
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            const int rr = min(row0 + r, N - 1);
            wv[r] = ld_nt_f4(w_ptr + (size_t) rr * row_bytes + off_b);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            xv[t] = ld_f4(x_f32 + (size_t) safe_t * stride_col_x + (size_t) it * 128 + lane * 4);
        }
    };
    auto comp_f32_chunk = [&](const float4 (&wv)[ROWS_PER_WAVE], const float4 (&xv)[MAX_T]) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc[r][t] = fmaf(wv[r].x, xv[t].x, fmaf(wv[r].y, xv[t].y, fmaf(wv[r].z, xv[t].z, fmaf(wv[r].w, xv[t].w, acc[r][t]))));
                }
            }
        }
    };

    if (n_chunks > 0) {
        float4 wv_cur[ROWS_PER_WAVE], xv_cur[MAX_T];
        load_f32_chunk(0, wv_cur, xv_cur);
#pragma unroll 4
        for (int it = 0; it < n_chunks - 1; ++it) {
            float4 wv_nxt[ROWS_PER_WAVE], xv_nxt[MAX_T];
            load_f32_chunk(it + 1, wv_nxt, xv_nxt);
            __builtin_amdgcn_sched_barrier(0);
            comp_f32_chunk(wv_cur, xv_cur);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int r = 0; r < ROWS_PER_WAVE; ++r) wv_cur[r] = wv_nxt[r];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) xv_cur[t] = xv_nxt[t];
        }
        comp_f32_chunk(wv_cur, xv_cur);
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        if (row0 + r < N) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    const float res = w32_sum(acc[r][t]);
                    if (lane == 0) {
                        dst[(size_t) t * stride_col_dst + row0 + r] = res * out_scale;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_ptr, x_f32, dst, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
#endif
}

template <int ROWS_PER_BLK, int WARPS, int MAX_T, bool EXACT_T>
__launch_bounds__(32 * WARPS)
static __global__ void dense_f32_nr_splitk_k(
        const uint8_t * __restrict__ w_ptr,
        const float   * __restrict__ x_f32,
        float         * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_x,
        const size_t  stride_col_dst,
        const float   out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row0 = blockIdx.x * ROWS_PER_BLK;
    if (row0 >= N) {
        return;
    }
    __shared__ float s_red[WARPS][ROWS_PER_BLK][MAX_T];

    const int w_sub = threadIdx.y;
    const int lane  = threadIdx.x;
    const int tid   = w_sub * 32 + lane;
    const int K4    = K >> 2;
    const int step  = WARPS * 32;

    float acc[ROWS_PER_BLK][MAX_T];
#pragma unroll
    for (int r = 0; r < ROWS_PER_BLK; ++r) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    // 2-Stage NT float4 SW-Pipeline for MoE Router GEMV (F32): overlaps DRAM latency & protects 32 MiB MALL!
    auto load_split_i4 = [&](int i4, float4 (&wv)[ROWS_PER_BLK], float4 (&xv)[MAX_T]) __attribute__((always_inline)) {
        const size_t off_b = (size_t) i4 * 16;
#pragma unroll
        for (int r = 0; r < ROWS_PER_BLK; ++r) {
            const int rr = min(row0 + r, N - 1);
            wv[r] = ld_nt_f4(w_ptr + (size_t) rr * row_bytes + off_b);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            xv[t] = ld_f4(x_f32 + (size_t) safe_t * stride_col_x + (size_t) i4 * 4);
        }
    };
    auto comp_split_i4 = [&](const float4 (&wv)[ROWS_PER_BLK], const float4 (&xv)[MAX_T]) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_BLK; ++r) {
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    acc[r][t] = fmaf(wv[r].x, xv[t].x, fmaf(wv[r].y, xv[t].y, fmaf(wv[r].z, xv[t].z, fmaf(wv[r].w, xv[t].w, acc[r][t]))));
                }
            }
        }
    };

    if (tid < K4) {
        float4 wv_cur[ROWS_PER_BLK], xv_cur[MAX_T];
        load_split_i4(tid, wv_cur, xv_cur);
        for (int i4 = tid + step; i4 < K4; i4 += step) {
            float4 wv_nxt[ROWS_PER_BLK], xv_nxt[MAX_T];
            load_split_i4(i4, wv_nxt, xv_nxt);
            __builtin_amdgcn_sched_barrier(0);
            comp_split_i4(wv_cur, xv_cur);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int r = 0; r < ROWS_PER_BLK; ++r) wv_cur[r] = wv_nxt[r];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) xv_cur[t] = xv_nxt[t];
        }
        comp_split_i4(wv_cur, xv_cur);
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_BLK; ++r) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float v = w32_sum(acc[r][t]);
                if (lane == 0) {
                    s_red[w_sub][r][t] = v;
                }
            }
        }
    }
    __syncthreads();
    if (w_sub == 0 && lane == 0) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_BLK; ++r) {
            if (row0 + r < N) {
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (EXACT_T || t < T) {
                        float sum = 0.0f;
#pragma unroll
                        for (int w = 0; w < WARPS; ++w) {
                            sum += s_red[w][r][t];
                        }
                        dst[(size_t) t * stride_col_dst + row0 + r] = sum * out_scale;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_ptr, x_f32, dst, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
#endif
}

template <int MAX_T, bool EXACT_T>
__launch_bounds__(128)
static __global__ void dense_bf16_4w_swpipe_k(
        const uint8_t * __restrict__ w_ptr,
        const float   * __restrict__ x_f32,
        float         * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_x,
        const size_t  stride_col_dst,
        const float   out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= N) {
        return;
    }
    const int lane     = threadIdx.x;
    const int n_chunks = K / 256;
    const uint8_t * w_row = w_ptr + (size_t) row * row_bytes;

    struct StepPack {
        u32x4  w;
        float4 y0[MAX_T];
        float4 y1[MAX_T];
    };
    auto load_it = [&](int it) __attribute__((always_inline)) {
        StepPack s;
        s.w = ld_nt_u32x4(w_row + ((size_t) it * 32 + lane) * 16);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            const int safe_t = EXACT_T ? t : min(t, T - 1);
            const float * xp = x_f32 + (size_t) safe_t * stride_col_x + (size_t) it * 256 + lane * 8;
            s.y0[t] = ld_f4(xp + 0);
            s.y1[t] = ld_f4(xp + 4);
        }
        return s;
    };

    float acc[MAX_T] = {0.0f};
    auto compute_it = [&](const StepPack & s) __attribute__((always_inline)) {
        const float w0 = bf16_lo_to_f32(s.w[0]); const float w1 = bf16_hi_to_f32(s.w[0]);
        const float w2 = bf16_lo_to_f32(s.w[1]); const float w3 = bf16_hi_to_f32(s.w[1]);
        const float w4 = bf16_lo_to_f32(s.w[2]); const float w5 = bf16_hi_to_f32(s.w[2]);
        const float w6 = bf16_lo_to_f32(s.w[3]); const float w7 = bf16_hi_to_f32(s.w[3]);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                float a = fmaf(w0, s.y0[t].x, fmaf(w1, s.y0[t].y, fmaf(w2, s.y0[t].z, fmaf(w3, s.y0[t].w, acc[t]))));
                acc[t]  = fmaf(w4, s.y1[t].x, fmaf(w5, s.y1[t].y, fmaf(w6, s.y1[t].z, fmaf(w7, s.y1[t].w, a))));
            }
        }
    };

    StepPack cur = load_it(0);
#pragma unroll 4
    for (int it = 0; it < n_chunks - 1; ++it) {
        StepPack nxt = load_it(it + 1);
        __builtin_amdgcn_sched_barrier(0);
        compute_it(cur);
        __builtin_amdgcn_sched_barrier(0);
        cur = nxt;
    }
    compute_it(cur);

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            const float res = w32_sum(acc[t]);
            if (lane == 0) {
                dst[(size_t) t * stride_col_dst + row] = res * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_ptr, x_f32, dst, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
#endif
}

template <int WARPS_PER_ROW, int MAX_T, bool EXACT_T>
__launch_bounds__(32 * WARPS_PER_ROW)
static __global__ void dense_bf16_splitk_swpipe_k(
        const uint8_t * __restrict__ w_ptr,
        const float   * __restrict__ x_f32,
        float         * __restrict__ dst,
        const int32_t K,
        const int32_t N,
        const int32_t T,
        const size_t  row_bytes,
        const size_t  stride_col_x,
        const size_t  stride_col_dst,
        const float   out_scale) {
#if GFX1151_SWPIPE_DEV
    const int row = blockIdx.x;
    if (row >= N) {
        return;
    }
    __shared__ float s_red[WARPS_PER_ROW][MAX_T];

    const int w_sub    = threadIdx.y;
    const int lane     = threadIdx.x;
    const int n_chunks = K / 256;
    const int iters    = (n_chunks - w_sub + WARPS_PER_ROW - 1) / WARPS_PER_ROW;
    const uint8_t * w_row = w_ptr + (size_t) row * row_bytes;

    float acc[MAX_T] = {0.0f};
    if (iters > 0) {
        struct StepPack {
            u32x4  w;
            float4 y0[MAX_T];
            float4 y1[MAX_T];
        };
        auto load_k = [&](int k_idx) __attribute__((always_inline)) {
            StepPack s;
            s.w = ld_nt_u32x4(w_row + ((size_t) k_idx * 32 + lane) * 16);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                const int safe_t = EXACT_T ? t : min(t, T - 1);
                const float * xp = x_f32 + (size_t) safe_t * stride_col_x + (size_t) k_idx * 256 + lane * 8;
                s.y0[t] = ld_f4(xp + 0);
                s.y1[t] = ld_f4(xp + 4);
            }
            return s;
        };
        auto compute_k = [&](const StepPack & s) __attribute__((always_inline)) {
            const float w0 = bf16_lo_to_f32(s.w[0]); const float w1 = bf16_hi_to_f32(s.w[0]);
            const float w2 = bf16_lo_to_f32(s.w[1]); const float w3 = bf16_hi_to_f32(s.w[1]);
            const float w4 = bf16_lo_to_f32(s.w[2]); const float w5 = bf16_hi_to_f32(s.w[2]);
            const float w6 = bf16_lo_to_f32(s.w[3]); const float w7 = bf16_hi_to_f32(s.w[3]);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (EXACT_T || t < T) {
                    float a = fmaf(w0, s.y0[t].x, fmaf(w1, s.y0[t].y, fmaf(w2, s.y0[t].z, fmaf(w3, s.y0[t].w, acc[t]))));
                    acc[t]  = fmaf(w4, s.y1[t].x, fmaf(w5, s.y1[t].y, fmaf(w6, s.y1[t].z, fmaf(w7, s.y1[t].w, a))));
                }
            }
        };

        StepPack cur = load_k(w_sub);
#pragma unroll 4
        for (int it = 0; it < iters - 1; ++it) {
            StepPack nxt = load_k(w_sub + (it + 1) * WARPS_PER_ROW);
            __builtin_amdgcn_sched_barrier(0);
            compute_k(cur);
            __builtin_amdgcn_sched_barrier(0);
            cur = nxt;
        }
        compute_k(cur);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                acc[t] = w32_sum(acc[t]);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_red[w_sub][t] = acc[t];
        }
    }
    __syncthreads();
    if (w_sub == 0 && lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_ROW; ++w) {
                    sum += s_red[w][t];
                }
                dst[(size_t) t * stride_col_dst + row] = sum * out_scale;
            }
        }
    }
#else
    GGML_UNUSED_VARS(w_ptr, x_f32, dst, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
#endif
}

// ============================================================================
// Fused Elementwise / Gate / Norm+Quantize Micro-Kernels (Eliminating AQL Gaps)
// ============================================================================
static __global__ void __launch_bounds__(256) gdn_add_softplus_mul_k(
        const uint8_t * __restrict__ alpha_ptr, size_t a_nb1, size_t a_nb2,
        const float   * __restrict__ dt_bias,
        const float   * __restrict__ ssm_a,
        float         * __restrict__ dst,
        int32_t ne0, int32_t ne1, int32_t total) {
#if GFX1151_SWPIPE_DEV
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int i0 = idx % ne0;
    const int rem = idx / ne0;
    const int i1 = rem % ne1;
    const int i2 = rem / ne1;
    const float a = *reinterpret_cast<const float *>(alpha_ptr + (size_t) i2 * a_nb2 + (size_t) i1 * a_nb1 + (size_t) i0 * sizeof(float));
    const float v = a + dt_bias[i0];
    const float sp = (v > 20.0f) ? v : log1pf(expf(v));
    dst[idx] = sp * ssm_a[i0];
#else
    GGML_UNUSED_VARS(alpha_ptr, a_nb1, a_nb2, dt_bias, ssm_a, dst, ne0, ne1, total);
#endif
}

template <int MAX_T, bool EXACT_T>
static __global__ void __launch_bounds__(256) shexp_gate_mul_add_k(
        const float * __restrict__ gate_w,
        const float * __restrict__ x_f32,
        const float * shexp_out,
        const float * moe_out,
        float       * dst,
        int32_t K4, int32_t T,
        size_t stride_x4, size_t stride_sh4, size_t stride_m4, size_t stride_d4) {
#if GFX1151_SWPIPE_DEV
    __shared__ float s_part[8][MAX_T];
    __shared__ float s_gate[MAX_T];

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    float dot[MAX_T] = {0.0f};
    for (int i4 = tid; i4 < K4; i4 += 256) {
        const float4 wv = reinterpret_cast<const float4 *>(gate_w)[i4];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float4 xv = reinterpret_cast<const float4 *>(x_f32)[(size_t) t * stride_x4 + i4];
                dot[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, dot[t]))));
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (EXACT_T || t < T) {
            dot[t] = w32_sum(dot[t]);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            s_part[warp_id][t] = dot[t];
        }
    }
    __syncthreads();

    if (tid == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sum += s_part[w][t];
                }
                s_gate[t] = fast_sigmoid_f32(sum);
            }
        }
    }
    __syncthreads();

    for (int i4 = tid; i4 < K4; i4 += 256) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (EXACT_T || t < T) {
                const float  g  = s_gate[t];
                const float4 sh = reinterpret_cast<const float4 *>(shexp_out)[(size_t) t * stride_sh4 + i4];
                const float4 mo = reinterpret_cast<const float4 *>(moe_out)  [(size_t) t * stride_m4  + i4];
                float4 out;
                out.x = fmaf(sh.x, g, mo.x);
                out.y = fmaf(sh.y, g, mo.y);
                out.z = fmaf(sh.z, g, mo.z);
                out.w = fmaf(sh.w, g, mo.w);
                reinterpret_cast<float4 *>(dst)[(size_t) t * stride_d4 + i4] = out;
            }
        }
    }
#else
    GGML_UNUSED_VARS(gate_w, x_f32, shexp_out, moe_out, dst, K4, T, stride_x4, stride_sh4, stride_m4, stride_d4);
#endif
}

// Fused DSV4_HC_POST (hc=4, identity comb) + RMSNorm * w_norm + inline Q8_1 into ycache for Decode (ne0=2048):
// 1 block of 512 threads per (hc_stream s=0..3, token t=0..T-1) -> eliminates 80 HC_POST launches/step!
template <bool gated, bool w_has_hc>
static __global__ void __launch_bounds__(512) dsv4_hc_post_rms_norm_q8_1_2048_k(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float4 * __restrict__ w_norm,
        float4       * __restrict__ dst_post,
        float4       * __restrict__ dst_norm,
        block_q8_1   * __restrict__ dst_q8_1,
        const int64_t sx1_v4,
        const int64_t sr1_v4,
        const int64_t sr2_v4,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sw1_v4,
        const int64_t sdp1_v4,
        const int64_t sdp2_v4,
        const int64_t sdn1_v4,
        const int64_t sdn2_v4,
        const float   gate_scale_in,
        const float   gate_scale_out,
        const float   eps) {
#if GFX1151_SWPIPE_DEV
    __shared__ float s_sum[16];
    const int s       = (int) blockIdx.x; // 0..3
    const int it      = (int) blockIdx.y; // 0..T-1
    const int tid     = (int) threadIdx.x; // 0..511
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    float pv = post[(int64_t) s * sp0 + (int64_t) it * sp1];
    if constexpr (gated) {
        pv = gate_scale_out * fast_sigmoid_f32(gate_scale_in * pv);
    }

    const float4 xv = x[(int64_t) it * sx1_v4 + tid];
    const float4 rv = residual[(int64_t) it * sr2_v4 + (int64_t) s * sr1_v4 + tid];
    const float4 ov = make_float4(fmaf(xv.x, pv, rv.x), fmaf(xv.y, pv, rv.y), fmaf(xv.z, pv, rv.z), fmaf(xv.w, pv, rv.w));
    dst_post[(int64_t) it * sdp2_v4 + (int64_t) s * sdp1_v4 + tid] = ov;

    const float4 wv = w_has_hc ? w_norm[(int64_t) s * sw1_v4 + tid] : w_norm[tid];

    float sq = fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w)));
    sq = w32_sum(sq);
    if (lane == 0) {
        s_sum[warp_id] = sq;
    }
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 16) ? s_sum[lane] : 0.0f;
        tot = w32_sum(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    float4 val;
    val.x = ov.x * inv_rms * wv.x;
    val.y = ov.y * inv_rms * wv.y;
    val.z = ov.z * inv_rms * wv.z;
    val.w = ov.w * inv_rms * wv.w;
    dst_norm[(int64_t) it * sdn2_v4 + (int64_t) s * sdn1_v4 + tid] = val;

    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    const float d     = amax / 127.0f;
    const float inv_d = (amax == 0.0f) ? 0.0f : (1.0f / d);
    const int q0 = static_cast<int>(static_cast<int8_t>(roundf(val.x * inv_d)));
    const int q1 = static_cast<int>(static_cast<int8_t>(roundf(val.y * inv_d)));
    const int q2 = static_cast<int>(static_cast<int8_t>(roundf(val.z * inv_d)));
    const int q3 = static_cast<int>(static_cast<int8_t>(roundf(val.w * inv_d)));
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 4, 32);

    const int row = it * 4 + s;
    block_q8_1 * yb = dst_q8_1 + (size_t) row * 64 + (tid >> 3);
    reinterpret_cast<int32_t *>(yb->qs)[lane & 7] = pack_i8x4_swpipe(q0, q1, q2, q3);
    if ((lane & 7) == 0) {
        yb->ds = make_half2(__float2half(d), __float2half(d * static_cast<float>(qsum)));
    }
#else
    GGML_UNUSED_VARS(x, residual, post, w_norm, dst_post, dst_norm, dst_q8_1,
                     sx1_v4, sr1_v4, sr2_v4, sp0, sp1, sw1_v4, sdp1_v4, sdp2_v4, sdn1_v4, sdn2_v4,
                     gate_scale_in, gate_scale_out, eps);
#endif
}

// Fast single-pass vectorized 512-thread RMSNorm * weight + inline Q8_1 for ne0 == 2048
// (zero second read of x/w, 100% coalesced float4 loads/stores + 8-lane int32 q8_1 stores).
static __global__ void __launch_bounds__(512) rms_norm_mul_q8_1_2048_k(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float       * __restrict__ dst_f32,
        block_q8_1  * __restrict__ dst_q8_1,
        int32_t w_ne1, float eps) {
#if GFX1151_SWPIPE_DEV
    __shared__ float s_sum[16];
    const int row     = (int) blockIdx.x;
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float * xr = x + (size_t) row * 2048;
    const float * wr = w + (size_t) (row % w_ne1) * 2048;
    float *       dr = dst_f32 + (size_t) row * 2048;

    const float4 xv = reinterpret_cast<const float4 *>(xr)[tid];
    const float4 wv = reinterpret_cast<const float4 *>(wr)[tid];
    float sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
    sq = w32_sum(sq);
    if (lane == 0) {
        s_sum[warp_id] = sq;
    }
    __syncthreads();
    if (warp_id == 0) {
        float tot = (lane < 16) ? s_sum[lane] : 0.0f;
        tot = w32_sum(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    float4 val;
    val.x = xv.x * inv_rms * wv.x;
    val.y = xv.y * inv_rms * wv.y;
    val.z = xv.z * inv_rms * wv.z;
    val.w = xv.w * inv_rms * wv.w;
    reinterpret_cast<float4 *>(dr)[tid] = val;

    float amax = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    const float d     = amax / 127.0f;
    const float inv_d = (amax == 0.0f) ? 0.0f : (1.0f / d);
    const int q0 = static_cast<int>(static_cast<int8_t>(roundf(val.x * inv_d)));
    const int q1 = static_cast<int>(static_cast<int8_t>(roundf(val.y * inv_d)));
    const int q2 = static_cast<int>(static_cast<int8_t>(roundf(val.z * inv_d)));
    const int q3 = static_cast<int>(static_cast<int8_t>(roundf(val.w * inv_d)));
    int qsum = q0 + q1 + q2 + q3;
    qsum += __shfl_xor(qsum, 1, 32);
    qsum += __shfl_xor(qsum, 2, 32);
    qsum += __shfl_xor(qsum, 4, 32);

    block_q8_1 * yb = dst_q8_1 + (size_t) row * 64 + (tid >> 3);
    reinterpret_cast<int32_t *>(yb->qs)[lane & 7] = pack_i8x4_swpipe(q0, q1, q2, q3);
    if ((lane & 7) == 0) {
        yb->ds = make_half2(__float2half(d), __float2half(d * static_cast<float>(qsum)));
    }
#else
    GGML_UNUSED_VARS(x, w, dst_f32, dst_q8_1, w_ne1, eps);
#endif
}

static __global__ void __launch_bounds__(256) rms_norm_mul_q8_1_k(
        const float * __restrict__ x,
        const float * __restrict__ w,
        float       * __restrict__ dst_f32,
        block_q8_1  * __restrict__ dst_q8_1,
        int32_t ne0, int32_t w_ne1, float eps) {
#if GFX1151_SWPIPE_DEV
    __shared__ float s_sum[8];
    const int row     = (int) blockIdx.x;
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const float * xr = x + (size_t) row * ne0;
    const float * wr = w + (size_t) (row % w_ne1) * ne0;
    float *       dr = dst_f32 + (size_t) row * ne0;

    float sq = 0.0f;
    for (int i4 = tid; i4 < (ne0 >> 2); i4 += 256) {
        const float4 v = reinterpret_cast<const float4 *>(xr)[i4];
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
    }
    sq = w32_sum(sq);
    if (lane == 0) {
        s_sum[warp_id] = sq;
    }
    __syncthreads();
    float tot = 0.0f;
    if (warp_id == 0) {
        tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = w32_sum(tot);
        if (lane == 0) {
            s_sum[0] = rsqrtf(tot / static_cast<float>(ne0) + eps);
        }
    }
    __syncthreads();
    const float inv_rms = s_sum[0];

    const int nblk = ne0 >> 5;
    block_q8_1 * y_row = dst_q8_1 + (size_t) row * nblk;
    for (int b = warp_id; b < nblk; b += 8) {
        const int col = b * 32 + lane;
        const float val = xr[col] * inv_rms * wr[col];
        dr[col] = val;

        const float amax = w32_max(fabsf(val));
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(val / d));
        const int sum    = w32_sum_i32(static_cast<int>(q));
        y_row[b].qs[lane] = q;
        if (lane == 0) {
            y_row[b].ds = make_half2(d, d * sum);
        }
    }
#else
    GGML_UNUSED_VARS(x, w, dst_f32, dst_q8_1, ne0, w_ne1, eps);
#endif
}

// ============================================================================
// Per-Context Reusable y_q8_1 Cache (Eliminates Duplicate quantize_y Launches)
// ============================================================================
struct SwpipeYCache {
    int          device       = -1;
    block_q8_1 * d_buf        = nullptr;
    size_t       cap_blocks   = 0;
    bool         valid        = false;
    uint64_t     gen          = 0;
    uintptr_t    src_lo       = 0;
    uintptr_t    src_hi       = 0;
    ggml_type    src_type     = GGML_TYPE_F32;
    int32_t      K            = 0;
    int32_t      T            = 0;
    int64_t      stride_col_x = 0;
};

static std::mutex g_ycache_mtx;
static std::unordered_map<const ggml_backend_cuda_context *, SwpipeYCache> g_ycaches;

static SwpipeYCache & get_ycache(const ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lk(g_ycache_mtx);
    return g_ycaches[&ctx];
}

static block_q8_1 * ensure_ycache_buf(SwpipeYCache & yc, int device, size_t need_blocks, cudaStream_t stream) {
    static constexpr size_t kMaxCacheBlocks = 16384; // 590 KiB, covers T=8 * K=65536
    if (need_blocks > kMaxCacheBlocks) {
        return nullptr;
    }
    if (yc.d_buf != nullptr && yc.device == device) {
        return yc.d_buf;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
        return nullptr;
    }
    if (yc.d_buf != nullptr) {
        (void) hipFree(yc.d_buf);
        yc.d_buf = nullptr;
    }
    if (hipMalloc(reinterpret_cast<void **>(&yc.d_buf), kMaxCacheBlocks * sizeof(block_q8_1)) != hipSuccess) {
        yc.d_buf = nullptr;
        return nullptr;
    }
    yc.device     = device;
    yc.cap_blocks = kMaxCacheBlocks;
    yc.valid      = false;
    return yc.d_buf;
}

static bool tensor_is_local_gpu(int dev, const ggml_tensor * t) {
    if (!t) {
        return false;
    }
    if (!t->buffer) {
        return true;
    }
    const ggml_backend_buffer_type_t buft = t->buffer->buft;
    if (buft == ggml_backend_cuda_buffer_type(dev)) {
        return true;
    }
    if (ggml_cuda_info().devices[dev].integrated && buft == ggml_backend_cuda_host_buffer_type()) {
        return true;
    }
    return false;
}

// ============================================================================
// Decode-Only Shadow Weight Overlay (LLAMA_DECODE_SHADOW_GGUF)
// Keeps full-precision Q8_0 weights for WMMA Prefill (M > 8) while overlaying
// compact MXFP4 / Q4_0 / IQ4_NL / Q6_K shadow weights for Decode (T = 1..8).
// ============================================================================
struct DecodeShadowEntry {
    void *    d_ptr  = nullptr;
    ggml_type type   = GGML_TYPE_COUNT;
    int64_t   ne0    = 0;
    int64_t   ne1    = 0;
    size_t    nb0    = 0;
    size_t    nb1    = 0;
    size_t    nbytes = 0;
};

struct DecodeShadowStore {
    std::mutex                                                      mtx;
    std::atomic<int>                                                state{0}; // 0=uninit, 1=ready, -1=disabled/failed
    int                                                             device = -1;
    uint8_t *                                                       d_arena = nullptr;
    size_t                                                          arena_bytes = 0;
    std::unordered_map<std::string, DecodeShadowEntry>              by_name;
    std::unordered_map<const void *, std::unique_ptr<ggml_tensor>>  ptr_cache;
    std::unordered_map<const void *, bool>                          neg_cache;
};

static DecodeShadowStore g_decode_shadow;

static const char * decode_shadow_gguf_path() {
    static const char * p = []() -> const char * {
        const char * env = std::getenv("LLAMA_DECODE_SHADOW_GGUF");
        return (env && env[0] != '\0') ? env : nullptr;
    }();
    return p;
}

static bool is_shadow_quant_type(ggml_type t) {
    return t == GGML_TYPE_MXFP4 || t == GGML_TYPE_Q4_0 || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q6_K;
}

static void init_decode_shadow_locked(int device, const char * path) {
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gparams = { /*no_alloc=*/ true, /*ctx=*/ &meta_ctx };
    struct gguf_context * gctx = gguf_init_from_file(path, gparams);
    if (!gctx || !meta_ctx) {
        fprintf(stderr, "swpipe1151: failed to open LLAMA_DECODE_SHADOW_GGUF=%s\n", path);
        if (gctx) gguf_free(gctx);
        if (meta_ctx) ggml_free(meta_ctx);
        g_decode_shadow.state.store(-1, std::memory_order_release);
        return;
    }

    struct PendingTensor {
        std::string name;
        ggml_type   type;
        int64_t     ne0;
        int64_t     ne1;
        size_t      nb0;
        size_t      nb1;
        size_t      nbytes;
        size_t      file_off;
        size_t      arena_off;
    };

    const size_t data_off = gguf_get_data_offset(gctx);
    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    std::vector<PendingTensor> pending;
    pending.reserve(512);
    size_t total_aligned = 0;

    for (int64_t idx = 0; idx < n_tensors; ++idx) {
        const char * name = gguf_get_tensor_name(gctx, idx);
        if (!name || std::strstr(name, "embd") != nullptr) {
            continue;
        }
        const ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t || !is_shadow_quant_type(t->type)) {
            continue;
        }
        if (t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] < 256 || (t->ne[0] % 256) != 0) {
            continue;
        }
        const size_t nbytes = ggml_nbytes(t);
        const size_t aligned_off = (total_aligned + 63ULL) & ~63ULL;
        pending.push_back(PendingTensor{
            std::string(name),
            t->type,
            t->ne[0],
            t->ne[1],
            t->nb[0],
            t->nb[1],
            nbytes,
            data_off + gguf_get_tensor_offset(gctx, idx),
            aligned_off,
        });
        total_aligned = aligned_off + nbytes;
    }

    gguf_free(gctx);
    ggml_free(meta_ctx);

    if (pending.empty() || total_aligned == 0) {
        fprintf(stderr, "swpipe1151: no eligible shadow tensors in %s\n", path);
        g_decode_shadow.state.store(-1, std::memory_order_release);
        return;
    }

    FILE * fp = std::fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "swpipe1151: fopen failed for %s\n", path);
        g_decode_shadow.state.store(-1, std::memory_order_release);
        return;
    }

    uint8_t * d_arena = nullptr;
    if (hipMalloc(reinterpret_cast<void **>(&d_arena), total_aligned) != hipSuccess) {
        fprintf(stderr, "swpipe1151: hipMalloc(%zu bytes) failed for decode shadow\n", total_aligned);
        std::fclose(fp);
        g_decode_shadow.state.store(-1, std::memory_order_release);
        return;
    }

    std::vector<uint8_t> host_buf;
    bool ok = true;
    for (const auto & pt : pending) {
        if (host_buf.size() < pt.nbytes) {
            host_buf.resize(pt.nbytes);
        }
        if (fseeko(fp, static_cast<off_t>(pt.file_off), SEEK_SET) != 0 ||
            std::fread(host_buf.data(), 1, pt.nbytes, fp) != pt.nbytes) {
            ok = false;
            break;
        }
        if (hipMemcpy(d_arena + pt.arena_off, host_buf.data(), pt.nbytes, hipMemcpyHostToDevice) != hipSuccess) {
            ok = false;
            break;
        }
        g_decode_shadow.by_name.emplace(pt.name, DecodeShadowEntry{
            d_arena + pt.arena_off, pt.type, pt.ne0, pt.ne1, pt.nb0, pt.nb1, pt.nbytes
        });
    }
    std::fclose(fp);

    if (!ok) {
        fprintf(stderr, "swpipe1151: failed reading/uploading shadow tensors from %s\n", path);
        (void) hipFree(d_arena);
        g_decode_shadow.by_name.clear();
        g_decode_shadow.state.store(-1, std::memory_order_release);
        return;
    }

    g_decode_shadow.device      = device;
    g_decode_shadow.d_arena     = d_arena;
    g_decode_shadow.arena_bytes = total_aligned;
    g_decode_shadow.state.store(1, std::memory_order_release);
    fprintf(stderr, "swpipe1151: decode-shadow active: loaded %zu tensors (%.1f MiB) from %s\n",
            pending.size(), static_cast<double>(total_aligned) / (1024.0 * 1024.0), path);
}

static const ggml_tensor * resolve_decode_shadow(int device, const ggml_tensor * src0, cudaStream_t stream) {
    const char * path = decode_shadow_gguf_path();
    if (!path || !src0 || src0->view_src != nullptr || src0->name[0] == '\0' ||
        src0->ne[2] != 1 || src0->ne[3] != 1) {
        return src0;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return src0;
    }

    int st = g_decode_shadow.state.load(std::memory_order_acquire);
    if (st == -1) {
        return src0;
    }
    if (st == 0) {
        // Only trigger lazy shadow arena load for non-shadow weights (e.g. Q8_0 primary model)
        // and strictly outside HIP Graph stream capture.
        if (src0->type != GGML_TYPE_Q8_0) {
            return src0;
        }
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap) != hipSuccess || cap != hipStreamCaptureStatusNone) {
            return src0;
        }
        std::lock_guard<std::mutex> lk(g_decode_shadow.mtx);
        if (g_decode_shadow.state.load(std::memory_order_relaxed) == 0) {
            init_decode_shadow_locked(device, path);
        }
        st = g_decode_shadow.state.load(std::memory_order_acquire);
        if (st != 1) {
            return src0;
        }
    }

    if (g_decode_shadow.device != device) {
        return src0;
    }

    std::lock_guard<std::mutex> lk(g_decode_shadow.mtx);
    auto it = g_decode_shadow.ptr_cache.find(src0->data);
    if (it != g_decode_shadow.ptr_cache.end()) {
        const ggml_tensor * cached = it->second.get();
        if (cached->ne[0] == src0->ne[0] && cached->ne[1] == src0->ne[1]) {
            return cached;
        }
    }
    if (g_decode_shadow.neg_cache.find(src0->data) != g_decode_shadow.neg_cache.end()) {
        return src0;
    }

    auto nit = g_decode_shadow.by_name.find(src0->name);
    if (nit == g_decode_shadow.by_name.end() ||
        nit->second.ne0 != src0->ne[0] || nit->second.ne1 != src0->ne[1] ||
        nit->second.type == src0->type) {
        g_decode_shadow.neg_cache.emplace(src0->data, true);
        return src0;
    }

    const auto & e = nit->second;
    auto synth = std::make_unique<ggml_tensor>();
    *synth = *src0;
    synth->type   = e.type;
    synth->buffer = nullptr;
    synth->data   = e.d_ptr;
    synth->nb[0]  = e.nb0;
    synth->nb[1]  = e.nb1;
    synth->nb[2]  = e.nbytes;
    synth->nb[3]  = e.nbytes;
    const ggml_tensor * ret = synth.get();
    g_decode_shadow.ptr_cache[src0->data] = std::move(synth);
    return ret;
}

// ============================================================================
// Host Dispatchers
// ============================================================================

static void launch_quantize_y_and_dedup(
        const ggml_tensor * src1,
        const ggml_tensor * sigmoid_gate,
        block_q8_1 * y_q8_1,
        MoeDedupTable * d_tab,
        const ggml_tensor * ids,
        const ggml_tensor * weights,
        const ggml_tensor * expert_scale,
        const int16_t * hot_slots,
        int32_t T,
        cudaStream_t stream) {
    const int32_t K = static_cast<int32_t>(src1->ne[0]);
    const int32_t q_blocks_per_tok = K / 256;
    const int32_t total_blocks = T * q_blocks_per_tok + (d_tab != nullptr ? 1 : 0);

    const size_t ts_src1 = ggml_type_size(src1->type);
    const int64_t stride_col_x = (ids ? src1->nb[2] : src1->nb[1]) / ts_src1;
    const int64_t stride_col_g = sigmoid_gate ? (sigmoid_gate->nb[1] / sizeof(float)) : 0;

    const int32_t * ids_d   = ids ? static_cast<const int32_t *>(ids->data) : nullptr;
    const int32_t   n_used  = ids ? static_cast<int32_t>(ids->ne[0]) : 0;
    const int32_t   ids_str = ids ? static_cast<int32_t>(ids->nb[1] / sizeof(int32_t)) : 0;
    const float *   w_d     = weights ? static_cast<const float *>(weights->data) : nullptr;
    const float *   esc_d   = expert_scale ? static_cast<const float *>(expert_scale->data) : nullptr;
    const float *   sg_d    = sigmoid_gate ? static_cast<const float *>(sigmoid_gate->data) : nullptr;

    if (src1->type == GGML_TYPE_F32) {
        quantize_y_and_moe_dedup_k<float><<<dim3(total_blocks), dim3(256), 0, stream>>>(
            static_cast<const float *>(src1->data), sg_d, y_q8_1, K, stride_col_x, stride_col_g,
            T, q_blocks_per_tok, d_tab, ids_d, n_used, ids_str, w_d, esc_d, hot_slots);
    } else {
        quantize_y_and_moe_dedup_k<nv_bfloat16><<<dim3(total_blocks), dim3(256), 0, stream>>>(
            static_cast<const nv_bfloat16 *>(src1->data), sg_d, y_q8_1, K, stride_col_x, stride_col_g,
            T, q_blocks_per_tok, d_tab, ids_d, n_used, ids_str, w_d, esc_d, hot_slots);
    }
}

template <bool HAS_GATE, int MAX_T, bool EXACT_T>
static void dispatch_dense_swpipe_t(
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const block_q8_1 * y_q8_1,
        ggml_tensor * dst,
        float out_scale,
        int32_t T,
        cudaStream_t stream) {
    const int32_t K = static_cast<int32_t>(src0_up->ne[0]);
    const int32_t N = static_cast<int32_t>(src0_up->ne[1]);
    const size_t  row_bytes      = src0_up->nb[1];
    const size_t  stride_col_dst = dst->nb[1] / sizeof(float);

    const uint8_t * u_ptr = static_cast<const uint8_t *>(src0_up->data);
    const uint8_t * g_ptr = HAS_GATE ? static_cast<const uint8_t *>(src0_gate->data) : nullptr;
    float *         d_ptr = static_cast<float *>(dst->data);

    if (src0_up->type == GGML_TYPE_Q8_0) {
        if (N <= 512 && K >= 4096) {
            dense_q8_0_splitk_swpipe_k<4, HAS_GATE, MAX_T, EXACT_T><<<dim3(N), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        } else {
            dense_q8_0_4w_swpipe_k<HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        }
    } else if (src0_up->type == GGML_TYPE_Q5_K) {
        if (N <= 512 && K >= 4096) {
            dense_q5_K_splitk_swpipe_k<4, HAS_GATE, MAX_T, EXACT_T><<<dim3(N), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        } else {
            dense_q5_K_4w_swpipe_k<HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        }
    } else if (src0_up->type == GGML_TYPE_Q6_K) {
        dense_q6_K_4w_swpipe_k<HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
            u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
    } else if (src0_up->type == GGML_TYPE_MXFP4) {
        if ((K % 512) == 0) {
            if (!HAS_GATE && K == 512) {
                dense_q4_4w2r_k512_swpipe_k<GGML_TYPE_MXFP4, MAX_T, EXACT_T><<<dim3((N + 7) / 8), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, y_q8_1, d_ptr, N, T, row_bytes, stride_col_dst, out_scale);
            } else if (N <= 512 && K >= 4096) {
                dense_q4_splitk_swpipe_k<GGML_TYPE_MXFP4, 2, 4, HAS_GATE, MAX_T, EXACT_T><<<dim3(N), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
            } else {
                dense_q4_4w_swpipe_k<GGML_TYPE_MXFP4, 2, HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
            }
        } else {
            dense_q4_4w_swpipe_k<GGML_TYPE_MXFP4, 1, HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        }
    } else if (src0_up->type == GGML_TYPE_Q4_0) {
        if ((K % 512) == 0) {
            if (!HAS_GATE && K == 512) {
                dense_q4_4w2r_k512_swpipe_k<GGML_TYPE_Q4_0, MAX_T, EXACT_T><<<dim3((N + 7) / 8), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, y_q8_1, d_ptr, N, T, row_bytes, stride_col_dst, out_scale);
            } else if (N <= 512 && K >= 4096) {
                dense_q4_splitk_swpipe_k<GGML_TYPE_Q4_0, 2, 4, HAS_GATE, MAX_T, EXACT_T><<<dim3(N), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
            } else {
                dense_q4_4w_swpipe_k<GGML_TYPE_Q4_0, 2, HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
            }
        } else {
            dense_q4_4w_swpipe_k<GGML_TYPE_Q4_0, 1, HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        }
    } else if (src0_up->type == GGML_TYPE_IQ4_NL) {
        if ((K % 512) == 0) {
            if (!HAS_GATE && K == 512) {
                dense_q4_4w2r_k512_swpipe_k<GGML_TYPE_IQ4_NL, MAX_T, EXACT_T><<<dim3((N + 7) / 8), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, y_q8_1, d_ptr, N, T, row_bytes, stride_col_dst, out_scale);
            } else if (N <= 512 && K >= 4096) {
                dense_q4_splitk_swpipe_k<GGML_TYPE_IQ4_NL, 2, 4, HAS_GATE, MAX_T, EXACT_T><<<dim3(N), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
            } else {
                dense_q4_4w_swpipe_k<GGML_TYPE_IQ4_NL, 2, HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                    u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
            }
        } else {
            dense_q4_4w_swpipe_k<GGML_TYPE_IQ4_NL, 1, HAS_GATE, MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                u_ptr, g_ptr, y_q8_1, d_ptr, K, N, T, row_bytes, stride_col_dst, out_scale);
        }
    }
}

template <int MAX_T, bool EXACT_T>
static void dispatch_dense_fp_swpipe_t(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        int32_t T,
        cudaStream_t stream) {
    const int32_t K              = static_cast<int32_t>(src0->ne[0]);
    const int32_t N              = static_cast<int32_t>(src0->ne[1]);
    const size_t  row_bytes      = src0->nb[1];
    const size_t  stride_col_x   = src1->nb[1] / sizeof(float);
    const size_t  stride_col_dst = dst->nb[1] / sizeof(float);

    const uint8_t * w_ptr = static_cast<const uint8_t *>(src0->data);
    const float *   x_ptr = static_cast<const float *>(src1->data);
    float *         d_ptr = static_cast<float *>(dst->data);

    if (src0->type == GGML_TYPE_F32) {
        if (N <= 512 && K >= 1024) {
            if (N >= 192) {
                dense_f32_nr_splitk_k<2, 8, MAX_T, EXACT_T><<<dim3((N + 1) / 2), dim3(32, 8, 1), 0, stream>>>(
                    w_ptr, x_ptr, d_ptr, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
            } else {
                dense_f32_nr_splitk_k<1, 8, MAX_T, EXACT_T><<<dim3(N), dim3(32, 8, 1), 0, stream>>>(
                    w_ptr, x_ptr, d_ptr, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
            }
        } else if (N >= 2048) {
            dense_f32_nr_4w_k<4, MAX_T, EXACT_T><<<dim3((N + 15) / 16), dim3(32, 4, 1), 0, stream>>>(
                w_ptr, x_ptr, d_ptr, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
        } else {
            dense_f32_nr_4w_k<2, MAX_T, EXACT_T><<<dim3((N + 7) / 8), dim3(32, 4, 1), 0, stream>>>(
                w_ptr, x_ptr, d_ptr, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (N <= 512 && K >= 2048) {
            dense_bf16_splitk_swpipe_k<4, MAX_T, EXACT_T><<<dim3(N), dim3(32, 4, 1), 0, stream>>>(
                w_ptr, x_ptr, d_ptr, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
        } else {
            dense_bf16_4w_swpipe_k<MAX_T, EXACT_T><<<dim3((N + 3) / 4), dim3(32, 4, 1), 0, stream>>>(
                w_ptr, x_ptr, d_ptr, K, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
        }
    }
}

static bool dense_fp_supported(int dev, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_gfx1151_swpipe_enabled()) {
        return false;
    }
    if (!tensor_is_local_gpu(dev, src0) || !tensor_is_local_gpu(dev, src1) || !tensor_is_local_gpu(dev, dst)) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t T = src1->ne[1];
    if (K < 256 || (K % 256) != 0 || N < 16 || T < 1 || T > 8) {
        return false;
    }
    const size_t ts0 = ggml_type_size(src0->type);
    if (src0->nb[0] != ts0 || src0->nb[1] != (size_t) K * ts0 || (src0->nb[1] & 15U) != 0U) {
        return false;
    }
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] & 15U) != 0U || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(src0->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(src1->data) & 15U) != 0U)) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    return true;
}

template <bool APPLY_SILU, int MAX_T, bool EXACT_T>
static void dispatch_dense_k256_inline_t(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        int32_t T,
        cudaStream_t stream) {
    const int32_t N              = static_cast<int32_t>(src0->ne[1]);
    const size_t  row_bytes      = src0->nb[1];
    const size_t  stride_col_x   = src1->nb[1] / sizeof(float);
    const size_t  stride_col_dst = dst->nb[1] / sizeof(float);
    const dim3    grid(static_cast<unsigned>((N + 31) / 32), 1, 1);
    const dim3    block(32, 4, 1);
    const uint8_t * wp = static_cast<const uint8_t *>(src0->data);
    const float *   xp = static_cast<const float *>(src1->data);
    float *         dp = static_cast<float *>(dst->data);
    if (src0->type == GGML_TYPE_Q8_0) {
        dense_k256_inline_8r_swpipe_k<GGML_TYPE_Q8_0, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
            wp, xp, dp, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
    } else if (src0->type == GGML_TYPE_Q4_0) {
        dense_k256_inline_8r_swpipe_k<GGML_TYPE_Q4_0, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
            wp, xp, dp, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
    } else if (src0->type == GGML_TYPE_MXFP4) {
        dense_k256_inline_8r_swpipe_k<GGML_TYPE_MXFP4, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
            wp, xp, dp, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
    } else if (src0->type == GGML_TYPE_IQ4_NL) {
        dense_k256_inline_8r_swpipe_k<GGML_TYPE_IQ4_NL, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
            wp, xp, dp, N, T, row_bytes, stride_col_x, stride_col_dst, out_scale);
    }
}

template <bool APPLY_SILU, int MAX_T, bool EXACT_T>
static void dispatch_hc_up_pre_gated_t(
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        int32_t T,
        cudaStream_t stream) {
    const int32_t n_embd        = static_cast<int32_t>(xn_3d->ne[0]);
    const size_t  row_bytes     = w_up->nb[1];
    const size_t  stride_col_lo = lo_in->nb[1] / sizeof(float);
    const size_t  sx1           = xn_3d->nb[1] / sizeof(float);
    const size_t  sx2           = xn_3d->nb[2] / sizeof(float);
    const size_t  sd1           = dst->nb[1] / sizeof(float);
    const dim3    block(32, 4, 1);
    const uint8_t * wp = static_cast<const uint8_t *>(w_up->data);
    const float *   lp = static_cast<const float *>(lo_in->data);
    const float *   xp = static_cast<const float *>(xn_3d->data);
    float *         dp = static_cast<float *>(dst->data);
    if constexpr (MAX_T == 1) {
        const dim3 grid(static_cast<unsigned>((n_embd + 3) / 4), 1, 1);
        if (w_up->type == GGML_TYPE_Q8_0) {
            hc_up_pre_gated_swpipe_k<GGML_TYPE_Q8_0, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        } else if (w_up->type == GGML_TYPE_Q4_0) {
            hc_up_pre_gated_swpipe_k<GGML_TYPE_Q4_0, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        } else if (w_up->type == GGML_TYPE_MXFP4) {
            hc_up_pre_gated_swpipe_k<GGML_TYPE_MXFP4, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        } else if (w_up->type == GGML_TYPE_IQ4_NL) {
            hc_up_pre_gated_swpipe_k<GGML_TYPE_IQ4_NL, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        }
    } else {
        const dim3 grid(static_cast<unsigned>((n_embd + 7) / 8), 1, 1);
        if (w_up->type == GGML_TYPE_Q8_0) {
            hc_up_pre_gated_lds_swpipe_k<GGML_TYPE_Q8_0, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        } else if (w_up->type == GGML_TYPE_Q4_0) {
            hc_up_pre_gated_lds_swpipe_k<GGML_TYPE_Q4_0, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        } else if (w_up->type == GGML_TYPE_MXFP4) {
            hc_up_pre_gated_lds_swpipe_k<GGML_TYPE_MXFP4, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        } else if (w_up->type == GGML_TYPE_IQ4_NL) {
            hc_up_pre_gated_lds_swpipe_k<GGML_TYPE_IQ4_NL, APPLY_SILU, MAX_T, EXACT_T><<<grid, block, 0, stream>>>(
                wp, lp, xp, dp, n_embd, T, row_bytes, stride_col_lo, sx1, sx2, sd1, scale);
        }
    }
}

static size_t dense_type_req_align(ggml_type t) {
    if (t == GGML_TYPE_Q5_K)  return 16;
    if (t == GGML_TYPE_MXFP4) return 1;
    return 2;
}

static bool dense_common_supported(int dev, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, bool has_extra_fusion) {
    if (!ggml_cuda_gfx1151_swpipe_enabled()) {
        return false;
    }
    if (!tensor_is_local_gpu(dev, src0) || !tensor_is_local_gpu(dev, src1) || !tensor_is_local_gpu(dev, dst)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K &&
        src0->type != GGML_TYPE_MXFP4 && src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_IQ4_NL) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t T = src1->ne[1];
    const int64_t max_t = (!has_extra_fusion && src0->type == GGML_TYPE_Q8_0) ? 6 : 8;
    if (K < 256 || K % 256 != 0 || T < 1 || T > max_t) {
        return false;
    }
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t bs0 = ggml_blck_size(src0->type);
    if (src0->nb[0] != ts0 || src0->nb[1] != (size_t)(K / bs0) * ts0) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const size_t req_align = dense_type_req_align(src0->type);
    if ((reinterpret_cast<uintptr_t>(src0->data) % req_align) != 0) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    return true;
}

template <int MAX_T, bool EXACT_T>
static void launch_moe_gu_and_down_t(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const uint8_t * hot_arena,
        const int16_t * hot_slots,
        const block_q8_1 * y_q8_1,
        const MoeDedupTable * d_tab,
        ggml_tensor * glu_f32_tensor,
        const ggml_tensor * w_down,
        ggml_tensor * down_tensor,
        ggml_tensor * dst_reduced,
        int32_t T,
        int32_t n_exp_used,
        cudaStream_t stream) {
    const int32_t K       = static_cast<int32_t>(w_up->ne[0]);
    const int32_t N_inter = static_cast<int32_t>(w_up->ne[1]);
    const int32_t max_u   = n_exp_used * T;

    ggml_cuda_pool_alloc<float>      glu_dedup_f32;
    ggml_cuda_pool_alloc<block_q8_1> glu_dedup_q8_1;
    if (w_down) {
        glu_dedup_f32.alloc(ctx.pool(), (size_t) max_u * MAX_T * N_inter);
        glu_dedup_q8_1.alloc(ctx.pool(), (size_t) max_u * MAX_T * (N_inter / 32));
    }

    float * glu_f32_ptr = glu_f32_tensor ? static_cast<float *>(glu_f32_tensor->data) : nullptr;
    const size_t stride_ch_glu  = glu_f32_tensor ? (glu_f32_tensor->nb[1] / sizeof(float)) : 0;
    const size_t stride_col_glu = glu_f32_tensor ? (glu_f32_tensor->nb[2] / sizeof(float)) : 0;

    const uint8_t * down_pf_ptr = w_down ? static_cast<const uint8_t *>(w_down->data) : nullptr;
    const size_t    down_exp_b  = w_down ? w_down->nb[2] : 0;

    const dim3 gu_grid((N_inter + 3) / 4, max_u, 1);
    const dim3 gu_block(32, 4, 1);
    if (w_up->type == GGML_TYPE_Q4_K) {
        moe_gate_up_swiglu_4w_swpipe_k<GGML_TYPE_Q4_K, MAX_T, EXACT_T><<<gu_grid, gu_block, 0, stream>>>(
            static_cast<const uint8_t *>(w_gate->data), static_cast<const uint8_t *>(w_up->data),
            hot_arena, hot_slots, y_q8_1, d_tab, glu_dedup_f32.get(), glu_f32_ptr, down_pf_ptr, down_exp_b,
            K, N_inter, T, w_up->nb[1], w_up->nb[2], stride_ch_glu, stride_col_glu);
    } else if (w_up->type == GGML_TYPE_Q5_K) {
        moe_gate_up_swiglu_4w_swpipe_k<GGML_TYPE_Q5_K, MAX_T, EXACT_T><<<gu_grid, gu_block, 0, stream>>>(
            static_cast<const uint8_t *>(w_gate->data), static_cast<const uint8_t *>(w_up->data),
            hot_arena, hot_slots, y_q8_1, d_tab, glu_dedup_f32.get(), glu_f32_ptr, down_pf_ptr, down_exp_b,
            K, N_inter, T, w_up->nb[1], w_up->nb[2], stride_ch_glu, stride_col_glu);
    } else if (w_up->type == GGML_TYPE_IQ4_XS) {
        moe_gate_up_swiglu_4w_swpipe_k<GGML_TYPE_IQ4_XS, MAX_T, EXACT_T><<<gu_grid, gu_block, 0, stream>>>(
            static_cast<const uint8_t *>(w_gate->data), static_cast<const uint8_t *>(w_up->data),
            hot_arena, hot_slots, y_q8_1, d_tab, glu_dedup_f32.get(), glu_f32_ptr, down_pf_ptr, down_exp_b,
            K, N_inter, T, w_up->nb[1], w_up->nb[2], stride_ch_glu, stride_col_glu);
    }

    if (!w_down) {
        return;
    }

    const dim3 q_grid((N_inter / 32 + 7) / 8, max_u, 1);
    quantize_glu_dedup_k<MAX_T><<<q_grid, dim3(32, 8, 1), 0, stream>>>(
        glu_dedup_f32.get(), d_tab, glu_dedup_q8_1.get(), N_inter, T);

    const int32_t N_out = static_cast<int32_t>(w_down->ne[1]);
    ggml_cuda_pool_alloc<float> tmp_down;
    if (dst_reduced) {
        tmp_down.alloc(ctx.pool(), (size_t) max_u * MAX_T * N_out);
    }

    float * dst_unred_ptr = (!dst_reduced && down_tensor) ? static_cast<float *>(down_tensor->data) : nullptr;
    const size_t stride_ch_unred  = down_tensor ? (down_tensor->nb[1] / sizeof(float)) : 0;
    const size_t stride_col_unred = down_tensor ? (down_tensor->nb[2] / sizeof(float)) : 0;

    const dim3 down_grid((N_out + 7) / 8, max_u, 1);
    const dim3 down_block(32, 4, 1);

    if (w_down->type == GGML_TYPE_Q5_K) {
        moe_down_dedup_4w2r_swpipe_k<GGML_TYPE_Q5_K, MAX_T, EXACT_T><<<down_grid, down_block, 0, stream>>>(
            static_cast<const uint8_t *>(w_down->data), glu_dedup_q8_1.get(), d_tab, tmp_down.get(), dst_unred_ptr,
            N_inter, N_out, T, w_down->nb[1], w_down->nb[2], stride_ch_unred, stride_col_unred);
    } else if (w_down->type == GGML_TYPE_Q6_K) {
        moe_down_dedup_4w2r_swpipe_k<GGML_TYPE_Q6_K, MAX_T, EXACT_T><<<down_grid, down_block, 0, stream>>>(
            static_cast<const uint8_t *>(w_down->data), glu_dedup_q8_1.get(), d_tab, tmp_down.get(), dst_unred_ptr,
            N_inter, N_out, T, w_down->nb[1], w_down->nb[2], stride_ch_unred, stride_col_unred);
    } else if (w_down->type == GGML_TYPE_Q4_K) {
        moe_down_dedup_4w2r_swpipe_k<GGML_TYPE_Q4_K, MAX_T, EXACT_T><<<down_grid, down_block, 0, stream>>>(
            static_cast<const uint8_t *>(w_down->data), glu_dedup_q8_1.get(), d_tab, tmp_down.get(), dst_unred_ptr,
            N_inter, N_out, T, w_down->nb[1], w_down->nb[2], stride_ch_unred, stride_col_unred);
    }

    if (dst_reduced) {
        const size_t stride_col_red = dst_reduced->nb[1] / sizeof(float);
        const dim3 red_grid((N_out + 255) / 256, T, 1);
        moe_reduce_u_gl2_k<MAX_T><<<red_grid, dim3(256, 1, 1), 0, stream>>>(
            tmp_down.get(), d_tab, static_cast<float *>(dst_reduced->data), N_out, stride_col_red);
    }
}

} // namespace swpipe1151

void ggml_cuda_gfx1151_swpipe_ycache_invalidate(ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    swpipe1151::get_ycache(ctx).valid = false;
#else
    GGML_UNUSED(ctx);
#endif
}

uint64_t ggml_cuda_gfx1151_swpipe_ycache_gen(ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    return swpipe1151::get_ycache(ctx).gen;
#else
    GGML_UNUSED(ctx);
    return 0;
#endif
}

void ggml_cuda_gfx1151_swpipe_ycache_on_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!dst || !dst->data) {
        return;
    }
    auto & yc = swpipe1151::get_ycache(ctx);
    if (!yc.valid) {
        return;
    }
    if (ctx.curr_stream_no != 0) {
        yc.valid = false;
        return;
    }
    const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst->data);
    const uintptr_t d_hi = d_lo + ggml_nbytes(dst);
    if (d_lo < yc.src_hi && yc.src_lo < d_hi) {
        yc.valid = false;
    }
#else
    GGML_UNUSED_VARS(ctx, dst);
#endif
}

bool ggml_cuda_gfx1151_swpipe_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        const ggml_tensor * sigmoid_gate,
        bool apply_silu) {
#if defined(GGML_USE_HIP)
    cudaStream_t stream = ctx.stream();

    // Fast path 1: Native 4-Wave / Split-K=4 F32 & BF16 SW-Pipeline (zero Q8_1 quantize!)
    if (!apply_silu && sigmoid_gate == nullptr && swpipe1151::dense_fp_supported(ctx.device, src0, src1, dst)) {
        const int32_t T = static_cast<int32_t>(src1->ne[1]);
        if (T == 1) {
            swpipe1151::dispatch_dense_fp_swpipe_t<1, true>(src0, src1, dst, out_scale, T, stream);
        } else if (T == 2) {
            swpipe1151::dispatch_dense_fp_swpipe_t<2, true>(src0, src1, dst, out_scale, T, stream);
        } else if (T == 3) {
            swpipe1151::dispatch_dense_fp_swpipe_t<3, true>(src0, src1, dst, out_scale, T, stream);
        } else if (T == 4) {
            swpipe1151::dispatch_dense_fp_swpipe_t<4, true>(src0, src1, dst, out_scale, T, stream);
        } else {
            swpipe1151::dispatch_dense_fp_swpipe_t<8, false>(src0, src1, dst, out_scale, T, stream);
        }
        return true;
    }

    const bool has_extra = (out_scale != 1.0f || sigmoid_gate != nullptr || apply_silu);
    src0 = swpipe1151::resolve_decode_shadow(ctx.device, src0, stream);
    if (!swpipe1151::dense_common_supported(ctx.device, src0, src1, dst, has_extra)) {
        return false;
    }

    const int32_t K = static_cast<int32_t>(src0->ne[0]);
    const int32_t T = static_cast<int32_t>(src1->ne[1]);

    // Fast path 2: K=256 Register-Resident Inline Q8_1 + DP4A (optional SiLU, zero quantize_y!)
    if (K == 256 &&
        (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_0 ||
         src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_IQ4_NL) &&
        src1->type == GGML_TYPE_F32 &&
        sigmoid_gate == nullptr && src0->ne[1] > 512 &&
        ((reinterpret_cast<uintptr_t>(src1->data) & 15U) == 0U) &&
        ((src1->nb[1] & 15U) == 0U)) {
        if (apply_silu) {
            if (T == 1)      swpipe1151::dispatch_dense_k256_inline_t<true, 1, true>(src0, src1, dst, out_scale, T, stream);
            else if (T == 2) swpipe1151::dispatch_dense_k256_inline_t<true, 2, true>(src0, src1, dst, out_scale, T, stream);
            else if (T == 3) swpipe1151::dispatch_dense_k256_inline_t<true, 3, true>(src0, src1, dst, out_scale, T, stream);
            else if (T == 4) swpipe1151::dispatch_dense_k256_inline_t<true, 4, true>(src0, src1, dst, out_scale, T, stream);
            else             swpipe1151::dispatch_dense_k256_inline_t<true, 8, false>(src0, src1, dst, out_scale, T, stream);
        } else {
            if (T == 1)      swpipe1151::dispatch_dense_k256_inline_t<false, 1, true>(src0, src1, dst, out_scale, T, stream);
            else if (T == 2) swpipe1151::dispatch_dense_k256_inline_t<false, 2, true>(src0, src1, dst, out_scale, T, stream);
            else if (T == 3) swpipe1151::dispatch_dense_k256_inline_t<false, 3, true>(src0, src1, dst, out_scale, T, stream);
            else if (T == 4) swpipe1151::dispatch_dense_k256_inline_t<false, 4, true>(src0, src1, dst, out_scale, T, stream);
            else             swpipe1151::dispatch_dense_k256_inline_t<false, 8, false>(src0, src1, dst, out_scale, T, stream);
        }
        return true;
    }
    if (apply_silu) {
        return false;
    }

    if (sigmoid_gate) {
        if (sigmoid_gate->type != GGML_TYPE_F32 ||
            sigmoid_gate->ne[0] != src1->ne[0] || sigmoid_gate->ne[1] != src1->ne[1] ||
            sigmoid_gate->ne[2] != 1 || sigmoid_gate->ne[3] != 1 ||
            sigmoid_gate->nb[0] != sizeof(float)) {
            return false;
        }
    }

    const size_t  nblk_need    = (size_t) T * (K / 32);
    const size_t  ts_src1      = ggml_type_size(src1->type);
    const int64_t stride_col_x = src1->nb[1] / ts_src1;

    ggml_cuda_pool_alloc<block_q8_1> y_pool;
    block_q8_1 * y_ptr = nullptr;
    if (sigmoid_gate == nullptr && ctx.curr_stream_no == 0) {
        auto & yc = swpipe1151::get_ycache(ctx);
        const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src1->data);
        if (yc.valid && yc.d_buf != nullptr && yc.device == ctx.device &&
            yc.src_lo == s_lo && yc.src_type == src1->type &&
            yc.K == K && yc.T == T && yc.stride_col_x == stride_col_x) {
            y_ptr = yc.d_buf;
        } else if (block_q8_1 * cbuf = swpipe1151::ensure_ycache_buf(yc, ctx.device, nblk_need, stream)) {
            y_ptr = cbuf;
            swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, stream);
            yc.valid        = true;
            yc.gen++;
            yc.src_lo       = s_lo;
            yc.src_hi       = s_lo + std::max<size_t>(ggml_nbytes(src1), (size_t) T * src1->nb[1]);
            yc.src_type     = src1->type;
            yc.K            = K;
            yc.T            = T;
            yc.stride_col_x = stride_col_x;
        }
    }
    if (y_ptr == nullptr) {
        y_pool.alloc(ctx.pool(), nblk_need);
        y_ptr = y_pool.get();
        swpipe1151::launch_quantize_y_and_dedup(src1, sigmoid_gate, y_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, stream);
    }

    if (T == 1) {
        swpipe1151::dispatch_dense_swpipe_t<false, 1, true>(src0, nullptr, y_ptr, dst, out_scale, T, stream);
    } else if (T == 2) {
        swpipe1151::dispatch_dense_swpipe_t<false, 2, true>(src0, nullptr, y_ptr, dst, out_scale, T, stream);
    } else if (T == 3) {
        swpipe1151::dispatch_dense_swpipe_t<false, 3, true>(src0, nullptr, y_ptr, dst, out_scale, T, stream);
    } else if (T == 4) {
        swpipe1151::dispatch_dense_swpipe_t<false, 4, true>(src0, nullptr, y_ptr, dst, out_scale, T, stream);
    } else if (T == 8) {
        swpipe1151::dispatch_dense_swpipe_t<false, 8, true>(src0, nullptr, y_ptr, dst, out_scale, T, stream);
    } else {
        swpipe1151::dispatch_dense_swpipe_t<false, 8, false>(src0, nullptr, y_ptr, dst, out_scale, T, stream);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, out_scale, sigmoid_gate, apply_silu);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_gdn_decay_gate(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha,
        const ggml_tensor * dt_bias,
        const ggml_tensor * ssm_a,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled()) {
        return false;
    }
    if (!swpipe1151::tensor_is_local_gpu(ctx.device, alpha) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, dt_bias) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, ssm_a) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, dst)) {
        return false;
    }
    if (alpha->type != GGML_TYPE_F32 || dt_bias->type != GGML_TYPE_F32 ||
        ssm_a->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (alpha->ne[3] != 1 || alpha->nb[0] != sizeof(float) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(dt_bias) || !ggml_is_contiguous(ssm_a) ||
        !ggml_are_same_shape(alpha, dst)) {
        return false;
    }
    const int64_t ne0 = alpha->ne[0];
    if (dt_bias->ne[0] != ne0 || dt_bias->ne[1] != 1 || dt_bias->ne[2] != 1 || dt_bias->ne[3] != 1 ||
        ssm_a->ne[0] != ne0 || ssm_a->ne[1] != 1 || ssm_a->ne[2] != 1 || ssm_a->ne[3] != 1) {
        return false;
    }
    const int64_t total = ggml_nelements(dst);
    if (total <= 0 || total > INT32_MAX) {
        return false;
    }
    const dim3 grid(static_cast<unsigned>((total + 255) / 256), 1, 1);
    swpipe1151::gdn_add_softplus_mul_k<<<grid, 256, 0, ctx.stream()>>>(
        static_cast<const uint8_t *>(alpha->data), alpha->nb[1], alpha->nb[2],
        static_cast<const float *>(dt_bias->data),
        static_cast<const float *>(ssm_a->data),
        static_cast<float *>(dst->data),
        static_cast<int32_t>(ne0), static_cast<int32_t>(alpha->ne[1]), static_cast<int32_t>(total));
    return true;
#else
    GGML_UNUSED_VARS(ctx, alpha, dt_bias, ssm_a, dst);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_shexp_gate_mul_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * shexp_out,
        const ggml_tensor * moe_out,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled()) {
        return false;
    }
    if (!swpipe1151::tensor_is_local_gpu(ctx.device, gate_w) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, x) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, shexp_out) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, moe_out) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, dst)) {
        return false;
    }
    if (gate_w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        shexp_out->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = gate_w->ne[0];
    const int64_t T = x->ne[1];
    if (gate_w->ne[1] != 1 || gate_w->ne[2] != 1 || gate_w->ne[3] != 1 ||
        x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 ||
        shexp_out->ne[0] != K || shexp_out->ne[1] != T || shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
        moe_out->ne[0] != K || moe_out->ne[1] != T || moe_out->ne[2] != 1 || moe_out->ne[3] != 1 ||
        dst->ne[0] != K || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (K < 64 || (K % 4) != 0 || T < 1 || T > 8) {
        return false;
    }
    if (gate_w->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) ||
        shexp_out->nb[0] != sizeof(float) || moe_out->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (x->nb[1] & 15U) != 0U || (shexp_out->nb[1] & 15U) != 0U ||
        (moe_out->nb[1] & 15U) != 0U || (dst->nb[1] & 15U) != 0U ||
        ((reinterpret_cast<uintptr_t>(gate_w->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(x->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(shexp_out->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(moe_out->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(dst->data) & 15U) != 0U)) {
        return false;
    }
    const int32_t K4         = static_cast<int32_t>(K >> 2);
    const size_t  stride_x4  = x->nb[1] >> 4;
    const size_t  stride_sh4 = shexp_out->nb[1] >> 4;
    const size_t  stride_m4  = moe_out->nb[1] >> 4;
    const size_t  stride_d4  = dst->nb[1] >> 4;
    cudaStream_t  stream     = ctx.stream();

    if (T == 1) {
        swpipe1151::shexp_gate_mul_add_k<1, true><<<1, 256, 0, stream>>>(
            static_cast<const float *>(gate_w->data), static_cast<const float *>(x->data),
            static_cast<const float *>(shexp_out->data), static_cast<const float *>(moe_out->data),
            static_cast<float *>(dst->data), K4, 1, stride_x4, stride_sh4, stride_m4, stride_d4);
    } else if (T == 2) {
        swpipe1151::shexp_gate_mul_add_k<2, true><<<1, 256, 0, stream>>>(
            static_cast<const float *>(gate_w->data), static_cast<const float *>(x->data),
            static_cast<const float *>(shexp_out->data), static_cast<const float *>(moe_out->data),
            static_cast<float *>(dst->data), K4, 2, stride_x4, stride_sh4, stride_m4, stride_d4);
    } else if (T == 3) {
        swpipe1151::shexp_gate_mul_add_k<3, true><<<1, 256, 0, stream>>>(
            static_cast<const float *>(gate_w->data), static_cast<const float *>(x->data),
            static_cast<const float *>(shexp_out->data), static_cast<const float *>(moe_out->data),
            static_cast<float *>(dst->data), K4, 3, stride_x4, stride_sh4, stride_m4, stride_d4);
    } else if (T == 4) {
        swpipe1151::shexp_gate_mul_add_k<4, true><<<1, 256, 0, stream>>>(
            static_cast<const float *>(gate_w->data), static_cast<const float *>(x->data),
            static_cast<const float *>(shexp_out->data), static_cast<const float *>(moe_out->data),
            static_cast<float *>(dst->data), K4, 4, stride_x4, stride_sh4, stride_m4, stride_d4);
    } else {
        swpipe1151::shexp_gate_mul_add_k<8, false><<<1, 256, 0, stream>>>(
            static_cast<const float *>(gate_w->data), static_cast<const float *>(x->data),
            static_cast<const float *>(shexp_out->data), static_cast<const float *>(moe_out->data),
            static_cast<float *>(dst->data), K4, static_cast<int32_t>(T), stride_x4, stride_sh4, stride_m4, stride_d4);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, gate_w, x, shexp_out, moe_out, dst);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_rms_norm_mul_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_node,
        ggml_tensor * mul_node,
        int32_t next_k,
        int32_t next_t) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled() || ctx.curr_stream_no != 0) {
        return false;
    }
    const ggml_tensor * x = rms_node->src[0];
    const ggml_tensor * w = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];
    if (!x || !w || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul_node)) {
        return false;
    }
    const int64_t ne0    = x->ne[0];
    const int64_t n_rows = ggml_nrows(x);
    if (ne0 < 256 || (ne0 % 256) != 0 || w->ne[0] != ne0 || w->ne[2] != 1 || w->ne[3] != 1 ||
        (n_rows % w->ne[1]) != 0 || (int64_t) next_k * next_t != n_rows * ne0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(w->data) & 15U) != 0U) ||
        ((reinterpret_cast<uintptr_t>(mul_node->data) & 15U) != 0U)) {
        return false;
    }
    const size_t nblk_need = (size_t) next_t * (next_k / 32);
    auto & yc = swpipe1151::get_ycache(ctx);
    block_q8_1 * cbuf = swpipe1151::ensure_ycache_buf(yc, ctx.device, nblk_need, ctx.stream());
    if (cbuf == nullptr) {
        return false;
    }
    float eps = 0.0f;
    std::memcpy(&eps, rms_node->op_params, sizeof(float));

    if (ne0 == 2048) {
        swpipe1151::rms_norm_mul_q8_1_2048_k<<<dim3(static_cast<unsigned>(n_rows)), dim3(512), 0, ctx.stream()>>>(
            static_cast<const float *>(x->data),
            static_cast<const float *>(w->data),
            static_cast<float *>(mul_node->data),
            cbuf,
            static_cast<int32_t>(w->ne[1]),
            eps);
    } else {
        swpipe1151::rms_norm_mul_q8_1_k<<<dim3(static_cast<unsigned>(n_rows)), dim3(256), 0, ctx.stream()>>>(
            static_cast<const float *>(x->data),
            static_cast<const float *>(w->data),
            static_cast<float *>(mul_node->data),
            cbuf,
            static_cast<int32_t>(ne0),
            static_cast<int32_t>(w->ne[1]),
            eps);
    }

    yc.valid        = true;
    yc.gen++;
    yc.src_lo       = reinterpret_cast<uintptr_t>(mul_node->data);
    yc.src_hi       = yc.src_lo + ggml_nbytes(mul_node);
    yc.src_type     = GGML_TYPE_F32;
    yc.K            = next_k;
    yc.T            = next_t;
    yc.stride_col_x = next_k;
    return true;
#else
    GGML_UNUSED_VARS(ctx, rms_node, mul_node, next_k, next_t);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_dsv4_hc_post_rms_norm_q8_1(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst_post,
        const ggml_tensor * rms_node,
        const ggml_tensor * w_norm,
        ggml_tensor * dst_norm,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled() || ctx.curr_stream_no != 0) {
        return false;
    }
    const ggml_tensor * x        = dst_post->src[0];
    const ggml_tensor * residual = dst_post->src[1];
    const ggml_tensor * comb     = dst_post->src[3];
    if (comb != nullptr) {
        return false;
    }
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst_post->src[2];
    if (!x || !residual || !post || !rms_node || !w_norm || !dst_norm) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        w_norm->type != GGML_TYPE_F32 || dst_post->type != GGML_TYPE_F32 || dst_norm->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    if (n_embd != 2048 || hc != 4 || n_tokens < 1 || n_tokens > 8) {
        return false;
    }
    if (dst_post->ne[0] != n_embd || dst_post->ne[1] != hc || dst_post->ne[2] != n_tokens ||
        dst_norm->ne[0] != n_embd || dst_norm->ne[1] != hc || dst_norm->ne[2] != n_tokens ||
        w_norm->ne[0] != n_embd || (w_norm->ne[1] != 1 && w_norm->ne[1] != hc) ||
        w_norm->ne[2] != 1 || w_norm->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(dst_norm)) {
        return false;
    }
    const bool w_has_hc = (w_norm->ne[1] == hc);
    const int64_t sx0  = x->nb[0] / sizeof(float),        sx1  = x->nb[1] / sizeof(float);
    const int64_t sr0  = residual->nb[0] / sizeof(float), sr1  = residual->nb[1] / sizeof(float), sr2  = residual->nb[2] / sizeof(float);
    const int64_t sp0  = post->nb[0] / sizeof(float),     sp1  = post->nb[1] / sizeof(float);
    const int64_t sw0  = w_norm->nb[0] / sizeof(float),   sw1  = w_norm->nb[1] / sizeof(float);
    const int64_t sdp0 = dst_post->nb[0] / sizeof(float), sdp1 = dst_post->nb[1] / sizeof(float), sdp2 = dst_post->nb[2] / sizeof(float);
    const int64_t sdn0 = dst_norm->nb[0] / sizeof(float), sdn1 = dst_norm->nb[1] / sizeof(float), sdn2 = dst_norm->nb[2] / sizeof(float);
    if (sx0 != 1 || sr0 != 1 || sw0 != 1 || sdp0 != 1 || sdn0 != 1 ||
        (sx1 & 3) != 0 || (sr1 & 3) != 0 || (sr2 & 3) != 0 || (w_has_hc && (sw1 & 3) != 0) ||
        (sdp1 & 3) != 0 || (sdp2 & 3) != 0 || (sdn1 & 3) != 0 || (sdn2 & 3) != 0 ||
        ((uintptr_t) x->data & 15U) != 0U || ((uintptr_t) residual->data & 15U) != 0U ||
        ((uintptr_t) w_norm->data & 15U) != 0U || ((uintptr_t) dst_post->data & 15U) != 0U ||
        ((uintptr_t) dst_norm->data & 15U) != 0U) {
        return false;
    }

    const int32_t next_k = 8192;
    const int32_t next_t = static_cast<int32_t>(n_tokens);
    const size_t  nblk_need = (size_t) next_t * (next_k / 32);
    auto & yc = swpipe1151::get_ycache(ctx);
    block_q8_1 * cbuf = swpipe1151::ensure_ycache_buf(yc, ctx.device, nblk_need, ctx.stream());
    if (cbuf == nullptr) {
        return false;
    }

    const float gate_in  = (gated && gate_scale_in->op == GGML_OP_SCALE) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    float eps = 0.0f;
    std::memcpy(&eps, rms_node->op_params, sizeof(float));

    auto k = gated
        ? (w_has_hc ? swpipe1151::dsv4_hc_post_rms_norm_q8_1_2048_k<true,  true>
                    : swpipe1151::dsv4_hc_post_rms_norm_q8_1_2048_k<true,  false>)
        : (w_has_hc ? swpipe1151::dsv4_hc_post_rms_norm_q8_1_2048_k<false, true>
                    : swpipe1151::dsv4_hc_post_rms_norm_q8_1_2048_k<false, false>);
    k<<<dim3(4, static_cast<unsigned>(n_tokens), 1), dim3(512), 0, ctx.stream()>>>(
        reinterpret_cast<const float4 *>(x->data),
        reinterpret_cast<const float4 *>(residual->data),
        static_cast<const float *>(post->data),
        reinterpret_cast<const float4 *>(w_norm->data),
        reinterpret_cast<float4 *>(dst_post->data),
        reinterpret_cast<float4 *>(dst_norm->data),
        cbuf,
        sx1 >> 2, sr1 >> 2, sr2 >> 2,
        sp0, sp1, w_has_hc ? (sw1 >> 2) : 0,
        sdp1 >> 2, sdp2 >> 2, sdn1 >> 2, sdn2 >> 2,
        gate_in, gate_out, eps);

    yc.valid        = true;
    yc.gen++;
    yc.src_lo       = reinterpret_cast<uintptr_t>(dst_norm->data);
    yc.src_hi       = yc.src_lo + ggml_nbytes(dst_norm);
    yc.src_type     = GGML_TYPE_F32;
    yc.K            = next_k;
    yc.T            = next_t;
    yc.stride_col_x = next_k;
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst_post, rms_node, w_norm, dst_norm, gate_scale_in, gate_scale_out);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_mul_mat_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled() || !src0 || !src1 || !ids || !dst) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    src0 = swpipe1151::resolve_decode_shadow(ctx.device, src0, stream);
    if (src0->type != GGML_TYPE_MXFP4 && src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_IQ4_NL) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t T     = src1->ne[1];
    const int64_t n_ids = ids->ne[0];
    if (K < 512 || (K % 512) != 0 || T < 1 || T > 4 || n_ids <= 0 || src1->ne[0] != K || dst->ne[0] != n_ids) {
        return false;
    }
    if (!swpipe1151::tensor_is_local_gpu(ctx.device, src0) || !swpipe1151::tensor_is_local_gpu(ctx.device, src1) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, ids)  || !swpipe1151::tensor_is_local_gpu(ctx.device, dst)) {
        return false;
    }
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t bs0 = ggml_blck_size(src0->type);
    if (src0->nb[0] != ts0 || src0->nb[1] != (size_t)(K / bs0) * ts0 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }

    const int32_t Ki = static_cast<int32_t>(K);
    const int32_t Ti = static_cast<int32_t>(T);
    const size_t  nblk_need    = (size_t) Ti * (Ki / 32);
    const int64_t stride_col_x = src1->nb[1] / sizeof(float);

    ggml_cuda_pool_alloc<block_q8_1> y_pool;
    block_q8_1 * y_ptr = nullptr;
    if (ctx.curr_stream_no == 0) {
        auto & yc = swpipe1151::get_ycache(ctx);
        const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src1->data);
        if (yc.valid && yc.src_lo == s_lo && yc.src_type == src1->type &&
            yc.K == Ki && yc.T == Ti && yc.stride_col_x == stride_col_x) {
            y_ptr = yc.d_buf;
        } else if (block_q8_1 * cbuf = swpipe1151::ensure_ycache_buf(yc, ctx.device, nblk_need, stream)) {
            y_ptr = cbuf;
            swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, Ti, stream);
            yc.valid        = true;
            yc.gen++;
            yc.src_lo       = s_lo;
            yc.src_hi       = s_lo + std::max<size_t>(ggml_nbytes(src1), (size_t) Ti * src1->nb[1]);
            yc.src_type     = src1->type;
            yc.K            = Ki;
            yc.T            = Ti;
            yc.stride_col_x = stride_col_x;
        }
    }
    if (y_ptr == nullptr) {
        y_pool.alloc(ctx.pool(), nblk_need);
        y_ptr = y_pool.get();
        swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, Ti, stream);
    }

    const dim3 grid(static_cast<unsigned>((n_ids + 3) / 4), 1, 1);
    const dim3 block(32, 4, 1);
    const uint8_t * u_ptr = static_cast<const uint8_t *>(src0->data);
    const int32_t * id_ptr = static_cast<const int32_t *>(ids->data);
    float * d_ptr = static_cast<float *>(dst->data);
    const size_t row_bytes = src0->nb[1];
    const size_t stride_col_dst = dst->nb[1] / sizeof(float);

    auto launch_type = [&](auto tag_type) {
        constexpr ggml_type QT = decltype(tag_type)::value;
        if (Ti == 1) {
            swpipe1151::dense_q4_rows_4w_swpipe_k<QT, 2, 1, true><<<grid, block, 0, stream>>>(
                u_ptr, y_ptr, id_ptr, d_ptr, Ki, static_cast<int32_t>(n_ids), 1, row_bytes, stride_col_dst);
        } else if (Ti == 2) {
            swpipe1151::dense_q4_rows_4w_swpipe_k<QT, 2, 2, true><<<grid, block, 0, stream>>>(
                u_ptr, y_ptr, id_ptr, d_ptr, Ki, static_cast<int32_t>(n_ids), 2, row_bytes, stride_col_dst);
        } else if (Ti == 3) {
            swpipe1151::dense_q4_rows_4w_swpipe_k<QT, 2, 3, true><<<grid, block, 0, stream>>>(
                u_ptr, y_ptr, id_ptr, d_ptr, Ki, static_cast<int32_t>(n_ids), 3, row_bytes, stride_col_dst);
        } else {
            swpipe1151::dense_q4_rows_4w_swpipe_k<QT, 2, 4, true><<<grid, block, 0, stream>>>(
                u_ptr, y_ptr, id_ptr, d_ptr, Ki, static_cast<int32_t>(n_ids), 4, row_bytes, stride_col_dst);
        }
    };
    if (src0->type == GGML_TYPE_MXFP4) {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
    } else if (src0->type == GGML_TYPE_Q4_0) {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_Q4_0>{});
    } else {
        launch_type(std::integral_constant<ggml_type, GGML_TYPE_IQ4_NL>{});
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        bool apply_silu_in) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled()) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    w_up = swpipe1151::resolve_decode_shadow(ctx.device, w_up, stream);
    if (!swpipe1151::tensor_is_local_gpu(ctx.device, w_up) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, lo_in) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, xn_3d) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, dst)) {
        return false;
    }
    if (w_up->type != GGML_TYPE_Q8_0 && w_up->type != GGML_TYPE_Q4_0 &&
        w_up->type != GGML_TYPE_MXFP4 && w_up->type != GGML_TYPE_IQ4_NL) {
        return false;
    }
    if (lo_in->type != GGML_TYPE_F32 || xn_3d->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K      = w_up->ne[0];
    const int64_t n_embd = xn_3d->ne[0];
    const int64_t hc     = xn_3d->ne[1];
    const int64_t T      = xn_3d->ne[2];
    if (K != 256 || hc != 4 || w_up->ne[1] != 4 * n_embd || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        lo_in->ne[0] != 256 || lo_in->ne[1] != T || lo_in->ne[2] != 1 || lo_in->ne[3] != 1 ||
        xn_3d->ne[3] != 1 || dst->ne[0] != n_embd || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        T < 1 || T > 8 || n_embd < 64) {
        return false;
    }
    const size_t ts0 = ggml_type_size(w_up->type);
    const size_t bs0 = ggml_blck_size(w_up->type);
    if (w_up->nb[0] != ts0 || w_up->nb[1] != (size_t) (K / bs0) * ts0 ||
        lo_in->nb[0] != sizeof(float) || xn_3d->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (lo_in->nb[1] & 15U) != 0U || ((reinterpret_cast<uintptr_t>(lo_in->data) & 15U) != 0U) ||
        (xn_3d->nb[1] % sizeof(float)) != 0 || (xn_3d->nb[2] % sizeof(float)) != 0 ||
        (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const size_t req_align = swpipe1151::dense_type_req_align(w_up->type);
    if ((reinterpret_cast<uintptr_t>(w_up->data) % req_align) != 0) {
        return false;
    }
    if (w_up->buffer && ggml_backend_buffer_get_usage(w_up->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int32_t Ti    = static_cast<int32_t>(T);
    if (apply_silu_in) {
        if (Ti == 1)      swpipe1151::dispatch_hc_up_pre_gated_t<true, 1, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 2) swpipe1151::dispatch_hc_up_pre_gated_t<true, 2, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 3) swpipe1151::dispatch_hc_up_pre_gated_t<true, 3, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 4) swpipe1151::dispatch_hc_up_pre_gated_t<true, 4, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 8) swpipe1151::dispatch_hc_up_pre_gated_t<true, 8, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else              swpipe1151::dispatch_hc_up_pre_gated_t<true, 8, false>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
    } else {
        if (Ti == 1)      swpipe1151::dispatch_hc_up_pre_gated_t<false, 1, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 2) swpipe1151::dispatch_hc_up_pre_gated_t<false, 2, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 3) swpipe1151::dispatch_hc_up_pre_gated_t<false, 3, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 4) swpipe1151::dispatch_hc_up_pre_gated_t<false, 4, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else if (Ti == 8) swpipe1151::dispatch_hc_up_pre_gated_t<false, 8, true>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
        else              swpipe1151::dispatch_hc_up_pre_gated_t<false, 8, false>(w_up, lo_in, xn_3d, dst, scale, Ti, stream);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_up, lo_in, xn_3d, dst, scale, apply_silu_in);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    cudaStream_t stream = ctx.stream();
    {
        const ggml_tensor * sh_up   = swpipe1151::resolve_decode_shadow(ctx.device, src0_up,   stream);
        const ggml_tensor * sh_gate = swpipe1151::resolve_decode_shadow(ctx.device, src0_gate, stream);
        if (sh_up->type == sh_gate->type) {
            src0_up   = sh_up;
            src0_gate = sh_gate;
        }
    }
    if (!swpipe1151::dense_common_supported(ctx.device, src0_up, src1, dst, true) ||
        !swpipe1151::tensor_is_local_gpu(ctx.device, src0_gate)) {
        return false;
    }
    if (src0_gate->type != src0_up->type || !ggml_are_same_shape(src0_up, src0_gate) || !ggml_are_same_stride(src0_up, src0_gate)) {
        return false;
    }
    const size_t req_align = swpipe1151::dense_type_req_align(src0_gate->type);
    if ((reinterpret_cast<uintptr_t>(src0_gate->data) % req_align) != 0) {
        return false;
    }
    if (src0_gate->buffer && ggml_backend_buffer_get_usage(src0_gate->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }

    const int32_t K = static_cast<int32_t>(src0_up->ne[0]);
    const int32_t T = static_cast<int32_t>(src1->ne[1]);

    const size_t  nblk_need    = (size_t) T * (K / 32);
    const size_t  ts_src1      = ggml_type_size(src1->type);
    const int64_t stride_col_x = src1->nb[1] / ts_src1;

    ggml_cuda_pool_alloc<block_q8_1> y_pool;
    block_q8_1 * y_ptr = nullptr;
    if (ctx.curr_stream_no == 0) {
        auto & yc = swpipe1151::get_ycache(ctx);
        const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src1->data);
        if (yc.valid && yc.d_buf != nullptr && yc.device == ctx.device &&
            yc.src_lo == s_lo && yc.src_type == src1->type &&
            yc.K == K && yc.T == T && yc.stride_col_x == stride_col_x) {
            y_ptr = yc.d_buf;
        } else if (block_q8_1 * cbuf = swpipe1151::ensure_ycache_buf(yc, ctx.device, nblk_need, stream)) {
            y_ptr = cbuf;
            swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, stream);
            yc.valid        = true;
            yc.gen++;
            yc.src_lo       = s_lo;
            yc.src_hi       = s_lo + std::max<size_t>(ggml_nbytes(src1), (size_t) T * src1->nb[1]);
            yc.src_type     = src1->type;
            yc.K            = K;
            yc.T            = T;
            yc.stride_col_x = stride_col_x;
        }
    }
    if (y_ptr == nullptr) {
        y_pool.alloc(ctx.pool(), nblk_need);
        y_ptr = y_pool.get();
        swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, stream);
    }

    if (T == 1) {
        swpipe1151::dispatch_dense_swpipe_t<true, 1, true>(src0_up, src0_gate, y_ptr, dst, 1.0f, T, stream);
    } else if (T == 2) {
        swpipe1151::dispatch_dense_swpipe_t<true, 2, true>(src0_up, src0_gate, y_ptr, dst, 1.0f, T, stream);
    } else if (T == 3) {
        swpipe1151::dispatch_dense_swpipe_t<true, 3, true>(src0_up, src0_gate, y_ptr, dst, 1.0f, T, stream);
    } else if (T == 4) {
        swpipe1151::dispatch_dense_swpipe_t<true, 4, true>(src0_up, src0_gate, y_ptr, dst, 1.0f, T, stream);
    } else if (T == 8) {
        swpipe1151::dispatch_dense_swpipe_t<true, 8, true>(src0_up, src0_gate, y_ptr, dst, 1.0f, T, stream);
    } else {
        swpipe1151::dispatch_dense_swpipe_t<true, 8, false>(src0_up, src0_gate, y_ptr, dst, 1.0f, T, stream);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0_up, src0_gate, src1, dst);
    return false;
#endif
}

static bool moe_gu_common_supported(
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * glu) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_swpipe_enabled()) {
        return false;
    }
    if (!w_up || !w_gate || !src1 || !ids || !glu) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    if (!swpipe1151::tensor_is_local_gpu(dev, w_up) || !swpipe1151::tensor_is_local_gpu(dev, w_gate) ||
        !swpipe1151::tensor_is_local_gpu(dev, src1) || !swpipe1151::tensor_is_local_gpu(dev, ids) ||
        !swpipe1151::tensor_is_local_gpu(dev, glu)) {
        return false;
    }
    if (w_up->type != w_gate->type || !ggml_are_same_shape(w_up, w_gate) || !ggml_are_same_stride(w_up, w_gate)) {
        return false;
    }
    if (w_up->type != GGML_TYPE_Q4_K && w_up->type != GGML_TYPE_Q5_K && w_up->type != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || ids->type != GGML_TYPE_I32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const int64_t K          = w_up->ne[0];
    const int64_t N_inter    = w_up->ne[1];
    const int64_t n_exp_used = ids->ne[0];
    const int64_t T          = ids->ne[1];

    if (K < 512 || K % 512 != 0 || N_inter < 32 || N_inter % 32 != 0) {
        return false;
    }
    if (src1->ne[1] != 1 || src1->ne[2] != T || src1->ne[3] != 1 || w_up->ne[3] != 1) {
        return false;
    }
    if (T < 1 || T > 8 || n_exp_used < 1 || n_exp_used > 16 || n_exp_used * T > 64) {
        return false;
    }
    const size_t ts0 = ggml_type_size(w_up->type);
    const size_t bs0 = ggml_blck_size(w_up->type);
    if (w_up->nb[0] != ts0 || w_up->nb[1] != (size_t)(K / bs0) * ts0) {
        return false;
    }
    if (src1->nb[0] != ggml_type_size(src1->type) || ids->nb[0] != sizeof(int32_t) || glu->nb[0] != sizeof(float)) {
        return false;
    }
    const size_t align_gu = (w_up->type == GGML_TYPE_IQ4_XS) ? 8 : 16;
    if ((reinterpret_cast<uintptr_t>(w_up->data) % align_gu) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate->data) % align_gu) != 0) {
        return false;
    }
    if ((w_up->buffer && ggml_backend_buffer_get_usage(w_up->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) ||
        (w_gate->buffer && ggml_backend_buffer_get_usage(w_gate->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(w_up, w_gate, src1, ids, glu);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_moe_glu_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * glu,
        const ggml_tensor * w_down,
        ggml_tensor * down,
        const ggml_tensor * weights,
        const ggml_tensor * expert_scale,
        ggml_tensor * dst_reduced) {
#if defined(GGML_USE_HIP)
    if (!moe_gu_common_supported(w_up, w_gate, src1, ids, glu)) {
        return false;
    }
    if (!w_down || !down || down->type != GGML_TYPE_F32 || down->nb[0] != sizeof(float)) {
        return false;
    }
    if (w_down->type != GGML_TYPE_Q5_K && w_down->type != GGML_TYPE_Q6_K && w_down->type != GGML_TYPE_Q4_K) {
        return false;
    }
    const int64_t N_inter = w_up->ne[1];
    if (w_down->ne[0] != N_inter || w_down->ne[2] != w_up->ne[2] || w_down->ne[3] != 1) {
        return false;
    }
    if (N_inter < 256 || N_inter % 256 != 0) {
        return false;
    }
    const size_t ts_d = ggml_type_size(w_down->type);
    const size_t bs_d = ggml_blck_size(w_down->type);
    if (w_down->nb[0] != ts_d || w_down->nb[1] != (size_t)(N_inter / bs_d) * ts_d) {
        return false;
    }
    const size_t align_d = (w_down->type == GGML_TYPE_Q6_K) ? 2 : 16;
    if ((reinterpret_cast<uintptr_t>(w_down->data) % align_d) != 0) {
        return false;
    }
    if (w_down->buffer && ggml_backend_buffer_get_usage(w_down->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (dst_reduced) {
        if (!weights || weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) ||
            dst_reduced->type != GGML_TYPE_F32 || dst_reduced->nb[0] != sizeof(float)) {
            return false;
        }
        if (expert_scale && (expert_scale->type != GGML_TYPE_F32 || ggml_nelements(expert_scale) != 1)) {
            return false;
        }
    }

    const int32_t K          = static_cast<int32_t>(w_up->ne[0]);
    const int32_t n_exp_used = static_cast<int32_t>(ids->ne[0]);
    const int32_t T          = static_cast<int32_t>(ids->ne[1]);

    cudaStream_t stream = ctx.stream();

    int layer_id = -1;
    if (std::strncmp(w_up->name, "blk.", 4) == 0 && std::strstr(w_up->name, ".ffn_up_exps") != nullptr) {
        layer_id = std::atoi(w_up->name + 4);
    }
    uint8_t * hot_arena = nullptr;
    const int16_t * hot_slots = swpipe1151::get_or_pack_hot_expert_layer(layer_id, w_up, w_gate, &hot_arena, stream);

    const size_t  nblk_need    = (size_t) T * (K / 32);
    const size_t  ts_src1      = ggml_type_size(src1->type);
    const int64_t stride_col_x = src1->nb[2] / ts_src1;

    ggml_cuda_pool_alloc<block_q8_1>                y_pool;
    ggml_cuda_pool_alloc<swpipe1151::MoeDedupTable> d_tab(ctx.pool(), 1);
    block_q8_1 * y_ptr = nullptr;
    if (ctx.curr_stream_no == 0) {
        auto & yc = swpipe1151::get_ycache(ctx);
        if (block_q8_1 * cbuf = swpipe1151::ensure_ycache_buf(yc, ctx.device, nblk_need, stream)) {
            y_ptr = cbuf;
            swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, d_tab.get(), ids, weights, expert_scale, hot_slots, T, stream);
            yc.valid        = true;
            yc.gen++;
            yc.src_lo       = reinterpret_cast<uintptr_t>(src1->data);
            yc.src_hi       = yc.src_lo + std::max<size_t>(ggml_nbytes(src1), (size_t) T * src1->nb[2]);
            yc.src_type     = src1->type;
            yc.K            = K;
            yc.T            = T;
            yc.stride_col_x = stride_col_x;
        }
    }
    if (y_ptr == nullptr) {
        y_pool.alloc(ctx.pool(), nblk_need);
        y_ptr = y_pool.get();
        swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_ptr, d_tab.get(), ids, weights, expert_scale, hot_slots, T, stream);
    }

    if (T == 1) {
        swpipe1151::launch_moe_gu_and_down_t<1, true>(
            ctx, w_up, w_gate, hot_arena, hot_slots, y_ptr, d_tab.get(), nullptr,
            w_down, down, dst_reduced, T, n_exp_used, stream);
    } else if (T == 2) {
        swpipe1151::launch_moe_gu_and_down_t<2, true>(
            ctx, w_up, w_gate, hot_arena, hot_slots, y_ptr, d_tab.get(), nullptr,
            w_down, down, dst_reduced, T, n_exp_used, stream);
    } else if (T == 3) {
        swpipe1151::launch_moe_gu_and_down_t<3, true>(
            ctx, w_up, w_gate, hot_arena, hot_slots, y_ptr, d_tab.get(), nullptr,
            w_down, down, dst_reduced, T, n_exp_used, stream);
    } else if (T == 4) {
        swpipe1151::launch_moe_gu_and_down_t<4, true>(
            ctx, w_up, w_gate, hot_arena, hot_slots, y_ptr, d_tab.get(), nullptr,
            w_down, down, dst_reduced, T, n_exp_used, stream);
    } else if (T == 8) {
        swpipe1151::launch_moe_gu_and_down_t<8, true>(
            ctx, w_up, w_gate, hot_arena, hot_slots, y_ptr, d_tab.get(), nullptr,
            w_down, down, dst_reduced, T, n_exp_used, stream);
    } else {
        swpipe1151::launch_moe_gu_and_down_t<8, false>(
            ctx, w_up, w_gate, hot_arena, hot_slots, y_ptr, d_tab.get(), nullptr,
            w_down, down, dst_reduced, T, n_exp_used, stream);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_up, w_gate, src1, ids, glu, w_down, down, weights, expert_scale, dst_reduced);
    return false;
#endif
}

bool ggml_cuda_gfx1151_swpipe_moe_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * glu) {
#if defined(GGML_USE_HIP)
    if (!moe_gu_common_supported(w_up, w_gate, src1, ids, glu)) {
        return false;
    }

    const int32_t K          = static_cast<int32_t>(w_up->ne[0]);
    const int32_t n_exp_used = static_cast<int32_t>(ids->ne[0]);
    const int32_t T          = static_cast<int32_t>(ids->ne[1]);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1>                y_q8_1(ctx.pool(), (size_t) T * (K / 32));
    ggml_cuda_pool_alloc<swpipe1151::MoeDedupTable> d_tab(ctx.pool(), 1);

    swpipe1151::launch_quantize_y_and_dedup(src1, nullptr, y_q8_1.get(), d_tab.get(), ids, nullptr, nullptr, nullptr, T, stream);

    if (T == 1) {
        swpipe1151::launch_moe_gu_and_down_t<1, true>(
            ctx, w_up, w_gate, nullptr, nullptr, y_q8_1.get(), d_tab.get(), glu,
            nullptr, nullptr, nullptr, T, n_exp_used, stream);
    } else if (T == 2) {
        swpipe1151::launch_moe_gu_and_down_t<2, true>(
            ctx, w_up, w_gate, nullptr, nullptr, y_q8_1.get(), d_tab.get(), glu,
            nullptr, nullptr, nullptr, T, n_exp_used, stream);
    } else if (T == 3) {
        swpipe1151::launch_moe_gu_and_down_t<3, true>(
            ctx, w_up, w_gate, nullptr, nullptr, y_q8_1.get(), d_tab.get(), glu,
            nullptr, nullptr, nullptr, T, n_exp_used, stream);
    } else if (T == 4) {
        swpipe1151::launch_moe_gu_and_down_t<4, true>(
            ctx, w_up, w_gate, nullptr, nullptr, y_q8_1.get(), d_tab.get(), glu,
            nullptr, nullptr, nullptr, T, n_exp_used, stream);
    } else {
        swpipe1151::launch_moe_gu_and_down_t<8, false>(
            ctx, w_up, w_gate, nullptr, nullptr, y_q8_1.get(), d_tab.get(), glu,
            nullptr, nullptr, nullptr, T, n_exp_used, stream);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_up, w_gate, src1, ids, glu);
    return false;
#endif
}

#endif // defined(GGML_USE_HIP)
