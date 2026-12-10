#include "wmma-gfx1151.cuh"
#include "xdna-prefill-qwen4.h"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "mmid.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_gfx1151_wmma_enabled() {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_WMMA");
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
#define GFX1151_WMMA_DEV 1
#else
#define GFX1151_WMMA_DEV 0
#endif

namespace wmma1151 {

enum ActMode {
    ACT_F32    = 0,
    ACT_BF16   = 1,
    ACT_SIGMUL = 2, // X[m, k] * sigmoid(G[m, k])
    ACT_SILU   = 3, // silu(X[m, k])
};

#if GFX1151_WMMA_DEV
typedef _Float16 h2_t  __attribute__((ext_vector_type(2)));
typedef _Float16 h16   __attribute__((ext_vector_type(16)));
typedef __bf16   hb16  __attribute__((ext_vector_type(16)));
typedef float    f8    __attribute__((ext_vector_type(8)));
typedef float    f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ h2_t u16_splat_h2(uint16_t bits) {
    const uint32_t u = (uint32_t) bits | ((uint32_t) bits << 16);
    return __builtin_bit_cast(h2_t, u);
}

static __device__ __forceinline__ h2_t f32_splat_h2(float v) {
    const _Float16 h = (_Float16) v;
    return h2_t{h, h};
}

static __device__ __forceinline__ uint32_t h2_to_u32(h2_t v) {
    return __builtin_bit_cast(uint32_t, v);
}

// IEEE-754 FP16 magic-bias 0x6400 (1024.0, ULP = 1.0 exact for all u in [0..1023]):
//   perm_sel = 0x05010500U -> half2(1024 + byte0, 1024 + byte1) in 1 v_perm_b32 cycle
//   perm_sel = 0x05030502U -> half2(1024 + byte2, 1024 + byte3) in 1 v_perm_b32 cycle
static __device__ __forceinline__ h2_t unpack_u8x2_biased_h2(uint32_t u, uint32_t perm_sel) {
    const uint32_t raw = __builtin_amdgcn_perm(0x64006400U, u, perm_sel);
    return __builtin_bit_cast(h2_t, raw);
}

static __device__ __forceinline__ h2_t pk_fma_h2(h2_t a, h2_t b, h2_t c) {
    return __builtin_elementwise_fma(a, b, c);
}

static __device__ __forceinline__ f8 wmma_f16(h16 a, h16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ f8 wmma_bf16(hb16 a, hb16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

static __device__ __forceinline__ h16 load_h16(const _Float16 * p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(h16, w);
}

static __device__ __forceinline__ hb16 load_hb16(const uint16_t * p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(hb16, w);
}

static __device__ __forceinline__ _Float16 f32_to_f16_sat(float x) {
    return (_Float16) (isnan(x) ? x : fminf(fmaxf(x, -65504.0f), 65504.0f));
}

static __device__ __forceinline__ uint32_t pack_f32x2_to_f16_u32(float a, float b) {
    const auto h2 = __builtin_amdgcn_cvt_pkrtz(a, b);
    return __builtin_bit_cast(uint32_t, h2);
}

static __device__ __forceinline__ uint32_t pack_f32x2_to_bf16_u32(float a, float b) {
    const uint32_t ua = __float_as_uint(a) + 0x8000U;
    const uint32_t ub = __float_as_uint(b) + 0x8000U;
    return __builtin_amdgcn_perm(ub, ua, 0x07060302U);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffU) <= 0x7f800000U) {
        u += 0x7fffU + ((u >> 16) & 1U);
    } else {
        u |= 0x00400000U;
    }
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t) b) << 16);
}

static __device__ __forceinline__ float fast_silu(float x) {
    return x * __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}

static __device__ __forceinline__ float fast_sigm(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return (float) v;
}

static __device__ __forceinline__ uint32_t ld32_align2(const uint8_t * p) {
    if (((uintptr_t) p & 3U) == 0U) {
        return *reinterpret_cast<const uint32_t *>(p);
    }
    const uint32_t lo = *reinterpret_cast<const uint16_t *>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t *>(p + 2);
    return lo | (hi << 16);
}

struct RawQ8_0 {
    uint32_t w[9];
};

// Full 64-weight pair of Q8_0 blocks (68 bytes = 17 uint32_t words when 4B-aligned)
struct RawQ8_0_Pair {
    uint32_t w[17];
};

static __device__ __forceinline__ RawQ8_0_Pair load_raw_q8_0_pair_aligned4(const uint8_t * row_ptr, int slab64) {
    const uint32_t * bp = reinterpret_cast<const uint32_t *>(row_ptr + (size_t) slab64 * 68);
    // Vectorized 128-bit global loads (AMDGPU global_load_b128 requires 4B alignment, which nb_w1 % 4 == 0 guarantees!)
    const uint4 v0 = *reinterpret_cast<const uint4 *>(bp +  0);
    const uint4 v1 = *reinterpret_cast<const uint4 *>(bp +  4);
    const uint4 v2 = *reinterpret_cast<const uint4 *>(bp +  8);
    const uint4 v3 = *reinterpret_cast<const uint4 *>(bp + 12);
    RawQ8_0_Pair r;
    r.w[ 0] = v0.x; r.w[ 1] = v0.y; r.w[ 2] = v0.z; r.w[ 3] = v0.w;
    r.w[ 4] = v1.x; r.w[ 5] = v1.y; r.w[ 6] = v1.z; r.w[ 7] = v1.w;
    r.w[ 8] = v2.x; r.w[ 9] = v2.y; r.w[10] = v2.z; r.w[11] = v2.w;
    r.w[12] = v3.x; r.w[13] = v3.y; r.w[14] = v3.z; r.w[15] = v3.w;
    r.w[16] = bp[16];
    return r;
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q8_0_pair_half(const RawQ8_0_Pair & r, _Float16 * dst32) {
    const h2_t d_h2    = u16_splat_h2((uint16_t) (HALF == 0 ? (r.w[0] & 0xFFFFU) : (r.w[8] >> 16)));
    const h2_t neg1152 = h2_t{(_Float16) -1152.0f, (_Float16) -1152.0f};
    if constexpr (HALF == 0) {
        // Direct unshifted byte extraction from r.w[0..8]: eliminates all 16 alignment shift/or ops!
        uint32_t u_prev = r.w[0] ^ 0x80808080U;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u_mid  = r.w[2 * i + 1] ^ 0x80808080U;
            const uint32_t u_next = r.w[2 * i + 2] ^ 0x80808080U;
            uint4 out;
            out.x = h2_to_u32((unpack_u8x2_biased_h2(u_prev, 0x05030502U) + neg1152) * d_h2);
            out.y = h2_to_u32((unpack_u8x2_biased_h2(u_mid,  0x05010500U) + neg1152) * d_h2);
            out.z = h2_to_u32((unpack_u8x2_biased_h2(u_mid,  0x05030502U) + neg1152) * d_h2);
            out.w = h2_to_u32((unpack_u8x2_biased_h2(u_next, 0x05010500U) + neg1152) * d_h2);
            *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
            u_prev = u_next;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u0 = r.w[9 + 2 * i + 0] ^ 0x80808080U;
            const uint32_t u1 = r.w[9 + 2 * i + 1] ^ 0x80808080U;
            uint4 out;
            out.x = h2_to_u32((unpack_u8x2_biased_h2(u0, 0x05010500U) + neg1152) * d_h2);
            out.y = h2_to_u32((unpack_u8x2_biased_h2(u0, 0x05030502U) + neg1152) * d_h2);
            out.z = h2_to_u32((unpack_u8x2_biased_h2(u1, 0x05010500U) + neg1152) * d_h2);
            out.w = h2_to_u32((unpack_u8x2_biased_h2(u1, 0x05030502U) + neg1152) * d_h2);
            *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
        }
    }
}

static __device__ __forceinline__ void store_lds_q8_0_pair(const RawQ8_0_Pair & r, _Float16 * dst64) {
    store_lds_q8_0_pair_half<0>(r, dst64);
    store_lds_q8_0_pair_half<1>(r, dst64 + 32);
}

static __device__ __forceinline__ RawQ8_0 load_raw_q8_0(const uint8_t * row_ptr, int k32) {
    const uint8_t * bp = row_ptr + (size_t) k32 * 34;
    RawQ8_0 r;
    if (((uintptr_t) bp & 3U) == 2U) {
        r.w[8] = *reinterpret_cast<const uint16_t *>(bp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r.w[i] = *reinterpret_cast<const uint32_t *>(bp + 2 + 4 * i);
        }
    } else {
        r.w[8] = *reinterpret_cast<const uint16_t *>(bp);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r.w[i] = ld32_align2(bp + 2 + 4 * i);
        }
    }
    return r;
}

static __device__ __forceinline__ void store_lds_q8_0(const RawQ8_0 & r, _Float16 * dst32) {
    const h2_t d_h2    = u16_splat_h2((uint16_t) r.w[8]);
    const h2_t neg1152 = h2_t{(_Float16) -1152.0f, (_Float16) -1152.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u0 = r.w[2 * i + 0] ^ 0x80808080U;
        const uint32_t u1 = r.w[2 * i + 1] ^ 0x80808080U;
        uint4 out;
        out.x = h2_to_u32((unpack_u8x2_biased_h2(u0, 0x05010500U) + neg1152) * d_h2);
        out.y = h2_to_u32((unpack_u8x2_biased_h2(u0, 0x05030502U) + neg1152) * d_h2);
        out.z = h2_to_u32((unpack_u8x2_biased_h2(u1, 0x05010500U) + neg1152) * d_h2);
        out.w = h2_to_u32((unpack_u8x2_biased_h2(u1, 0x05030502U) + neg1152) * d_h2);
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    }
}

struct RawQ5_K {
    uint32_t qs[8];
    uint32_t qh[8];
    uint32_t dm;
    uint32_t sc_ib;
};

static __device__ __forceinline__ RawQ5_K load_raw_q5_k(const uint8_t * row_ptr, int k32) {
    const int sb = k32 >> 3;
    const int ib = k32 & 7;
    const uint8_t * bp = row_ptr + (size_t) sb * 176;
    RawQ5_K r;
    const uint8_t * q = bp + 48 + 32 * (ib >> 1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.qs[i] = ld32_align2(q + 4 * i);
        r.qh[i] = ld32_align2(bp + 16 + 4 * i);
    }
    r.dm = ld32_align2(bp);
    const uint8_t * sc = bp + 4;
    uint32_t s = (ib < 4)
        ? ((uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8))
        : ((uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16));
    r.sc_ib = s | ((uint32_t) ib << 24);
    return r;
}

static __device__ __forceinline__ void store_lds_q5_k(const RawQ5_K & r, _Float16 * dst32) {
    const int ib = (int) (r.sc_ib >> 24);
    const int sh = 4 * (ib & 1);
    uint32_t sc, mn;
    if (ib < 4) {
        sc = r.sc_ib & 63U;
        mn = (r.sc_ib >> 8) & 63U;
    } else {
        sc = (r.sc_ib & 0xFU) | (((r.sc_ib >> 8) & 0xC0U) >> 2);
        mn = ((r.sc_ib >> 4) & 0xFU) | (((r.sc_ib >> 16) & 0xC0U) >> 2);
    }
    const h2_t d_h2    = f32_splat_h2(fp16_bits_to_f32((uint16_t) (r.dm & 0xFFFFU)) * (float) sc);
    const h2_t b_h2    = f32_splat_h2(-fp16_bits_to_f32((uint16_t) (r.dm >> 16)) * (float) mn);
    const h2_t neg1024 = h2_t{(_Float16) -1024.0f, (_Float16) -1024.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = (r.qs[2 * i + 0] >> sh) & 0x0F0F0F0FU;
        const uint32_t q1 = (r.qs[2 * i + 1] >> sh) & 0x0F0F0F0FU;
        const uint32_t h0 = ((r.qh[2 * i + 0] >> ib) & 0x01010101U) << 4;
        const uint32_t h1 = ((r.qh[2 * i + 1] >> ib) & 0x01010101U) << 4;
        const uint32_t v0 = q0 | h0;
        const uint32_t v1 = q1 | h1;
        uint4 out;
        out.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v0, 0x05010500U) + neg1024, d_h2, b_h2));
        out.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v0, 0x05030502U) + neg1024, d_h2, b_h2));
        out.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v1, 0x05010500U) + neg1024, d_h2, b_h2));
        out.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v1, 0x05030502U) + neg1024, d_h2, b_h2));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    }
}

template <int MODE>
static __device__ __forceinline__ void load_act8(
        const uint8_t * X, size_t nb_x1,
        const uint8_t * G, size_t nb_g1,
        int m_clamped, int k_col, bool aligned16,
        float4 & v0, float4 & v1) {
    if constexpr (MODE == ACT_BF16) {
        const uint16_t * row = reinterpret_cast<const uint16_t *>(X + (size_t) m_clamped * nb_x1) + k_col;
        if (aligned16) {
            const uint4 raw = *reinterpret_cast<const uint4 *>(row);
            const uint16_t * h = reinterpret_cast<const uint16_t *>(&raw);
            v0 = make_float4(bf16_bits_to_f32(h[0]), bf16_bits_to_f32(h[1]), bf16_bits_to_f32(h[2]), bf16_bits_to_f32(h[3]));
            v1 = make_float4(bf16_bits_to_f32(h[4]), bf16_bits_to_f32(h[5]), bf16_bits_to_f32(h[6]), bf16_bits_to_f32(h[7]));
        } else {
            v0 = make_float4(bf16_bits_to_f32(row[0]), bf16_bits_to_f32(row[1]), bf16_bits_to_f32(row[2]), bf16_bits_to_f32(row[3]));
            v1 = make_float4(bf16_bits_to_f32(row[4]), bf16_bits_to_f32(row[5]), bf16_bits_to_f32(row[6]), bf16_bits_to_f32(row[7]));
        }
    } else {
        const float * row = reinterpret_cast<const float *>(X + (size_t) m_clamped * nb_x1) + k_col;
        if (aligned16) {
            v0 = *reinterpret_cast<const float4 *>(row);
            v1 = *reinterpret_cast<const float4 *>(row + 4);
        } else {
            v0 = make_float4(row[0], row[1], row[2], row[3]);
            v1 = make_float4(row[4], row[5], row[6], row[7]);
        }
        if constexpr (MODE == ACT_SIGMUL) {
            const float * grow = reinterpret_cast<const float *>(G + (size_t) m_clamped * nb_g1) + k_col;
            float4 g0, g1;
            if (aligned16) {
                g0 = *reinterpret_cast<const float4 *>(grow);
                g1 = *reinterpret_cast<const float4 *>(grow + 4);
            } else {
                g0 = make_float4(grow[0], grow[1], grow[2], grow[3]);
                g1 = make_float4(grow[4], grow[5], grow[6], grow[7]);
            }
            v0.x *= fast_sigm(g0.x); v0.y *= fast_sigm(g0.y); v0.z *= fast_sigm(g0.z); v0.w *= fast_sigm(g0.w);
            v1.x *= fast_sigm(g1.x); v1.y *= fast_sigm(g1.y); v1.z *= fast_sigm(g1.z); v1.w *= fast_sigm(g1.w);
        } else if constexpr (MODE == ACT_SILU) {
            v0.x = fast_silu(v0.x); v0.y = fast_silu(v0.y); v0.z = fast_silu(v0.z); v0.w = fast_silu(v0.w);
            v1.x = fast_silu(v1.x); v1.y = fast_silu(v1.y); v1.z = fast_silu(v1.z); v1.w = fast_silu(v1.w);
        }
    }
}

static __device__ __forceinline__ void store_lds_act8(_Float16 * dst8, const float4 & v0, const float4 & v1) {
    auto clamp_f16 = [](float x) -> float {
        return fminf(fmaxf(x, -65504.0f), 65504.0f);
    };
    uint4 out;
    out.x = pack_f32x2_to_f16_u32(clamp_f16(v0.x), clamp_f16(v0.y));
    out.y = pack_f32x2_to_f16_u32(clamp_f16(v0.z), clamp_f16(v0.w));
    out.z = pack_f32x2_to_f16_u32(clamp_f16(v1.x), clamp_f16(v1.y));
    out.w = pack_f32x2_to_f16_u32(clamp_f16(v1.z), clamp_f16(v1.w));
    *reinterpret_cast<uint4 *>(dst8) = out;
}
#endif // GFX1151_WMMA_DEV

// =================================================================================================
// 0. Coalesced 1-Pass Activation Pre-Pack to Padded FP16 (ldx = K + 64 defeats 4 KB channel camping
//    and halves activation footprint so [4096, 4096] fits inside Strix Halo's 32 MB MALL cache!)
// =================================================================================================
template <int ACT_MODE>
__global__ void __launch_bounds__(256)
pack_act_f16_padded_kernel(
        const uint8_t * __restrict__ X, size_t nb_x1,
        const uint8_t * __restrict__ G, size_t nb_g1,
        _Float16 * __restrict__ dst_f16, int M, int K, int ldx, int aligned16) {
#if GFX1151_WMMA_DEV
    const int k8 = K >> 3;
    const int64_t total8 = (int64_t) M * k8;
    for (int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x; idx < total8; idx += (int64_t) gridDim.x * 256) {
        const int m = (int) (idx / k8);
        const int k = (int) (idx - (int64_t) m * k8) * 8;
        float4 v0, v1;
        load_act8<ACT_MODE>(X, nb_x1, G, nb_g1, m, k, aligned16 != 0, v0, v1);
        store_lds_act8(dst_f16 + (size_t) m * ldx + k, v0, v1);
    }
#else
    GGML_UNUSED_VARS(X, nb_x1, G, nb_g1, dst_f16, M, K, ldx, aligned16);
#endif
}

// 0B. Fused GDN Per-Head (D_h=128) RMSNorm * w_norm * Sigmoid(G) -> Padded FP16 X16
//     1 token/block (256 thr = 8 waves, 0 LDS, 0 __syncthreads()), NT loads on X & G keep X16 MALL-warm!
__global__ void __launch_bounds__(256)
pack_rms_norm_sigmul_128_f16_padded_kernel(
        const uint8_t * __restrict__ X, size_t nb_x1,
        const uint8_t * __restrict__ G, size_t nb_g1,
        const float4  * __restrict__ w_norm4,
        _Float16      * __restrict__ dst_f16,
        int M, int K, int ldx, float eps) {
#if GFX1151_WMMA_DEV
    const int tid  = threadIdx.x; // 0..255
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int m    = blockIdx.x;
    if (m >= M) {
        return;
    }

    const float4 wn = w_norm4[lane];
    const float4 * x_row = reinterpret_cast<const float4 *>(X + (size_t) m * nb_x1);
    const float4 * g_row = reinterpret_cast<const float4 *>(G + (size_t) m * nb_g1);
    _Float16 * dst_row   = dst_f16 + (size_t) m * ldx;

    const int H   = K >> 7; // K / 128
    const int rot = m & 7;
    auto clamp_f16 = [](float v) -> float {
        return fminf(fmaxf(v, -65504.0f), 65504.0f);
    };

    for (int h0 = 0; h0 < H; h0 += 8) {
        const int h    = h0 + (wave ^ rot);
        const int idx4 = (h << 5) + lane;
        const float4 xv = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(x_row + idx4)));
        const float4 gv = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(g_row + idx4)));
        float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        ss = warp_reduce_sum<32>(ss);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const float y0 = clamp_f16(xv.x * inv_rms * wn.x * fast_sigm(gv.x));
        const float y1 = clamp_f16(xv.y * inv_rms * wn.y * fast_sigm(gv.y));
        const float y2 = clamp_f16(xv.z * inv_rms * wn.z * fast_sigm(gv.z));
        const float y3 = clamp_f16(xv.w * inv_rms * wn.w * fast_sigm(gv.w));
        *reinterpret_cast<uint2 *>(dst_row + (idx4 << 2)) = make_uint2(
            pack_f32x2_to_f16_u32(y0, y1),
            pack_f32x2_to_f16_u32(y2, y3));
    }
#else
    GGML_UNUSED_VARS(X, nb_x1, G, nb_g1, w_norm4, dst_f16, M, K, ldx, eps);
#endif
}

// =================================================================================================
// 1A-db. Double-Buffered Overlapped 128x256 (8-wave, BK=32 x 2 = 64) Q8_0 x FP16 WMMA GEMM
//        sA[2][128][40] + sB[2][256][40] = 61,440 B <= 64 KiB -> overlaps Q8_0 dequant & global loads
//        with WMMA compute, only 2 uint4 A-prefetch regs (zero VGPR spill!).
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_f16_q8_db32_128x256_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 256;
    constexpr int WN  = 64;
    constexpr int BK  = 32;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / 64;
    const int rot    = (mtile * 2) % nslabs;

    // 128x32 halfs = 4096 halfs = 512 uint4 -> 2 uint4 per thread!
    const int sr32 = tid >> 2; // 0..63
    const int sq32 = tid & 3;  // 0..3
    const _Float16 * xp0 = X16 + (size_t) min(m0 + sr32,      M - 1) * ldx + 8 * sq32;
    const _Float16 * xp1 = X16 + (size_t) min(m0 + sr32 + 64, M - 1) * ldx + 8 * sq32;
    const uint8_t * w_row_ptr = W + (size_t) min(n0 + tid, N - 1) * nb_w1;

    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const int ar = 64 * wm + l16;
    const int br = WN * wn + l16;

    auto mma_k16 = [&](int buf, int ks) {
        const h16 a0 = load_h16(&sA[buf][ar +  0][ks]);
        const h16 a1 = load_h16(&sA[buf][ar + 16][ks]);
        const h16 a2 = load_h16(&sA[buf][ar + 32][ks]);
        const h16 a3 = load_h16(&sA[buf][ar + 48][ks]);
        {
            const h16 b0 = load_h16(&sB[buf][br +  0][ks]);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[3][0] = wmma_f16(a3, b0, acc[3][0]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const h16 b1 = load_h16(&sB[buf][br + 16][ks]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            acc[2][1] = wmma_f16(a2, b1, acc[2][1]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const h16 b2 = load_h16(&sB[buf][br + 32][ks]);
            acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
            acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[3][2] = wmma_f16(a3, b2, acc[3][2]);
        }
        __builtin_amdgcn_sched_barrier(0);
        {
            const h16 b3 = load_h16(&sB[buf][br + 48][ks]);
            acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            acc[2][3] = wmma_f16(a2, b3, acc[2][3]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
        }
        __builtin_amdgcn_sched_barrier(0);
    };

    int cur_slab = rot;
    int cur_k0   = cur_slab * 64;
    u32x4 ra0 = *reinterpret_cast<const u32x4 *>(xp0 + cur_k0);
    u32x4 ra1 = *reinterpret_cast<const u32x4 *>(xp1 + cur_k0);
    RawQ8_0_Pair rw = load_raw_q8_0_pair_aligned4(w_row_ptr, cur_slab);
    *reinterpret_cast<u32x4 *>(&sA[0][sr32][8 * sq32])      = ra0;
    *reinterpret_cast<u32x4 *>(&sA[0][sr32 + 64][8 * sq32]) = ra1;
    store_lds_q8_0_pair_half<0>(rw, &sB[0][tid][0]);
    __syncthreads();

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        ra0 = *reinterpret_cast<const u32x4 *>(xp0 + cur_k0 + 32);
        ra1 = *reinterpret_cast<const u32x4 *>(xp1 + cur_k0 + 32);
        mma_k16(0, 0);
        *reinterpret_cast<u32x4 *>(&sA[1][sr32][8 * sq32])      = ra0;
        *reinterpret_cast<u32x4 *>(&sA[1][sr32 + 64][8 * sq32]) = ra1;
        store_lds_q8_0_pair_half<1>(rw, &sB[1][tid][0]);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            cur_k0 = cur_slab * 64;
            ra0 = *reinterpret_cast<const u32x4 *>(xp0 + cur_k0);
            ra1 = *reinterpret_cast<const u32x4 *>(xp1 + cur_k0);
            rw  = load_raw_q8_0_pair_aligned4(w_row_ptr, cur_slab);
        }
        mma_k16(0, 16);
        __syncthreads();

        mma_k16(1, 0);
        if (more) {
            *reinterpret_cast<u32x4 *>(&sA[0][sr32][8 * sq32])      = ra0;
            *reinterpret_cast<u32x4 *>(&sA[0][sr32 + 64][8 * sq32]) = ra1;
            store_lds_q8_0_pair_half<0>(rw, &sB[0][tid][0]);
        }
        mma_k16(1, 16);
        if (more) {
            __syncthreads();
        }
    }

    const int m_base = m0 + 64 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 64 * wm + 64 <= M);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + WN * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = acc[i][j][e] * out_scale;
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = acc[i][j][e] * out_scale;
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 1A. High-Throughput 128x256 (8-wave, BK=64) SW-Pipelined Q8_0 x Padded-FP16 WMMA GEMM (~38-41 TFLOPS)
//     1 thread per Q8_0 weight row (17-word 4B-aligned load), 4 uint4 loads for sA, 64 WMMAs/slab.
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_f16_q8_bk64_128x256_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 256;
    constexpr int WN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const uint8_t * w_row_ptr = W + (size_t) min(n0 + tid, N - 1) * nb_w1;

    uint4 ra0, ra1, ra2, ra3;
    RawQ8_0_Pair rw;

    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ra2 = ldA(k0, sr + 64);
        ra3 = ldA(k0, sr + 96);
        rw  = load_raw_q8_0_pair_aligned4(w_row_ptr, slab);
    };

    auto store_stage = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        store_lds_q8_0_pair(rw, &sB[tid][0]);
    };

    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = WN * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 a2 = load_h16(&sA[ar + 32][ks]);
            const h16 a3 = load_h16(&sA[ar + 48][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[3][0] = wmma_f16(a3, b0, acc[3][0]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                acc[2][1] = wmma_f16(a2, b1, acc[2][1]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[3][2] = wmma_f16(a3, b2, acc[3][2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                acc[2][3] = wmma_f16(a2, b3, acc[2][3]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int m_base = m0 + 64 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 64 * wm + 64 <= M);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + WN * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = acc[i][j][e] * out_scale;
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = acc[i][j][e] * out_scale;
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 1A-s. Compact 64x64 (4-wave, BK=64, 3 blocks/WGP) SW-Pipelined Q8_0 x Padded-FP16 WMMA GEMM
//       For narrow-N projections (e.g. GDN ssm_ba N=64, K=2048): hits MALL-hot X16 cache instead of
//       re-reading 33.5 MiB F32 attn_norm from DRAM!
// =================================================================================================
__global__ void __launch_bounds__(128)
wmma_gemm_f16_q8_bk64_64x64_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wave = tid >> 5;    // 0..3
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;    // 0..1 -> 32 M rows (2 M-tiles)
    const int wn   = wave >> 1;   // 0..1 -> 32 N cols (2 N-tiles)

    const int num_m = (M + BM - 1) / BM;
    const int b     = blockIdx.x;
    const int mtile = b % num_m;
    const int ntile = b / num_m;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3; // 0..15
    const int sq = tid & 7;  // 0..7
    const uint8_t * w_row_ptr = W + (size_t) min(n0 + (tid & 63), N - 1) * nb_w1;

    u32x4 ra0, ra1, ra2, ra3;
    RawQ8_0_Pair rw;

    auto ldA = [&](int k0, int r) -> u32x4 {
        return *reinterpret_cast<const u32x4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 16);
        ra2 = ldA(k0, sr + 32);
        ra3 = ldA(k0, sr + 48);
        if (tid < 64) {
            rw = load_raw_q8_0_pair_aligned4(w_row_ptr, slab);
        }
    };

    auto store_stage = [&]() {
        *reinterpret_cast<u32x4 *>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<u32x4 *>(&sA[sr + 16][8 * sq]) = ra1;
        *reinterpret_cast<u32x4 *>(&sA[sr + 32][8 * sq]) = ra2;
        *reinterpret_cast<u32x4 *>(&sA[sr + 48][8 * sq]) = ra3;
        if (tid < 64) {
            store_lds_q8_0_pair(rw, &sB[tid][0]);
        }
    };

    f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 b0 = load_h16(&sB[br +  0][ks]);
            const h16 b1 = load_h16(&sB[br + 16][ks]);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int m_base = m0 + 32 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 32 * wm + 32 <= M);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 32 * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = acc[i][j][e] * out_scale;
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = acc[i][j][e] * out_scale;
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 1B. Specialized 96x160 (6-wave, BK=64, 3 blocks/WGP) Q8_0 x Padded-FP16 WMMA GEMM for Medium-N
//     (e.g. hc_*_down_inject N=260 -> only 2 N-blocks instead of 5, reading X16 from MALL!)
// =================================================================================================
__global__ void __launch_bounds__(192)
wmma_gemm_f16_q8_bk64_96x160_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 96;
    constexpr int BN  = 160;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int NT  = 192;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave % 3; // 0..2 -> 32 M rows each
    const int wn   = wave / 3; // 0..1 -> 80 N cols each (5 WMMA tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const uint8_t * w_row_ptr = W + (size_t) min(n0 + min(tid, BN - 1), N - 1) * nb_w1;

    uint4 ra0, ra1, ra2, ra3;
    RawQ8_0_Pair rw;

    auto ldA = [&](int k0, int p) -> uint4 {
        const int idx = tid + NT * p;
        const int r   = idx >> 3;
        const int q   = idx & 7;
        return *reinterpret_cast<const uint4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * q);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, 0);
        ra1 = ldA(k0, 1);
        ra2 = ldA(k0, 2);
        ra3 = ldA(k0, 3);
        if (tid < BN) {
            rw = load_raw_q8_0_pair_aligned4(w_row_ptr, slab);
        }
    };

    auto store_stage = [&]() {
        const int i0 = tid, i1 = tid + NT, i2 = tid + 2 * NT, i3 = tid + 3 * NT;
        *reinterpret_cast<uint4 *>(&sA[i0 >> 3][8 * (i0 & 7)]) = ra0;
        *reinterpret_cast<uint4 *>(&sA[i1 >> 3][8 * (i1 & 7)]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[i2 >> 3][8 * (i2 & 7)]) = ra2;
        *reinterpret_cast<uint4 *>(&sA[i3 >> 3][8 * (i3 & 7)]) = ra3;
        if (tid < BN) {
            store_lds_q8_0_pair(rw, &sB[tid][0]);
        }
    };

    f8 acc[2][5];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 80 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 b0 = load_h16(&sB[br +  0][ks]);
            const h16 b1 = load_h16(&sB[br + 16][ks]);
            const h16 b2 = load_h16(&sB[br + 32][ks]);
            const h16 b3 = load_h16(&sB[br + 48][ks]);
            const h16 b4 = load_h16(&sB[br + 64][ks]);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
            acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            acc[0][4] = wmma_f16(a0, b4, acc[0][4]); acc[1][4] = wmma_f16(a1, b4, acc[1][4]);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int n = n0 + 80 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 1C-fast. Single-Pass 32x272 (8-wave, BK=64) Direct-(F32/F16) x Q8_0 WMMA GEMM for Tall-K Medium-N
//          (e.g. hc_*_down_inject N=260, K=8192 -> num_n=1, reads X once with zero pre-pack!)
// =================================================================================================
template <bool X_IS_F16 = false>
__global__ void __launch_bounds__(256)
wmma_gemm_f32_q8_1pass_32x272_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 32;
    constexpr int BN  = 272;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 16;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 16 M rows each (1 WMMA M-tile)
    const int wn   = wave >> 1;  // 0..3 -> 64, 64, 64, 80 N cols (4, 4, 4, 5 WMMA N-tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 17) % nslabs;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const int sq_swz = sq ^ (sr & 7); // defeats 32 KiB power-of-2 DRAM/MALL channel camping on X[M, 8192]!
    const int m_clamped = min(m0 + sr, M - 1);
    const uint8_t * w_ptr0 = W + (size_t) min(n0 + tid, N - 1) * nb_w1;
    const uint8_t * w_ptr1 = W + (size_t) min(n0 + 256 + tid, N - 1) * nb_w1;

    float4 ax0, ax1;
    u32x4 ax_h;
    RawQ8_0_Pair rw0, rw1;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        if constexpr (X_IS_F16) {
            ax_h = *reinterpret_cast<const u32x4 *>(X + (size_t) m_clamped * nb_x1 + (size_t) (k0 + 8 * sq_swz) * sizeof(_Float16));
        } else {
            load_act8<ACT_F32>(X, nb_x1, nullptr, 0, m_clamped, k0 + 8 * sq_swz, aligned16 != 0, ax0, ax1);
        }
        rw0 = load_raw_q8_0_pair_aligned4(w_ptr0, slab);
        if (tid < 16) {
            rw1 = load_raw_q8_0_pair_aligned4(w_ptr1, slab);
        }
    };

    auto store_stage = [&]() {
        if constexpr (X_IS_F16) {
            *reinterpret_cast<u32x4 *>(&sA[sr][8 * sq_swz]) = ax_h;
        } else {
            store_lds_act8(&sA[sr][8 * sq_swz], ax0, ax1);
        }
        store_lds_q8_0_pair(rw0, &sB[tid][0]);
        if (tid < 16) {
            store_lds_q8_0_pair(rw1, &sB[256 + tid][0]);
        }
    };

    f8 acc[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 16 * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar][ks]);
            const h16 b0 = load_h16(&sB[br +  0][ks]);
            const h16 b1 = load_h16(&sB[br + 16][ks]);
            const h16 b2 = load_h16(&sB[br + 32][ks]);
            const h16 b3 = load_h16(&sB[br + 48][ks]);
            acc[0] = wmma_f16(a0, b0, acc[0]);
            acc[1] = wmma_f16(a0, b1, acc[1]);
            acc[2] = wmma_f16(a0, b2, acc[2]);
            acc[3] = wmma_f16(a0, b3, acc[3]);
            if (wn == 3) {
                const h16 b4 = load_h16(&sB[br + 64][ks]);
                acc[4] = wmma_f16(a0, b4, acc[4]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (j == 4 && wn != 3) {
            break;
        }
        const int n = n0 + 64 * wn + 16 * j + l16;
        if (n < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 16 * wm + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}


// =================================================================================================
// 1C-fast2. Single-Pass 64x272 (8-wave, BK=64) Direct-F16 x Q8_0 WMMA GEMM for HC Mega-Block
//           (2x4 WMMA tiles/wave = 0.75 ds_load_b128/WMMA, 2x fewer weight loads & Q8_0 dequants!
//            Supports deterministic Split-K so all 20 WGPs hit 2 WGs/WGP on both 1280 & 256 strips!)
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_f16_q8_1pass_64x272_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale,
        int split_k = 1, int m_tiles = 0) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BN  = 272;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 32 M rows each (2 WMMA M-tiles!)
    const int wn   = wave >> 1;  // 0..3 -> 64, 64, 64, 80 N cols (4, 4, 4, 5 WMMA N-tiles)

    const int sk    = (split_k > 1) ? ((int) blockIdx.x / m_tiles) : 0;
    const int mtile = (split_k > 1) ? ((int) blockIdx.x - sk * m_tiles) : (int) blockIdx.x;
    const int m0    = mtile * BM;
    const int n0    = 0;

    const int nslabs     = K / BK;
    const int s_start    = (split_k > 1) ? ((nslabs * sk) / split_k) : 0;
    const int s_end      = (split_k > 1) ? ((nslabs * (sk + 1)) / split_k) : nslabs;
    const int n_my_slabs = s_end - s_start;
    if (n_my_slabs <= 0) {
        return;
    }
    const int rot = (mtile * 17) % n_my_slabs;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const int sq_swz0 = sq ^ (sr & 7);
    const int sq_swz1 = sq ^ ((sr + 32) & 7);
    const int m_cl0 = min(m0 + sr, M - 1);
    const int m_cl1 = min(m0 + sr + 32, M - 1);
    const uint8_t * w_ptr0 = W + (size_t) min(n0 + tid, N - 1) * nb_w1;
    const uint8_t * w_ptr1 = W + (size_t) min(n0 + 256 + tid, N - 1) * nb_w1;

    u32x4 ax_h0, ax_h1;
    RawQ8_0_Pair rw0, rw1;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ax_h0 = *reinterpret_cast<const u32x4 *>(X + (size_t) m_cl0 * nb_x1 + (size_t) (k0 + 8 * sq_swz0) * sizeof(_Float16));
        ax_h1 = *reinterpret_cast<const u32x4 *>(X + (size_t) m_cl1 * nb_x1 + (size_t) (k0 + 8 * sq_swz1) * sizeof(_Float16));
        rw0 = load_raw_q8_0_pair_aligned4(w_ptr0, slab);
        if (tid < 16) {
            rw1 = load_raw_q8_0_pair_aligned4(w_ptr1, slab);
        }
    };

    auto store_stage = [&]() {
        *reinterpret_cast<u32x4 *>(&sA[sr][8 * sq_swz0])      = ax_h0;
        *reinterpret_cast<u32x4 *>(&sA[sr + 32][8 * sq_swz1]) = ax_h1;
        store_lds_q8_0_pair(rw0, &sB[tid][0]);
        if (tid < 16) {
            store_lds_q8_0_pair(rw1, &sB[256 + tid][0]);
        }
    };

    f8 acc[2][5];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_off = rot;
    fetch_stage(s_start + cur_off);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < n_my_slabs; ++s) {
        const bool more = (s + 1 < n_my_slabs);
        if (more) {
            if (++cur_off == n_my_slabs) {
                cur_off = 0;
            }
            fetch_stage(s_start + cur_off);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
                acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
                acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]);
                acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]);
                acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            }
            if (wn == 3) {
                const h16 b4 = load_h16(&sB[br + 64][ks]);
                acc[0][4] = wmma_f16(a0, b4, acc[0][4]);
                acc[1][4] = wmma_f16(a1, b4, acc[1][4]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    float * Y_dst = (split_k > 1) ? (Y + (size_t) sk * (size_t) M * sd1) : Y;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        if (j == 4 && wn != 3) {
            break;
        }
        const int n = n0 + 64 * wn + 16 * j + l16;
        if (n < N) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                    if (m < M) {
                        Y_dst[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, split_k, m_tiles);
#endif
}

__global__ void __launch_bounds__(256)
wmma_splitk_reduce_f32_kernel(
        const float * __restrict__ partial,
        float * __restrict__ dst,
        size_t sd1, int M, int N, int split_k, float out_scale) {
    const int m = (int) blockIdx.x;
    if (m >= M) {
        return;
    }
    const size_t plane = (size_t) M * (size_t) N;
    const size_t row_p = (size_t) m * (size_t) N;
    float * dst_row    = dst + (size_t) m * sd1;
    for (int n = (int) threadIdx.x; n < N; n += 256) {
        float sum = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            sum += partial[(size_t) sk * plane + row_p + n];
        }
        dst_row[n] = sum * out_scale;
    }
}

// =================================================================================================
// 1C. General Fallback Quantized (Q8_0 / Q5_K) x (F32 / BF16) -> F32 WMMA GEMM (128x128 8w & 64x64 4w)
// =================================================================================================
template <bool IS_Q5K, int BM, int BN, int NWAVES, int ACT_MODE>
__global__ void __launch_bounds__(NWAVES * 32)
wmma_gemm_quant_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        const uint8_t * __restrict__ G, size_t nb_g1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int NT  = NWAVES * 32;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;
    constexpr int WM_TILES = (BM / 2) / 16;
    constexpr int WN_WAVES = NWAVES / 2;
    constexpr int WN       = BN / WN_WAVES;
    constexpr int WN_TILES = WN / 16;
    constexpr int A_PASSES = (BM * 8) / NT;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int b_row = min(n0 + (tid >> 1), N - 1);
    const int b_sub = tid & 1;
    const uint8_t * w_row_ptr = W + (size_t) b_row * nb_w1;

    float4 ax0[A_PASSES], ax1[A_PASSES];
    float4 ag0[ACT_MODE == ACT_SIGMUL ? A_PASSES : 1], ag1[ACT_MODE == ACT_SIGMUL ? A_PASSES : 1];
    using RawW = typename std::conditional<IS_Q5K, RawQ5_K, RawQ8_0>::type;
    RawW rw;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_local = sr + p * (NT >> 3);
            const int m_clamped = min(m0 + r_local, M - 1);
            const int sq_swz = sq ^ (r_local & 7);
            const int k_col  = k0 + 8 * sq_swz;
            if constexpr (ACT_MODE == ACT_BF16) {
                load_act8<ACT_BF16>(X, nb_x1, nullptr, 0, m_clamped, k_col, aligned16 != 0, ax0[p], ax1[p]);
            } else {
                const float * row = reinterpret_cast<const float *>(X + (size_t) m_clamped * nb_x1) + k_col;
                if (aligned16) {
                    ax0[p] = *reinterpret_cast<const float4 *>(row);
                    ax1[p] = *reinterpret_cast<const float4 *>(row + 4);
                } else {
                    ax0[p] = make_float4(row[0], row[1], row[2], row[3]);
                    ax1[p] = make_float4(row[4], row[5], row[6], row[7]);
                }
                if constexpr (ACT_MODE == ACT_SIGMUL) {
                    const float * grow = reinterpret_cast<const float *>(G + (size_t) m_clamped * nb_g1) + k_col;
                    if (aligned16) {
                        ag0[p] = *reinterpret_cast<const float4 *>(grow);
                        ag1[p] = *reinterpret_cast<const float4 *>(grow + 4);
                    } else {
                        ag0[p] = make_float4(grow[0], grow[1], grow[2], grow[3]);
                        ag1[p] = make_float4(grow[4], grow[5], grow[6], grow[7]);
                    }
                }
            }
        }
        const int k32 = (k0 >> 5) + b_sub;
        if constexpr (IS_Q5K) {
            rw = load_raw_q5_k(w_row_ptr, k32);
        } else {
            rw = load_raw_q8_0(w_row_ptr, k32);
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_local = sr + p * (NT >> 3);
            const int sq_swz  = sq ^ (r_local & 7);
            float4 v0 = ax0[p], v1 = ax1[p];
            if constexpr (ACT_MODE == ACT_SIGMUL) {
                v0.x *= fast_sigm(ag0[p].x); v0.y *= fast_sigm(ag0[p].y); v0.z *= fast_sigm(ag0[p].z); v0.w *= fast_sigm(ag0[p].w);
                v1.x *= fast_sigm(ag1[p].x); v1.y *= fast_sigm(ag1[p].y); v1.z *= fast_sigm(ag1[p].z); v1.w *= fast_sigm(ag1[p].w);
            } else if constexpr (ACT_MODE == ACT_SILU) {
                v0.x = fast_silu(v0.x); v0.y = fast_silu(v0.y); v0.z = fast_silu(v0.z); v0.w = fast_silu(v0.w);
                v1.x = fast_silu(v1.x); v1.y = fast_silu(v1.y); v1.z = fast_silu(v1.z); v1.w = fast_silu(v1.w);
            }
            store_lds_act8(&sA[r_local][8 * sq_swz], v0, v1);
        }
        if constexpr (IS_Q5K) {
            store_lds_q5_k(rw, &sB[tid >> 1][32 * b_sub]);
        } else {
            store_lds_q8_0(rw, &sB[tid >> 1][32 * b_sub]);
        }
    };

    f8 acc[WM_TILES][WN_TILES];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    fetch_stage(rot);
    store_stage();
    __syncthreads();

    const int ar = (BM / 2) * wm + l16;
    const int br = WN * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            fetch_stage((s + 1 + rot) % nslabs);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 b_frag[WN_TILES];
#pragma unroll
            for (int j = 0; j < WN_TILES; ++j) {
                b_frag[j] = load_h16(&sB[br + 16 * j][ks]);
            }
#pragma unroll
            for (int i = 0; i < WM_TILES; ++i) {
                const h16 af = load_h16(&sA[ar + 16 * i][ks]);
#pragma unroll
                for (int j = 0; j < WN_TILES; ++j) {
                    acc[i][j] = wmma_f16(af, b_frag[j], acc[i][j]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < WN_TILES; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + (BM / 2) * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, G, nb_g1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}

// =================================================================================================
// 2A. High-Throughput 128x128 Dual-Weight Fused SwiGLU WMMA Kernel (Q8_0 x MALL-Padded FP16 X16)
//     Exact BK=64 clone of bk64_128x256: ALL 256 threads load weights (128 Gate + 128 Up), 0 SPILL!
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_swiglu_f16_q8_128x128_kernel(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 128; // 128 Gate + 128 Up = 256 rows
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[256][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;  // 0..1 -> 64 M rows (4 M-tiles)
    const int wn   = wave >> 1; // 0..3 -> 32 N cols (2 Gate + 2 Up tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    // Uniform-per-wave Gate/Up assignment: waves 0,2,4,6 load Gate; waves 1,3,5,7 load Up
    const int wn_load = tid >> 6;
    const int is_up   = (tid >> 5) & 1;
    const int local_r = tid & 31;
    const int w_row   = min(n0 + 32 * wn_load + local_r, N - 1);
    const uint8_t * w_ptr = (is_up ? W_up : W_gate) + (size_t) w_row * nb_w1;

    uint4 ra0, ra1, ra2, ra3;
    RawQ8_0_Pair rw;

    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ra2 = ldA(k0, sr + 64);
        ra3 = ldA(k0, sr + 96);
        rw  = load_raw_q8_0_pair_aligned4(w_ptr, slab);
    };

    auto store_stage = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = ra3;
        store_lds_q8_0_pair(rw, &sB[tid][0]);
    };

    f8 acc[4][4]; // [0..3] M-tiles, [0..1]=Gate, [2..3]=Up
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 a2 = load_h16(&sA[ar + 32][ks]);
            const h16 a3 = load_h16(&sA[ar + 48][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[3][0] = wmma_f16(a3, b0, acc[3][0]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                acc[2][1] = wmma_f16(a2, b1, acc[2][1]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[3][2] = wmma_f16(a3, b2, acc[3][2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                acc[2][3] = wmma_f16(a2, b3, acc[2][3]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int m_base = m0 + 64 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 64 * wm + 64 <= M);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 32 * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = fast_silu(acc[i][j][e]) * acc[i][j + 2][e];
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = fast_silu(acc[i][j][e]) * acc[i][j + 2][e];
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, nb_w1, X16, ldx, Y, sd1, M, N, K);
#endif
}

// =================================================================================================
// 2. Dual-Weight Fused SwiGLU WMMA Kernel (silu(W_gate @ X) * (W_up @ X)) for Dense Q8_0 / Q5_K
// =================================================================================================
template <bool IS_Q5K>
__global__ void __launch_bounds__(256)
wmma_gemm_swiglu_quant_kernel(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1, int x_is_bf16,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sU[BN][LDK];
    __shared__ __align__(16) _Float16 sG[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    const int b_active = (tid < 128);
    const int b_row    = min(n0 + ((tid & 127) >> 1), N - 1);
    const int b_sub    = tid & 1;
    const uint8_t * up_ptr   = W_up   + (size_t) b_row * nb_w1;
    const uint8_t * gate_ptr = W_gate + (size_t) b_row * nb_w1;

    float4 ax0[4], ax1[4];
    using RawW = typename std::conditional<IS_Q5K, RawQ5_K, RawQ8_0>::type;
    RawW ru, rg;

    auto fetch_stage = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_local   = sr + p * 32;
            const int m_clamped = min(m0 + r_local, M - 1);
            const int sq_swz    = sq ^ (r_local & 7);
            const int k_col     = k0 + 8 * sq_swz;
            if (x_is_bf16) {
                load_act8<ACT_BF16>(X, nb_x1, nullptr, 0, m_clamped, k_col, aligned16 != 0, ax0[p], ax1[p]);
            } else {
                load_act8<ACT_F32>(X, nb_x1, nullptr, 0, m_clamped, k_col, aligned16 != 0, ax0[p], ax1[p]);
            }
        }
        if (b_active) {
            const int k32 = (k0 >> 5) + b_sub;
            if constexpr (IS_Q5K) {
                ru = load_raw_q5_k(up_ptr,   k32);
                rg = load_raw_q5_k(gate_ptr, k32);
            } else {
                ru = load_raw_q8_0(up_ptr,   k32);
                rg = load_raw_q8_0(gate_ptr, k32);
            }
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_local = sr + p * 32;
            const int sq_swz  = sq ^ (r_local & 7);
            store_lds_act8(&sA[r_local][8 * sq_swz], ax0[p], ax1[p]);
        }
        if (b_active) {
            const int r_b = (tid & 127) >> 1;
            if constexpr (IS_Q5K) {
                store_lds_q5_k(ru, &sU[r_b][32 * b_sub]);
                store_lds_q5_k(rg, &sG[r_b][32 * b_sub]);
            } else {
                store_lds_q8_0(ru, &sU[r_b][32 * b_sub]);
                store_lds_q8_0(rg, &sG[r_b][32 * b_sub]);
            }
        }
    };

    f8 acc_u[4], acc_g[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc_u[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        acc_g[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    fetch_stage(0);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = 16 * wn + l16;

#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) {
            fetch_stage(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 bu = load_h16(&sU[br][ks]);
            const h16 bg = load_h16(&sG[br][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const h16 af = load_h16(&sA[ar + 16 * i][ks]);
                acc_u[i] = wmma_f16(af, bu, acc_u[i]);
                acc_g[i] = wmma_f16(af, bg, acc_g[i]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int n = n0 + 16 * wn + l16;
    if (n < N) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = fast_silu(acc_g[i][e]) * acc_u[i][e];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, nb_w1, X, nb_x1, x_is_bf16, Y, sd1, M, N, K, aligned16);
#endif
}

// =================================================================================================
// 3. Stream-Sharded Hyper-Connection Up + Coalesced Pre-Gated Reduction WMMA Kernel (hc = 4)
//    WMMA computes gate_c in registers -> stores FP32 sigmoid(gate_c) into sGate[4][32][68] (0 memory!)
//    -> ALL 256 threads cooperatively load Xn via 256-byte coalesced float4s with rotated token order!
// =================================================================================================
template <bool IS_Q5K, bool APPLY_SILU_IN, bool XN_IS_F16 = false, bool WRITE_F16 = false>
__global__ void __launch_bounds__(256)
wmma_hc_up_pre_gated_kernel(
        const uint8_t * __restrict__ W_up, size_t nb_w1,
        const uint8_t * __restrict__ Lo,   size_t nb_lo1,
        const void    * __restrict__ Xn_raw, size_t sx1, size_t sx2,
        float         * __restrict__ Mixed, size_t sd1,
        int M, int n_embd, int K, float scale, int aligned16, int aligned_xn16,
        _Float16      * __restrict__ Mixed_f16 = nullptr, int ldx_f16 = 0,
        int nt_mixed_f32 = 0) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BE  = 64;
    constexpr int BN  = 256; // 4 streams * 64 embd dims
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK]; // 36,864 bytes; reused as float sGate[4][32][68] (34,816 B)

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 32 tokens per wave
    const int sc   = wave >> 1;  // 0..3 -> stream c

    const int num_e = (n_embd + BE - 1) / BE;
    const int e0    = (blockIdx.x % num_e) * BE;
    const int m0    = (blockIdx.x / num_e) * BM;

    const int sr = tid >> 3;
    const int sq = tid & 7;

    const int b_sub  = tid & 1;
    const int br0    = tid >> 1;
    const int br1    = br0 + 128;
    const int wrow0  = (br0 >> 6) * n_embd + min(e0 + (br0 & 63), n_embd - 1);
    const int wrow1  = (br1 >> 6) * n_embd + min(e0 + (br1 & 63), n_embd - 1);
    const uint8_t * wp0 = W_up + (size_t) wrow0 * nb_w1;
    const uint8_t * wp1 = W_up + (size_t) wrow1 * nb_w1;
    const int wrow_q8   = (tid >> 6) * n_embd + min(e0 + (tid & 63), n_embd - 1);
    const uint8_t * wp_q8 = W_up + (size_t) wrow_q8 * nb_w1;

    float4 ax0[2], ax1[2];
    RawQ5_K      rw5_0, rw5_1;
    RawQ8_0_Pair rw8;

    auto fetch_stage = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local   = sr + p * 32;
            const int m_clamped = min(m0 + r_local, M - 1);
            const int sq_swz    = sq ^ (r_local & 7);
            load_act8<ACT_F32>(Lo, nb_lo1, nullptr, 0, m_clamped, k0 + 8 * sq_swz, aligned16 != 0, ax0[p], ax1[p]);
        }
        if constexpr (IS_Q5K) {
            const int k32 = (k0 >> 5) + b_sub;
            rw5_0 = load_raw_q5_k(wp0, k32);
            rw5_1 = load_raw_q5_k(wp1, k32);
        } else {
            rw8 = load_raw_q8_0_pair_aligned4(wp_q8, k0 >> 6);
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 32;
            const int sq_swz  = sq ^ (r_local & 7);
            float4 v0 = ax0[p], v1 = ax1[p];
            if constexpr (APPLY_SILU_IN) {
                v0.x = fast_silu(v0.x); v0.y = fast_silu(v0.y); v0.z = fast_silu(v0.z); v0.w = fast_silu(v0.w);
                v1.x = fast_silu(v1.x); v1.y = fast_silu(v1.y); v1.z = fast_silu(v1.z); v1.w = fast_silu(v1.w);
            }
            store_lds_act8(&sA[r_local][8 * sq_swz], v0, v1);
        }
        if constexpr (IS_Q5K) {
            store_lds_q5_k(rw5_0, &sB[br0][32 * b_sub]);
            store_lds_q5_k(rw5_1, &sB[br1][32 * b_sub]);
        } else {
            store_lds_q8_0_pair(rw8, &sB[tid][0]);
        }
    };

    f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    fetch_stage(0);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 64 * sc + l16;

#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) {
            fetch_stage(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    __syncthreads();
    // Alias sB (36,864 B) as sGate[4][32][68] floats (34,816 B): pure register->LDS store of sigmoid(gate_c),
    // followed by 256-thread 256-byte coalesced float4 global reads of Xn with rotated token indexing!
    float (*sGate)[32][68] = reinterpret_cast<float (*)[32][68]>(&sB[0][0]);
    const int lane_e  = tid & 15; // 0..15 -> 4 floats each = 64 floats coalesced!
    const int row_grp = tid >> 4; // 0..15
    const int re4     = lane_e * 4;
    const int rot_m   = (blockIdx.x * 5) & 31;

#pragma unroll
    for (int half_m = 0; half_m < 2; ++half_m) {
        if (wm == half_m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int re = 16 * j + l16;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const int mt = 16 * i + 2 * u + hi;
                        sGate[sc][mt][re] = fast_sigm(acc[i][j][u]);
                    }
                }
            }
        }
        __syncthreads();

        if (aligned_xn16 && e0 + BE <= n_embd) {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int mt = (row_grp + 16 * s + rot_m) & 31;
                const int m  = m0 + 32 * half_m + mt;
                if (m < M) {
                    float4 x0, x1, x2, x3;
                    if constexpr (XN_IS_F16) {
                        const _Float16 * xbase = reinterpret_cast<const _Float16 *>(Xn_raw) + (size_t) m * sx2 + e0 + re4;
                        auto ld4h = [](const _Float16 * p) -> float4 {
                            const uint2 v = *reinterpret_cast<const uint2 *>(p);
                            const __half2 h0 = __builtin_bit_cast(__half2, v.x);
                            const __half2 h1 = __builtin_bit_cast(__half2, v.y);
                            const float2 f0 = __half22float2(h0);
                            const float2 f1 = __half22float2(h1);
                            return make_float4(f0.x, f0.y, f1.x, f1.y);
                        };
                        x0 = ld4h(xbase + 0 * sx1);
                        x1 = ld4h(xbase + 1 * sx1);
                        x2 = ld4h(xbase + 2 * sx1);
                        x3 = ld4h(xbase + 3 * sx1);
                    } else {
                        const float * xbase = reinterpret_cast<const float *>(Xn_raw) + (size_t) m * sx2 + e0 + re4;
                        x0 = *reinterpret_cast<const float4 *>(xbase + 0 * sx1);
                        x1 = *reinterpret_cast<const float4 *>(xbase + 1 * sx1);
                        x2 = *reinterpret_cast<const float4 *>(xbase + 2 * sx1);
                        x3 = *reinterpret_cast<const float4 *>(xbase + 3 * sx1);
                    }
                    const float4 g0 = *reinterpret_cast<const float4 *>(&sGate[0][mt][re4]);
                    const float4 g1 = *reinterpret_cast<const float4 *>(&sGate[1][mt][re4]);
                    const float4 g2 = *reinterpret_cast<const float4 *>(&sGate[2][mt][re4]);
                    const float4 g3 = *reinterpret_cast<const float4 *>(&sGate[3][mt][re4]);
                    float4 out;
                    out.x = (x0.x * g0.x + x1.x * g1.x + x2.x * g2.x + x3.x * g3.x) * scale;
                    out.y = (x0.y * g0.y + x1.y * g1.y + x2.y * g2.y + x3.y * g3.y) * scale;
                    out.z = (x0.z * g0.z + x1.z * g1.z + x2.z * g2.z + x3.z * g3.z) * scale;
                    out.w = (x0.w * g0.w + x1.w * g1.w + x2.w * g2.w + x3.w * g3.w) * scale;
                    if constexpr (WRITE_F16) {
                        if (nt_mixed_f32) {
                            using f32x4_nt = float __attribute__((ext_vector_type(4)));
                            __builtin_nontemporal_store(
                                f32x4_nt{out.x, out.y, out.z, out.w},
                                reinterpret_cast<f32x4_nt *>(Mixed + (size_t) m * sd1 + e0 + re4));
                        } else {
                            *reinterpret_cast<float4 *>(Mixed + (size_t) m * sd1 + e0 + re4) = out;
                        }
                        auto clamp_f16 = [](float x) -> float { return fminf(fmaxf(x, -65504.0f), 65504.0f); };
                        *reinterpret_cast<uint2 *>(Mixed_f16 + (size_t) m * ldx_f16 + e0 + re4) =
                            make_uint2(pack_f32x2_to_f16_u32(clamp_f16(out.x), clamp_f16(out.y)),
                                       pack_f32x2_to_f16_u32(clamp_f16(out.z), clamp_f16(out.w)));
                    } else {
                        *reinterpret_cast<float4 *>(Mixed + (size_t) m * sd1 + e0 + re4) = out;
                    }
                }
            }
        } else {
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int mt = (row_grp + 16 * s + rot_m) & 31;
                const int m  = m0 + 32 * half_m + mt;
                if (m < M) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int re = re4 + k;
                        const int e  = e0 + re;
                        if (e < n_embd) {
                            float sum;
                            if constexpr (XN_IS_F16) {
                                const _Float16 * xbase = reinterpret_cast<const _Float16 *>(Xn_raw) + (size_t) m * sx2 + e;
                                sum = (float) xbase[0 * sx1] * sGate[0][mt][re] +
                                      (float) xbase[1 * sx1] * sGate[1][mt][re] +
                                      (float) xbase[2 * sx1] * sGate[2][mt][re] +
                                      (float) xbase[3 * sx1] * sGate[3][mt][re];
                            } else {
                                const float * xbase = reinterpret_cast<const float *>(Xn_raw) + (size_t) m * sx2 + e;
                                sum = xbase[0 * sx1] * sGate[0][mt][re] +
                                      xbase[1 * sx1] * sGate[1][mt][re] +
                                      xbase[2 * sx1] * sGate[2][mt][re] +
                                      xbase[3 * sx1] * sGate[3][mt][re];
                            }
                            Mixed[(size_t) m * sd1 + e] = sum * scale;
                            if constexpr (WRITE_F16) {
                                Mixed_f16[(size_t) m * ldx_f16 + e] = f32_to_f16_sat(sum * scale);
                            }
                        }
                    }
                }
            }
        }
        if (half_m == 0) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(W_up, nb_w1, Lo, nb_lo1, Xn_raw, sx1, sx2, Mixed, sd1, M, n_embd, K, scale, aligned16, aligned_xn16, Mixed_f16, ldx_f16, nt_mixed_f32);
#endif
}

// =================================================================================================
// 3B. MALL-Resident Strip HC Post + Grouped RMSNorm -> FP16 Xn (for 14-node HC Mega-Block Fusion)
// =================================================================================================
typedef uint32_t u32x4_nt __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ uint2 pack_f32x4_to_f16_u2(float4 v) {
#if GFX1151_WMMA_DEV
    return make_uint2(pack_f32x2_to_f16_u32(v.x, v.y), pack_f32x2_to_f16_u32(v.z, v.w));
#else
    const _Float16 h[4] = { (_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w };
    uint2 out;
    memcpy(&out, h, sizeof(out));
    return out;
#endif
}

template <bool GATED, bool W_HAS_HC, bool NT_POST_STORE, bool NT_LOAD>
__global__ void __launch_bounds__(512, 2)
dsv4_hc_post_rms_norm_f16_strip_kernel(
        const float4 * __restrict__ x,
        const float4 * __restrict__ residual,
        const float  * __restrict__ post,
        const float4 * __restrict__ w_norm,
        float4       * __restrict__ dst_post,
        _Float16     * __restrict__ dst_xn_f16,
        const int64_t t0,
        const int64_t n_embd4,
        const int64_t sx1_v4,
        const int64_t sr1_v4,
        const int64_t sr2_v4,
        const int64_t sp0,
        const int64_t sp1,
        const int64_t sw1_v4,
        const int64_t sdp1_v4,
        const int64_t sdp2_v4,
        const int64_t xn_ld,
        const float   gate_scale_in,
        const float   gate_scale_out,
        const float   inv_n_embd,
        const float   eps) {
#if GFX1151_WMMA_DEV
    const int tid    = threadIdx.x; // 0..511
    const int warp   = tid >> 5;    // 0..15
    const int lane   = tid & 31;    // 0..31
    const int64_t it = blockIdx.x;
    const int64_t gt = t0 + it;

    float p[4];
#pragma unroll
    for (int idst = 0; idst < 4; ++idst) {
        float pv = post[idst * sp0 + gt * sp1];
        if constexpr (GATED) {
            pv = gate_scale_out * fast_sigm(gate_scale_in * pv);
        }
        p[idst] = pv;
    }

    const float4 * xb  = x        + gt * sx1_v4;
    const float4 * rb  = residual + gt * sr2_v4;
    float4       * dpb = dst_post + gt * sdp2_v4;
    _Float16     * dnb = dst_xn_f16 + it * xn_ld;
    const int64_t n_embd = n_embd4 << 2;

    __shared__ float s_sum[4][16];

    // Warp-level XOR permutation defeats 8 KiB / 32 KiB DRAM channel camping across blocks while keeping every wave32 contiguous!
    const int e = (n_embd4 == 512) ? (tid ^ (int) ((gt & 15) << 5)) : tid;

    float4 o0 = make_float4(0, 0, 0, 0), o1 = o0, o2 = o0, o3 = o0;
    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
    if (e < n_embd4) {
        float4 xv, r0, r1, r2, r3;
        if constexpr (NT_LOAD) {
            xv = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(&xb[e])));
            r0 = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(&rb[0 * sr1_v4 + e])));
            r1 = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(&rb[1 * sr1_v4 + e])));
            r2 = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(&rb[2 * sr1_v4 + e])));
            r3 = __builtin_bit_cast(float4, __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(&rb[3 * sr1_v4 + e])));
        } else {
            xv = xb[e];
            r0 = rb[0 * sr1_v4 + e];
            r1 = rb[1 * sr1_v4 + e];
            r2 = rb[2 * sr1_v4 + e];
            r3 = rb[3 * sr1_v4 + e];
        }
        o0 = make_float4(fmaf(xv.x, p[0], r0.x), fmaf(xv.y, p[0], r0.y), fmaf(xv.z, p[0], r0.z), fmaf(xv.w, p[0], r0.w));
        o1 = make_float4(fmaf(xv.x, p[1], r1.x), fmaf(xv.y, p[1], r1.y), fmaf(xv.z, p[1], r1.z), fmaf(xv.w, p[1], r1.w));
        o2 = make_float4(fmaf(xv.x, p[2], r2.x), fmaf(xv.y, p[2], r2.y), fmaf(xv.z, p[2], r2.z), fmaf(xv.w, p[2], r2.w));
        o3 = make_float4(fmaf(xv.x, p[3], r3.x), fmaf(xv.y, p[3], r3.y), fmaf(xv.z, p[3], r3.z), fmaf(xv.w, p[3], r3.w));
        if constexpr (NT_POST_STORE) {
            __builtin_nontemporal_store(__builtin_bit_cast(u32x4_nt, o0), reinterpret_cast<u32x4_nt *>(&dpb[0 * sdp1_v4 + e]));
            __builtin_nontemporal_store(__builtin_bit_cast(u32x4_nt, o1), reinterpret_cast<u32x4_nt *>(&dpb[1 * sdp1_v4 + e]));
            __builtin_nontemporal_store(__builtin_bit_cast(u32x4_nt, o2), reinterpret_cast<u32x4_nt *>(&dpb[2 * sdp1_v4 + e]));
            __builtin_nontemporal_store(__builtin_bit_cast(u32x4_nt, o3), reinterpret_cast<u32x4_nt *>(&dpb[3 * sdp1_v4 + e]));
        } else {
            dpb[0 * sdp1_v4 + e] = o0;
            dpb[1 * sdp1_v4 + e] = o1;
            dpb[2 * sdp1_v4 + e] = o2;
            dpb[3 * sdp1_v4 + e] = o3;
        }
        sq0 = o0.x * o0.x + o0.y * o0.y + o0.z * o0.z + o0.w * o0.w;
        sq1 = o1.x * o1.x + o1.y * o1.y + o1.z * o1.z + o1.w * o1.w;
        sq2 = o2.x * o2.x + o2.y * o2.y + o2.z * o2.z + o2.w * o2.w;
        sq3 = o3.x * o3.x + o3.y * o3.y + o3.z * o3.z + o3.w * o3.w;
    }
    sq0 = warp_reduce_sum<32>(sq0);
    sq1 = warp_reduce_sum<32>(sq1);
    sq2 = warp_reduce_sum<32>(sq2);
    sq3 = warp_reduce_sum<32>(sq3);
    if (lane == 0) {
        s_sum[0][warp] = sq0;
        s_sum[1][warp] = sq1;
        s_sum[2][warp] = sq2;
        s_sum[3][warp] = sq3;
    }
    __syncthreads();
    float inv_rms[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            tot += s_sum[s][w];
        }
        inv_rms[s] = rsqrtf(tot * inv_n_embd + eps);
    }
    if (e < n_embd4) {
        const float4 w0 = w_norm[e];
        const float4 w1 = W_HAS_HC ? w_norm[1 * sw1_v4 + e] : w0;
        const float4 w2 = W_HAS_HC ? w_norm[2 * sw1_v4 + e] : w0;
        const float4 w3 = W_HAS_HC ? w_norm[3 * sw1_v4 + e] : w0;
        const float4 y0 = make_float4(o0.x * inv_rms[0] * w0.x, o0.y * inv_rms[0] * w0.y, o0.z * inv_rms[0] * w0.z, o0.w * inv_rms[0] * w0.w);
        const float4 y1 = make_float4(o1.x * inv_rms[1] * w1.x, o1.y * inv_rms[1] * w1.y, o1.z * inv_rms[1] * w1.z, o1.w * inv_rms[1] * w1.w);
        const float4 y2 = make_float4(o2.x * inv_rms[2] * w2.x, o2.y * inv_rms[2] * w2.y, o2.z * inv_rms[2] * w2.z, o2.w * inv_rms[2] * w2.w);
        const float4 y3 = make_float4(o3.x * inv_rms[3] * w3.x, o3.y * inv_rms[3] * w3.y, o3.z * inv_rms[3] * w3.z, o3.w * inv_rms[3] * w3.w);
        *reinterpret_cast<uint2 *>(dnb + 0 * n_embd + (e << 2)) = pack_f32x4_to_f16_u2(y0);
        *reinterpret_cast<uint2 *>(dnb + 1 * n_embd + (e << 2)) = pack_f32x4_to_f16_u2(y1);
        *reinterpret_cast<uint2 *>(dnb + 2 * n_embd + (e << 2)) = pack_f32x4_to_f16_u2(y2);
        *reinterpret_cast<uint2 *>(dnb + 3 * n_embd + (e << 2)) = pack_f32x4_to_f16_u2(y3);
    }
#else
    GGML_UNUSED_VARS(x, residual, post, w_norm, dst_post, dst_xn_f16, t0, n_embd4, sx1_v4, sr1_v4, sr2_v4,
                     sp0, sp1, sw1_v4, sdp1_v4, sdp2_v4, xn_ld, gate_scale_in, gate_scale_out, inv_n_embd, eps);
#endif
}

// =================================================================================================
// 4. High-Accuracy BF16x2 Residual WMMA GEMM for F32/BF16 Weights (MoE Router ffn_gate_inp & Indexer/PLE)
// =================================================================================================
template <bool W_IS_BF16, bool X_IS_BF16>
__global__ void __launch_bounds__(128)
wmma_gemm_bf16x2_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BN  = 64;
    constexpr int BK  = 32;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) uint16_t sA_hi[BM][LDK];
    __shared__ __align__(16) uint16_t sA_lo[X_IS_BF16 ? 1 : BM][LDK];
    __shared__ __align__(16) uint16_t sB_hi[BN][LDK];
    __shared__ __align__(16) uint16_t sB_lo[W_IS_BF16 ? 1 : BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int sr = tid >> 2;
    const int sq = tid & 3;

    float4 ax0[2], ax1[2], bw0[2], bw1[2];
    uint4  ax16[2], bw16[2];

    auto fetch_stage = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 32;
            const int mc = min(m0 + r_local, M - 1);
            const int nc = min(n0 + r_local, N - 1);
            const int kc = k0 + 8 * sq;
            if constexpr (X_IS_BF16) {
                const uint16_t * xr = reinterpret_cast<const uint16_t *>(X + (size_t) mc * nb_x1) + kc;
                if (aligned16) {
                    ax16[p] = *reinterpret_cast<const uint4 *>(xr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = xr[i];
                    ax16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(X, nb_x1, nullptr, 0, mc, kc, aligned16 != 0, ax0[p], ax1[p]);
            }
            if constexpr (W_IS_BF16) {
                const uint16_t * wr = reinterpret_cast<const uint16_t *>(W + (size_t) nc * nb_w1) + kc;
                if (aligned16) {
                    bw16[p] = *reinterpret_cast<const uint4 *>(wr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = wr[i];
                    bw16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(W, nb_w1, nullptr, 0, nc, kc, aligned16 != 0, bw0[p], bw1[p]);
            }
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 32;
            const int kc      = 8 * sq;
            if constexpr (X_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = ax16[p];
            } else {
                const float vals[8] = { ax0[p].x, ax0[p].y, ax0[p].z, ax0[p].w, ax1[p].x, ax1[p].y, ax1[p].z, ax1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sA_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
            if constexpr (W_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = bw16[p];
            } else {
                const float vals[8] = { bw0[p].x, bw0[p].y, bw0[p].z, bw0[p].w, bw1[p].x, bw1[p].y, bw1[p].z, bw1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sB_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
        }
    };

    f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    fetch_stage(0);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 32 * wn + l16;

#pragma nounroll
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) {
            fetch_stage(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 ah0 = load_hb16(&sA_hi[ar][ks]);
            const hb16 ah1 = load_hb16(&sA_hi[ar + 16][ks]);
            const hb16 bh0 = load_hb16(&sB_hi[br][ks]);
            const hb16 bh1 = load_hb16(&sB_hi[br + 16][ks]);

            acc[0][0] = wmma_bf16(ah0, bh0, acc[0][0]);
            acc[1][0] = wmma_bf16(ah1, bh0, acc[1][0]);
            acc[0][1] = wmma_bf16(ah0, bh1, acc[0][1]);
            acc[1][1] = wmma_bf16(ah1, bh1, acc[1][1]);

            if constexpr (!W_IS_BF16) {
                const hb16 bl0 = load_hb16(&sB_lo[br][ks]);
                const hb16 bl1 = load_hb16(&sB_lo[br + 16][ks]);
                acc[0][0] = wmma_bf16(ah0, bl0, acc[0][0]);
                acc[1][0] = wmma_bf16(ah1, bl0, acc[1][0]);
                acc[0][1] = wmma_bf16(ah0, bl1, acc[0][1]);
                acc[1][1] = wmma_bf16(ah1, bl1, acc[1][1]);
            }
            if constexpr (!X_IS_BF16) {
                const hb16 al0 = load_hb16(&sA_lo[ar][ks]);
                const hb16 al1 = load_hb16(&sA_lo[ar + 16][ks]);
                acc[0][0] = wmma_bf16(al0, bh0, acc[0][0]);
                acc[1][0] = wmma_bf16(al1, bh0, acc[1][0]);
                acc[0][1] = wmma_bf16(al0, bh1, acc[0][1]);
                acc[1][1] = wmma_bf16(al1, bh1, acc[1][1]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}


// 128x128 8-wave high-throughput BF16(x2) WMMA GEMM for M>=128, N>=128 (Router ffn_gate_inp & PLE projections)
// SINGLE_PASS=true is used when W is already BF16 (e.g. PLE projections): halves WMMAs & drops LDS to 20 KiB (5 wg/WGP)!
template <bool W_IS_BF16, bool X_IS_BF16, bool SINGLE_PASS = false>
__global__ void __launch_bounds__(256)
wmma_gemm_bf16x2_128x128_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale, int aligned16) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 128;
    constexpr int BK  = 32;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) uint16_t sA_hi[BM][LDK];
    __shared__ __align__(16) uint16_t sA_lo[(X_IS_BF16 || SINGLE_PASS) ? 1 : BM][LDK];
    __shared__ __align__(16) uint16_t sB_hi[BN][LDK];
    __shared__ __align__(16) uint16_t sB_lo[(W_IS_BF16 || SINGLE_PASS) ? 1 : BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;   // 0..1 -> 64 M rows (4 M-tiles)
    const int wn   = wave >> 1;  // 0..3 -> 32 N cols (2 N-tiles)

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = ((b % (GM * num_n)) / gsz);
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 2; // 0..63
    const int sq = tid & 3;  // 0..3

    float4 ax0[2], ax1[2], bw0[2], bw1[2];
    uint4  ax16[2], bw16[2];

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        const int kc = k0 + 8 * sq;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 64;
            const int mc = min(m0 + r_local, M - 1);
            const int nc = min(n0 + r_local, N - 1);
            if constexpr (X_IS_BF16) {
                const uint16_t * xr = reinterpret_cast<const uint16_t *>(X + (size_t) mc * nb_x1) + kc;
                if (aligned16) {
                    ax16[p] = *reinterpret_cast<const uint4 *>(xr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = xr[i];
                    ax16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(X, nb_x1, nullptr, 0, mc, kc, aligned16 != 0, ax0[p], ax1[p]);
            }
            if constexpr (W_IS_BF16) {
                const uint16_t * wr = reinterpret_cast<const uint16_t *>(W + (size_t) nc * nb_w1) + kc;
                if (aligned16) {
                    bw16[p] = *reinterpret_cast<const uint4 *>(wr);
                } else {
                    uint16_t tmp[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[i] = wr[i];
                    bw16[p] = *reinterpret_cast<const uint4 *>(tmp);
                }
            } else {
                load_act8<ACT_F32>(W, nb_w1, nullptr, 0, nc, kc, aligned16 != 0, bw0[p], bw1[p]);
            }
        }
    };

    auto store_stage = [&]() {
        const int kc = 8 * sq;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r_local = sr + p * 64;
            if constexpr (X_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = ax16[p];
            } else if constexpr (SINGLE_PASS) {
                uint4 hi;
                hi.x = pack_f32x2_to_bf16_u32(ax0[p].x, ax0[p].y);
                hi.y = pack_f32x2_to_bf16_u32(ax0[p].z, ax0[p].w);
                hi.z = pack_f32x2_to_bf16_u32(ax1[p].x, ax1[p].y);
                hi.w = pack_f32x2_to_bf16_u32(ax1[p].z, ax1[p].w);
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = hi;
            } else {
                const float vals[8] = { ax0[p].x, ax0[p].y, ax0[p].z, ax0[p].w, ax1[p].x, ax1[p].y, ax1[p].z, ax1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sA_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sA_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
            if constexpr (W_IS_BF16) {
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = bw16[p];
            } else if constexpr (SINGLE_PASS) {
                uint4 hi;
                hi.x = pack_f32x2_to_bf16_u32(bw0[p].x, bw0[p].y);
                hi.y = pack_f32x2_to_bf16_u32(bw0[p].z, bw0[p].w);
                hi.z = pack_f32x2_to_bf16_u32(bw1[p].x, bw1[p].y);
                hi.w = pack_f32x2_to_bf16_u32(bw1[p].z, bw1[p].w);
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = hi;
            } else {
                const float vals[8] = { bw0[p].x, bw0[p].y, bw0[p].z, bw0[p].w, bw1[p].x, bw1[p].y, bw1[p].z, bw1[p].w };
                uint16_t hi8[8], lo8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint16_t h = f32_to_bf16_rne(vals[i]);
                    hi8[i] = h;
                    lo8[i] = isfinite(vals[i]) ? f32_to_bf16_rne(vals[i] - bf16_bits_to_f32(h)) : 0;
                }
                *reinterpret_cast<uint4 *>(&sB_hi[r_local][kc]) = *reinterpret_cast<const uint4 *>(hi8);
                *reinterpret_cast<uint4 *>(&sB_lo[r_local][kc]) = *reinterpret_cast<const uint4 *>(lo8);
            }
        }
    };

    f8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = 32 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 ah0 = load_hb16(&sA_hi[ar +  0][ks]);
            const hb16 ah1 = load_hb16(&sA_hi[ar + 16][ks]);
            const hb16 ah2 = load_hb16(&sA_hi[ar + 32][ks]);
            const hb16 ah3 = load_hb16(&sA_hi[ar + 48][ks]);
            const hb16 bh0 = load_hb16(&sB_hi[br +  0][ks]);
            const hb16 bh1 = load_hb16(&sB_hi[br + 16][ks]);

            acc[0][0] = wmma_bf16(ah0, bh0, acc[0][0]); acc[1][0] = wmma_bf16(ah1, bh0, acc[1][0]);
            acc[2][0] = wmma_bf16(ah2, bh0, acc[2][0]); acc[3][0] = wmma_bf16(ah3, bh0, acc[3][0]);
            acc[0][1] = wmma_bf16(ah0, bh1, acc[0][1]); acc[1][1] = wmma_bf16(ah1, bh1, acc[1][1]);
            acc[2][1] = wmma_bf16(ah2, bh1, acc[2][1]); acc[3][1] = wmma_bf16(ah3, bh1, acc[3][1]);

            if constexpr (!W_IS_BF16 && !SINGLE_PASS) {
                const hb16 bl0 = load_hb16(&sB_lo[br +  0][ks]);
                const hb16 bl1 = load_hb16(&sB_lo[br + 16][ks]);
                acc[0][0] = wmma_bf16(ah0, bl0, acc[0][0]); acc[1][0] = wmma_bf16(ah1, bl0, acc[1][0]);
                acc[2][0] = wmma_bf16(ah2, bl0, acc[2][0]); acc[3][0] = wmma_bf16(ah3, bl0, acc[3][0]);
                acc[0][1] = wmma_bf16(ah0, bl1, acc[0][1]); acc[1][1] = wmma_bf16(ah1, bl1, acc[1][1]);
                acc[2][1] = wmma_bf16(ah2, bl1, acc[2][1]); acc[3][1] = wmma_bf16(ah3, bl1, acc[3][1]);
            }
            if constexpr (!X_IS_BF16 && !SINGLE_PASS) {
                const hb16 al0 = load_hb16(&sA_lo[ar +  0][ks]);
                const hb16 al1 = load_hb16(&sA_lo[ar + 16][ks]);
                const hb16 al2 = load_hb16(&sA_lo[ar + 32][ks]);
                const hb16 al3 = load_hb16(&sA_lo[ar + 48][ks]);
                acc[0][0] = wmma_bf16(al0, bh0, acc[0][0]); acc[1][0] = wmma_bf16(al1, bh0, acc[1][0]);
                acc[2][0] = wmma_bf16(al2, bh0, acc[2][0]); acc[3][0] = wmma_bf16(al3, bh0, acc[3][0]);
                acc[0][1] = wmma_bf16(al0, bh1, acc[0][1]); acc[1][1] = wmma_bf16(al1, bh1, acc[1][1]);
                acc[2][1] = wmma_bf16(al2, bh1, acc[2][1]); acc[3][1] = wmma_bf16(al3, bh1, acc[3][1]);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    Y[(size_t) m * sd1 + n] = acc[i][j][e] * out_scale;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale, aligned16);
#endif
}

// =================================================================================================
// 4B. Fast 64x256 (8-wave, BK=64) F32-W x MALL-Cached-X16 FP16-WMMA GEMM (MoE Router N=256, K=2048)
//     Reads ffn_norm X16 directly from the 2-entry LRU MALL cache (979 GB/s) & converts F32 W -> FP16.
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_f16_f32_bk64_64x256_kernel(
        const uint8_t  * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float          * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 64;
    constexpr int BN  = 256;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;    // 0..1 -> 32 M rows (2 M-tiles)
    const int wn   = wave >> 1;   // 0..3 -> 64 N cols (4 N-tiles)

    const int num_m = (M + BM - 1) / BM;
    const int b     = blockIdx.x;
    const int mtile = b % num_m;
    const int ntile = b / num_m;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const float * w_row = reinterpret_cast<const float *>(W + (size_t) min(n0 + tid, N - 1) * nb_w1);
    const _Float16 * x_row0 = X16 + (size_t) min(m0 + sr,      M - 1) * ldx + 8 * sq;
    const _Float16 * x_row1 = X16 + (size_t) min(m0 + sr + 32, M - 1) * ldx + 8 * sq;

    u32x4 ra0, ra1;
    f32x4 rw[16];

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = *reinterpret_cast<const u32x4 *>(x_row0 + k0);
        ra1 = *reinterpret_cast<const u32x4 *>(x_row1 + k0);
        const f32x4 * wp = reinterpret_cast<const f32x4 *>(w_row + k0);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            rw[i] = wp[i];
        }
    };

    auto store_stage = [&]() {
        *reinterpret_cast<u32x4 *>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<u32x4 *>(&sA[sr + 32][8 * sq]) = ra1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v0 = rw[2 * i + 0];
            const f32x4 v1 = rw[2 * i + 1];
            uint4 out;
            out.x = pack_f32x2_to_f16_u32(v0[0], v0[1]);
            out.y = pack_f32x2_to_f16_u32(v0[2], v0[3]);
            out.z = pack_f32x2_to_f16_u32(v1[0], v1[1]);
            out.w = pack_f32x2_to_f16_u32(v1[2], v1[3]);
            *reinterpret_cast<uint4 *>(&sB[tid][8 * i]) = out;
        }
    };

    f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 32 * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int m_base = m0 + 32 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 32 * wm + 32 <= M);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + 64 * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = acc[i][j][e] * out_scale;
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = acc[i][j][e] * out_scale;
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// =================================================================================================
// 4C. High-Throughput 128x256 (8-wave, BK=64) Single-Pass BF16-W x F32-X WMMA GEMM (PLE Projections)
//     Halves F32 X DRAM reads vs 128x128 & quadruples WMMAs/barrier (64 WMMAs/slab, 0.75 b128/WMMA)!
// =================================================================================================
__global__ void __launch_bounds__(256)
wmma_gemm_bf16_f32_bk64_128x256_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const uint8_t * __restrict__ X, size_t nb_x1,
        float         * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 256;
    constexpr int WN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) uint16_t sA[BM][LDK];
    __shared__ __align__(16) uint16_t sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const uint16_t * w_row = reinterpret_cast<const uint16_t *>(W + (size_t) min(n0 + tid, N - 1) * nb_w1);
    const float * xr0 = reinterpret_cast<const float *>(X + (size_t) min(m0 + sr +  0, M - 1) * nb_x1) + 8 * sq;
    const float * xr1 = reinterpret_cast<const float *>(X + (size_t) min(m0 + sr + 32, M - 1) * nb_x1) + 8 * sq;
    const float * xr2 = reinterpret_cast<const float *>(X + (size_t) min(m0 + sr + 64, M - 1) * nb_x1) + 8 * sq;
    const float * xr3 = reinterpret_cast<const float *>(X + (size_t) min(m0 + sr + 96, M - 1) * nb_x1) + 8 * sq;

    f32x4 rx0a, rx0b, rx1a, rx1b, rx2a, rx2b, rx3a, rx3b;
    u32x4 rw[8];

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        rx0a = *reinterpret_cast<const f32x4 *>(xr0 + k0); rx0b = *reinterpret_cast<const f32x4 *>(xr0 + k0 + 4);
        rx1a = *reinterpret_cast<const f32x4 *>(xr1 + k0); rx1b = *reinterpret_cast<const f32x4 *>(xr1 + k0 + 4);
        rx2a = *reinterpret_cast<const f32x4 *>(xr2 + k0); rx2b = *reinterpret_cast<const f32x4 *>(xr2 + k0 + 4);
        rx3a = *reinterpret_cast<const f32x4 *>(xr3 + k0); rx3b = *reinterpret_cast<const f32x4 *>(xr3 + k0 + 4);
        const u32x4 * wp = reinterpret_cast<const u32x4 *>(w_row + k0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            rw[i] = wp[i];
        }
    };

    auto pack_bf16_u4 = [](f32x4 a, f32x4 b) -> uint4 {
        uint4 u;
        u.x = pack_f32x2_to_bf16_u32(a[0], a[1]);
        u.y = pack_f32x2_to_bf16_u32(a[2], a[3]);
        u.z = pack_f32x2_to_bf16_u32(b[0], b[1]);
        u.w = pack_f32x2_to_bf16_u32(b[2], b[3]);
        return u;
    };

    auto store_stage = [&]() {
        *reinterpret_cast<uint4 *>(&sA[sr +  0][8 * sq]) = pack_bf16_u4(rx0a, rx0b);
        *reinterpret_cast<uint4 *>(&sA[sr + 32][8 * sq]) = pack_bf16_u4(rx1a, rx1b);
        *reinterpret_cast<uint4 *>(&sA[sr + 64][8 * sq]) = pack_bf16_u4(rx2a, rx2b);
        *reinterpret_cast<uint4 *>(&sA[sr + 96][8 * sq]) = pack_bf16_u4(rx3a, rx3b);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            *reinterpret_cast<u32x4 *>(&sB[tid][8 * i]) = rw[i];
        }
    };

    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = WN * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 a0 = load_hb16(&sA[ar +  0][ks]);
            const hb16 a1 = load_hb16(&sA[ar + 16][ks]);
            const hb16 a2 = load_hb16(&sA[ar + 32][ks]);
            const hb16 a3 = load_hb16(&sA[ar + 48][ks]);
            {
                const hb16 b0 = load_hb16(&sB[br +  0][ks]);
                acc[0][0] = wmma_bf16(a0, b0, acc[0][0]); acc[1][0] = wmma_bf16(a1, b0, acc[1][0]);
                acc[2][0] = wmma_bf16(a2, b0, acc[2][0]); acc[3][0] = wmma_bf16(a3, b0, acc[3][0]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const hb16 b1 = load_hb16(&sB[br + 16][ks]);
                acc[0][1] = wmma_bf16(a0, b1, acc[0][1]); acc[1][1] = wmma_bf16(a1, b1, acc[1][1]);
                acc[2][1] = wmma_bf16(a2, b1, acc[2][1]); acc[3][1] = wmma_bf16(a3, b1, acc[3][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const hb16 b2 = load_hb16(&sB[br + 32][ks]);
                acc[0][2] = wmma_bf16(a0, b2, acc[0][2]); acc[1][2] = wmma_bf16(a1, b2, acc[1][2]);
                acc[2][2] = wmma_bf16(a2, b2, acc[2][2]); acc[3][2] = wmma_bf16(a3, b2, acc[3][2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const hb16 b3 = load_hb16(&sB[br + 48][ks]);
                acc[0][3] = wmma_bf16(a0, b3, acc[0][3]); acc[1][3] = wmma_bf16(a1, b3, acc[1][3]);
                acc[2][3] = wmma_bf16(a2, b3, acc[2][3]); acc[3][3] = wmma_bf16(a3, b3, acc[3][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int m_base = m0 + 64 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 64 * wm + 64 <= M);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + WN * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = acc[i][j][e] * out_scale;
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = acc[i][j][e] * out_scale;
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X, nb_x1, Y, sd1, M, N, K, out_scale);
#endif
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

static bool common_shape_ok(int dev, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int min_m) {
    if (!tensor_is_local_gpu(dev, src0) || !tensor_is_local_gpu(dev, src1) || !tensor_is_local_gpu(dev, dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src1->nb[0] != ggml_type_size(src1->type) ||
        dst->nb[0]  != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (M < min_m || N < 16 || K <= 0 || K > INT32_MAX || N > INT32_MAX || M > INT32_MAX) {
        return false;
    }
    return true;
}

} // namespace wmma1151

// =================================================================================================
// 5. RDNA 3.5 Roofline-Aligned Grouped-MoE FP16-WMMA Pipeline (Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0)
//    - Gate+Up+SwiGLU: BM=64, BN=128 (128 Gate + 128 Up = 256 weight rows), BK=64, 8 waves (256 thr)
//      * 100% SW-pipelined global_load_b128 overlapped with 32 WMMAs/wave/slab (ZERO mmq K=32 rescale!)
//      * Gathers X16 directly from 16 MB MALL-resident pre-packed FP16 (eliminates 128 MB scatter + q8_1!)
//      * Writes padded FP16 glu_compact_f16 (~34 MB MALL-resident -> eliminates second q8_1 quantize!)
//    - Down: BM=64, BN=256, BK=64, 8 waves (256 thr), SW-pipelined, reads glu_compact_f16 from MALL
//      * Writes compact BF16 (when fused with 8-expert reduce) or scattered F32
// =================================================================================================
namespace wmma1151 {

enum MoeWType {
    MOE_W_Q4_K   = 0,
    MOE_W_Q5_K   = 1,
    MOE_W_Q6_K   = 2,
    MOE_W_IQ4_XS = 3,
    MOE_W_Q8_0   = 4,
};

#if GFX1151_WMMA_DEV

static __device__ __forceinline__ void decode_k4_scale_min_pair(
        uint32_t s0, uint32_t s1, uint32_t s2, uint32_t sub64,
        uint32_t & sc0, uint32_t & m0, uint32_t & sc1, uint32_t & m1) {
    const uint32_t sh  = (sub64 & 1U) << 4;
    const uint32_t s0p = s0 >> sh;
    const uint32_t s1p = s1 >> sh;
    const uint32_t s2p = s2 >> sh;
    if ((sub64 & 2U) == 0U) {
        sc0 = s0p & 63U;
        m0  = s1p & 63U;
        sc1 = (s0p >> 8) & 63U;
        m1  = (s1p >> 8) & 63U;
    } else {
        sc0 = (s2p & 15U) | ((s0p >> 2) & 48U);
        m0  = ((s2p >> 4) & 15U) | ((s1p >> 2) & 48U);
        sc1 = ((s2p >> 8) & 15U) | ((s0p >> 10) & 48U);
        m1  = ((s2p >> 12) & 15U) | ((s1p >> 10) & 48U);
    }
}

struct RawQ4K_64 {
    uint4 hdr;
    uint4 q0;
    uint4 q1;
    uint32_t sub64;
};

static __device__ __forceinline__ RawQ4K_64 load_raw_q4_k_64(const uint8_t * row_ptr, int slab) {
    const int sb    = slab >> 2;
    const int sub64 = slab & 3;
    const uint8_t * bp = row_ptr + (size_t) sb * 144;
    RawQ4K_64 r;
    r.hdr   = *reinterpret_cast<const uint4 *>(bp);
    r.q0    = *reinterpret_cast<const uint4 *>(bp + 16 + 32 * sub64);
    r.q1    = *reinterpret_cast<const uint4 *>(bp + 32 + 32 * sub64);
    r.sub64 = (uint32_t) sub64;
    return r;
}

static __device__ __forceinline__ void store_lds_q4_k_64(const RawQ4K_64 & r, _Float16 * dst64) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const h2_t d0_h2   = f32_splat_h2(dall * (float) sc0);
    const h2_t b0_h2   = f32_splat_h2(-dmin * (float) m0);
    const h2_t d1_h2   = f32_splat_h2(dall * (float) sc1);
    const h2_t b1_h2   = f32_splat_h2(-dmin * (float) m1);
    const h2_t neg1024 = h2_t{(_Float16) -1024.0f, (_Float16) -1024.0f};

    auto emit_pair = [&](uint32_t w0, uint32_t w1, int i) {
        const uint32_t lo0 = w0 & 0x0F0F0F0FU;
        const uint32_t lo1 = w1 & 0x0F0F0F0FU;
        const uint32_t hi0 = (w0 >> 4) & 0x0F0F0F0FU;
        const uint32_t hi1 = (w1 >> 4) & 0x0F0F0F0FU;
        uint4 lo, hi;
        lo.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo0, 0x05010500U) + neg1024, d0_h2, b0_h2));
        lo.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo0, 0x05030502U) + neg1024, d0_h2, b0_h2));
        lo.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo1, 0x05010500U) + neg1024, d0_h2, b0_h2));
        lo.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo1, 0x05030502U) + neg1024, d0_h2, b0_h2));
        hi.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi0, 0x05010500U) + neg1024, d1_h2, b1_h2));
        hi.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi0, 0x05030502U) + neg1024, d1_h2, b1_h2));
        hi.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi1, 0x05010500U) + neg1024, d1_h2, b1_h2));
        hi.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi1, 0x05030502U) + neg1024, d1_h2, b1_h2));
        *reinterpret_cast<uint4 *>(dst64 + 8 * i)      = lo;
        *reinterpret_cast<uint4 *>(dst64 + 32 + 8 * i) = hi;
    };
    emit_pair(r.q0.x, r.q0.y, 0);
    emit_pair(r.q0.z, r.q0.w, 1);
    emit_pair(r.q1.x, r.q1.y, 2);
    emit_pair(r.q1.z, r.q1.w, 3);
}

struct RawQ5K_64 {
    uint4 hdr;
    uint4 qh0;
    uint4 qh1;
    uint4 q0;
    uint4 q1;
    uint32_t sub64;
};

static __device__ __forceinline__ RawQ5K_64 load_raw_q5_k_64(const uint8_t * row_ptr, int slab) {
    const int sb    = slab >> 2;
    const int sub64 = slab & 3;
    const uint8_t * bp = row_ptr + (size_t) sb * 176;
    RawQ5K_64 r;
    r.hdr   = *reinterpret_cast<const uint4 *>(bp);
    r.qh0   = *reinterpret_cast<const uint4 *>(bp + 16);
    r.qh1   = *reinterpret_cast<const uint4 *>(bp + 32);
    r.q0    = *reinterpret_cast<const uint4 *>(bp + 48 + 32 * sub64);
    r.q1    = *reinterpret_cast<const uint4 *>(bp + 64 + 32 * sub64);
    r.sub64 = (uint32_t) sub64;
    return r;
}

static __device__ __forceinline__ void store_lds_q5_k_64(const RawQ5K_64 & r, _Float16 * dst64) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const h2_t d0_h2   = f32_splat_h2(dall * (float) sc0);
    const h2_t b0_h2   = f32_splat_h2(-dmin * (float) m0);
    const h2_t d1_h2   = f32_splat_h2(dall * (float) sc1);
    const h2_t b1_h2   = f32_splat_h2(-dmin * (float) m1);
    const h2_t neg1024 = h2_t{(_Float16) -1024.0f, (_Float16) -1024.0f};
    const uint32_t sh0 = r.sub64 * 2U;
    const uint32_t sh1 = sh0 + 1U;

    auto emit_pair = [&](uint32_t w0, uint32_t w1, uint32_t h0, uint32_t h1, int i) {
        const uint32_t lo0 = (w0 & 0x0F0F0F0FU) | (((h0 >> sh0) & 0x01010101U) << 4);
        const uint32_t lo1 = (w1 & 0x0F0F0F0FU) | (((h1 >> sh0) & 0x01010101U) << 4);
        const uint32_t hi0 = ((w0 >> 4) & 0x0F0F0F0FU) | (((h0 >> sh1) & 0x01010101U) << 4);
        const uint32_t hi1 = ((w1 >> 4) & 0x0F0F0F0FU) | (((h1 >> sh1) & 0x01010101U) << 4);
        uint4 lo, hi;
        lo.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo0, 0x05010500U) + neg1024, d0_h2, b0_h2));
        lo.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo0, 0x05030502U) + neg1024, d0_h2, b0_h2));
        lo.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo1, 0x05010500U) + neg1024, d0_h2, b0_h2));
        lo.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(lo1, 0x05030502U) + neg1024, d0_h2, b0_h2));
        hi.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi0, 0x05010500U) + neg1024, d1_h2, b1_h2));
        hi.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi0, 0x05030502U) + neg1024, d1_h2, b1_h2));
        hi.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi1, 0x05010500U) + neg1024, d1_h2, b1_h2));
        hi.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(hi1, 0x05030502U) + neg1024, d1_h2, b1_h2));
        *reinterpret_cast<uint4 *>(dst64 + 8 * i)      = lo;
        *reinterpret_cast<uint4 *>(dst64 + 32 + 8 * i) = hi;
    };
    emit_pair(r.q0.x, r.q0.y, r.qh0.x, r.qh0.y, 0);
    emit_pair(r.q0.z, r.q0.w, r.qh0.z, r.qh0.w, 1);
    emit_pair(r.q1.x, r.q1.y, r.qh1.x, r.qh1.y, 2);
    emit_pair(r.q1.z, r.q1.w, r.qh1.z, r.qh1.w, 3);
}

struct RawIQ4XS_64 {
    uint2 hdr;
    uint4 q0;
    uint4 q1;
    uint32_t sub64;
};

static __device__ __forceinline__ RawIQ4XS_64 load_raw_iq4_xs_64(const uint8_t * row_ptr, int slab) {
    const int sb    = slab >> 2;
    const int sub64 = slab & 3;
    const uint8_t * bp = row_ptr + (size_t) sb * 136;
    RawIQ4XS_64 r;
    r.hdr   = *reinterpret_cast<const uint2 *>(bp);
    r.q0    = *reinterpret_cast<const uint4 *>(bp + 8 + 32 * sub64);
    r.q1    = *reinterpret_cast<const uint4 *>(bp + 24 + 32 * sub64);
    r.sub64 = (uint32_t) sub64;
    return r;
}

static __device__ __forceinline__ void store_lds_iq4_xs_64(const RawIQ4XS_64 & r, _Float16 * dst64) {
    const float d = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const uint32_t sh_bits = r.hdr.x >> 16;
    const uint32_t sl_bits = r.hdr.y;
    const uint32_t ib0 = r.sub64 * 2U;
    const uint32_t ib1 = ib0 + 1U;
    const int ls0 = (int) (((sl_bits >> (4U * ib0)) & 0xFU) | (((sh_bits >> (2U * ib0)) & 3U) << 4)) - 32;
    const int ls1 = (int) (((sl_bits >> (4U * ib1)) & 0xFU) | (((sh_bits >> (2U * ib1)) & 3U) << 4)) - 32;
    const h2_t d0_h2   = f32_splat_h2(d * (float) ls0);
    const h2_t d1_h2   = f32_splat_h2(d * (float) ls1);
    const h2_t neg1152 = h2_t{(_Float16) -1152.0f, (_Float16) -1152.0f};

    auto emit_block32 = [&](const uint4 & qv, h2_t ds_h2, _Float16 * out32) {
        const int2 p0 = get_int_from_table_16((int) qv.x, kvalues_iq4nl);
        const int2 p1 = get_int_from_table_16((int) qv.y, kvalues_iq4nl);
        const int2 p2 = get_int_from_table_16((int) qv.z, kvalues_iq4nl);
        const int2 p3 = get_int_from_table_16((int) qv.w, kvalues_iq4nl);
        auto emit8 = [&](uint32_t a, uint32_t b, _Float16 * dst8) {
            const uint32_t ua = a ^ 0x80808080U;
            const uint32_t ub = b ^ 0x80808080U;
            uint4 h;
            h.x = h2_to_u32((unpack_u8x2_biased_h2(ua, 0x05010500U) + neg1152) * ds_h2);
            h.y = h2_to_u32((unpack_u8x2_biased_h2(ua, 0x05030502U) + neg1152) * ds_h2);
            h.z = h2_to_u32((unpack_u8x2_biased_h2(ub, 0x05010500U) + neg1152) * ds_h2);
            h.w = h2_to_u32((unpack_u8x2_biased_h2(ub, 0x05030502U) + neg1152) * ds_h2);
            *reinterpret_cast<uint4 *>(dst8) = h;
        };
        emit8((uint32_t) p0.x, (uint32_t) p1.x, out32 +  0);
        emit8((uint32_t) p2.x, (uint32_t) p3.x, out32 +  8);
        emit8((uint32_t) p0.y, (uint32_t) p1.y, out32 + 16);
        emit8((uint32_t) p2.y, (uint32_t) p3.y, out32 + 24);
    };
    emit_block32(r.q0, d0_h2, dst64 +  0);
    emit_block32(r.q1, d1_h2, dst64 + 32);
}

struct RawQ6K_64 {
    uint32_t ql[16];
    uint32_t qh[8];
    uint32_t sc;
    uint32_t d_half;
};

static __device__ __forceinline__ RawQ6K_64 load_raw_q6_k_64(const uint8_t * row_ptr, int slab) {
    const int sb    = slab >> 2;
    const int sub64 = slab & 3;
    const int ip    = sub64 >> 1;
    const int half  = sub64 & 1;
    const uint8_t * bp = row_ptr + (size_t) sb * 210;
    RawQ6K_64 r;
    const uint8_t * qlp = bp + 64 * ip;
    const uint8_t * qhp = bp + 128 + 32 * ip;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        r.ql[i] = ld32_align2(qlp + 4 * i);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.qh[i] = ld32_align2(qhp + 4 * i);
    }
    r.sc     = ld32_align2(bp + 192 + 8 * ip + 4 * half);
    r.d_half = (uint32_t) (*reinterpret_cast<const uint16_t *>(bp + 208)) | ((uint32_t) half << 16);
    return r;
}

static __device__ __forceinline__ void store_lds_q6_k_64(const RawQ6K_64 & r, _Float16 * dst64) {
    const float d    = fp16_bits_to_f32((uint16_t) (r.d_half & 0xFFFFU));
    const int   half = (int) (r.d_half >> 16);
    const h2_t d0_h2   = f32_splat_h2(d * (float) (int8_t) (r.sc & 0xFFU));
    const h2_t d1_h2   = f32_splat_h2(d * (float) (int8_t) ((r.sc >>  8) & 0xFFU));
    const h2_t d2_h2   = f32_splat_h2(d * (float) (int8_t) ((r.sc >> 16) & 0xFFU));
    const h2_t d3_h2   = f32_splat_h2(d * (float) (int8_t) ((r.sc >> 24) & 0xFFU));
    const h2_t neg1056 = h2_t{(_Float16) -1056.0f, (_Float16) -1056.0f};
    const uint32_t qsh  = half ? 4U : 0U;
    const uint32_t hsh0 = half ? 4U : 0U;
    const uint32_t hsh2 = half ? 6U : 2U;

    auto emit8 = [&](uint32_t ql0, uint32_t ql1, uint32_t qh0, uint32_t qh1, uint32_t hsh, h2_t ds_h2, _Float16 * dst8) {
        const uint32_t v0 = ((ql0 >> qsh) & 0x0F0F0F0FU) | (((qh0 >> hsh) & 0x03030303U) << 4);
        const uint32_t v1 = ((ql1 >> qsh) & 0x0F0F0F0FU) | (((qh1 >> hsh) & 0x03030303U) << 4);
        uint4 h;
        h.x = h2_to_u32((unpack_u8x2_biased_h2(v0, 0x05010500U) + neg1056) * ds_h2);
        h.y = h2_to_u32((unpack_u8x2_biased_h2(v0, 0x05030502U) + neg1056) * ds_h2);
        h.z = h2_to_u32((unpack_u8x2_biased_h2(v1, 0x05010500U) + neg1056) * ds_h2);
        h.w = h2_to_u32((unpack_u8x2_biased_h2(v1, 0x05030502U) + neg1056) * ds_h2);
        *reinterpret_cast<uint4 *>(dst8) = h;
    };
    emit8(r.ql[ 0], r.ql[ 1], r.qh[0], r.qh[1], hsh0, d0_h2, dst64 +  0);
    emit8(r.ql[ 2], r.ql[ 3], r.qh[2], r.qh[3], hsh0, d0_h2, dst64 +  8);
    emit8(r.ql[ 4], r.ql[ 5], r.qh[4], r.qh[5], hsh0, d1_h2, dst64 + 16);
    emit8(r.ql[ 6], r.ql[ 7], r.qh[6], r.qh[7], hsh0, d1_h2, dst64 + 24);
    emit8(r.ql[ 8], r.ql[ 9], r.qh[0], r.qh[1], hsh2, d2_h2, dst64 + 32);
    emit8(r.ql[10], r.ql[11], r.qh[2], r.qh[3], hsh2, d2_h2, dst64 + 40);
    emit8(r.ql[12], r.ql[13], r.qh[4], r.qh[5], hsh2, d3_h2, dst64 + 48);
    emit8(r.ql[14], r.ql[15], r.qh[6], r.qh[7], hsh2, d3_h2, dst64 + 56);
}

template <int WTYPE> struct MoeRawW;
template <> struct MoeRawW<MOE_W_Q4_K>   { using type = RawQ4K_64;    };
template <> struct MoeRawW<MOE_W_Q5_K>   { using type = RawQ5K_64;    };
template <> struct MoeRawW<MOE_W_Q6_K>   { using type = RawQ6K_64;    };
template <> struct MoeRawW<MOE_W_IQ4_XS> { using type = RawIQ4XS_64;  };
template <> struct MoeRawW<MOE_W_Q8_0>   { using type = RawQ8_0_Pair; };

template <int WTYPE>
static __device__ __forceinline__ typename MoeRawW<WTYPE>::type load_moe_raw_64(const uint8_t * row_ptr, int slab) {
    if constexpr (WTYPE == MOE_W_Q4_K)        return load_raw_q4_k_64(row_ptr, slab);
    else if constexpr (WTYPE == MOE_W_Q5_K)   return load_raw_q5_k_64(row_ptr, slab);
    else if constexpr (WTYPE == MOE_W_Q6_K)   return load_raw_q6_k_64(row_ptr, slab);
    else if constexpr (WTYPE == MOE_W_IQ4_XS) return load_raw_iq4_xs_64(row_ptr, slab);
    else                                      return load_raw_q8_0_pair_aligned4(row_ptr, slab);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_fast(float f) {
    // Fast round-to-nearest-even without NaN branch (inputs are finite dequantized weights / activations)
    uint32_t u = __float_as_uint(f);
    u += 0x7fffU + ((u >> 16) & 1U);
    return (uint16_t) (u >> 16);
}

static __device__ __forceinline__ void store_lds_q4_k_64_bf16(const RawQ4K_64 & r, uint16_t * dst64) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const float d0 = dall * (float) sc0;
    const float b0 = -dmin * (float) m0;
    const float d1 = dall * (float) sc1;
    const float b1 = -dmin * (float) m1;

    auto emit_pair = [&](uint32_t w0, uint32_t w1, int i) {
        uint4 lo, hi;
        lo.x = pack_f32x2_to_bf16_u32(fmaf(d0, (float) (w0 & 0xFU),         b0), fmaf(d0, (float) ((w0 >>  8) & 0xFU), b0));
        lo.y = pack_f32x2_to_bf16_u32(fmaf(d0, (float) ((w0 >> 16) & 0xFU), b0), fmaf(d0, (float) ((w0 >> 24) & 0xFU), b0));
        lo.z = pack_f32x2_to_bf16_u32(fmaf(d0, (float) (w1 & 0xFU),         b0), fmaf(d0, (float) ((w1 >>  8) & 0xFU), b0));
        lo.w = pack_f32x2_to_bf16_u32(fmaf(d0, (float) ((w1 >> 16) & 0xFU), b0), fmaf(d0, (float) ((w1 >> 24) & 0xFU), b0));
        hi.x = pack_f32x2_to_bf16_u32(fmaf(d1, (float) ((w0 >>  4) & 0xFU), b1), fmaf(d1, (float) ((w0 >> 12) & 0xFU), b1));
        hi.y = pack_f32x2_to_bf16_u32(fmaf(d1, (float) ((w0 >> 20) & 0xFU), b1), fmaf(d1, (float) ((w0 >> 28) & 0xFU), b1));
        hi.z = pack_f32x2_to_bf16_u32(fmaf(d1, (float) ((w1 >>  4) & 0xFU), b1), fmaf(d1, (float) ((w1 >> 12) & 0xFU), b1));
        hi.w = pack_f32x2_to_bf16_u32(fmaf(d1, (float) ((w1 >> 20) & 0xFU), b1), fmaf(d1, (float) ((w1 >> 28) & 0xFU), b1));
        *reinterpret_cast<uint4 *>(dst64 + 8 * i)      = lo;
        *reinterpret_cast<uint4 *>(dst64 + 32 + 8 * i) = hi;
    };
    emit_pair(r.q0.x, r.q0.y, 0);
    emit_pair(r.q0.z, r.q0.w, 1);
    emit_pair(r.q1.x, r.q1.y, 2);
    emit_pair(r.q1.z, r.q1.w, 3);
}

static __device__ __forceinline__ void store_lds_q5_k_64_bf16(const RawQ5K_64 & r, uint16_t * dst64) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const float d0 = dall * (float) sc0;
    const float b0 = -dmin * (float) m0;
    const float d1 = dall * (float) sc1;
    const float b1 = -dmin * (float) m1;
    const uint32_t sh0 = r.sub64 * 2U;
    const uint32_t sh1 = sh0 + 1U;

    auto emit_pair = [&](uint32_t w0, uint32_t w1, uint32_t h0, uint32_t h1, int i) {
        const uint32_t lo0 = (w0 & 0x0F0F0F0FU) | (((h0 >> sh0) & 0x01010101U) << 4);
        const uint32_t lo1 = (w1 & 0x0F0F0F0FU) | (((h1 >> sh0) & 0x01010101U) << 4);
        const uint32_t hi0 = ((w0 >> 4) & 0x0F0F0F0FU) | (((h0 >> sh1) & 0x01010101U) << 4);
        const uint32_t hi1 = ((w1 >> 4) & 0x0F0F0F0FU) | (((h1 >> sh1) & 0x01010101U) << 4);
        uint4 lo, hi;
        lo.x = pack_f32x2_to_bf16_u32(fmaf(d0, (float) (lo0 & 0xFFU),         b0), fmaf(d0, (float) ((lo0 >>  8) & 0xFFU), b0));
        lo.y = pack_f32x2_to_bf16_u32(fmaf(d0, (float) ((lo0 >> 16) & 0xFFU), b0), fmaf(d0, (float) ((lo0 >> 24) & 0xFFU), b0));
        lo.z = pack_f32x2_to_bf16_u32(fmaf(d0, (float) (lo1 & 0xFFU),         b0), fmaf(d0, (float) ((lo1 >>  8) & 0xFFU), b0));
        lo.w = pack_f32x2_to_bf16_u32(fmaf(d0, (float) ((lo1 >> 16) & 0xFFU), b0), fmaf(d0, (float) ((lo1 >> 24) & 0xFFU), b0));
        hi.x = pack_f32x2_to_bf16_u32(fmaf(d1, (float) (hi0 & 0xFFU),         b1), fmaf(d1, (float) ((hi0 >>  8) & 0xFFU), b1));
        hi.y = pack_f32x2_to_bf16_u32(fmaf(d1, (float) ((hi0 >> 16) & 0xFFU), b1), fmaf(d1, (float) ((hi0 >> 24) & 0xFFU), b1));
        hi.z = pack_f32x2_to_bf16_u32(fmaf(d1, (float) (hi1 & 0xFFU),         b1), fmaf(d1, (float) ((hi1 >>  8) & 0xFFU), b1));
        hi.w = pack_f32x2_to_bf16_u32(fmaf(d1, (float) ((hi1 >> 16) & 0xFFU), b1), fmaf(d1, (float) ((hi1 >> 24) & 0xFFU), b1));
        *reinterpret_cast<uint4 *>(dst64 + 8 * i)      = lo;
        *reinterpret_cast<uint4 *>(dst64 + 32 + 8 * i) = hi;
    };
    emit_pair(r.q0.x, r.q0.y, r.qh0.x, r.qh0.y, 0);
    emit_pair(r.q0.z, r.q0.w, r.qh0.z, r.qh0.w, 1);
    emit_pair(r.q1.x, r.q1.y, r.qh1.x, r.qh1.y, 2);
    emit_pair(r.q1.z, r.q1.w, r.qh1.z, r.qh1.w, 3);
}

static __device__ __forceinline__ void store_lds_iq4_xs_64_bf16(const RawIQ4XS_64 & r, uint16_t * dst64) {
    const float d = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const uint32_t sh_bits = r.hdr.x >> 16;
    const uint32_t sl_bits = r.hdr.y;
    const uint32_t ib0 = r.sub64 * 2U;
    const uint32_t ib1 = ib0 + 1U;
    const int ls0 = (int) (((sl_bits >> (4U * ib0)) & 0xFU) | (((sh_bits >> (2U * ib0)) & 3U) << 4)) - 32;
    const int ls1 = (int) (((sl_bits >> (4U * ib1)) & 0xFU) | (((sh_bits >> (2U * ib1)) & 3U) << 4)) - 32;
    const float d0 = d * (float) ls0;
    const float d1 = d * (float) ls1;

    auto emit_block32 = [&](const uint4 & qv, float ds, uint16_t * out32) {
        const int2 p0 = get_int_from_table_16((int) qv.x, kvalues_iq4nl);
        const int2 p1 = get_int_from_table_16((int) qv.y, kvalues_iq4nl);
        const int2 p2 = get_int_from_table_16((int) qv.z, kvalues_iq4nl);
        const int2 p3 = get_int_from_table_16((int) qv.w, kvalues_iq4nl);
        auto emit8 = [&](uint32_t a, uint32_t b, uint16_t * dst8) {
            uint4 h;
            h.x = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) (a & 0xFFU),         ds * (float) (int8_t) ((a >>  8) & 0xFFU));
            h.y = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) ((a >> 16) & 0xFFU), ds * (float) (int8_t) ((a >> 24) & 0xFFU));
            h.z = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) (b & 0xFFU),         ds * (float) (int8_t) ((b >>  8) & 0xFFU));
            h.w = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) ((b >> 16) & 0xFFU), ds * (float) (int8_t) ((b >> 24) & 0xFFU));
            *reinterpret_cast<uint4 *>(dst8) = h;
        };
        emit8((uint32_t) p0.x, (uint32_t) p1.x, out32 +  0);
        emit8((uint32_t) p2.x, (uint32_t) p3.x, out32 +  8);
        emit8((uint32_t) p0.y, (uint32_t) p1.y, out32 + 16);
        emit8((uint32_t) p2.y, (uint32_t) p3.y, out32 + 24);
    };
    emit_block32(r.q0, d0, dst64 +  0);
    emit_block32(r.q1, d1, dst64 + 32);
}

static __device__ __forceinline__ void store_lds_q6_k_64_bf16(const RawQ6K_64 & r, uint16_t * dst64) {
    const float d    = fp16_bits_to_f32((uint16_t) (r.d_half & 0xFFFFU));
    const int   half = (int) (r.d_half >> 16);
    const float d0 = d * (float) (int8_t) (r.sc & 0xFFU);
    const float d1 = d * (float) (int8_t) ((r.sc >>  8) & 0xFFU);
    const float d2 = d * (float) (int8_t) ((r.sc >> 16) & 0xFFU);
    const float d3 = d * (float) (int8_t) ((r.sc >> 24) & 0xFFU);
    const uint32_t qsh  = half ? 4U : 0U;
    const uint32_t hsh0 = half ? 4U : 0U;
    const uint32_t hsh2 = half ? 6U : 2U;

    auto emit8 = [&](uint32_t ql0, uint32_t ql1, uint32_t qh0, uint32_t qh1, uint32_t hsh, float ds, uint16_t * dst8) {
        const uint32_t v0 = ((ql0 >> qsh) & 0x0F0F0F0FU) | (((qh0 >> hsh) & 0x03030303U) << 4);
        const uint32_t v1 = ((ql1 >> qsh) & 0x0F0F0F0FU) | (((qh1 >> hsh) & 0x03030303U) << 4);
        uint4 h;
        h.x = pack_f32x2_to_bf16_u32(ds * (float) ((int) (v0 & 0xFFU)         - 32), ds * (float) ((int) ((v0 >>  8) & 0xFFU) - 32));
        h.y = pack_f32x2_to_bf16_u32(ds * (float) ((int) ((v0 >> 16) & 0xFFU) - 32), ds * (float) ((int) ((v0 >> 24) & 0xFFU) - 32));
        h.z = pack_f32x2_to_bf16_u32(ds * (float) ((int) (v1 & 0xFFU)         - 32), ds * (float) ((int) ((v1 >>  8) & 0xFFU) - 32));
        h.w = pack_f32x2_to_bf16_u32(ds * (float) ((int) ((v1 >> 16) & 0xFFU) - 32), ds * (float) ((int) ((v1 >> 24) & 0xFFU) - 32));
        *reinterpret_cast<uint4 *>(dst8) = h;
    };
    emit8(r.ql[ 0], r.ql[ 1], r.qh[0], r.qh[1], hsh0, d0, dst64 +  0);
    emit8(r.ql[ 2], r.ql[ 3], r.qh[2], r.qh[3], hsh0, d0, dst64 +  8);
    emit8(r.ql[ 4], r.ql[ 5], r.qh[4], r.qh[5], hsh0, d1, dst64 + 16);
    emit8(r.ql[ 6], r.ql[ 7], r.qh[6], r.qh[7], hsh0, d1, dst64 + 24);
    emit8(r.ql[ 8], r.ql[ 9], r.qh[0], r.qh[1], hsh2, d2, dst64 + 32);
    emit8(r.ql[10], r.ql[11], r.qh[2], r.qh[3], hsh2, d2, dst64 + 40);
    emit8(r.ql[12], r.ql[13], r.qh[4], r.qh[5], hsh2, d3, dst64 + 48);
    emit8(r.ql[14], r.ql[15], r.qh[6], r.qh[7], hsh2, d3, dst64 + 56);
}

static __device__ __forceinline__ void store_lds_q8_0_pair_bf16(const RawQ8_0_Pair & r, uint16_t * dst64) {
    const float d0 = fp16_bits_to_f32((uint16_t) (r.w[0] & 0xFFFFU));
    const float d1 = fp16_bits_to_f32((uint16_t) (r.w[8] >> 16));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = (r.w[2 * i + 0] >> 16) | (r.w[2 * i + 1] << 16);
        const uint32_t w1 = (r.w[2 * i + 1] >> 16) | (r.w[2 * i + 2] << 16);
        uint4 out;
        out.x = pack_f32x2_to_bf16_u32(d0 * (float) (int8_t) (w0 & 0xFFU),         d0 * (float) (int8_t) ((w0 >>  8) & 0xFFU));
        out.y = pack_f32x2_to_bf16_u32(d0 * (float) (int8_t) ((w0 >> 16) & 0xFFU), d0 * (float) (int8_t) ((w0 >> 24) & 0xFFU));
        out.z = pack_f32x2_to_bf16_u32(d0 * (float) (int8_t) (w1 & 0xFFU),         d0 * (float) (int8_t) ((w1 >>  8) & 0xFFU));
        out.w = pack_f32x2_to_bf16_u32(d0 * (float) (int8_t) ((w1 >> 16) & 0xFFU), d0 * (float) (int8_t) ((w1 >> 24) & 0xFFU));
        *reinterpret_cast<uint4 *>(dst64 + 8 * i) = out;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = r.w[9 + 2 * i + 0];
        const uint32_t w1 = r.w[9 + 2 * i + 1];
        uint4 out;
        out.x = pack_f32x2_to_bf16_u32(d1 * (float) (int8_t) (w0 & 0xFFU),         d1 * (float) (int8_t) ((w0 >>  8) & 0xFFU));
        out.y = pack_f32x2_to_bf16_u32(d1 * (float) (int8_t) ((w0 >> 16) & 0xFFU), d1 * (float) (int8_t) ((w0 >> 24) & 0xFFU));
        out.z = pack_f32x2_to_bf16_u32(d1 * (float) (int8_t) (w1 & 0xFFU),         d1 * (float) (int8_t) ((w1 >>  8) & 0xFFU));
        out.w = pack_f32x2_to_bf16_u32(d1 * (float) (int8_t) ((w1 >> 16) & 0xFFU), d1 * (float) (int8_t) ((w1 >> 24) & 0xFFU));
        *reinterpret_cast<uint4 *>(dst64 + 32 + 8 * i) = out;
    }
}

template <int WTYPE>
static __device__ __forceinline__ void store_moe_lds_64_bf16(const typename MoeRawW<WTYPE>::type & r, uint16_t * dst64) {
    if constexpr (WTYPE == MOE_W_Q4_K)        store_lds_q4_k_64_bf16(r, dst64);
    else if constexpr (WTYPE == MOE_W_Q5_K)   store_lds_q5_k_64_bf16(r, dst64);
    else if constexpr (WTYPE == MOE_W_Q6_K)   store_lds_q6_k_64_bf16(r, dst64);
    else if constexpr (WTYPE == MOE_W_IQ4_XS) store_lds_iq4_xs_64_bf16(r, dst64);
    else                                      store_lds_q8_0_pair_bf16(r, dst64);
}

template <int WTYPE>
static __device__ __forceinline__ void store_moe_lds_64(const typename MoeRawW<WTYPE>::type & r, _Float16 * dst64) {
    if constexpr (WTYPE == MOE_W_Q4_K)        store_lds_q4_k_64(r, dst64);
    else if constexpr (WTYPE == MOE_W_Q5_K)   store_lds_q5_k_64(r, dst64);
    else if constexpr (WTYPE == MOE_W_Q6_K)   store_lds_q6_k_64(r, dst64);
    else if constexpr (WTYPE == MOE_W_IQ4_XS) store_lds_iq4_xs_64(r, dst64);
    else                                      store_lds_q8_0_pair(r, dst64);
}

// Half-slab (32-weight) split dequantizers for double-buffered BK=32 MoE BM=64 kernels
template <int HALF>
static __device__ __forceinline__ void store_lds_q4_k_32(const RawQ4K_64 & r, _Float16 * dst32) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const h2_t d_h2    = f32_splat_h2(dall * (float) (HALF == 0 ? sc0 : sc1));
    const h2_t b_h2    = f32_splat_h2(-dmin * (float) (HALF == 0 ? m0 : m1));
    const h2_t neg1024 = h2_t{(_Float16) -1024.0f, (_Float16) -1024.0f};

    auto emit_half = [&](uint32_t w0, uint32_t w1, int i) {
        const uint32_t v0 = (HALF == 0) ? (w0 & 0x0F0F0F0FU) : ((w0 >> 4) & 0x0F0F0F0FU);
        const uint32_t v1 = (HALF == 0) ? (w1 & 0x0F0F0F0FU) : ((w1 >> 4) & 0x0F0F0F0FU);
        uint4 out;
        out.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v0, 0x05010500U) + neg1024, d_h2, b_h2));
        out.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v0, 0x05030502U) + neg1024, d_h2, b_h2));
        out.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v1, 0x05010500U) + neg1024, d_h2, b_h2));
        out.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v1, 0x05030502U) + neg1024, d_h2, b_h2));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    };
    emit_half(r.q0.x, r.q0.y, 0);
    emit_half(r.q0.z, r.q0.w, 1);
    emit_half(r.q1.x, r.q1.y, 2);
    emit_half(r.q1.z, r.q1.w, 3);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q5_k_32(const RawQ5K_64 & r, _Float16 * dst32) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const h2_t d_h2    = f32_splat_h2(dall * (float) (HALF == 0 ? sc0 : sc1));
    const h2_t b_h2    = f32_splat_h2(-dmin * (float) (HALF == 0 ? m0 : m1));
    const h2_t neg1024 = h2_t{(_Float16) -1024.0f, (_Float16) -1024.0f};
    const uint32_t sh  = r.sub64 * 2U + (uint32_t) HALF;

    auto emit_half = [&](uint32_t w0, uint32_t w1, uint32_t h0, uint32_t h1, int i) {
        const uint32_t v0 = ((HALF == 0 ? w0 : (w0 >> 4)) & 0x0F0F0F0FU) | (((h0 >> sh) & 0x01010101U) << 4);
        const uint32_t v1 = ((HALF == 0 ? w1 : (w1 >> 4)) & 0x0F0F0F0FU) | (((h1 >> sh) & 0x01010101U) << 4);
        uint4 out;
        out.x = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v0, 0x05010500U) + neg1024, d_h2, b_h2));
        out.y = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v0, 0x05030502U) + neg1024, d_h2, b_h2));
        out.z = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v1, 0x05010500U) + neg1024, d_h2, b_h2));
        out.w = h2_to_u32(pk_fma_h2(unpack_u8x2_biased_h2(v1, 0x05030502U) + neg1024, d_h2, b_h2));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    };
    emit_half(r.q0.x, r.q0.y, r.qh0.x, r.qh0.y, 0);
    emit_half(r.q0.z, r.q0.w, r.qh0.z, r.qh0.w, 1);
    emit_half(r.q1.x, r.q1.y, r.qh1.x, r.qh1.y, 2);
    emit_half(r.q1.z, r.q1.w, r.qh1.z, r.qh1.w, 3);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_iq4_xs_32(const RawIQ4XS_64 & r, _Float16 * dst32) {
    const float d = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const uint32_t sh_bits = r.hdr.x >> 16;
    const uint32_t sl_bits = r.hdr.y;
    const uint32_t ib = r.sub64 * 2U + (uint32_t) HALF;
    const int ls = (int) (((sl_bits >> (4U * ib)) & 0xFU) | (((sh_bits >> (2U * ib)) & 3U) << 4)) - 32;
    const h2_t ds_h2   = f32_splat_h2(d * (float) ls);
    const h2_t neg1152 = h2_t{(_Float16) -1152.0f, (_Float16) -1152.0f};
    const uint4 qv = (HALF == 0) ? r.q0 : r.q1;
    const int2 p0 = get_int_from_table_16((int) qv.x, kvalues_iq4nl);
    const int2 p1 = get_int_from_table_16((int) qv.y, kvalues_iq4nl);
    const int2 p2 = get_int_from_table_16((int) qv.z, kvalues_iq4nl);
    const int2 p3 = get_int_from_table_16((int) qv.w, kvalues_iq4nl);
    auto emit8 = [&](uint32_t a, uint32_t b, _Float16 * dst8) {
        const uint32_t ua = a ^ 0x80808080U;
        const uint32_t ub = b ^ 0x80808080U;
        uint4 h;
        h.x = h2_to_u32((unpack_u8x2_biased_h2(ua, 0x05010500U) + neg1152) * ds_h2);
        h.y = h2_to_u32((unpack_u8x2_biased_h2(ua, 0x05030502U) + neg1152) * ds_h2);
        h.z = h2_to_u32((unpack_u8x2_biased_h2(ub, 0x05010500U) + neg1152) * ds_h2);
        h.w = h2_to_u32((unpack_u8x2_biased_h2(ub, 0x05030502U) + neg1152) * ds_h2);
        *reinterpret_cast<uint4 *>(dst8) = h;
    };
    emit8((uint32_t) p0.x, (uint32_t) p1.x, dst32 +  0);
    emit8((uint32_t) p2.x, (uint32_t) p3.x, dst32 +  8);
    emit8((uint32_t) p0.y, (uint32_t) p1.y, dst32 + 16);
    emit8((uint32_t) p2.y, (uint32_t) p3.y, dst32 + 24);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q6_k_32(const RawQ6K_64 & r, _Float16 * dst32) {
    const float d    = fp16_bits_to_f32((uint16_t) (r.d_half & 0xFFFFU));
    const int   half = (int) (r.d_half >> 16);
    const h2_t da_h2 = f32_splat_h2(d * (float) (int8_t) ((r.sc >> (HALF == 0 ?  0 : 16)) & 0xFFU));
    const h2_t db_h2 = f32_splat_h2(d * (float) (int8_t) ((r.sc >> (HALF == 0 ?  8 : 24)) & 0xFFU));
    const h2_t neg1056 = h2_t{(_Float16) -1056.0f, (_Float16) -1056.0f};
    const uint32_t qsh = half ? 4U : 0U;
    const uint32_t hsh = (HALF == 0) ? (half ? 4U : 0U) : (half ? 6U : 2U);
    constexpr int qoff = HALF * 8;
    auto emit8 = [&](uint32_t ql0, uint32_t ql1, uint32_t qh0, uint32_t qh1, h2_t ds_h2, _Float16 * dst8) {
        const uint32_t v0 = ((ql0 >> qsh) & 0x0F0F0F0FU) | (((qh0 >> hsh) & 0x03030303U) << 4);
        const uint32_t v1 = ((ql1 >> qsh) & 0x0F0F0F0FU) | (((qh1 >> hsh) & 0x03030303U) << 4);
        uint4 h;
        h.x = h2_to_u32((unpack_u8x2_biased_h2(v0, 0x05010500U) + neg1056) * ds_h2);
        h.y = h2_to_u32((unpack_u8x2_biased_h2(v0, 0x05030502U) + neg1056) * ds_h2);
        h.z = h2_to_u32((unpack_u8x2_biased_h2(v1, 0x05010500U) + neg1056) * ds_h2);
        h.w = h2_to_u32((unpack_u8x2_biased_h2(v1, 0x05030502U) + neg1056) * ds_h2);
        *reinterpret_cast<uint4 *>(dst8) = h;
    };
    emit8(r.ql[qoff + 0], r.ql[qoff + 1], r.qh[0], r.qh[1], da_h2, dst32 +  0);
    emit8(r.ql[qoff + 2], r.ql[qoff + 3], r.qh[2], r.qh[3], da_h2, dst32 +  8);
    emit8(r.ql[qoff + 4], r.ql[qoff + 5], r.qh[4], r.qh[5], db_h2, dst32 + 16);
    emit8(r.ql[qoff + 6], r.ql[qoff + 7], r.qh[6], r.qh[7], db_h2, dst32 + 24);
}

template <int WTYPE, int HALF>
static __device__ __forceinline__ void store_moe_lds_32(const typename MoeRawW<WTYPE>::type & r, _Float16 * dst32) {
    if constexpr (WTYPE == MOE_W_Q4_K)        store_lds_q4_k_32<HALF>(r, dst32);
    else if constexpr (WTYPE == MOE_W_Q5_K)   store_lds_q5_k_32<HALF>(r, dst32);
    else if constexpr (WTYPE == MOE_W_Q6_K)   store_lds_q6_k_32<HALF>(r, dst32);
    else if constexpr (WTYPE == MOE_W_IQ4_XS) store_lds_iq4_xs_32<HALF>(r, dst32);
    else                                      store_lds_q8_0_pair_half<HALF>(r, dst32);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q4_k_32_bf16(const RawQ4K_64 & r, uint16_t * dst32) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const float ds = dall * (float) (HALF == 0 ? sc0 : sc1);
    const float bs = -dmin * (float) (HALF == 0 ? m0 : m1);
    auto emit_half = [&](uint32_t w0, uint32_t w1, int i) {
        const uint32_t v0 = (HALF == 0) ? (w0 & 0x0F0F0F0FU) : ((w0 >> 4) & 0x0F0F0F0FU);
        const uint32_t v1 = (HALF == 0) ? (w1 & 0x0F0F0F0FU) : ((w1 >> 4) & 0x0F0F0F0FU);
        uint4 out;
        out.x = pack_f32x2_to_bf16_u32(fmaf(ds, (float) (v0 & 0xFFU),         bs), fmaf(ds, (float) ((v0 >>  8) & 0xFFU), bs));
        out.y = pack_f32x2_to_bf16_u32(fmaf(ds, (float) ((v0 >> 16) & 0xFFU), bs), fmaf(ds, (float) ((v0 >> 24) & 0xFFU), bs));
        out.z = pack_f32x2_to_bf16_u32(fmaf(ds, (float) (v1 & 0xFFU),         bs), fmaf(ds, (float) ((v1 >>  8) & 0xFFU), bs));
        out.w = pack_f32x2_to_bf16_u32(fmaf(ds, (float) ((v1 >> 16) & 0xFFU), bs), fmaf(ds, (float) ((v1 >> 24) & 0xFFU), bs));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    };
    emit_half(r.q0.x, r.q0.y, 0);
    emit_half(r.q0.z, r.q0.w, 1);
    emit_half(r.q1.x, r.q1.y, 2);
    emit_half(r.q1.z, r.q1.w, 3);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q5_k_32_bf16(const RawQ5K_64 & r, uint16_t * dst32) {
    const float dall = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const float dmin = fp16_bits_to_f32((uint16_t) (r.hdr.x >> 16));
    uint32_t sc0, m0, sc1, m1;
    decode_k4_scale_min_pair(r.hdr.y, r.hdr.z, r.hdr.w, r.sub64, sc0, m0, sc1, m1);
    const float ds = dall * (float) (HALF == 0 ? sc0 : sc1);
    const float bs = -dmin * (float) (HALF == 0 ? m0 : m1);
    const uint32_t sh = r.sub64 * 2U + (uint32_t) HALF;
    auto emit_half = [&](uint32_t w0, uint32_t w1, uint32_t h0, uint32_t h1, int i) {
        const uint32_t v0 = ((HALF == 0 ? w0 : (w0 >> 4)) & 0x0F0F0F0FU) | (((h0 >> sh) & 0x01010101U) << 4);
        const uint32_t v1 = ((HALF == 0 ? w1 : (w1 >> 4)) & 0x0F0F0F0FU) | (((h1 >> sh) & 0x01010101U) << 4);
        uint4 out;
        out.x = pack_f32x2_to_bf16_u32(fmaf(ds, (float) (v0 & 0xFFU),         bs), fmaf(ds, (float) ((v0 >>  8) & 0xFFU), bs));
        out.y = pack_f32x2_to_bf16_u32(fmaf(ds, (float) ((v0 >> 16) & 0xFFU), bs), fmaf(ds, (float) ((v0 >> 24) & 0xFFU), bs));
        out.z = pack_f32x2_to_bf16_u32(fmaf(ds, (float) (v1 & 0xFFU),         bs), fmaf(ds, (float) ((v1 >>  8) & 0xFFU), bs));
        out.w = pack_f32x2_to_bf16_u32(fmaf(ds, (float) ((v1 >> 16) & 0xFFU), bs), fmaf(ds, (float) ((v1 >> 24) & 0xFFU), bs));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    };
    emit_half(r.q0.x, r.q0.y, r.qh0.x, r.qh0.y, 0);
    emit_half(r.q0.z, r.q0.w, r.qh0.z, r.qh0.w, 1);
    emit_half(r.q1.x, r.q1.y, r.qh1.x, r.qh1.y, 2);
    emit_half(r.q1.z, r.q1.w, r.qh1.z, r.qh1.w, 3);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_iq4_xs_32_bf16(const RawIQ4XS_64 & r, uint16_t * dst32) {
    const float d = fp16_bits_to_f32((uint16_t) (r.hdr.x & 0xFFFFU));
    const uint32_t sh_bits = r.hdr.x >> 16;
    const uint32_t sl_bits = r.hdr.y;
    const uint32_t ib = r.sub64 * 2U + (uint32_t) HALF;
    const int ls = (int) (((sl_bits >> (4U * ib)) & 0xFU) | (((sh_bits >> (2U * ib)) & 3U) << 4)) - 32;
    const float ds = d * (float) ls;
    const uint4 qv = (HALF == 0) ? r.q0 : r.q1;
    const int2 p0 = get_int_from_table_16((int) qv.x, kvalues_iq4nl);
    const int2 p1 = get_int_from_table_16((int) qv.y, kvalues_iq4nl);
    const int2 p2 = get_int_from_table_16((int) qv.z, kvalues_iq4nl);
    const int2 p3 = get_int_from_table_16((int) qv.w, kvalues_iq4nl);
    auto emit8 = [&](uint32_t a, uint32_t b, uint16_t * dst8) {
        uint4 h;
        h.x = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) (a & 0xFFU),         ds * (float) (int8_t) ((a >>  8) & 0xFFU));
        h.y = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) ((a >> 16) & 0xFFU), ds * (float) (int8_t) ((a >> 24) & 0xFFU));
        h.z = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) (b & 0xFFU),         ds * (float) (int8_t) ((b >>  8) & 0xFFU));
        h.w = pack_f32x2_to_bf16_u32(ds * (float) (int8_t) ((b >> 16) & 0xFFU), ds * (float) (int8_t) ((b >> 24) & 0xFFU));
        *reinterpret_cast<uint4 *>(dst8) = h;
    };
    emit8((uint32_t) p0.x, (uint32_t) p1.x, dst32 +  0);
    emit8((uint32_t) p2.x, (uint32_t) p3.x, dst32 +  8);
    emit8((uint32_t) p0.y, (uint32_t) p1.y, dst32 + 16);
    emit8((uint32_t) p2.y, (uint32_t) p3.y, dst32 + 24);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q6_k_32_bf16(const RawQ6K_64 & r, uint16_t * dst32) {
    const float d    = fp16_bits_to_f32((uint16_t) (r.d_half & 0xFFFFU));
    const int   half = (int) (r.d_half >> 16);
    const float da = d * (float) (int8_t) ((r.sc >> (HALF == 0 ?  0 : 16)) & 0xFFU);
    const float db = d * (float) (int8_t) ((r.sc >> (HALF == 0 ?  8 : 24)) & 0xFFU);
    const uint32_t qsh = half ? 4U : 0U;
    const uint32_t hsh = (HALF == 0) ? (half ? 4U : 0U) : (half ? 6U : 2U);
    constexpr int qoff = HALF * 8;
    auto emit8 = [&](uint32_t ql0, uint32_t ql1, uint32_t qh0, uint32_t qh1, float ds, uint16_t * dst8) {
        const uint32_t v0 = ((ql0 >> qsh) & 0x0F0F0F0FU) | (((qh0 >> hsh) & 0x03030303U) << 4);
        const uint32_t v1 = ((ql1 >> qsh) & 0x0F0F0F0FU) | (((qh1 >> hsh) & 0x03030303U) << 4);
        uint4 h;
        h.x = pack_f32x2_to_bf16_u32(ds * (float) ((int) (v0 & 0xFFU)         - 32), ds * (float) ((int) ((v0 >>  8) & 0xFFU) - 32));
        h.y = pack_f32x2_to_bf16_u32(ds * (float) ((int) ((v0 >> 16) & 0xFFU) - 32), ds * (float) ((int) ((v0 >> 24) & 0xFFU) - 32));
        h.z = pack_f32x2_to_bf16_u32(ds * (float) ((int) (v1 & 0xFFU)         - 32), ds * (float) ((int) ((v1 >>  8) & 0xFFU) - 32));
        h.w = pack_f32x2_to_bf16_u32(ds * (float) ((int) ((v1 >> 16) & 0xFFU) - 32), ds * (float) ((int) ((v1 >> 24) & 0xFFU) - 32));
        *reinterpret_cast<uint4 *>(dst8) = h;
    };
    emit8(r.ql[qoff + 0], r.ql[qoff + 1], r.qh[0], r.qh[1], da, dst32 +  0);
    emit8(r.ql[qoff + 2], r.ql[qoff + 3], r.qh[2], r.qh[3], da, dst32 +  8);
    emit8(r.ql[qoff + 4], r.ql[qoff + 5], r.qh[4], r.qh[5], db, dst32 + 16);
    emit8(r.ql[qoff + 6], r.ql[qoff + 7], r.qh[6], r.qh[7], db, dst32 + 24);
}

template <int HALF>
static __device__ __forceinline__ void store_lds_q8_0_pair_half_bf16(const RawQ8_0_Pair & r, uint16_t * dst32) {
    const float d = fp16_bits_to_f32((uint16_t) (HALF == 0 ? (r.w[0] & 0xFFFFU) : (r.w[8] >> 16)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w0 = (HALF == 0) ? ((r.w[2 * i + 0] >> 16) | (r.w[2 * i + 1] << 16)) : r.w[9 + 2 * i + 0];
        const uint32_t w1 = (HALF == 0) ? ((r.w[2 * i + 1] >> 16) | (r.w[2 * i + 2] << 16)) : r.w[9 + 2 * i + 1];
        uint4 out;
        out.x = pack_f32x2_to_bf16_u32(d * (float) (int8_t) (w0 & 0xFFU),         d * (float) (int8_t) ((w0 >>  8) & 0xFFU));
        out.y = pack_f32x2_to_bf16_u32(d * (float) (int8_t) ((w0 >> 16) & 0xFFU), d * (float) (int8_t) ((w0 >> 24) & 0xFFU));
        out.z = pack_f32x2_to_bf16_u32(d * (float) (int8_t) (w1 & 0xFFU),         d * (float) (int8_t) ((w1 >>  8) & 0xFFU));
        out.w = pack_f32x2_to_bf16_u32(d * (float) (int8_t) ((w1 >> 16) & 0xFFU), d * (float) (int8_t) ((w1 >> 24) & 0xFFU));
        *reinterpret_cast<uint4 *>(dst32 + 8 * i) = out;
    }
}

template <int WTYPE, int HALF>
static __device__ __forceinline__ void store_moe_lds_32_bf16(const typename MoeRawW<WTYPE>::type & r, uint16_t * dst32) {
    if constexpr (WTYPE == MOE_W_Q4_K)        store_lds_q4_k_32_bf16<HALF>(r, dst32);
    else if constexpr (WTYPE == MOE_W_Q5_K)   store_lds_q5_k_32_bf16<HALF>(r, dst32);
    else if constexpr (WTYPE == MOE_W_Q6_K)   store_lds_q6_k_32_bf16<HALF>(r, dst32);
    else if constexpr (WTYPE == MOE_W_IQ4_XS) store_lds_iq4_xs_32_bf16<HALF>(r, dst32);
    else                                      store_lds_q8_0_pair_half_bf16<HALF>(r, dst32);
}
#endif // GFX1151_WMMA_DEV

// High-Throughput 128x256 (8-wave, BK=64) SW-Pipelined Dense Q5_K x Padded-FP16 WMMA GEMM (Zero-Spill!)
__global__ void __launch_bounds__(256)
wmma_gemm_f16_q5k_bk64_128x256_kernel(
        const uint8_t * __restrict__ W, size_t nb_w1,
        const _Float16 * __restrict__ X16, int ldx,
        float * __restrict__ Y, size_t sd1,
        int M, int N, int K, float out_scale) {
#if GFX1151_WMMA_DEV
    constexpr int BM  = 128;
    constexpr int BN  = 256;
    constexpr int WN  = 64;
    constexpr int BK  = 64;
    constexpr int LDK = BK + 8;
    constexpr int GM  = 8;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;
    const int wn   = wave >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int b     = blockIdx.x;
    const int group = b / (GM * num_n);
    const int fm    = group * GM;
    const int gsz   = min(GM, num_m - fm);
    const int mtile = fm + (b % (GM * num_n)) % gsz;
    const int ntile = (b % (GM * num_n)) / gsz;
    const int m0    = mtile * BM;
    const int n0    = ntile * BN;

    const int nslabs = K / BK;
    const int rot    = (mtile * 2) % nslabs;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const uint8_t * w_row_ptr = W + (size_t) min(n0 + tid, N - 1) * nb_w1;

    u32x4 ra0, ra1, ra2, ra3;
    RawQ5K_64 rw;

    auto ldA = [&](int k0, int r) -> u32x4 {
        return *reinterpret_cast<const u32x4 *>(X16 + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = ldA(k0, sr);
        ra1 = ldA(k0, sr + 32);
        ra2 = ldA(k0, sr + 64);
        ra3 = ldA(k0, sr + 96);
        rw  = load_raw_q5_k_64(w_row_ptr, slab);
    };

    auto store_stage = [&]() {
        *reinterpret_cast<u32x4 *>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<u32x4 *>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<u32x4 *>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<u32x4 *>(&sA[sr + 96][8 * sq]) = ra3;
        store_lds_q5_k_64(rw, &sB[tid][0]);
    };

    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = 64 * wm + l16;
    const int br = WN * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            const h16 a2 = load_h16(&sA[ar + 32][ks]);
            const h16 a3 = load_h16(&sA[ar + 48][ks]);
            {
                const h16 b0 = load_h16(&sB[br +  0][ks]);
                acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[3][0] = wmma_f16(a3, b0, acc[3][0]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b1 = load_h16(&sB[br + 16][ks]);
                acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                acc[2][1] = wmma_f16(a2, b1, acc[2][1]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b2 = load_h16(&sB[br + 32][ks]);
                acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[3][2] = wmma_f16(a3, b2, acc[3][2]);
            }
            __builtin_amdgcn_sched_barrier(0);
            {
                const h16 b3 = load_h16(&sB[br + 48][ks]);
                acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                acc[2][3] = wmma_f16(a2, b3, acc[2][3]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    const int m_base = m0 + 64 * wm + hi;
    const size_t step2  = sd1 * 2;
    const size_t step16 = sd1 * 16;
    const bool full_m = (m0 + 64 * wm + 64 <= M);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + WN * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        float * col_ptr = Y + (size_t) m_base * sd1 + n;
        if (full_m) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *p = acc[i][j][e] * out_scale;
                    p += step2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float * p = col_ptr + (size_t) i * step16;
                int m = m_base + 16 * i;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (m < M) {
                        *p = acc[i][j][e] * out_scale;
                    }
                    p += step2;
                    m += 2;
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W, nb_w1, X16, ldx, Y, sd1, M, N, K, out_scale);
#endif
}

// 5A. Grouped-MoE Fused Gate+Up+SwiGLU WMMA Kernel (BM=64 or 128, BN=128 Gate + 128 Up, BK=64, 8 waves)
//     BM=128: 4x4 WMMA tiles/wave (1.00 ds_load_b128/WMMA), 55.8 KiB LDS, halves weight DRAM reads & dequants!
template <int WTYPE, int BM = 64>
__global__ void __launch_bounds__(256)
wmma_moe_gate_up_swiglu_kernel(
        const uint8_t * __restrict__ W_up,
        const uint8_t * __restrict__ W_gate,
        size_t nb_w1, size_t nb_w2,
        const _Float16 * __restrict__ X16, int ldx,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        uint16_t * __restrict__ glu_bf16, int ldg,
        int N, int K, int n_expert_used, int num_n) {
#if GFX1151_WMMA_DEV
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int BN       = 128; // 128 Gate + 128 Up = 256 weight rows
    constexpr int BK       = 64;
    constexpr int LDK      = BK + 8;
    constexpr int WM_TILES = BM / 32; // 2 for BM=64, 4 for BM=128
    constexpr int A_PASSES = BM / 32; // 2 for BM=64, 4 for BM=128

    const int b     = blockIdx.x;
    const int t     = b / num_n;
    const int ntile = b - t * num_n;

    const ggml_cuda_mm_id_tile_spec spec = tile_spec[t];
    const int col_low  = spec.col_low;
    const int col_high = spec.col_high;
    if (col_low >= col_high) {
        return;
    }
    const int expert = spec.expert;
    const int n0     = ntile * BN;

    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[256][LDK];
    __shared__ int s_tok[BM];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;  // 0..1 -> BM/2 tokens (WM_TILES M-tiles)
    const int wn   = wave >> 1; // 0..3 -> 32 N-cols (2 Gate + 2 Up tiles)

    if (tid < BM) {
        const int slot = min(col_low + tid, col_high - 1);
        s_tok[tid] = ids_dst[slot] / n_expert_used;
    }
    __syncthreads();

    // Uniform-per-wave Gate/Up weight assignment: waves 0,2,4,6 load Gate; waves 1,3,5,7 load Up
    const int wn_load = tid >> 6;        // 0..3
    const int is_up   = (tid >> 5) & 1;  // uniform across entire wave32!
    const int local_r = tid & 31;        // 0..31
    const int w_row   = min(n0 + 32 * wn_load + local_r, N - 1);
    const uint8_t * w_base = (is_up ? W_up : W_gate) + (size_t) expert * nb_w2;
    const uint8_t * w_ptr  = w_base + (size_t) w_row * nb_w1;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const _Float16 * x_base = X16 + 8 * sq;
    const size_t tok_off0 = (size_t) s_tok[sr +  0] * ldx;
    const size_t tok_off1 = (size_t) s_tok[sr + 32] * ldx;
    const size_t tok_off2 = (BM == 128) ? ((size_t) s_tok[sr + 64] * ldx) : 0;
    const size_t tok_off3 = (BM == 128) ? ((size_t) s_tok[sr + 96] * ldx) : 0;

    const int nslabs = K / BK;
    const int rot    = (t * 2) % nslabs;

    u32x4 ra0, ra1, ra2, ra3;
    typename MoeRawW<WTYPE>::type rw;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = *reinterpret_cast<const u32x4 *>(x_base + tok_off0 + k0);
        ra1 = *reinterpret_cast<const u32x4 *>(x_base + tok_off1 + k0);
        if constexpr (BM == 128) {
            ra2 = *reinterpret_cast<const u32x4 *>(x_base + tok_off2 + k0);
            ra3 = *reinterpret_cast<const u32x4 *>(x_base + tok_off3 + k0);
        }
        rw = load_moe_raw_64<WTYPE>(w_ptr, slab);
    };

    auto store_stage = [&]() {
        *reinterpret_cast<u32x4 *>(&sA[sr +  0][8 * sq]) = ra0;
        *reinterpret_cast<u32x4 *>(&sA[sr + 32][8 * sq]) = ra1;
        if constexpr (BM == 128) {
            *reinterpret_cast<u32x4 *>(&sA[sr + 64][8 * sq]) = ra2;
            *reinterpret_cast<u32x4 *>(&sA[sr + 96][8 * sq]) = ra3;
        }
        store_moe_lds_64<WTYPE>(rw, &sB[tid][0]);
    };

    f8 acc[WM_TILES][4]; // [0..WM_TILES-1] M-tiles, [0..1]=Gate, [2..3]=Up
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = (BM / 2) * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 a0 = load_h16(&sA[ar +  0][ks]);
            const h16 a1 = load_h16(&sA[ar + 16][ks]);
            if constexpr (WM_TILES == 4) {
                const h16 a2 = load_h16(&sA[ar + 32][ks]);
                const h16 a3 = load_h16(&sA[ar + 48][ks]);
                {
                    const h16 b0 = load_h16(&sB[br +  0][ks]);
                    acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                    acc[2][0] = wmma_f16(a2, b0, acc[2][0]); acc[3][0] = wmma_f16(a3, b0, acc[3][0]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const h16 b1 = load_h16(&sB[br + 16][ks]);
                    acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                    acc[2][1] = wmma_f16(a2, b1, acc[2][1]); acc[3][1] = wmma_f16(a3, b1, acc[3][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const h16 b2 = load_h16(&sB[br + 32][ks]);
                    acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                    acc[2][2] = wmma_f16(a2, b2, acc[2][2]); acc[3][2] = wmma_f16(a3, b2, acc[3][2]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const h16 b3 = load_h16(&sB[br + 48][ks]);
                    acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                    acc[2][3] = wmma_f16(a2, b3, acc[2][3]); acc[3][3] = wmma_f16(a3, b3, acc[3][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            } else {
                {
                    const h16 b0 = load_h16(&sB[br +  0][ks]);
                    const h16 b1 = load_h16(&sB[br + 16][ks]);
                    acc[0][0] = wmma_f16(a0, b0, acc[0][0]); acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
                    acc[0][1] = wmma_f16(a0, b1, acc[0][1]); acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const h16 b2 = load_h16(&sB[br + 32][ks]);
                    const h16 b3 = load_h16(&sB[br + 48][ks]);
                    acc[0][2] = wmma_f16(a0, b2, acc[0][2]); acc[1][2] = wmma_f16(a1, b2, acc[1][2]);
                    acc[0][3] = wmma_f16(a0, b3, acc[0][3]); acc[1][3] = wmma_f16(a1, b3, acc[1][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 32 * wn + 16 * j + l16;
        if (n >= N) {
            continue;
        }
        uint16_t * col_ptr = glu_bf16 + (size_t) (col_low + (BM / 2) * wm + hi) * ldg + n;
        const size_t step2  = (size_t) ldg * 2;
        const size_t step16 = (size_t) ldg * 16;
#pragma unroll
        for (int i = 0; i < WM_TILES; ++i) {
            uint16_t * p = col_ptr + (size_t) i * step16;
            int slot = col_low + (BM / 2) * wm + 16 * i + hi;
            if (slot >= col_high) {
                break;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (slot < col_high) {
                    const float val = fast_silu(acc[i][j][e]) * acc[i][j + 2][e];
                    *p = f32_to_bf16_fast(val);
                }
                p += step2;
                slot += 2;
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_up, W_gate, nb_w1, nb_w2, X16, ldx, ids_dst, tile_spec, glu_bf16, ldg, N, K, n_expert_used, num_n);
#endif
}

// 5B. Grouped-MoE Down Projection BF16-WMMA Kernel (BM=64 or 128, BN=256, BK=64, 8 waves)
//     Uses v_wmma_f32_16x16x16_bf16 (54.53 TFLOP/s silicon ceiling, full FP32 dynamic range!)
//     OUT_MODE: 0 = scattered F32, 1 = compact BF16 (100% deterministic reduce path)
template <int WTYPE, int OUT_MODE, int BM = 64>
__global__ void __launch_bounds__(256)
wmma_moe_down_kernel(
        const uint8_t * __restrict__ W_down,
        size_t nb_w1, size_t nb_w2,
        const uint16_t * __restrict__ glu_bf16, int ldg,
        const int32_t * __restrict__ ids_dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        void * __restrict__ dst_out, size_t sd1,
        int N, int K, int num_n,
        int nt_store = 0) {
#if GFX1151_WMMA_DEV
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int BN       = 256;
    constexpr int BK       = 64;
    constexpr int LDK      = BK + 8;
    constexpr int WM_TILES = BM / 32;
    constexpr int A_PASSES = BM / 32;

    const int b     = blockIdx.x;
    const int t     = b / num_n;
    const int ntile = b - t * num_n;

    const ggml_cuda_mm_id_tile_spec spec = tile_spec[t];
    const int col_low  = spec.col_low;
    const int col_high = spec.col_high;
    if (col_low >= col_high) {
        return;
    }
    const int expert = spec.expert;
    const int n0     = ntile * BN;

    __shared__ __align__(16) uint16_t sA[BM][LDK];
    __shared__ __align__(16) uint16_t sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = wave & 1;  // 0..1 -> BM/2 tokens
    const int wn   = wave >> 1; // 0..3 -> 64 N-cols (4 N-tiles)

    const uint8_t * w_ptr = W_down + (size_t) expert * nb_w2 + (size_t) min(n0 + tid, N - 1) * nb_w1;

    const int sr = tid >> 3; // 0..31
    const int sq = tid & 7;  // 0..7
    const uint16_t * x_base = glu_bf16 + 8 * sq;
    const size_t slot_off0 = (size_t) min(col_low + sr +  0, col_high - 1) * ldg;
    const size_t slot_off1 = (size_t) min(col_low + sr + 32, col_high - 1) * ldg;
    const size_t slot_off2 = (BM == 128) ? ((size_t) min(col_low + sr + 64, col_high - 1) * ldg) : 0;
    const size_t slot_off3 = (BM == 128) ? ((size_t) min(col_low + sr + 96, col_high - 1) * ldg) : 0;

    const int nslabs = K / BK;
    const int rot    = (t * 2) % nslabs;

    u32x4 ra0, ra1, ra2, ra3;
    typename MoeRawW<WTYPE>::type rw;

    auto fetch_stage = [&](int slab) {
        const int k0 = slab * BK;
        ra0 = *reinterpret_cast<const u32x4 *>(x_base + slot_off0 + k0);
        ra1 = *reinterpret_cast<const u32x4 *>(x_base + slot_off1 + k0);
        if constexpr (BM == 128) {
            ra2 = *reinterpret_cast<const u32x4 *>(x_base + slot_off2 + k0);
            ra3 = *reinterpret_cast<const u32x4 *>(x_base + slot_off3 + k0);
        }
        rw = load_moe_raw_64<WTYPE>(w_ptr, slab);
    };

    auto store_stage = [&]() {
        *reinterpret_cast<u32x4 *>(&sA[sr +  0][8 * sq]) = ra0;
        *reinterpret_cast<u32x4 *>(&sA[sr + 32][8 * sq]) = ra1;
        if constexpr (BM == 128) {
            *reinterpret_cast<u32x4 *>(&sA[sr + 64][8 * sq]) = ra2;
            *reinterpret_cast<u32x4 *>(&sA[sr + 96][8 * sq]) = ra3;
        }
        store_moe_lds_64_bf16<WTYPE>(rw, &sB[tid][0]);
    };

    f8 acc[WM_TILES][4];
#pragma unroll
    for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    int cur_slab = rot;
    fetch_stage(cur_slab);
    store_stage();
    __syncthreads();

    const int ar = (BM / 2) * wm + l16;
    const int br = 64 * wn + l16;

#pragma nounroll
    for (int s = 0; s < nslabs; ++s) {
        const bool more = (s + 1 < nslabs);
        if (more) {
            if (++cur_slab == nslabs) {
                cur_slab = 0;
            }
            fetch_stage(cur_slab);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 a0 = load_hb16(&sA[ar +  0][ks]);
            const hb16 a1 = load_hb16(&sA[ar + 16][ks]);
            if constexpr (WM_TILES == 4) {
                const hb16 a2 = load_hb16(&sA[ar + 32][ks]);
                const hb16 a3 = load_hb16(&sA[ar + 48][ks]);
                {
                    const hb16 b0 = load_hb16(&sB[br +  0][ks]);
                    acc[0][0] = wmma_bf16(a0, b0, acc[0][0]); acc[1][0] = wmma_bf16(a1, b0, acc[1][0]);
                    acc[2][0] = wmma_bf16(a2, b0, acc[2][0]); acc[3][0] = wmma_bf16(a3, b0, acc[3][0]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const hb16 b1 = load_hb16(&sB[br + 16][ks]);
                    acc[0][1] = wmma_bf16(a0, b1, acc[0][1]); acc[1][1] = wmma_bf16(a1, b1, acc[1][1]);
                    acc[2][1] = wmma_bf16(a2, b1, acc[2][1]); acc[3][1] = wmma_bf16(a3, b1, acc[3][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const hb16 b2 = load_hb16(&sB[br + 32][ks]);
                    acc[0][2] = wmma_bf16(a0, b2, acc[0][2]); acc[1][2] = wmma_bf16(a1, b2, acc[1][2]);
                    acc[2][2] = wmma_bf16(a2, b2, acc[2][2]); acc[3][2] = wmma_bf16(a3, b2, acc[3][2]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const hb16 b3 = load_hb16(&sB[br + 48][ks]);
                    acc[0][3] = wmma_bf16(a0, b3, acc[0][3]); acc[1][3] = wmma_bf16(a1, b3, acc[1][3]);
                    acc[2][3] = wmma_bf16(a2, b3, acc[2][3]); acc[3][3] = wmma_bf16(a3, b3, acc[3][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            } else {
                {
                    const hb16 b0 = load_hb16(&sB[br +  0][ks]);
                    const hb16 b1 = load_hb16(&sB[br + 16][ks]);
                    acc[0][0] = wmma_bf16(a0, b0, acc[0][0]); acc[1][0] = wmma_bf16(a1, b0, acc[1][0]);
                    acc[0][1] = wmma_bf16(a0, b1, acc[0][1]); acc[1][1] = wmma_bf16(a1, b1, acc[1][1]);
                }
                __builtin_amdgcn_sched_barrier(0);
                {
                    const hb16 b2 = load_hb16(&sB[br + 32][ks]);
                    const hb16 b3 = load_hb16(&sB[br + 48][ks]);
                    acc[0][2] = wmma_bf16(a0, b2, acc[0][2]); acc[1][2] = wmma_bf16(a1, b2, acc[1][2]);
                    acc[0][3] = wmma_bf16(a0, b3, acc[0][3]); acc[1][3] = wmma_bf16(a1, b3, acc[1][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (more) {
            __syncthreads();
            store_stage();
            __syncthreads();
        }
    }

    if constexpr (OUT_MODE == 1) {
        uint16_t * dst_bf16 = reinterpret_cast<uint16_t *>(dst_out);
        const size_t base_row = (size_t) (col_low + (BM / 2) * wm + hi) * sd1;
        const size_t step2  = sd1 * 2;
        const size_t step16 = sd1 * 16;
        if (nt_store) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + 64 * wn + 16 * j + l16;
                if (n >= N) {
                    continue;
                }
                uint16_t * col_ptr = dst_bf16 + base_row + n;
#pragma unroll
                for (int i = 0; i < WM_TILES; ++i) {
                    uint16_t * p = col_ptr + (size_t) i * step16;
                    int slot = col_low + (BM / 2) * wm + 16 * i + hi;
                    if (slot >= col_high) {
                        break;
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (slot < col_high) {
                            __builtin_nontemporal_store(f32_to_bf16_fast(acc[i][j][e]), p);
                        }
                        p += step2;
                        slot += 2;
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + 64 * wn + 16 * j + l16;
                if (n >= N) {
                    continue;
                }
                uint16_t * col_ptr = dst_bf16 + base_row + n;
#pragma unroll
                for (int i = 0; i < WM_TILES; ++i) {
                    uint16_t * p = col_ptr + (size_t) i * step16;
                    int slot = col_low + (BM / 2) * wm + 16 * i + hi;
                    if (slot >= col_high) {
                        break;
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (slot < col_high) {
                            *p = f32_to_bf16_fast(acc[i][j][e]);
                        }
                        p += step2;
                        slot += 2;
                    }
                }
            }
        }
    } else {
        float * dst_f32 = reinterpret_cast<float *>(dst_out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + 64 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < WM_TILES; ++i) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int slot = col_low + (BM / 2) * wm + 16 * i + 2 * e + hi;
                    if (slot < col_high) {
                        const int dst_row = ids_dst[slot];
                        dst_f32[(size_t) dst_row * sd1 + n] = acc[i][j][e];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(W_down, nb_w1, nb_w2, glu_bf16, ldg, ids_dst, tile_spec, dst_out, sd1, N, K, num_n, nt_store);
#endif
}

template <int K_TEMPLATE>
__global__ void __launch_bounds__(256)
wmma_moe_reduce_compact_bf16_vec8_kernel(
        const uint16_t * __restrict__ down_bf16,
        const int32_t  * __restrict__ inv_map,
        const float    * __restrict__ weights,
        const float    * __restrict__ expert_scale,
        float          * __restrict__ dst,
        const int n_out, const int n_expert_used_var,
        const int nt_load = 0) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int K   = (K_TEMPLATE > 0) ? K_TEMPLATE : n_expert_used_var;

    __shared__ int32_t s_col[16];
    __shared__ float   s_w[16];
    if (tid < K) {
        const int slot = tok * K + tid;
        s_col[tid] = inv_map[slot];
        s_w[tid]   = weights[slot] * (expert_scale ? expert_scale[slot] : 1.0f);
    }
    __syncthreads();

    const int n_vec8 = n_out >> 3;
    float * dst_tok  = dst + (size_t) tok * n_out;
    using vec4u = uint32_t __attribute__((ext_vector_type(4)));
    for (int v = tid; v < n_vec8; v += 256) {
        const int i0 = v << 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if constexpr (K_TEMPLATE > 0) {
#pragma unroll
            for (int e = 0; e < K_TEMPLATE; ++e) {
                const float w = s_w[e];
                const vec4u * ptr = reinterpret_cast<const vec4u *>(down_bf16 + (size_t) s_col[e] * n_out + i0);
#if defined(__HIP_DEVICE_COMPILE__)
                const vec4u raw = nt_load ? __builtin_nontemporal_load(ptr) : *ptr;
#else
                const vec4u raw = *ptr;
                (void) nt_load;
#endif
                a0 += __uint_as_float(raw[0] << 16)         * w;
                a1 += __uint_as_float(raw[0] & 0xFFFF0000U) * w;
                a2 += __uint_as_float(raw[1] << 16)         * w;
                a3 += __uint_as_float(raw[1] & 0xFFFF0000U) * w;
                a4 += __uint_as_float(raw[2] << 16)         * w;
                a5 += __uint_as_float(raw[2] & 0xFFFF0000U) * w;
                a6 += __uint_as_float(raw[3] << 16)         * w;
                a7 += __uint_as_float(raw[3] & 0xFFFF0000U) * w;
            }
        } else {
            for (int e = 0; e < K; ++e) {
                const float w = s_w[e];
                const vec4u * ptr = reinterpret_cast<const vec4u *>(down_bf16 + (size_t) s_col[e] * n_out + i0);
#if defined(__HIP_DEVICE_COMPILE__)
                const vec4u raw = nt_load ? __builtin_nontemporal_load(ptr) : *ptr;
#else
                const vec4u raw = *ptr;
                (void) nt_load;
#endif
                a0 += __uint_as_float(raw[0] << 16)         * w;
                a1 += __uint_as_float(raw[0] & 0xFFFF0000U) * w;
                a2 += __uint_as_float(raw[1] << 16)         * w;
                a3 += __uint_as_float(raw[1] & 0xFFFF0000U) * w;
                a4 += __uint_as_float(raw[2] << 16)         * w;
                a5 += __uint_as_float(raw[2] & 0xFFFF0000U) * w;
                a6 += __uint_as_float(raw[3] << 16)         * w;
                a7 += __uint_as_float(raw[3] & 0xFFFF0000U) * w;
            }
        }
        *reinterpret_cast<float4 *>(dst_tok + i0)     = make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4 *>(dst_tok + i0 + 4) = make_float4(a4, a5, a6, a7);
    }
}

static bool moe_wtype_ok(const ggml_tensor * t, int & out_wtype) {
    if (!t || t->nb[0] != ggml_type_size(t->type)) {
        return false;
    }
    const uintptr_t p = (uintptr_t) t->data;
    switch (t->type) {
        case GGML_TYPE_Q4_K:
            if ((t->ne[0] % 256) != 0 || (p & 3U) != 0U || (t->nb[1] & 3U) != 0U || (t->nb[2] & 3U) != 0U) return false;
            out_wtype = MOE_W_Q4_K;
            return true;
        case GGML_TYPE_Q5_K:
            if ((t->ne[0] % 256) != 0 || (p & 3U) != 0U || (t->nb[1] & 3U) != 0U || (t->nb[2] & 3U) != 0U) return false;
            out_wtype = MOE_W_Q5_K;
            return true;
        case GGML_TYPE_Q6_K:
            if ((t->ne[0] % 256) != 0 || (p & 1U) != 0U || (t->nb[1] & 1U) != 0U || (t->nb[2] & 1U) != 0U) return false;
            out_wtype = MOE_W_Q6_K;
            return true;
        case GGML_TYPE_IQ4_XS:
            if ((t->ne[0] % 256) != 0 || (p & 3U) != 0U || (t->nb[1] & 3U) != 0U || (t->nb[2] & 3U) != 0U) return false;
            out_wtype = MOE_W_IQ4_XS;
            return true;
        case GGML_TYPE_Q8_0:
            if ((t->ne[0] % 64) != 0 || (p & 3U) != 0U || (t->nb[1] & 3U) != 0U || (t->nb[2] & 3U) != 0U) return false;
            out_wtype = MOE_W_Q8_0;
            return true;
        default:
            return false;
    }
}

struct WmmaX16Slot {
    _Float16 * dev_ptr   = nullptr;
    size_t     cap_elems = 0;
    uintptr_t  src_lo    = 0;
    uintptr_t  src_hi    = 0;
    size_t     nb1       = 0;
    int        M         = 0;
    int        K         = 0;
    int        ldx       = 0;
    int        act_mode  = 0;
    uint64_t   last_used = 0;
    bool       valid     = false;
};

struct WmmaX16Cache {
    static constexpr int NSLOTS = 2;
    WmmaX16Slot slots[NSLOTS];
    uint64_t    clock = 0;
    uint64_t    gen   = 0;
};

static WmmaX16Cache & get_x16_cache(int device) {
    static WmmaX16Cache caches[GGML_CUDA_MAX_DEVICES];
    return caches[(device >= 0 && device < GGML_CUDA_MAX_DEVICES) ? device : 0];
}

static bool x16_cache_enabled_for_stream(ggml_backend_cuda_context & ctx, size_t need_bytes, cudaStream_t stream) {
    static const bool cache_enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_X16_CACHE");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!cache_enabled || ctx.curr_stream_no != 0 || need_bytes > (size_t) 64 * 1024 * 1024) {
        return false;
    }
    hipStreamCaptureStatus cstat = hipStreamCaptureStatusNone;
    return (hipStreamIsCapturing(stream, &cstat) == hipSuccess && cstat == hipStreamCaptureStatusNone);
}

static WmmaX16Slot * pick_and_alloc_x16_slot(WmmaX16Cache & xc, uintptr_t s_lo, size_t need_elems) {
    // Prefer matching address slot, then invalid slot, then LRU slot
    int victim = -1;
    for (int i = 0; i < WmmaX16Cache::NSLOTS; ++i) {
        if (xc.slots[i].valid && xc.slots[i].src_lo == s_lo) {
            victim = i;
            break;
        }
    }
    if (victim < 0) {
        for (int i = 0; i < WmmaX16Cache::NSLOTS; ++i) {
            if (!xc.slots[i].valid) {
                victim = i;
                break;
            }
        }
    }
    if (victim < 0) {
        victim = (xc.slots[0].last_used <= xc.slots[1].last_used) ? 0 : 1;
    }
    WmmaX16Slot & sl = xc.slots[victim];
    sl.valid = false;
    if (need_elems > sl.cap_elems) {
        if (sl.dev_ptr) {
            CUDA_CHECK(cudaFree(sl.dev_ptr));
            sl.dev_ptr   = nullptr;
            sl.cap_elems = 0;
        }
        if (cudaMalloc(&sl.dev_ptr, need_elems * sizeof(_Float16)) == cudaSuccess) {
            sl.cap_elems = need_elems;
        } else {
            (void) cudaGetLastError();
            sl.dev_ptr   = nullptr;
            sl.cap_elems = 0;
            return nullptr;
        }
    }
    return &sl;
}

static _Float16 * get_or_pack_x16(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        size_t nb1,
        int M, int K, int ldx,
        int act_mode,
        bool aligned16,
        ggml_cuda_pool_alloc<_Float16> & pool_fallback,
        cudaStream_t stream) {
    const size_t need_elems = (size_t) M * (size_t) ldx;
    const size_t need_bytes = need_elems * sizeof(_Float16);
    bool use_cache = (act_mode == ACT_F32 || act_mode == ACT_BF16) &&
                     x16_cache_enabled_for_stream(ctx, need_bytes, stream);

    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src1->data);
    const size_t    s_sz = std::max<size_t>((size_t) M * nb1, ggml_nbytes(src1));
    const uintptr_t s_hi = s_lo + s_sz;

    _Float16 * dst_ptr = nullptr;
    if (use_cache) {
        auto & xc = get_x16_cache(ctx.device);
        for (int i = 0; i < WmmaX16Cache::NSLOTS; ++i) {
            auto & sl = xc.slots[i];
            if (sl.valid && sl.src_lo == s_lo && sl.nb1 == nb1 &&
                sl.M == M && sl.K == K && sl.ldx == ldx && sl.act_mode == act_mode) {
                sl.last_used = ++xc.clock;
                return sl.dev_ptr;
            }
        }
        WmmaX16Slot * sl = pick_and_alloc_x16_slot(xc, s_lo, need_elems);
        if (sl) {
            dst_ptr       = sl->dev_ptr;
            sl->src_lo    = s_lo;
            sl->src_hi    = s_hi;
            sl->nb1       = nb1;
            sl->M         = M;
            sl->K         = K;
            sl->ldx       = ldx;
            sl->act_mode  = act_mode;
            sl->last_used = ++xc.clock;
            sl->valid     = true;
        } else {
            use_cache = false;
        }
    }
    if (!use_cache) {
        pool_fallback.alloc(need_elems);
        dst_ptr = pool_fallback.get();
    }

    const int64_t total8 = (int64_t) M * (K >> 3);
    const unsigned pack_grid = (unsigned) std::min<int64_t>((total8 + 255) / 256, 4096);
    if (act_mode == ACT_BF16) {
        pack_act_f16_padded_kernel<ACT_BF16><<<pack_grid, 256, 0, stream>>>(
            (const uint8_t *) src1->data, nb1, nullptr, 0, dst_ptr, M, K, ldx, aligned16 ? 1 : 0);
    } else {
        pack_act_f16_padded_kernel<ACT_F32><<<pack_grid, 256, 0, stream>>>(
            (const uint8_t *) src1->data, nb1, nullptr, 0, dst_ptr, M, K, ldx, aligned16 ? 1 : 0);
    }
    return dst_ptr;
}

// Reserve an X16 cache slot for a freshly written F32 output tensor (e.g. HC Mega-Block dst_mixed),
// bumping xc.gen so ggml-cuda.cu skips redundant post-fusion invalidation after we already invalidated
// all overlapping slots on the fused block's outputs.
static _Float16 * reserve_x16_cache_for_f32_output(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst_out,
        size_t nb1,
        int M, int K, int ldx,
        cudaStream_t stream) {
    static const bool hc_dual_f16 = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_HC_DUAL_F16");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!hc_dual_f16) {
        return nullptr;
    }
    const size_t need_elems = (size_t) M * (size_t) ldx;
    const size_t need_bytes = need_elems * sizeof(_Float16);
    if (!x16_cache_enabled_for_stream(ctx, need_bytes, stream)) {
        return nullptr;
    }
    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(dst_out->data);
    const size_t    s_sz = std::max<size_t>((size_t) M * nb1, ggml_nbytes(dst_out));
    const uintptr_t s_hi = s_lo + s_sz;
    auto & xc = get_x16_cache(ctx.device);
    WmmaX16Slot * sl = pick_and_alloc_x16_slot(xc, s_lo, need_elems);
    if (!sl) {
        return nullptr;
    }
    sl->src_lo    = s_lo;
    sl->src_hi    = s_hi;
    sl->nb1       = nb1;
    sl->M         = M;
    sl->K         = K;
    sl->ldx       = ldx;
    sl->act_mode  = ACT_F32;
    sl->last_used = ++xc.clock;
    sl->valid     = true;
    ++xc.gen;
    return sl->dev_ptr;
}

// =================================================================================================
// 6. Prefill Shared-Expert Gate+Mul+Add Fusion (1 token/block, 256 threads, reads MALL-hot X16)
// =================================================================================================
template <bool X_IS_F16>
__global__ void __launch_bounds__(256)
shexp_gate_mul_add_prefill_kernel(
        const float4   * __restrict__ gate_w4,
        const void     * __restrict__ x_raw,
        const size_t                  stride_x, // in float4s if !X_IS_F16, in _Float16 elems (ldx) if X_IS_F16
        const float4   * __restrict__ shexp4,
        const size_t                  stride_sh4,
        const float4   * __restrict__ moe4,
        const size_t                  stride_m4,
        float4         * __restrict__ dst4,
        const size_t                  stride_d4,
        const int                     K4) {
#if GFX1151_WMMA_DEV
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int t    = blockIdx.x;

    float sum = 0.0f;
    if constexpr (X_IS_F16) {
        const int K8 = K4 >> 1;
        const _Float16 * x16_row = reinterpret_cast<const _Float16 *>(x_raw) + (size_t) t * stride_x;
        const int xor_mask = ((K8 & 255) == 0) ? ((t & 7) << 5) : 0;
        for (int b8 = 0; b8 < K8; b8 += 256) {
            const int i8 = b8 + (tid ^ xor_mask);
            if (i8 < K8) {
                const uint4 xh   = *reinterpret_cast<const uint4 *>(x16_row + (i8 << 3));
                const float4 gw0 = gate_w4[2 * i8 + 0];
                const float4 gw1 = gate_w4[2 * i8 + 1];
                const h2_t h0 = __builtin_bit_cast(h2_t, xh.x);
                const h2_t h1 = __builtin_bit_cast(h2_t, xh.y);
                const h2_t h2 = __builtin_bit_cast(h2_t, xh.z);
                const h2_t h3 = __builtin_bit_cast(h2_t, xh.w);
                sum = fmaf((float) h0[0], gw0.x, sum);
                sum = fmaf((float) h0[1], gw0.y, sum);
                sum = fmaf((float) h1[0], gw0.z, sum);
                sum = fmaf((float) h1[1], gw0.w, sum);
                sum = fmaf((float) h2[0], gw1.x, sum);
                sum = fmaf((float) h2[1], gw1.y, sum);
                sum = fmaf((float) h3[0], gw1.z, sum);
                sum = fmaf((float) h3[1], gw1.w, sum);
            }
        }
    } else {
        const float4 * x4_row = reinterpret_cast<const float4 *>(x_raw) + (size_t) t * stride_x;
        const int xor_mask = ((K4 & 255) == 0) ? ((t & 7) << 5) : 0;
        for (int b4 = 0; b4 < K4; b4 += 256) {
            const int i4 = b4 + (tid ^ xor_mask);
            if (i4 < K4) {
                const float4 xv = x4_row[i4];
                const float4 gw = gate_w4[i4];
                sum = fmaf(xv.x, gw.x, sum);
                sum = fmaf(xv.y, gw.y, sum);
                sum = fmaf(xv.z, gw.z, sum);
                sum = fmaf(xv.w, gw.w, sum);
            }
        }
    }

    sum = warp_reduce_sum<32>(sum);
    __shared__ float s_sum[8];
    if (lane == 0) {
        s_sum[warp] = sum;
    }
    __syncthreads();
    float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3] + s_sum[4] + s_sum[5] + s_sum[6] + s_sum[7];
    const float g = fast_sigm(tot);

    const float4 * sh_row = shexp4 + (size_t) t * stride_sh4;
    const float4 * mo_row = moe4   + (size_t) t * stride_m4;
    float4       * d_row  = dst4   + (size_t) t * stride_d4;
    const int xor_mask = ((K4 & 255) == 0) ? ((t & 7) << 5) : 0;
    for (int b4 = 0; b4 < K4; b4 += 256) {
        const int i4 = b4 + (tid ^ xor_mask);
        if (i4 < K4) {
            const float4 sh = sh_row[i4];
            const float4 mo = mo_row[i4];
            d_row[i4] = make_float4(
                fmaf(g, sh.x, mo.x),
                fmaf(g, sh.y, mo.y),
                fmaf(g, sh.z, mo.z),
                fmaf(g, sh.w, mo.w));
        }
    }
#else
    GGML_UNUSED_VARS(gate_w4, x_raw, stride_x, shexp4, stride_sh4, moe4, stride_m4, dst4, stride_d4, K4);
#endif
}

static _Float16 * lookup_x16_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src1,
        size_t nb1,
        int M, int K,
        int & out_ldx,
        cudaStream_t stream) {
    if (!x16_cache_enabled_for_stream(ctx, 0, stream)) {
        return nullptr;
    }
    const uintptr_t s_lo = reinterpret_cast<uintptr_t>(src1->data);
    auto & xc = get_x16_cache(ctx.device);
    for (int i = 0; i < WmmaX16Cache::NSLOTS; ++i) {
        auto & sl = xc.slots[i];
        if (sl.valid && sl.src_lo == s_lo && sl.nb1 == nb1 &&
            sl.M == M && sl.K == K && sl.act_mode == ACT_F32) {
            sl.last_used = ++xc.clock;
            out_ldx = sl.ldx;
            return sl.dev_ptr;
        }
    }
    return nullptr;
}

} // namespace wmma1151

#endif // defined(GGML_USE_HIP)

void ggml_cuda_gfx1151_wmma_x16cache_invalidate(ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    auto & xc = wmma1151::get_x16_cache(ctx.device);
    for (int i = 0; i < wmma1151::WmmaX16Cache::NSLOTS; ++i) {
        xc.slots[i].valid = false;
    }
#else
    GGML_UNUSED(ctx);
#endif
}

uint64_t ggml_cuda_gfx1151_wmma_x16cache_gen(ggml_backend_cuda_context & ctx) {
#if defined(GGML_USE_HIP)
    return wmma1151::get_x16_cache(ctx.device).gen;
#else
    GGML_UNUSED(ctx);
    return 0;
#endif
}

void ggml_cuda_gfx1151_wmma_x16cache_on_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!dst || !dst->data) {
        return;
    }
    auto & xc = wmma1151::get_x16_cache(ctx.device);
    if (ctx.curr_stream_no != 0) {
        for (int i = 0; i < wmma1151::WmmaX16Cache::NSLOTS; ++i) {
            xc.slots[i].valid = false;
        }
        return;
    }
    const uintptr_t d_lo = reinterpret_cast<uintptr_t>(dst->data);
    const uintptr_t d_hi = d_lo + ggml_nbytes(dst);
    for (int i = 0; i < wmma1151::WmmaX16Cache::NSLOTS; ++i) {
        auto & sl = xc.slots[i];
        if (sl.valid && d_lo < sl.src_hi && sl.src_lo < d_hi) {
            sl.valid = false;
        }
    }
#else
    GGML_UNUSED_VARS(ctx, dst);
#endif
}

bool ggml_cuda_gfx1151_wmma_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        const ggml_tensor * sigmoid_gate,
        const ggml_tensor * rms_norm_w,
        float rms_norm_eps,
        int rms_head_dim) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) != GGML_HINT_NONE) {
        return false;
    }
    if (!wmma1151::common_shape_ok(ctx.device, src0, src1, dst, /*min_m=*/ 64)) {
        return false;
    }
#ifdef GGML_HIP_XDNA_PREFILL
    if (ggml_cuda_xdna_prefill_mul_mat(ctx.stream(), src0, src1, dst, out_scale,
                                       sigmoid_gate, rms_norm_w, rms_norm_eps, rms_head_dim)) {
        return true;
    }
#endif

    const int M = (int) src1->ne[1];
    const int N = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    const size_t sd1 = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();

    if (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q5_K) {
        const int req_k = (src0->type == GGML_TYPE_Q5_K) ? 256 : 64;
        if (K % req_k != 0 || ((uintptr_t) src0->data & 1U) != 0U || (src0->nb[1] & 1U) != 0U) {
            return false;
        }
        if (sigmoid_gate != nullptr) {
            if (!wmma1151::tensor_is_local_gpu(ctx.device, sigmoid_gate) ||
                src1->type != GGML_TYPE_F32 || sigmoid_gate->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(src1, sigmoid_gate) || sigmoid_gate->nb[0] != sizeof(float)) {
                return false;
            }
        }
        const bool aligned16 = (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[1] & 15U) == 0U) &&
            (!sigmoid_gate || ((((uintptr_t) sigmoid_gate->data & 15U) == 0U) && ((sigmoid_gate->nb[1] & 15U) == 0U)));

        const uint8_t * W = (const uint8_t *) src0->data;
        const uint8_t * X = (const uint8_t *) src1->data;
        const uint8_t * G = sigmoid_gate ? (const uint8_t *) sigmoid_gate->data : nullptr;
        const size_t nb_g1 = sigmoid_gate ? sigmoid_gate->nb[1] : 0;
        float * Y = (float *) dst->data;

        // Fast 1-pass direct-F32 path for tall-K medium-N (e.g. hc_*_down_inject N=260, K=8192):
        // BN=272 covers all N<=272 in a SINGLE N-tile, reading 134 MB X once without any FP16 pre-pack pass!
        const bool w_aligned4 = (((uintptr_t) W & 3U) == 0U) && ((src0->nb[1] & 3U) == 0U);
        if (src0->type == GGML_TYPE_Q8_0 && w_aligned4 && sigmoid_gate == nullptr &&
            src1->type == GGML_TYPE_F32 && M >= 64 && N >= 129 && N <= 272 && K >= 2048) {
            const unsigned grid = (unsigned) (((M + 31) / 32) * ((N + 271) / 272));
            wmma1151::wmma_gemm_f32_q8_1pass_32x272_kernel<false><<<grid, 256, 0, stream>>>(
                W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            return true;
        }

        // Fast pre-packed padded-FP16 activation path for Q8_0 and Q5_K (40+ TFLOPS 128x256, 96x160, & 64x64):
        const bool w_aligned16 = (((uintptr_t) W & 15U) == 0U) && ((src0->nb[1] & 15U) == 0U);
        const bool fast_q8_ok  = (src0->type == GGML_TYPE_Q8_0) && w_aligned4  && M >= 64  && N >= 16;
        const bool fast_q5k_ok = (src0->type == GGML_TYPE_Q5_K) && w_aligned16 && M >= 128 && N >= 512;
        if (rms_norm_w != nullptr) {
            static const bool gdn_norm_fuse_enabled = []() {
                const char * env = std::getenv("LLAMA_DISABLE_GFX1151_GDN_NORM_FUSE");
                return !(env && env[0] != '\0' && env[0] != '0');
            }();
            if (!gdn_norm_fuse_enabled || !(fast_q8_ok || fast_q5k_ok) || !sigmoid_gate || !aligned16 ||
                rms_head_dim != 128 || (K % 128) != 0 || ((K >> 7) % 8) != 0 ||
                !wmma1151::tensor_is_local_gpu(ctx.device, rms_norm_w) ||
                rms_norm_w->type != GGML_TYPE_F32 || rms_norm_w->ne[0] != 128 ||
                !ggml_is_contiguous(rms_norm_w) || (((uintptr_t) rms_norm_w->data & 15U) != 0U)) {
                return false;
            }
        }
        if (fast_q8_ok || fast_q5k_ok) {
            const int ldx = K + 64; // +128B row padding avoids 4 KB channel camping and fits in 32 MB MALL
            ggml_cuda_pool_alloc<_Float16> x16_pool(ctx.pool());
            _Float16 * x16_ptr = nullptr;
            if (rms_norm_w != nullptr) {
                x16_pool.alloc((size_t) M * ldx);
                x16_ptr = x16_pool.get();
                wmma1151::pack_rms_norm_sigmul_128_f16_padded_kernel<<<(unsigned) M, 256, 0, stream>>>(
                    X, src1->nb[1], G, nb_g1, (const float4 *) rms_norm_w->data,
                    x16_ptr, M, K, ldx, rms_norm_eps);
            } else if (sigmoid_gate) {
                x16_pool.alloc((size_t) M * ldx);
                x16_ptr = x16_pool.get();
                const int64_t total8 = (int64_t) M * (K >> 3);
                const unsigned pack_grid = (unsigned) std::min<int64_t>((total8 + 255) / 256, 4096);
                wmma1151::pack_act_f16_padded_kernel<wmma1151::ACT_SIGMUL><<<pack_grid, 256, 0, stream>>>(
                    X, src1->nb[1], G, nb_g1, x16_ptr, M, K, ldx, aligned16 ? 1 : 0);
            } else {
                const int act_mode = (src1->type == GGML_TYPE_BF16) ? wmma1151::ACT_BF16 : wmma1151::ACT_F32;
                x16_ptr = wmma1151::get_or_pack_x16(ctx, src1, src1->nb[1], M, K, ldx, act_mode, aligned16, x16_pool, stream);
            }

            if (src0->type == GGML_TYPE_Q5_K) {
                const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 255) / 256));
                wmma1151::wmma_gemm_f16_q5k_bk64_128x256_kernel<<<grid, 256, 0, stream>>>(
                    W, src0->nb[1], x16_ptr, ldx, Y, sd1, M, N, K, out_scale);
            } else if (N >= 512 && M >= 128) {
                static const bool use_db128 = []() {
                    const char * env = std::getenv("LLAMA_ENABLE_GFX1151_DB128");
                    return env && env[0] != '\0' && env[0] != '0';
                }();
                const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 255) / 256));
                if (use_db128) {
                    wmma1151::wmma_gemm_f16_q8_db32_128x256_kernel<<<grid, 256, 0, stream>>>(
                        W, src0->nb[1], x16_ptr, ldx, Y, sd1, M, N, K, out_scale);
                } else {
                    wmma1151::wmma_gemm_f16_q8_bk64_128x256_kernel<<<grid, 256, 0, stream>>>(
                        W, src0->nb[1], x16_ptr, ldx, Y, sd1, M, N, K, out_scale);
                }
            } else if (N >= 128 && M >= 96) {
                const unsigned grid = (unsigned) (((M + 95) / 96) * ((N + 159) / 160));
                wmma1151::wmma_gemm_f16_q8_bk64_96x160_kernel<<<grid, 192, 0, stream>>>(
                    W, src0->nb[1], x16_ptr, ldx, Y, sd1, M, N, K, out_scale);
            } else {
                const unsigned grid = (unsigned) (((M + 63) / 64) * ((N + 63) / 64));
                wmma1151::wmma_gemm_f16_q8_bk64_64x64_kernel<<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], x16_ptr, ldx, Y, sd1, M, N, K, out_scale);
            }
            return true;
        }

        const bool use_large = (N >= 512 && M >= 128 && sigmoid_gate == nullptr);
        auto dispatch_q = [&](auto is_q5k_tag, auto act_tag) {
            constexpr bool IS_Q5K = decltype(is_q5k_tag)::value;
            constexpr int  ACT    = decltype(act_tag)::value;
            if (use_large) {
                const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));
                wmma1151::wmma_gemm_quant_kernel<IS_Q5K, 128, 128, 8, ACT><<<grid, 256, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], G, nb_g1, Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            } else {
                const unsigned grid = (unsigned) (((M + 63) / 64) * ((N + 63) / 64));
                wmma1151::wmma_gemm_quant_kernel<IS_Q5K, 64, 64, 4, ACT><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], G, nb_g1, Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            }
        };

        if (src0->type == GGML_TYPE_Q8_0) {
            if (sigmoid_gate) {
                dispatch_q(std::false_type{}, std::integral_constant<int, wmma1151::ACT_SIGMUL>{});
            } else if (src1->type == GGML_TYPE_BF16) {
                dispatch_q(std::false_type{}, std::integral_constant<int, wmma1151::ACT_BF16>{});
            } else {
                dispatch_q(std::false_type{}, std::integral_constant<int, wmma1151::ACT_F32>{});
            }
        } else {
            if (sigmoid_gate) {
                dispatch_q(std::true_type{}, std::integral_constant<int, wmma1151::ACT_SIGMUL>{});
            } else if (src1->type == GGML_TYPE_BF16) {
                dispatch_q(std::true_type{}, std::integral_constant<int, wmma1151::ACT_BF16>{});
            } else {
                dispatch_q(std::true_type{}, std::integral_constant<int, wmma1151::ACT_F32>{});
            }
        }
        return true;
    }

    if ((src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16) && sigmoid_gate == nullptr && rms_norm_w == nullptr) {
        if (K % 32 != 0) {
            return false;
        }
        const bool aligned16 = (((uintptr_t) src0->data & 15U) == 0U) && ((src0->nb[1] & 15U) == 0U) &&
                               (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[1] & 15U) == 0U);
        const uint8_t * W = (const uint8_t *) src0->data;
        const uint8_t * X = (const uint8_t *) src1->data;
        float * Y = (float *) dst->data;

        if (M >= 128 && N >= 128) {
            const unsigned grid128 = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));
            if (src0->type == GGML_TYPE_BF16) {
                if (src1->type == GGML_TYPE_BF16) {
                    wmma1151::wmma_gemm_bf16x2_128x128_kernel<true, true><<<grid128, 256, 0, stream>>>(
                        W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                } else {
                    static const bool bf16_1pass = []() {
                        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_BF16_1PASS");
                        return !(env && env[0] != '\0' && env[0] != '0');
                    }();
                    if (bf16_1pass && aligned16 && N >= 256 && (K % 64) == 0) {
                        const unsigned grid256 = (unsigned) (((M + 127) / 128) * ((N + 255) / 256));
                        wmma1151::wmma_gemm_bf16_f32_bk64_128x256_kernel<<<grid256, 256, 0, stream>>>(
                            W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale);
                    } else if (bf16_1pass) {
                        wmma1151::wmma_gemm_bf16x2_128x128_kernel<true, false, true><<<grid128, 256, 0, stream>>>(
                            W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                    } else {
                        wmma1151::wmma_gemm_bf16x2_128x128_kernel<true, false, false><<<grid128, 256, 0, stream>>>(
                            W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                    }
                }
            } else {
                if (src1->type == GGML_TYPE_BF16) {
                    wmma1151::wmma_gemm_bf16x2_128x128_kernel<false, true><<<grid128, 256, 0, stream>>>(
                        W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                } else {
                    static const bool f16_router = []() {
                        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_F16_ROUTER");
                        return !(env && env[0] != '\0' && env[0] != '0');
                    }();
                    if (f16_router && aligned16 && N <= 512 && (K % 64) == 0) {
                        const int ldx = K + 64;
                        ggml_cuda_pool_alloc<_Float16> x16_pool(ctx.pool());
                        _Float16 * x16_ptr = wmma1151::get_or_pack_x16(
                            ctx, src1, src1->nb[1], M, K, ldx, wmma1151::ACT_F32, true, x16_pool, stream);
                        const unsigned grid64 = (unsigned) (((M + 63) / 64) * ((N + 255) / 256));
                        wmma1151::wmma_gemm_f16_f32_bk64_64x256_kernel<<<grid64, 256, 0, stream>>>(
                            W, src0->nb[1], x16_ptr, ldx, Y, sd1, M, N, K, out_scale);
                    } else {
                        wmma1151::wmma_gemm_bf16x2_128x128_kernel<false, false><<<grid128, 256, 0, stream>>>(
                            W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
                    }
                }
            }
            return true;
        }

        const unsigned grid = (unsigned) (((M + 63) / 64) * ((N + 63) / 64));
        if (src0->type == GGML_TYPE_BF16) {
            if (src1->type == GGML_TYPE_BF16) {
                wmma1151::wmma_gemm_bf16x2_kernel<true, true><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            } else {
                wmma1151::wmma_gemm_bf16x2_kernel<true, false><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            }
        } else {
            if (src1->type == GGML_TYPE_BF16) {
                wmma1151::wmma_gemm_bf16x2_kernel<false, true><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            } else {
                wmma1151::wmma_gemm_bf16x2_kernel<false, false><<<grid, 128, 0, stream>>>(
                    W, src0->nb[1], X, src1->nb[1], Y, sd1, M, N, K, out_scale, aligned16 ? 1 : 0);
            }
        }
        return true;
    }

    return false;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, out_scale, sigmoid_gate, rms_norm_w, rms_norm_eps, rms_head_dim);
    return false;
#endif
}

bool ggml_cuda_gfx1151_wmma_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    if (!wmma1151::common_shape_ok(ctx.device, src0_up, src1, dst, /*min_m=*/ 64) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, src0_gate)) {
        return false;
    }
    if (!src0_gate || src0_gate->type != src0_up->type ||
        !ggml_are_same_shape(src0_up, src0_gate) || !ggml_are_same_stride(src0_up, src0_gate)) {
        return false;
    }
    if (src0_up->type != GGML_TYPE_Q8_0 && src0_up->type != GGML_TYPE_Q5_K) {
        return false;
    }
#ifdef GGML_HIP_XDNA_PREFILL
    if (ggml_cuda_xdna_prefill_mul_mat_swiglu(ctx.stream(), src0_up, src0_gate, src1, dst)) {
        return true;
    }
#endif
    const int K = (int) src0_up->ne[0];
    const int N = (int) src0_up->ne[1];
    const int M = (int) src1->ne[1];
    const int req_k = (src0_up->type == GGML_TYPE_Q5_K) ? 256 : 64;
    if (K % req_k != 0 || ((uintptr_t) src0_up->data & 1U) != 0U ||
        ((uintptr_t) src0_gate->data & 1U) != 0U || (src0_up->nb[1] & 1U) != 0U) {
        return false;
    }

    const bool aligned16 = (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[1] & 15U) == 0U);
    const size_t sd1 = dst->nb[1] / sizeof(float);
    const int x_bf16 = (src1->type == GGML_TYPE_BF16) ? 1 : 0;

    static const bool use_swiglu128 = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_SWIGLU128");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    const bool w_aligned4 = (((uintptr_t) src0_up->data & 3U) == 0U) &&
                            (((uintptr_t) src0_gate->data & 3U) == 0U) &&
                            ((src0_up->nb[1] & 3U) == 0U);
    if (use_swiglu128 && src0_up->type == GGML_TYPE_Q8_0 && w_aligned4 && M >= 128 && N >= 128) {
        cudaStream_t stream = ctx.stream();
        const int ldx = K + 64;
        ggml_cuda_pool_alloc<_Float16> x16_pool(ctx.pool());
        const int act_mode = x_bf16 ? wmma1151::ACT_BF16 : wmma1151::ACT_F32;
        _Float16 * x16_ptr = wmma1151::get_or_pack_x16(ctx, src1, src1->nb[1], M, K, ldx, act_mode, aligned16, x16_pool, stream);
        const unsigned grid128 = (unsigned) (((M + 127) / 128) * ((N + 127) / 128));
        wmma1151::wmma_gemm_swiglu_f16_q8_128x128_kernel<<<grid128, 256, 0, stream>>>(
            (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data, src0_up->nb[1],
            x16_ptr, ldx, (float *) dst->data, sd1, M, N, K);
        return true;
    }

    const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 63) / 64));
    if (src0_up->type == GGML_TYPE_Q8_0) {
        wmma1151::wmma_gemm_swiglu_quant_kernel<false><<<grid, 256, 0, ctx.stream()>>>(
            (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data, src0_up->nb[1],
            (const uint8_t *) src1->data, src1->nb[1], x_bf16, (float *) dst->data, sd1, M, N, K, aligned16 ? 1 : 0);
    } else {
        wmma1151::wmma_gemm_swiglu_quant_kernel<true><<<grid, 256, 0, ctx.stream()>>>(
            (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data, src0_up->nb[1],
            (const uint8_t *) src1->data, src1->nb[1], x_bf16, (float *) dst->data, sd1, M, N, K, aligned16 ? 1 : 0);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0_up, src0_gate, src1, dst);
    return false;
#endif
}

bool ggml_cuda_gfx1151_wmma_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        bool apply_silu_in) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    if (!wmma1151::tensor_is_local_gpu(ctx.device, w_up) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, lo_in) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, xn_3d) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst)) {
        return false;
    }
    if ((w_up->type != GGML_TYPE_Q8_0 && w_up->type != GGML_TYPE_Q5_K) ||
        lo_in->type != GGML_TYPE_F32 || xn_3d->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K      = w_up->ne[0];
    const int64_t hc     = xn_3d->ne[1];
    const int64_t n_embd = xn_3d->ne[0];
    const int64_t M      = xn_3d->ne[2];
    if (hc != 4 || w_up->ne[1] != 4 * n_embd || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        lo_in->ne[0] != K || lo_in->ne[1] != M || lo_in->ne[2] != 1 || lo_in->ne[3] != 1 ||
        xn_3d->ne[3] != 1 || dst->ne[0] != n_embd || dst->ne[1] != M || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    const int req_k = (w_up->type == GGML_TYPE_Q5_K) ? 256 : 64;
    if (M < 32 || K <= 0 || K % req_k != 0 || n_embd <= 0 ||
        w_up->nb[0] != ggml_type_size(w_up->type) || lo_in->nb[0] != sizeof(float) ||
        xn_3d->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        (xn_3d->nb[1] % sizeof(float)) != 0 || (xn_3d->nb[2] % sizeof(float)) != 0 ||
        (dst->nb[1] % sizeof(float)) != 0 || ((uintptr_t) w_up->data & 1U) != 0U || (w_up->nb[1] & 1U) != 0U) {
        return false;
    }

    const bool aligned16    = (((uintptr_t) lo_in->data & 15U) == 0U) && ((lo_in->nb[1] & 15U) == 0U);
    const bool aligned_xn16 = (((uintptr_t) xn_3d->data & 15U) == 0U) && ((xn_3d->nb[1] & 15U) == 0U) &&
                              ((xn_3d->nb[2] & 15U) == 0U) && (((uintptr_t) dst->data & 15U) == 0U) && ((dst->nb[1] & 15U) == 0U);
    const unsigned num_e = (unsigned) ((n_embd + 63) / 64);
    const unsigned num_m = (unsigned) ((M + 63) / 64);
    const unsigned grid  = num_e * num_m;
    const size_t sx1 = xn_3d->nb[1] / sizeof(float);
    const size_t sx2 = xn_3d->nb[2] / sizeof(float);
    const size_t sd1 = dst->nb[1] / sizeof(float);

    if (w_up->type == GGML_TYPE_Q8_0) {
        if (apply_silu_in) {
            wmma1151::wmma_hc_up_pre_gated_kernel<false, true, false><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const void *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        } else {
            wmma1151::wmma_hc_up_pre_gated_kernel<false, false, false><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const void *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        }
    } else {
        if (apply_silu_in) {
            wmma1151::wmma_hc_up_pre_gated_kernel<true, true, false><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const void *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        } else {
            wmma1151::wmma_hc_up_pre_gated_kernel<true, false, false><<<grid, 256, 0, ctx.stream()>>>(
                (const uint8_t *) w_up->data, w_up->nb[1], (const uint8_t *) lo_in->data, lo_in->nb[1],
                (const void *) xn_3d->data, sx1, sx2, (float *) dst->data, sd1,
                (int) M, (int) n_embd, (int) K, scale, aligned16 ? 1 : 0, aligned_xn16 ? 1 : 0);
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, w_up, lo_in, xn_3d, dst, scale, apply_silu_in);
    return false;
#endif
}

bool ggml_cuda_gfx1151_hc_mega_block(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst_post,
        const ggml_tensor * rms_node,
        const ggml_tensor * w_norm,
        const ggml_tensor * w_down_inject,
        ggml_tensor * dst_lo_inject,
        float down_scale,
        const ggml_tensor * w_up,
        ggml_tensor * dst_mixed,
        float pre_scale,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out) {
#if defined(GGML_USE_HIP)
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_HC_MEGA");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!enabled || !ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    static const int64_t strip_cfg = []() -> int64_t {
        const char * env = std::getenv("LLAMA_HC_MEGA_STRIP");
        if (env && env[0] != '\0') {
            const int64_t v = std::atoll(env);
            if (v >= 64) {
                return v;
            }
        }
        return 1280; // 40 blocks of 32x272 = 2 exact WGP waves, 21.1 MiB xn_f16 in 32 MiB MALL
    }();
    static const bool use_nt_post = []() {
        const char * env = std::getenv("LLAMA_HC_MEGA_NT");
        return !(env && env[0] == '0');
    }();
    static const bool use_nt_load = []() {
        const char * env = std::getenv("LLAMA_HC_MEGA_NT_LOAD");
        return !(env && env[0] == '0');
    }();

    const ggml_tensor * x        = dst_post->src[0];
    const ggml_tensor * residual = dst_post->src[1];
    const ggml_tensor * comb     = dst_post->src[3];
    if (comb != nullptr) {
        return false;
    }
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst_post->src[2];
    if (!x || !residual || !post || !rms_node || !w_norm || !w_down_inject || !dst_lo_inject || !w_up || !dst_mixed) {
        return false;
    }
    if (!wmma1151::tensor_is_local_gpu(ctx.device, x) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, residual) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, post) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, w_norm) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, w_down_inject) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, w_up) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst_post) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst_lo_inject) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst_mixed)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        w_norm->type != GGML_TYPE_F32 || dst_post->type != GGML_TYPE_F32 ||
        dst_lo_inject->type != GGML_TYPE_F32 || dst_mixed->type != GGML_TYPE_F32 ||
        w_down_inject->type != GGML_TYPE_Q8_0 ||
        (w_up->type != GGML_TYPE_Q8_0 && w_up->type != GGML_TYPE_Q5_K)) {
        return false;
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    const int64_t hc_dim   = hc * n_embd;
    const int64_t n_di     = w_down_inject->ne[1];
    const int64_t n_lo     = w_up->ne[0];

    if (hc != 4 || n_tokens < 128 || (n_embd % 64) != 0 || (n_embd >> 2) > 512 ||
        n_di < 129 || n_di > 272 || n_lo <= 0 || n_lo > n_di ||
        w_down_inject->ne[0] != hc_dim || w_down_inject->ne[2] != 1 || w_down_inject->ne[3] != 1 ||
        w_up->ne[1] != hc_dim || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        dst_post->ne[0] != n_embd || dst_post->ne[1] != hc || dst_post->ne[2] != n_tokens ||
        dst_lo_inject->ne[0] != n_di || dst_lo_inject->ne[1] != n_tokens || dst_lo_inject->ne[2] != 1 ||
        dst_mixed->ne[0] != n_embd || dst_mixed->ne[1] != n_tokens || dst_mixed->ne[2] != 1 ||
        w_norm->ne[0] != n_embd || (w_norm->ne[1] != 1 && w_norm->ne[1] != hc) ||
        w_norm->ne[2] != 1 || w_norm->ne[3] != 1) {
        return false;
    }
    const int req_k_up = (w_up->type == GGML_TYPE_Q5_K) ? 256 : 64;
    if ((hc_dim % 64) != 0 || (n_lo % req_k_up) != 0) {
        return false;
    }

    const bool w_has_hc = (w_norm->ne[1] == hc);
    const int64_t sx0  = x->nb[0] / sizeof(float),        sx1  = x->nb[1] / sizeof(float);
    const int64_t sr0  = residual->nb[0] / sizeof(float), sr1  = residual->nb[1] / sizeof(float), sr2  = residual->nb[2] / sizeof(float);
    const int64_t sp0  = post->nb[0] / sizeof(float),     sp1  = post->nb[1] / sizeof(float);
    const int64_t sw0  = w_norm->nb[0] / sizeof(float),   sw1  = w_norm->nb[1] / sizeof(float);
    const int64_t sdp0 = dst_post->nb[0] / sizeof(float), sdp1 = dst_post->nb[1] / sizeof(float), sdp2 = dst_post->nb[2] / sizeof(float);
    const size_t  sdi1 = dst_lo_inject->nb[1] / sizeof(float);
    const size_t  sdm1 = dst_mixed->nb[1] / sizeof(float);

    const bool w_down_aligned4 = (((uintptr_t) w_down_inject->data & 3U) == 0U) && ((w_down_inject->nb[1] & 3U) == 0U);
    if (!w_down_aligned4 ||
        w_down_inject->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) ||
        w_up->nb[0] != ggml_type_size(w_up->type) ||
        ((uintptr_t) w_up->data & 1U) != 0U || (w_up->nb[1] & 1U) != 0U ||
        dst_lo_inject->nb[0] != sizeof(float) || (dst_lo_inject->nb[1] % sizeof(float)) != 0 ||
        dst_mixed->nb[0] != sizeof(float) || (dst_mixed->nb[1] % sizeof(float)) != 0 ||
        sx0 != 1 || sr0 != 1 || sw0 != 1 || sdp0 != 1 ||
        (sx1 & 3) != 0 || (sr1 & 3) != 0 || (sr2 & 3) != 0 || (w_has_hc && (sw1 & 3) != 0) ||
        (sdp1 & 3) != 0 || (sdp2 & 3) != 0 ||
        ((uintptr_t) x->data & 15U) != 0U || ((uintptr_t) residual->data & 15U) != 0U ||
        ((uintptr_t) w_norm->data & 15U) != 0U || ((uintptr_t) dst_post->data & 15U) != 0U ||
        ((uintptr_t) dst_mixed->data & 15U) != 0U || (dst_mixed->nb[1] & 15U) != 0U) {
        return false;
    }

    const float gate_in  = (gated && gate_scale_in->op == GGML_OP_SCALE) ? ggml_get_op_params_f32(gate_scale_in, 0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));
    const float inv_n_embd = 1.0f / (float) n_embd;

    const int64_t xn_ld    = hc_dim + 64; // +128B padding avoids 32 KiB channel camping
    const int64_t strip_nt = std::min<int64_t>(n_tokens, strip_cfg);
    ggml_cuda_pool_alloc<_Float16> xn_f16_buf(ctx.pool(), (size_t) strip_nt * xn_ld);
    _Float16 * xn_f16_ptr = xn_f16_buf.get();
    cudaStream_t stream = ctx.stream();

    const bool lo_aligned16 = (((uintptr_t) dst_lo_inject->data & 15U) == 0U) && ((dst_lo_inject->nb[1] & 15U) == 0U);
    const unsigned num_e = (unsigned) ((n_embd + 63) / 64);

    // Invalidate any cached X16 entries overlapping this Mega-Block's outputs, then reserve a MALL-hot X16 slot
    // so Stage 3 dual-writes dst_mixed in padded FP16 -> eliminates subsequent pack_act_f16_padded_kernel<0>!
    ggml_cuda_gfx1151_wmma_x16cache_on_write(ctx, dst_post);
    ggml_cuda_gfx1151_wmma_x16cache_on_write(ctx, dst_lo_inject);
    ggml_cuda_gfx1151_wmma_x16cache_on_write(ctx, dst_mixed);
    const int mixed_ldx = (int) n_embd + 64;
    _Float16 * mixed_f16_base = wmma1151::reserve_x16_cache_for_f32_output(
        ctx, dst_mixed, dst_mixed->nb[1], (int) n_tokens, (int) n_embd, mixed_ldx, stream);

    static const bool use_down_splitk = []() {
        const char * env = std::getenv("LLAMA_HC_DOWN_SPLITK");
        return !(env && env[0] == '0');
    }();
    static const int nt_mixed_f32_flag = []() {
        const char * env = std::getenv("LLAMA_HC_UP_NT_MIXED");
        return (env && env[0] == '0') ? 0 : 1;
    }();
    const int nslabs_down = (int) (hc_dim / 64);
    auto pick_down_splitk = [&](int64_t nt_c) -> int {
        if (!use_down_splitk || n_di > 272 || nt_c < 64 || nslabs_down < 16) {
            return 1;
        }
        const int m_tiles = (int) ((nt_c + 63) / 64);
        int sk = (40 + m_tiles - 1) / m_tiles; // target 40 blocks = 2 WGs/WGP on 20-WGP gfx1151!
        const int max_sk_slabs = std::max(1, nslabs_down / 8);
        const size_t one_bytes = (size_t) nt_c * (size_t) n_di * sizeof(float);
        const int max_sk_mem   = (one_bytes > 0) ? std::max(1, (int) ((4ULL << 20) / one_bytes)) : 1;
        sk = std::min(sk, std::min(10, std::min(max_sk_slabs, max_sk_mem)));
        return std::max(1, sk);
    };
    size_t max_partial_elems = 0;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += strip_nt) {
        const int64_t nt_c = std::min<int64_t>(strip_nt, n_tokens - t0);
        const int sk = pick_down_splitk(nt_c);
        if (sk > 1) {
            max_partial_elems = std::max(max_partial_elems, (size_t) sk * (size_t) nt_c * (size_t) n_di);
        }
    }
    ggml_cuda_pool_alloc<float> lo_partial_buf(ctx.pool());
    if (max_partial_elems > 0) {
        lo_partial_buf.alloc(max_partial_elems);
    }

    for (int64_t t0 = 0; t0 < n_tokens; t0 += strip_nt) {
        const int64_t nt_c = std::min<int64_t>(strip_nt, n_tokens - t0);

        // Stage 1: HC Post (writes res_next NT, reads xb/rb NT) + Grouped RMSNorm -> MALL-resident FP16 xn_f16[nt_c, xn_ld]
        auto launch_k1 = [&](auto nt_store_tag, auto nt_load_tag) {
            constexpr bool NT_S = decltype(nt_store_tag)::value;
            constexpr bool NT_L = decltype(nt_load_tag)::value;
            auto k1 = gated
                ? (w_has_hc ? wmma1151::dsv4_hc_post_rms_norm_f16_strip_kernel<true,  true,  NT_S, NT_L>
                            : wmma1151::dsv4_hc_post_rms_norm_f16_strip_kernel<true,  false, NT_S, NT_L>)
                : (w_has_hc ? wmma1151::dsv4_hc_post_rms_norm_f16_strip_kernel<false, true,  NT_S, NT_L>
                            : wmma1151::dsv4_hc_post_rms_norm_f16_strip_kernel<false, false, NT_S, NT_L>);
            k1<<<(unsigned) nt_c, 512, 0, stream>>>(
                (const float4 *) x->data, (const float4 *) residual->data,
                (const float *) post->data, (const float4 *) w_norm->data,
                (float4 *) dst_post->data, xn_f16_ptr,
                t0, n_embd >> 2, sx1 >> 2, sr1 >> 2, sr2 >> 2,
                sp0, sp1, w_has_hc ? (sw1 >> 2) : 0,
                sdp1 >> 2, sdp2 >> 2, xn_ld,
                gate_in, gate_out, inv_n_embd, eps);
        };
        if (use_nt_post) {
            if (use_nt_load) launch_k1(std::true_type{},  std::true_type{});
            else             launch_k1(std::true_type{},  std::false_type{});
        } else {
            if (use_nt_load) launch_k1(std::false_type{}, std::true_type{});
            else             launch_k1(std::false_type{}, std::false_type{});
        }

        // Stage 2: lo_inject[t0..t0+nt_c) = down_scale * (w_down_inject @ xn_f16) — reads xn_f16 from MALL!
        // Deterministic Split-K on 64x272 saturates 40 blocks (2 WGs/WGP) on both 1280 & 256-token strips!
        float * lo_inj_strip = (float *) dst_lo_inject->data + (size_t) t0 * sdi1;
        const int sk_down = pick_down_splitk(nt_c);
        if (sk_down > 1) {
            const int m_tiles = (int) ((nt_c + 63) / 64);
            const unsigned grid_down = (unsigned) (m_tiles * sk_down);
            wmma1151::wmma_gemm_f16_q8_1pass_64x272_kernel<<<grid_down, 256, 0, stream>>>(
                (const uint8_t *) w_down_inject->data, w_down_inject->nb[1],
                (const uint8_t *) xn_f16_ptr, (size_t) xn_ld * sizeof(_Float16),
                lo_partial_buf.get(), (size_t) n_di, (int) nt_c, (int) n_di, (int) hc_dim, 1.0f,
                sk_down, m_tiles);
            wmma1151::wmma_splitk_reduce_f32_kernel<<<(unsigned) nt_c, 256, 0, stream>>>(
                lo_partial_buf.get(), lo_inj_strip, sdi1, (int) nt_c, (int) n_di, sk_down, down_scale);
        } else if (nt_c >= 1024 && n_di <= 272) {
            const unsigned grid_down = (unsigned) ((nt_c + 63) / 64);
            wmma1151::wmma_gemm_f16_q8_1pass_64x272_kernel<<<grid_down, 256, 0, stream>>>(
                (const uint8_t *) w_down_inject->data, w_down_inject->nb[1],
                (const uint8_t *) xn_f16_ptr, (size_t) xn_ld * sizeof(_Float16),
                lo_inj_strip, sdi1, (int) nt_c, (int) n_di, (int) hc_dim, down_scale);
        } else {
            const unsigned grid_down = (unsigned) (((nt_c + 31) / 32) * ((n_di + 271) / 272));
            wmma1151::wmma_gemm_f32_q8_1pass_32x272_kernel<true><<<grid_down, 256, 0, stream>>>(
                (const uint8_t *) w_down_inject->data, w_down_inject->nb[1],
                (const uint8_t *) xn_f16_ptr, (size_t) xn_ld * sizeof(_Float16),
                lo_inj_strip, sdi1, (int) nt_c, (int) n_di, (int) hc_dim, down_scale, 1);
        }

        // Stage 3: mixed[t0..t0+nt_c) = pre_scale * sum_c xn_f16[c] * sigmoid(w_up @ silu(lo)) — reads xn_f16 from MALL!
        const unsigned grid_up = num_e * (unsigned) ((nt_c + 63) / 64);
        const uint8_t * lo_strip_bytes = (const uint8_t *) dst_lo_inject->data + (size_t) t0 * dst_lo_inject->nb[1];
        float * mixed_strip = (float *) dst_mixed->data + (size_t) t0 * sdm1;
        _Float16 * mixed_f16_strip = mixed_f16_base ? (mixed_f16_base + (size_t) t0 * mixed_ldx) : nullptr;
        if (w_up->type == GGML_TYPE_Q8_0) {
            if (mixed_f16_strip) {
                wmma1151::wmma_hc_up_pre_gated_kernel<false, true, true, true><<<grid_up, 256, 0, stream>>>(
                    (const uint8_t *) w_up->data, w_up->nb[1],
                    lo_strip_bytes, dst_lo_inject->nb[1],
                    (const void *) xn_f16_ptr, (size_t) n_embd, (size_t) xn_ld,
                    mixed_strip, sdm1, (int) nt_c, (int) n_embd, (int) n_lo, pre_scale,
                    lo_aligned16 ? 1 : 0, 1, mixed_f16_strip, mixed_ldx, nt_mixed_f32_flag);
            } else {
                wmma1151::wmma_hc_up_pre_gated_kernel<false, true, true, false><<<grid_up, 256, 0, stream>>>(
                    (const uint8_t *) w_up->data, w_up->nb[1],
                    lo_strip_bytes, dst_lo_inject->nb[1],
                    (const void *) xn_f16_ptr, (size_t) n_embd, (size_t) xn_ld,
                    mixed_strip, sdm1, (int) nt_c, (int) n_embd, (int) n_lo, pre_scale,
                    lo_aligned16 ? 1 : 0, 1);
            }
        } else {
            if (mixed_f16_strip) {
                wmma1151::wmma_hc_up_pre_gated_kernel<true, true, true, true><<<grid_up, 256, 0, stream>>>(
                    (const uint8_t *) w_up->data, w_up->nb[1],
                    lo_strip_bytes, dst_lo_inject->nb[1],
                    (const void *) xn_f16_ptr, (size_t) n_embd, (size_t) xn_ld,
                    mixed_strip, sdm1, (int) nt_c, (int) n_embd, (int) n_lo, pre_scale,
                    lo_aligned16 ? 1 : 0, 1, mixed_f16_strip, mixed_ldx, nt_mixed_f32_flag);
            } else {
                wmma1151::wmma_hc_up_pre_gated_kernel<true, true, true, false><<<grid_up, 256, 0, stream>>>(
                    (const uint8_t *) w_up->data, w_up->nb[1],
                    lo_strip_bytes, dst_lo_inject->nb[1],
                    (const void *) xn_f16_ptr, (size_t) n_embd, (size_t) xn_ld,
                    mixed_strip, sdm1, (int) nt_c, (int) n_embd, (int) n_lo, pre_scale,
                    lo_aligned16 ? 1 : 0, 1);
            }
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst_post, rms_node, w_norm, w_down_inject, dst_lo_inject, down_scale,
                     w_up, dst_mixed, pre_scale, gate_scale_in, gate_scale_out);
    return false;
#endif
}

bool ggml_cuda_gfx1151_wmma_moe_glu_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * glu,
        const ggml_tensor * src0_down,
        ggml_tensor * dst_down,
        const ggml_tensor * moe_weights,
        const ggml_tensor * moe_expert_scale,
        ggml_tensor * dst_reduced) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    static const bool moe_wmma_enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_WMMA_MOE");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!moe_wmma_enabled) {
        return false;
    }
    if (!src0_up || !src0_gate || !src1 || !ids || !glu || !src0_down || !dst_down) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    if (!wmma1151::tensor_is_local_gpu(ctx.device, src0_up) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, src0_gate) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, src1) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, ids) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, src0_down) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst_down)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        ids->type != GGML_TYPE_I32 || dst_down->type != GGML_TYPE_F32 ||
        src1->nb[0] != ggml_type_size(src1->type) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (src0_up->type != src0_gate->type ||
        !ggml_are_same_shape(src0_up, src0_gate) || !ggml_are_same_stride(src0_up, src0_gate)) {
        return false;
    }
    int wt_gu = -1, wt_dn = -1;
    if (!wmma1151::moe_wtype_ok(src0_up, wt_gu) || !wmma1151::moe_wtype_ok(src0_down, wt_dn)) {
        return false;
    }
    const int64_t K_gu          = src0_up->ne[0];
    const int64_t N_ff          = src0_up->ne[1];
    const int64_t n_experts     = src0_up->ne[2];
    const int64_t N_out         = src0_down->ne[1];
    const int64_t ne11          = src1->ne[1];
    const int64_t ne12          = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];

    // Prefill threshold: only engage for batched Prefill (ne12 >= 128), keep Decode 100% untouched!
    if (ne12 < 128 || ne11 != 1 || n_expert_used <= 1 ||
        src1->ne[3] != 1 || dst_down->ne[3] != 1 || src0_up->ne[3] != 1 || src0_down->ne[3] != 1 ||
        src0_down->ne[0] != N_ff || src0_down->ne[2] != n_experts ||
        (src1->nb[2] % src1->nb[1]) != 0 || (dst_down->nb[2] % dst_down->nb[1]) != 0 ||
        (dst_down->nb[1] % sizeof(float)) != 0 || dst_down->nb[0] != sizeof(float)) {
        return false;
    }

    const bool fuse_red = (dst_reduced != nullptr);
    if (fuse_red) {
        if (!wmma1151::tensor_is_local_gpu(ctx.device, dst_reduced) ||
            (N_out % 8) != 0 || n_expert_used > 16 ||
            (((uintptr_t) dst_reduced->data & 15U) != 0U) ||
            !moe_weights || moe_weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_weights) ||
            (moe_expert_scale && (moe_expert_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_expert_scale))) ||
            dst_reduced->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_reduced) ||
            dst_reduced->ne[0] != N_out ||
            dst_reduced->ne[1] * dst_reduced->ne[2] * dst_reduced->ne[3] != ne12) {
            return false;
        }
#ifdef GGML_HIP_XDNA_PREFILL
        if (ggml_cuda_xdna_prefill_moe_glu_down(ctx.stream(), src0_up, src0_gate, src1, ids, glu,
                                                src0_down, dst_down, moe_weights, moe_expert_scale, dst_reduced)) {
            return true;
        }
#endif
    }

    cudaStream_t stream = ctx.stream();
    const int64_t ne_get_rows = ne12 * n_expert_used;
    static const int moe_bm_env = []() {
        const char * env = std::getenv("LLAMA_MOE_WMMA_BM");
        if (env && env[0] != '\0') {
            const int v = std::atoi(env);
            if (v == 64 || v == 128) {
                return v;
            }
        }
        return 0; // auto: BM=128 when avg_tok_per_exp >= 72, else BM=64
    }();
    const int BM_req = (moe_bm_env != 0) ? moe_bm_env : 64;
    const int BM = (wt_gu == wmma1151::MOE_W_Q6_K || wt_dn == wmma1151::MOE_W_Q6_K) ? 64 : BM_req;
    const int ntj = (int) ((ne_get_rows + BM - 1) / BM + n_experts);

    ggml_cuda_pool_alloc<int32_t> ids_inv(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + BM);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
    const int sis1 = (int) (src1->nb[2] / src1->nb[1]);

    // 1. Sort token-expert pairs into compact expert-grouped tiles (BM=64 or 128) once for both Gate+Up and Down
    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, ids_inv.get(), ids_dst.get(), tile_spec.get(),
        (int) n_experts, (int) ne12, (int) n_expert_used, (int) ne11, BM, si1, sis1,
        /*write_inverse=*/ true, stream, nullptr);
    CUDA_CHECK(cudaGetLastError());

    // 2. Pack (or reuse cached!) input activations X [ne12, K_gu] -> padded FP16 [ne12, K_gu+64] (~16.5 MB -> 100% MALL resident!)
    const int ldx = (int) K_gu + 64;
    ggml_cuda_pool_alloc<_Float16> x16_pool(ctx.pool());
    const bool aligned16 = (((uintptr_t) src1->data & 15U) == 0U) && ((src1->nb[2] & 15U) == 0U);
    const int act_mode = (src1->type == GGML_TYPE_BF16) ? wmma1151::ACT_BF16 : wmma1151::ACT_F32;
    _Float16 * x16_ptr = wmma1151::get_or_pack_x16(ctx, src1, src1->nb[2], (int) ne12, (int) K_gu, ldx, act_mode, aligned16, x16_pool, stream);

    // 3. Fused Gate+Up+SwiGLU WMMA writing compact padded BF16 [ne_get_rows, ldg] (~34 MB -> MALL resident!)
    const int ldg = (int) N_ff + 16; // +32B padding defeats power-of-2 channel camping while staying near 32 MiB MALL
    ggml_cuda_pool_alloc<uint16_t> glu_bf16(ctx.pool(), (size_t) ne_get_rows * ldg);
    const int num_n_gu = (int) ((N_ff + 127) / 128);
    const unsigned grid_gu = (unsigned) (ntj * num_n_gu);

    auto launch_gu = [&](auto wtag) {
        constexpr int WT = decltype(wtag)::value;
        if constexpr (WT != wmma1151::MOE_W_Q6_K) {
            if (BM == 128) {
                wmma1151::wmma_moe_gate_up_swiglu_kernel<WT, 128><<<grid_gu, 256, 0, stream>>>(
                    (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data,
                    src0_up->nb[1], src0_up->nb[2],
                    x16_ptr, ldx, ids_dst.get(), tile_spec.get(),
                    glu_bf16.get(), ldg, (int) N_ff, (int) K_gu, (int) n_expert_used, num_n_gu);
                return;
            }
        }
        wmma1151::wmma_moe_gate_up_swiglu_kernel<WT, 64><<<grid_gu, 256, 0, stream>>>(
            (const uint8_t *) src0_up->data, (const uint8_t *) src0_gate->data,
            src0_up->nb[1], src0_up->nb[2],
            x16_ptr, ldx, ids_dst.get(), tile_spec.get(),
            glu_bf16.get(), ldg, (int) N_ff, (int) K_gu, (int) n_expert_used, num_n_gu);
    };
    switch (wt_gu) {
        case wmma1151::MOE_W_Q4_K:   launch_gu(std::integral_constant<int, wmma1151::MOE_W_Q4_K>{});   break;
        case wmma1151::MOE_W_Q5_K:   launch_gu(std::integral_constant<int, wmma1151::MOE_W_Q5_K>{});   break;
        case wmma1151::MOE_W_Q6_K:   launch_gu(std::integral_constant<int, wmma1151::MOE_W_Q6_K>{});   break;
        case wmma1151::MOE_W_IQ4_XS: launch_gu(std::integral_constant<int, wmma1151::MOE_W_IQ4_XS>{}); break;
        case wmma1151::MOE_W_Q8_0:   launch_gu(std::integral_constant<int, wmma1151::MOE_W_Q8_0>{});   break;
        default: return false;
    }

    // 4. Down BF16-WMMA reading glu_bf16 from MALL (100% bit-deterministic compact BF16 reduce;
    //    hardware global_atomic_add_f32 is unsupported on fine-grained GTT/APU memory on gfx1151!)
    const int num_n_dn = (int) ((N_out + 255) / 256);
    const unsigned grid_dn = (unsigned) (ntj * num_n_dn);

    if (fuse_red) {
        static const int moe_down_nt_env = []() {
            const char * env = std::getenv("LLAMA_MOE_DOWN_NT");
            return (env && env[0] != '\0') ? std::atoi(env) : 0;
        }();
        const float * exp_sc = moe_expert_scale ? (const float *) moe_expert_scale->data : nullptr;
        const size_t down_bytes = (size_t) ne_get_rows * (size_t) N_out * sizeof(uint16_t);
        const int nt_down = (moe_down_nt_env > 0 && down_bytes > (32ULL << 20)) ? 1 : 0;
        ggml_cuda_pool_alloc<uint16_t> down_bf16(ctx.pool(), (size_t) ne_get_rows * (size_t) N_out);
        auto launch_dn_bf16 = [&](auto wtag) {
            constexpr int WT = decltype(wtag)::value;
            if constexpr (WT != wmma1151::MOE_W_Q6_K) {
                if (BM == 128) {
                    wmma1151::wmma_moe_down_kernel<WT, 1, 128><<<grid_dn, 256, 0, stream>>>(
                        (const uint8_t *) src0_down->data, src0_down->nb[1], src0_down->nb[2],
                        glu_bf16.get(), ldg, ids_dst.get(), tile_spec.get(),
                        down_bf16.get(), (size_t) N_out, (int) N_out, (int) N_ff, num_n_dn, nt_down);
                    return;
                }
            }
            wmma1151::wmma_moe_down_kernel<WT, 1, 64><<<grid_dn, 256, 0, stream>>>(
                (const uint8_t *) src0_down->data, src0_down->nb[1], src0_down->nb[2],
                glu_bf16.get(), ldg, ids_dst.get(), tile_spec.get(),
                down_bf16.get(), (size_t) N_out, (int) N_out, (int) N_ff, num_n_dn, nt_down);
        };
        switch (wt_dn) {
            case wmma1151::MOE_W_Q4_K:   launch_dn_bf16(std::integral_constant<int, wmma1151::MOE_W_Q4_K>{});   break;
            case wmma1151::MOE_W_Q5_K:   launch_dn_bf16(std::integral_constant<int, wmma1151::MOE_W_Q5_K>{});   break;
            case wmma1151::MOE_W_Q6_K:   launch_dn_bf16(std::integral_constant<int, wmma1151::MOE_W_Q6_K>{});   break;
            case wmma1151::MOE_W_IQ4_XS: launch_dn_bf16(std::integral_constant<int, wmma1151::MOE_W_IQ4_XS>{}); break;
            case wmma1151::MOE_W_Q8_0:   launch_dn_bf16(std::integral_constant<int, wmma1151::MOE_W_Q8_0>{});   break;
            default: return false;
        }
        if (n_expert_used == 8) {
            wmma1151::wmma_moe_reduce_compact_bf16_vec8_kernel<8><<<(unsigned) ne12, 256, 0, stream>>>(
                down_bf16.get(), ids_inv.get(), (const float *) moe_weights->data, exp_sc,
                (float *) dst_reduced->data, (int) N_out, 8, nt_down);
        } else {
            wmma1151::wmma_moe_reduce_compact_bf16_vec8_kernel<0><<<(unsigned) ne12, 256, 0, stream>>>(
                down_bf16.get(), ids_inv.get(), (const float *) moe_weights->data, exp_sc,
                (float *) dst_reduced->data, (int) N_out, (int) n_expert_used, nt_down);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const size_t sd1_f32 = dst_down->nb[1] / sizeof(float);
    auto launch_dn_f32 = [&](auto wtag) {
        constexpr int WT = decltype(wtag)::value;
        if constexpr (WT != wmma1151::MOE_W_Q6_K) {
            if (BM == 128) {
                wmma1151::wmma_moe_down_kernel<WT, 0, 128><<<grid_dn, 256, 0, stream>>>(
                    (const uint8_t *) src0_down->data, src0_down->nb[1], src0_down->nb[2],
                    glu_bf16.get(), ldg, ids_dst.get(), tile_spec.get(),
                    dst_down->data, sd1_f32, (int) N_out, (int) N_ff, num_n_dn);
                return;
            }
        }
        wmma1151::wmma_moe_down_kernel<WT, 0, 64><<<grid_dn, 256, 0, stream>>>(
            (const uint8_t *) src0_down->data, src0_down->nb[1], src0_down->nb[2],
            glu_bf16.get(), ldg, ids_dst.get(), tile_spec.get(),
            dst_down->data, sd1_f32, (int) N_out, (int) N_ff, num_n_dn);
    };
    switch (wt_dn) {
        case wmma1151::MOE_W_Q4_K:   launch_dn_f32(std::integral_constant<int, wmma1151::MOE_W_Q4_K>{});   break;
        case wmma1151::MOE_W_Q5_K:   launch_dn_f32(std::integral_constant<int, wmma1151::MOE_W_Q5_K>{});   break;
        case wmma1151::MOE_W_Q6_K:   launch_dn_f32(std::integral_constant<int, wmma1151::MOE_W_Q6_K>{});   break;
        case wmma1151::MOE_W_IQ4_XS: launch_dn_f32(std::integral_constant<int, wmma1151::MOE_W_IQ4_XS>{}); break;
        case wmma1151::MOE_W_Q8_0:   launch_dn_f32(std::integral_constant<int, wmma1151::MOE_W_Q8_0>{});   break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0_up, src0_gate, src1, ids, glu, src0_down, dst_down, moe_weights, moe_expert_scale, dst_reduced);
    return false;
#endif
}

bool ggml_cuda_gfx1151_wmma_shexp_gate_mul_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * shexp_out,
        const ggml_tensor * moe_out,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_gfx1151_wmma_enabled()) {
        return false;
    }
    static const bool enabled = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_SHEXP_FUSE");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    if (!enabled) {
        return false;
    }
    if (!wmma1151::tensor_is_local_gpu(ctx.device, gate_w) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, x) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, shexp_out) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, moe_out) ||
        !wmma1151::tensor_is_local_gpu(ctx.device, dst)) {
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
    if (K < 64 || (K % 4) != 0 || T <= 8 || T > INT32_MAX) {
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

    static const bool force_f32_x = []() {
        const char * env = std::getenv("LLAMA_SHEXP_FUSE_F32_X");
        return env && env[0] != '\0' && env[0] != '0';
    }();

    cudaStream_t stream = ctx.stream();
    const int K4 = (int) (K >> 2);
    const size_t stride_sh4 = shexp_out->nb[1] >> 4;
    const size_t stride_m4  = moe_out->nb[1] >> 4;
    const size_t stride_d4  = dst->nb[1] >> 4;

    int ldx_f16 = 0;
    const _Float16 * x16_cached = (!force_f32_x && (K % 8) == 0)
        ? wmma1151::lookup_x16_cache(ctx, x, x->nb[1], (int) T, (int) K, ldx_f16, stream)
        : nullptr;

    if (x16_cached && (ldx_f16 % 8) == 0) {
        wmma1151::shexp_gate_mul_add_prefill_kernel<true><<<(unsigned) T, 256, 0, stream>>>(
            (const float4 *) gate_w->data, (const void *) x16_cached, (size_t) ldx_f16,
            (const float4 *) shexp_out->data, stride_sh4,
            (const float4 *) moe_out->data, stride_m4,
            (float4 *) dst->data, stride_d4, K4);
    } else {
        wmma1151::shexp_gate_mul_add_prefill_kernel<false><<<(unsigned) T, 256, 0, stream>>>(
            (const float4 *) gate_w->data, (const void *) x->data, x->nb[1] >> 4,
            (const float4 *) shexp_out->data, stride_sh4,
            (const float4 *) moe_out->data, stride_m4,
            (float4 *) dst->data, stride_d4, K4);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, gate_w, x, shexp_out, moe_out, dst);
    return false;
#endif
}

#if defined(GGML_USE_HIP) && defined(GGML_HIP_XDNA_PREFILL)

static __device__ __forceinline__ float xdna_bfp_scale(uint8_t e) {
    return (e >= 7U) ? __uint_as_float((uint32_t) (e - 6U) << 23) : 0.0f;
}

static __device__ __forceinline__ float xdna_fast_silu(float x) {
    return x / (1.0f + __expf(-fminf(fmaxf(x, -40.0f), 40.0f)));
}

__global__ void __launch_bounds__(256)
xdna_unpack_dense_bfp_to_f32_kernel(
        const uint8_t * __restrict__ src,
        float * __restrict__ dst,
        size_t sd1,
        int valid_m,
        int P, int NC, int NW, int CH, int YS,
        int split_k, int fuse_swiglu,
        float out_scale, int col_offset) {
#if GFX1151_WMMA_DEV
    const int nt = 8 / CH;
    const int RPJ = 4 / YS;
    const int n_out_c8 = fuse_swiglu ? 64 : (split_k ? (nt * NW * 4) : (nt * NC * NW * 4));
    const int m = blockIdx.x;
    if (m >= valid_m) return;

    const int p = m >> 8;
    const int rem = m & 255;
    const int rcore = rem >> 6;
    const int ys = rcore / RPJ;
    const int rpj = rcore % RPJ;
    const int in_c = rem & 63;
    const int rp = in_c >> 4;
    const int r2 = (in_c >> 3) & 1;
    const int r8 = in_c & 7;

    float * dst_row = dst + (size_t) m * sd1 + col_offset;

    for (int c8 = threadIdx.x; c8 < n_out_c8; c8 += blockDim.x) {
        if (fuse_swiglu) {
            const int nw_g = c8 >> 2;
            const int nw_u = 16 + nw_g;
            const int q    = (c8 >> 1) & 1;
            const int cb   = c8 & 1;
            const size_t idx_g = (((((((((size_t) ys * NC + 0) * P + p) * NW + nw_g) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
            const size_t idx_u = (((((((((size_t) ys * NC + 0) * P + p) * NW + nw_u) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
            const uint8_t * pg = src + idx_g * 72 + r8 * 9;
            const uint8_t * pu = src + idx_u * 72 + r8 * 9;
            const float sg = xdna_bfp_scale(pg[0]);
            const float su = xdna_bfp_scale(pu[0]);
            float4 o0, o1;
            o0.x = xdna_fast_silu((float) (int8_t) pg[1] * sg) * ((float) (int8_t) pu[1] * su);
            o0.y = xdna_fast_silu((float) (int8_t) pg[2] * sg) * ((float) (int8_t) pu[2] * su);
            o0.z = xdna_fast_silu((float) (int8_t) pg[3] * sg) * ((float) (int8_t) pu[3] * su);
            o0.w = xdna_fast_silu((float) (int8_t) pg[4] * sg) * ((float) (int8_t) pu[4] * su);
            o1.x = xdna_fast_silu((float) (int8_t) pg[5] * sg) * ((float) (int8_t) pu[5] * su);
            o1.y = xdna_fast_silu((float) (int8_t) pg[6] * sg) * ((float) (int8_t) pu[6] * su);
            o1.z = xdna_fast_silu((float) (int8_t) pg[7] * sg) * ((float) (int8_t) pu[7] * su);
            o1.w = xdna_fast_silu((float) (int8_t) pg[8] * sg) * ((float) (int8_t) pu[8] * su);
            reinterpret_cast<float4 *>(dst_row + c8 * 8)[0] = o0;
            reinterpret_cast<float4 *>(dst_row + c8 * 8)[1] = o1;
        } else if (split_k) {
            const int nt_i = c8 / (NW * 4);
            const int remc = c8 % (NW * 4);
            const int nw   = remc >> 2;
            const int q    = (remc >> 1) & 1;
            const int cb   = remc & 1;
            float v[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int nc = 0; nc < NC; ++nc) {
                const size_t idx = ((((((((((size_t) nt_i * YS + ys) * NC + nc) * P + p) * NW + nw) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                const uint8_t * pb = src + idx * 72 + r8 * 9;
                const float sc = xdna_bfp_scale(pb[0]) * out_scale;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] += (float) (int8_t) pb[1 + i] * sc;
                }
            }
            reinterpret_cast<float4 *>(dst_row + c8 * 8)[0] = make_float4(v[0], v[1], v[2], v[3]);
            reinterpret_cast<float4 *>(dst_row + c8 * 8)[1] = make_float4(v[4], v[5], v[6], v[7]);
        } else {
            const int nt_i = c8 / (NC * NW * 4);
            const int rem0 = c8 % (NC * NW * 4);
            const int nc   = rem0 / (NW * 4);
            const int rem1 = rem0 % (NW * 4);
            const int nw   = rem1 >> 2;
            const int q    = (rem1 >> 1) & 1;
            const int cb   = rem1 & 1;
            const size_t idx = ((((((((((size_t) nt_i * YS + ys) * NC + nc) * P + p) * NW + nw) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
            const uint8_t * pb = src + idx * 72 + r8 * 9;
            const float sc = xdna_bfp_scale(pb[0]) * out_scale;
            float4 o0 = make_float4((float) (int8_t) pb[1] * sc, (float) (int8_t) pb[2] * sc,
                                    (float) (int8_t) pb[3] * sc, (float) (int8_t) pb[4] * sc);
            float4 o1 = make_float4((float) (int8_t) pb[5] * sc, (float) (int8_t) pb[6] * sc,
                                    (float) (int8_t) pb[7] * sc, (float) (int8_t) pb[8] * sc);
            reinterpret_cast<float4 *>(dst_row + c8 * 8)[0] = o0;
            reinterpret_cast<float4 *>(dst_row + c8 * 8)[1] = o1;
        }
    }
#else
    GGML_UNUSED_VARS(src, dst, sd1, valid_m, P, NC, NW, CH, YS, split_k, fuse_swiglu, out_scale, col_offset);
#endif
}

__global__ void __launch_bounds__(256)
xdna_preproc_sigmul_f32_kernel(
        const uint8_t * __restrict__ X, size_t nb_x1,
        const uint8_t * __restrict__ G, size_t nb_g1,
        const float   * __restrict__ w_norm,
        float eps,
        float * __restrict__ dst,
        int M, int K) {
#if GFX1151_WMMA_DEV
    const int m = blockIdx.x;
    if (m >= M) return;
    const float4 * x_row = reinterpret_cast<const float4 *>(X + (size_t) m * nb_x1);
    const float4 * g_row = reinterpret_cast<const float4 *>(G + (size_t) m * nb_g1);
    float4 * d_row = reinterpret_cast<float4 *>(dst + (size_t) m * K);

    if (w_norm != nullptr) {
        const int tid  = threadIdx.x;
        const int wave = tid >> 5;
        const int lane = tid & 31;
        const float4 wn = reinterpret_cast<const float4 *>(w_norm)[lane];
        const int H = K >> 7;
        for (int h = wave; h < H; h += 8) {
            const int idx4 = (h << 5) + lane;
            const float4 xv = x_row[idx4];
            const float4 gv = g_row[idx4];
            float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            for (int off = 16; off > 0; off >>= 1) {
                ss += __shfl_xor(ss, off, 32);
            }
            const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
            d_row[idx4] = make_float4(
                xv.x * inv_rms * wn.x * (1.0f / (1.0f + __expf(-gv.x))),
                xv.y * inv_rms * wn.y * (1.0f / (1.0f + __expf(-gv.y))),
                xv.z * inv_rms * wn.z * (1.0f / (1.0f + __expf(-gv.z))),
                xv.w * inv_rms * wn.w * (1.0f / (1.0f + __expf(-gv.w))));
        }
    } else {
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            const float4 xv = x_row[i];
            const float4 gv = g_row[i];
            d_row[i] = make_float4(
                xv.x * (1.0f / (1.0f + __expf(-gv.x))),
                xv.y * (1.0f / (1.0f + __expf(-gv.y))),
                xv.z * (1.0f / (1.0f + __expf(-gv.z))),
                xv.w * (1.0f / (1.0f + __expf(-gv.w))));
        }
    }
#else
    GGML_UNUSED_VARS(X, nb_x1, G, nb_g1, w_norm, eps, dst, M, K);
#endif
}

void ggml_cuda_xdna_hip_unpack_dense_bfp_to_f32(
        const uint8_t * d_bfp,
        float * d_out,
        size_t sd1,
        int valid_m,
        int P, int NC, int NW, int CH, int YS,
        int split_k, int fuse_swiglu,
        float out_scale, int col_offset,
        void * hip_stream) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(hip_stream);
    xdna_unpack_dense_bfp_to_f32_kernel<<<(unsigned) valid_m, 256, 0, stream>>>(
        d_bfp, d_out, sd1, valid_m, P, NC, NW, CH, YS, split_k, fuse_swiglu, out_scale, col_offset);
}

void ggml_cuda_xdna_hip_preproc_sigmul_f32(
        const uint8_t * d_x, size_t nb_x1,
        const uint8_t * d_g, size_t nb_g1,
        const float * d_rms_w, float rms_eps,
        float * d_out_f32, int M, int K,
        void * hip_stream) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(hip_stream);
    xdna_preproc_sigmul_f32_kernel<<<(unsigned) M, 256, 0, stream>>>(
        d_x, nb_x1, d_g, nb_g1, d_rms_w, rms_eps, d_out_f32, M, K);
}

__global__ void __launch_bounds__(256)
xdna_pack_dense_a_v11_kernel(
        const uint8_t * __restrict__ X,
        size_t nb_x1,
        int is_bf16,
        int row_offset,
        int valid_m,
        int k_offset,
        int P, int KB, int CH,
        uint8_t * __restrict__ dst) {
#if GFX1151_WMMA_DEV
    const int m_local = blockIdx.x;
    const int n_b8 = CH * KB;
    const int b8 = threadIdx.x;
    if (b8 >= n_b8) return;

    const int c  = b8 / KB;
    const int kb = b8 % KB;
    const int p     = m_local >> 8;
    const int rcore = (m_local >> 6) & 3;
    const int rp    = (m_local >> 4) & 3;
    const int r16   = m_local & 15;
    const int nt    = 8 / CH;

    const size_t rp_bytes   = (size_t) KB * 144;
    const size_t a_obj      = 4 * rp_bytes;
    const size_t p_bytes    = 4 * a_obj;
    const size_t col_stride = (size_t) P * p_bytes;
    const size_t in_col_off = (size_t) p * p_bytes + (size_t) rcore * a_obj +
                              (size_t) rp * rp_bytes + (size_t) kb * 144 + (size_t) r16 * 9;

    uint8_t out9[9];
    if (m_local >= valid_m) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) out9[i] = 0;
    } else {
        float v[8];
        const uint8_t * row_b = X + (size_t) (row_offset + m_local) * nb_x1;
        const int k0 = k_offset + b8 * 8;
        if (is_bf16) {
            const uint16_t * sp = reinterpret_cast<const uint16_t *>(row_b) + k0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = __uint_as_float((uint32_t) sp[i] << 16);
            }
        } else {
            const float4 * sp = reinterpret_cast<const float4 *>(row_b + (size_t) k0 * sizeof(float));
            const float4 a = sp[0];
            const float4 b = sp[1];
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
            v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                           fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        if (amax == 0.0f) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) out9[i] = 0;
        } else {
            float scaled = amax * (1.0f / 127.0f);
            uint32_t bits = __float_as_uint(scaled);
            int exp_u = (int) ((bits >> 23) & 0xFFU) - 127 + ((bits & 0x7FFFFFU) != 0U ? 1 : 0);
            int exp_b = exp_u + 133;
            if (exp_b < 0) exp_b = 0;
            if (exp_b > 255) exp_b = 255;
            float inv_s = __uint_as_float((uint32_t) (127 - (exp_b - 133)) << 23);
            out9[0] = (uint8_t) exp_b;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int q = __float2int_rn(v[i] * inv_s);
                q = max(-128, min(127, q));
                out9[1 + i] = (uint8_t) (int8_t) q;
            }
        }
    }

    for (int rep = 0; rep < nt; ++rep) {
        uint8_t * dp = dst + (size_t) (rep * CH + c) * col_stride + in_col_off;
        #pragma unroll
        for (int i = 0; i < 9; ++i) dp[i] = out9[i];
    }
#else
    GGML_UNUSED_VARS(X, nb_x1, is_bf16, row_offset, valid_m, k_offset, P, KB, CH, dst);
#endif
}

void ggml_cuda_xdna_hip_pack_dense_a_v11(
        const uint8_t * d_x, size_t nb_x1, int is_bf16,
        int row_offset, int valid_m, int k_offset,
        int P, int KB, int CH,
        uint8_t * d_bfp_a, void * hip_stream) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(hip_stream);
    xdna_pack_dense_a_v11_kernel<<<(unsigned) (P * 256), 256, 0, stream>>>(
        d_x, nb_x1, is_bf16, row_offset, valid_m, k_offset, P, KB, CH, d_bfp_a);
}

#endif // GGML_USE_HIP && GGML_HIP_XDNA_PREFILL
