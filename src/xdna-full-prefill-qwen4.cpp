// xdna-full-prefill-qwen4.cpp — Stage A+B+C Full 40-Layer Pure-NPU Prefill Engine for Qwen4-35B-A3B.
//
// Executes ALL 40 trunk layers of Qwen4-35B-A3B 100% on AMD XDNA2 NPU (AIE2P 8x4) + Zen 5 16T AVX-512
// with ZERO GPU compute shaders (0% HIP/ROCm kernels during Prefill!), keeping RDNA 3.5 GPU Decode
// (M <= 32, MXFP4 GPTQ Decode Shadow + Dec 7 MTP-3 + FlashHead + Hybrid Copy + Trie KV, ~100 tok/s)
// 100% untouched!
//
// Architectural Breakthroughs:
//   - Stage A (Full-Trunk Native BFP16EBS8 Pipeline): intercepts inside llama_context::decode() BEFORE
//     process_ubatch()/ggml-hip graph build; runs HC + 30L Stateful GDN WY V16 + 10L Block-Sparse QSA
//     FlashAttention V13 + 40L Dense W8 V15 + 40L Dynamic Bucketed MoE W4 + Layer-1 PLE + hc_head +
//     lm_head purely on NPU + Zen 5 16T; writes ONLY final KV/Indexer/GDN/h_nextn/logits via SDMA.
//   - Stage B (Single-Shot 21.5K Ubatch): expands eff_ubatch up to 21,504 tokens (P=84, gdn_wy_c1344,
//     qsa_fa_h224) while llama-server keeps tiny -ub 512 GPU VRAM reservation!
//   - Stage C (Dynamic Capacity-Bucketed Pure-NPU MoE W4): every non-empty expert runs ONCE in its
//     exact best-fit RP=2/4/10, P=1/2/4/8 bucket (0% dropped tokens, 0% empty experts, 0% double-read
//     weights, 100% overlapped CPU NT-store gather/repack/scatter!).

#include "xdna-full-prefill-qwen4.h"

#ifdef GGML_HIP_XDNA_PREFILL

#include "llama-context.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>

#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

static constexpr int NCOL     = 8;
static constexpr int NROW     = 4;
static constexpr int E0       = 133;
static constexpr int N_LAYER  = 40;
static constexpr int D_MODEL  = 2048;
static constexpr int HC       = 4;
static constexpr int HC_DIM   = 8192;
static constexpr int HC_LR    = 256;
static constexpr int N_EXP    = 256;
static constexpr int TOP_K    = 8;
// Bytes of one staged MoE DN row (2,048 values): BFP16 = 64 groups of 4 blocks (9 B each) in value order.
static constexpr size_t MOE_ROW_BFP_B  = (size_t) 64 * 36;  // 2,304 B
static constexpr size_t MOE_ROW_BF16_B = (size_t) 2048 * 2; // 4,096 B
static constexpr float LOG2E  = 1.4426950408889634f;

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// Fast branchless exponent -> float scale LUT (256 entries, L1 resident)
static const float BFP_EXP_LUT[256] = {
    0.0f,
    1.17549435e-38f, 1.17549435e-38f, 1.17549435e-38f, 1.17549435e-38f, 1.17549435e-38f, 1.17549435e-38f,
    0x1p-126f, 0x1p-125f, 0x1p-124f, 0x1p-123f, 0x1p-122f, 0x1p-121f, 0x1p-120f, 0x1p-119f,
    0x1p-118f, 0x1p-117f, 0x1p-116f, 0x1p-115f, 0x1p-114f, 0x1p-113f, 0x1p-112f, 0x1p-111f,
    0x1p-110f, 0x1p-109f, 0x1p-108f, 0x1p-107f, 0x1p-106f, 0x1p-105f, 0x1p-104f, 0x1p-103f,
    0x1p-102f, 0x1p-101f, 0x1p-100f, 0x1p-99f,  0x1p-98f,  0x1p-97f,  0x1p-96f,  0x1p-95f,
    0x1p-94f,  0x1p-93f,  0x1p-92f,  0x1p-91f,  0x1p-90f,  0x1p-89f,  0x1p-88f,  0x1p-87f,
    0x1p-86f,  0x1p-85f,  0x1p-84f,  0x1p-83f,  0x1p-82f,  0x1p-81f,  0x1p-80f,  0x1p-79f,
    0x1p-78f,  0x1p-77f,  0x1p-76f,  0x1p-75f,  0x1p-74f,  0x1p-73f,  0x1p-72f,  0x1p-71f,
    0x1p-70f,  0x1p-69f,  0x1p-68f,  0x1p-67f,  0x1p-66f,  0x1p-65f,  0x1p-64f,  0x1p-63f,
    0x1p-62f,  0x1p-61f,  0x1p-60f,  0x1p-59f,  0x1p-58f,  0x1p-57f,  0x1p-56f,  0x1p-55f,
    0x1p-54f,  0x1p-53f,  0x1p-52f,  0x1p-51f,  0x1p-50f,  0x1p-49f,  0x1p-48f,  0x1p-47f,
    0x1p-46f,  0x1p-45f,  0x1p-44f,  0x1p-43f,  0x1p-42f,  0x1p-41f,  0x1p-40f,  0x1p-39f,
    0x1p-38f,  0x1p-37f,  0x1p-36f,  0x1p-35f,  0x1p-34f,  0x1p-33f,  0x1p-32f,  0x1p-31f,
    0x1p-30f,  0x1p-29f,  0x1p-28f,  0x1p-27f,  0x1p-26f,  0x1p-25f,  0x1p-24f,  0x1p-23f,
    0x1p-22f,  0x1p-21f,  0x1p-20f,  0x1p-19f,  0x1p-18f,  0x1p-17f,  0x1p-16f,  0x1p-15f,
    0x1p-14f,  0x1p-13f,  0x1p-12f,  0x1p-11f,  0x1p-10f,  0x1p-9f,   0x1p-8f,   0x1p-7f,
    0x1p-6f,   0x1p-5f,   0x1p-4f,   0x1p-3f,   0x1p-2f,   0x1p-1f,   0x1p0f,    0x1p1f,
    0x1p2f,    0x1p3f,    0x1p4f,    0x1p5f,    0x1p6f,    0x1p7f,    0x1p8f,    0x1p9f,
    0x1p10f,   0x1p11f,   0x1p12f,   0x1p13f,   0x1p14f,   0x1p15f,   0x1p16f,   0x1p17f,
    0x1p18f,   0x1p19f,   0x1p20f,   0x1p21f,   0x1p22f,   0x1p23f,   0x1p24f,   0x1p25f,
    0x1p26f,   0x1p27f,   0x1p28f,   0x1p29f,   0x1p30f,   0x1p31f,   0x1p32f,   0x1p33f,
    0x1p34f,   0x1p35f,   0x1p36f,   0x1p37f,   0x1p38f,   0x1p39f,   0x1p40f,   0x1p41f,
    0x1p42f,   0x1p43f,   0x1p44f,   0x1p45f,   0x1p46f,   0x1p47f,   0x1p48f,   0x1p49f,
    0x1p50f,   0x1p51f,   0x1p52f,   0x1p53f,   0x1p54f,   0x1p55f,   0x1p56f,   0x1p57f,
    0x1p58f,   0x1p59f,   0x1p60f,   0x1p61f,   0x1p62f,   0x1p63f,   0x1p64f,   0x1p65f,
    0x1p66f,   0x1p67f,   0x1p68f,   0x1p69f,   0x1p70f,   0x1p71f,   0x1p72f,   0x1p73f,
    0x1p74f,   0x1p75f,   0x1p76f,   0x1p77f,   0x1p78f,   0x1p79f,   0x1p80f,   0x1p81f,
    0x1p82f,   0x1p83f,   0x1p84f,   0x1p85f,   0x1p86f,   0x1p87f,   0x1p88f,   0x1p89f,
    0x1p90f,   0x1p91f,   0x1p92f,   0x1p93f,   0x1p94f,   0x1p95f,   0x1p96f,   0x1p97f,
    0x1p98f,   0x1p99f,   0x1p100f,  0x1p101f,  0x1p102f,  0x1p103f,  0x1p104f,  0x1p105f,
    0x1p106f,  0x1p107f,  0x1p108f,  0x1p109f,  0x1p110f,  0x1p111f,  0x1p112f,  0x1p113f,
    0x1p114f,  0x1p115f,  0x1p116f,  0x1p117f,  0x1p118f,  0x1p119f,  0x1p120f,  0x1p121f,
    0x1p122f,
};

// -----------------------------------------------------------------------------
// Low-level AVX-512 / BF16 / BFP16EBS8 / MX4 / INT8-g32 Primitives
// -----------------------------------------------------------------------------

static inline uint16_t f32_to_bf16_u16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static inline float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline void f32_to_bf16_row(const float * __restrict src, uint16_t * __restrict dst, int n) {
    int i = 0;
#ifdef __AVX512BF16__
    for (; i + 32 <= n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512((__m512i *) (dst + i), (__m512i) bh);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_bf16_u16(src[i]);
    }
}

static inline __m512 fp16_load16(const uint16_t * __restrict src) {
    return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) src));
}

static inline void fp16_store16(uint16_t * __restrict dst, __m512 v) {
    v = _mm512_max_ps(_mm512_min_ps(v, _mm512_set1_ps(65504.0f)), _mm512_set1_ps(-65504.0f));
    _mm256_storeu_si256((__m256i *) dst, _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

static inline void f32_to_fp16_row(const float * __restrict src, uint16_t * __restrict dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        fp16_store16(dst + i, _mm512_loadu_ps(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = ggml_fp32_to_fp16(src[i]);
    }
}

static inline void fp16_to_f32_row(const uint16_t * __restrict src, float * __restrict dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, fp16_load16(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = ggml_fp16_to_fp32(src[i]);
    }
}

static inline __m512 bf16_load16(const uint16_t * __restrict src) {
    __m256i v16 = _mm256_loadu_si256((const __m256i *) src);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
}

static inline void bf16_store32(uint16_t * __restrict dst, __m512 lo, __m512 hi) {
#ifdef __AVX512BF16__
    _mm512_storeu_si512((__m512i *) dst, (__m512i) _mm512_cvtne2ps_pbh(hi, lo));
#else
    alignas(64) float tmp[32];
    _mm512_store_ps(tmp, lo);
    _mm512_store_ps(tmp + 16, hi);
    f32_to_bf16_row(tmp, dst, 32);
#endif
}

static inline void bf16_to_f32_row(const uint16_t * __restrict src, float * __restrict dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, bf16_load16(src + i));
    }
    for (; i < n; ++i) {
        dst[i] = bf16_u16_to_f32(src[i]);
    }
}

static inline void copy9(uint8_t * __restrict dst, const uint8_t * __restrict src) {
    uint64_t v;
    std::memcpy(&v, src, 8);
    std::memcpy(dst, &v, 8);
    dst[8] = src[8];
}

static inline void quant_f32_block8(__m256 v, uint8_t * __restrict out9) {
    __m256 av = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
    __m128 hi = _mm256_extractf128_ps(av, 1);
    __m128 lo = _mm256_castps256_ps128(av);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    float amax = _mm_cvtss_f32(m1);
    if (__builtin_expect(amax == 0.0f, 0)) {
        std::memset(out9, 0, 9);
        return;
    }
    float scaled = amax * (1.0f / 127.0f);
    uint32_t bits;
    std::memcpy(&bits, &scaled, 4);
    int exp_u = (int) ((bits + 0x7FFFFFu) >> 23) - 127;
    int exp_b = exp_u + E0;
    exp_b = (exp_b < 0) ? 0 : ((exp_b > 255) ? 255 : exp_b);
    uint32_t inv_bits = (uint32_t) (127 - exp_u) << 23;
    float inv_s;
    std::memcpy(&inv_s, &inv_bits, 4);
    out9[0] = (uint8_t) exp_b;
    __m256i qi = _mm256_cvtps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(inv_s)));
    __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
    __m128i q8  = _mm_packs_epi16(q16, q16);
    _mm_storel_epi64((__m128i *) (out9 + 1), q8);
}

static inline void quant_bf16_block8(const uint16_t * __restrict src8, uint8_t * __restrict out9) {
    __m128i v16 = _mm_loadu_si128((const __m128i *) src8);
    __m256 v = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16));
    quant_f32_block8(v, out9);
}

static inline void quant_bf16_pair8(const uint16_t * __restrict src16, uint8_t * __restrict out0, uint8_t * __restrict out1) {
    __m512 v = bf16_load16(src16);
    quant_f32_block8(_mm512_castps512_ps256(v), out0);
    quant_f32_block8(_mm512_extractf32x8_ps(v, 1), out1);
}

static inline __m256 decode_bfp8(const uint8_t * __restrict blk9) {
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (blk9 + 1))));
    return _mm256_mul_ps(vf, _mm256_set1_ps(BFP_EXP_LUT[blk9[0]]));
}

// 16-wide AVX-512 dual-block BFP16EBS8 decode (5 instructions for 16 floats!)
static inline __m512 decode_bfp8_16(const uint8_t * __restrict b0, const uint8_t * __restrict b1) {
    __m128i m0 = _mm_loadl_epi64((const __m128i *) (b0 + 1));
    __m128i m1 = _mm_loadl_epi64((const __m128i *) (b1 + 1));
    __m128i m16 = _mm_unpacklo_epi64(m0, m1);
    __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(m16));
    __m512 sc = _mm512_mask_broadcastss_ps(_mm512_set1_ps(BFP_EXP_LUT[b0[0]]), 0xFF00u, _mm_set_ss(BFP_EXP_LUT[b1[0]]));
    return _mm512_mul_ps(vf, sc);
}

static inline __m512 fmadd_bfp8_16(__m512 acc, const uint8_t * __restrict b0, const uint8_t * __restrict b1, float wk) {
    __m128i m0 = _mm_loadl_epi64((const __m128i *) (b0 + 1));
    __m128i m1 = _mm_loadl_epi64((const __m128i *) (b1 + 1));
    __m128i m16 = _mm_unpacklo_epi64(m0, m1);
    __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(m16));
    __m512 sc = _mm512_mask_broadcastss_ps(_mm512_set1_ps(wk * BFP_EXP_LUT[b0[0]]), 0xFF00u, _mm_set_ss(wk * BFP_EXP_LUT[b1[0]]));
    return _mm512_fmadd_ps(vf, sc, acc);
}

static inline __m256 fmadd_bfp8(__m256 acc, const uint8_t * __restrict blk9, float wk) {
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (blk9 + 1))));
    return _mm256_fmadd_ps(vf, _mm256_set1_ps(wk * BFP_EXP_LUT[blk9[0]]), acc);
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float fast_silu(float x) {
    float cx = (x < -40.0f) ? -40.0f : ((x > 40.0f) ? 40.0f : x);
    return x / (1.0f + std::exp(-cx));
}

static inline float fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1pf(std::exp(x));
}

// Branchless 16-wide AVX-512 exp(x), full FP32 accuracy (< 1.2e-7 rel err on [-80, 80])
static inline __m512 fast_exp_avx512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(LOG2E)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.3888889e-3f), _mm512_set1_ps(8.3333333e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666667e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i ki = _mm512_cvtps_epi32(kf);
    const __m512i pow2 = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2));
}

// Fast 16-wide AVX-512 sigmoid/silu (< 1e-4 rel err, 40x tighter than BFP16EBS8, 11 ops!)
static inline __m512 fast_sigmoid_avx512(__m512 x) {
    __m512 nx = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(_mm512_setzero_ps(), x),
                                            _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(nx, _mm512_set1_ps(LOG2E)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.69314718f), nx);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(4.1666667e-2f), _mm512_set1_ps(1.6666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512i pow2 = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(kf), _mm512_set1_epi32(127)), 23);
    const __m512 d = _mm512_add_ps(_mm512_set1_ps(1.0f), _mm512_mul_ps(p, _mm512_castsi512_ps(pow2)));
    return _mm512_rcp14_ps(d);
}

static inline __m512 fast_silu_avx512(__m512 x) {
    return _mm512_mul_ps(x, fast_sigmoid_avx512(x));
}

// 64B-aligned NT-store stream copy / zero with SEPARATED clflushopt loop:
//   - Loop 1: full-speed Zen 5 Write-Combining _mm512_stream_si512 burst (ZERO RFO reads, ZERO WC stalls!)
//   - Loop 2: pipelined _mm_clflushopt (mandatory for Strix Halo amdxdna host_only DMA to bypass L3/MALL!)
// Caller issues per-thread _mm_sfence() at end of parallel region.
static inline void stream_copy_64(uint8_t * __restrict dst, const uint8_t * __restrict src, size_t nbytes) {
    if (((uintptr_t) dst & 63u) == 0 && (nbytes & 63u) == 0) {
        if (((uintptr_t) src & 63u) == 0) {
            for (size_t o = 0; o < nbytes; o += 64) {
                _mm512_stream_si512((__m512i *) (dst + o), _mm512_load_si512((const __m512i *) (src + o)));
            }
        } else {
            for (size_t o = 0; o < nbytes; o += 64) {
                _mm512_stream_si512((__m512i *) (dst + o), _mm512_loadu_si512((const __m512i *) (src + o)));
            }
        }
        for (size_t o = 0; o < nbytes; o += 64) _mm_clflushopt(dst + o);
    } else {
        std::memcpy(dst, src, nbytes);
        for (size_t o = 0; o < nbytes; o += 64) _mm_clflushopt(dst + o);
    }
}

// Pure NT-store 64B stream copy WITHOUT clflushopt — for 100% CPU-only buffers (e.g. moe_y_flat) never DMA'd by NPU!
static inline void stream_copy_64_cpu(uint8_t * __restrict dst, const uint8_t * __restrict src, size_t nbytes) {
    if (((uintptr_t) dst & 63u) == 0 && (nbytes & 63u) == 0) {
        if (((uintptr_t) src & 63u) == 0) {
            for (size_t o = 0; o < nbytes; o += 64) {
                _mm512_stream_si512((__m512i *) (dst + o), _mm512_load_si512((const __m512i *) (src + o)));
            }
        } else {
            for (size_t o = 0; o < nbytes; o += 64) {
                _mm512_stream_si512((__m512i *) (dst + o), _mm512_loadu_si512((const __m512i *) (src + o)));
            }
        }
    } else {
        std::memcpy(dst, src, nbytes);
    }
}

static inline void stream_copy_64_dup(uint8_t * __restrict d0, uint8_t * __restrict d1,
                                      const uint8_t * __restrict src, size_t nbytes) {
    if (((uintptr_t) d0 & 63u) == 0 && ((uintptr_t) d1 & 63u) == 0 && (nbytes & 63u) == 0) {
        for (size_t o = 0; o < nbytes; o += 64) {
            __m512i v = _mm512_load_si512((const __m512i *) (src + o));
            _mm512_stream_si512((__m512i *) (d0 + o), v);
            _mm512_stream_si512((__m512i *) (d1 + o), v);
        }
        for (size_t o = 0; o < nbytes; o += 64) {
            _mm_clflushopt(d0 + o);
            _mm_clflushopt(d1 + o);
        }
    } else {
        std::memcpy(d0, src, nbytes);
        std::memcpy(d1, src, nbytes);
        for (size_t o = 0; o < nbytes; o += 64) {
            _mm_clflushopt(d0 + o);
            _mm_clflushopt(d1 + o);
        }
    }
}

static inline void stream_zero_64(uint8_t * __restrict dst, size_t nbytes) {
    if (((uintptr_t) dst & 63u) == 0 && (nbytes & 63u) == 0) {
        const __m512i z = _mm512_setzero_si512();
        for (size_t o = 0; o < nbytes; o += 64) {
            _mm512_stream_si512((__m512i *) (dst + o), z);
        }
        for (size_t o = 0; o < nbytes; o += 64) _mm_clflushopt(dst + o);
    } else {
        std::memset(dst, 0, nbytes);
        for (size_t o = 0; o < nbytes; o += 64) _mm_clflushopt(dst + o);
    }
}

// 16-thread parallel clflushopt invalidation for NPU output BOs (~170 GB/s, 2x faster than single-thread bo.sync!)
static inline void invalidate_from_device(uint8_t * ptr, size_t nbytes, int n_threads) {
    if (nbytes <= 65536) {
        for (size_t o = 0; o < nbytes; o += 64) _mm_clflushopt(ptr + o);
        _mm_sfence();
        return;
    }
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (size_t o = 0; o < nbytes; o += 64) {
            _mm_clflushopt(ptr + o);
        }
        _mm_sfence();
    }
}

static inline uint8_t mx4_g32_encode_32(const float * x, int8_t * out32) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        std::memset(out32, 0, 32);
        return 0;
    }
    float scaled = amax / 7.0f;
    uint32_t bits;
    std::memcpy(&bits, &scaled, 4);
    int exp_u = (int) ((bits >> 23) & 0xFF) - 127;
    if (bits & 0x7FFFFFu) exp_u += 1;
    int exp_b = std::min(255, std::max(0, exp_u + E0));
    uint32_t inv_bits = (uint32_t) (127 - exp_u) << 23;
    float inv_s;
    std::memcpy(&inv_s, &inv_bits, 4);
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyintf(x[i] * inv_s);
        if (q < -8) q = -8;
        if (q > 7) q = 7;
        out32[i] = (int8_t) q;
    }
    return (uint8_t) exp_b;
}

static inline uint8_t int8_g32_encode_32(const float * x, int8_t * out32) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        std::memset(out32, 0, 32);
        return 0;
    }
    float scaled = amax / 127.0f;
    uint32_t bits;
    std::memcpy(&bits, &scaled, 4);
    int exp_u = (int) ((bits >> 23) & 0xFF) - 127;
    if (bits & 0x7FFFFFu) exp_u += 1;
    int exp_b = std::min(255, std::max(0, exp_u + E0));
    uint32_t inv_bits = (uint32_t) (127 - exp_u) << 23;
    float inv_s;
    std::memcpy(&inv_s, &inv_bits, 4);
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyintf(x[i] * inv_s);
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        out32[i] = (int8_t) q;
    }
    return (uint8_t) exp_b;
}

// Fast AVX-512 BF16 dot product over K (K multiple of 32)
static inline float dot_bf16_avx512(const uint16_t * __restrict a, const uint16_t * __restrict b, int K) {
#ifdef __AVX512BF16__
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 64 <= K; k += 64) {
        __m512bh a0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a + k));
        __m512bh b0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b + k));
        __m512bh a1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a + k + 32));
        __m512bh b1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b + k + 32));
        acc0 = _mm512_dpbf16_ps(acc0, a0, b0);
        acc1 = _mm512_dpbf16_ps(acc1, a1, b1);
    }
    for (; k + 32 <= K; k += 32) {
        __m512bh a0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a + k));
        __m512bh b0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b + k));
        acc0 = _mm512_dpbf16_ps(acc0, a0, b0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s += bf16_u16_to_f32(a[k]) * bf16_u16_to_f32(b[k]);
    return s;
#endif
}

// Fast 4x4 register-blocked AVX-512 BF16 GEMM: C [M, N] = A_bf16 [M, K] @ B_bf16 [N, K]^T (K % 32 == 0)
static void gemm_bf16_avx512(const uint16_t * __restrict A,
                             const uint16_t * __restrict B,
                             float * __restrict C,
                             int M, int N, int K, int n_threads) {
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mr = std::min(4, M - m0);
        const uint16_t * a0 = A + (size_t) (m0 + 0) * K;
        const uint16_t * a1 = A + (size_t) (m0 + std::min(1, mr - 1)) * K;
        const uint16_t * a2 = A + (size_t) (m0 + std::min(2, mr - 1)) * K;
        const uint16_t * a3 = A + (size_t) (m0 + std::min(3, mr - 1)) * K;
        int n = 0;
#ifdef __AVX512BF16__
        for (; n + 4 <= N; n += 4) {
            const uint16_t * b0 = B + (size_t) (n + 0) * K;
            const uint16_t * b1 = B + (size_t) (n + 1) * K;
            const uint16_t * b2 = B + (size_t) (n + 2) * K;
            const uint16_t * b3 = B + (size_t) (n + 3) * K;
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 32) {
                __m512bh va0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a0 + k));
                __m512bh va1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a1 + k));
                __m512bh va2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a2 + k));
                __m512bh va3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (a3 + k));
                __m512bh vb0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b0 + k));
                __m512bh vb1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b1 + k));
                __m512bh vb2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b2 + k));
                __m512bh vb3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (b3 + k));
                c00 = _mm512_dpbf16_ps(c00, va0, vb0); c01 = _mm512_dpbf16_ps(c01, va0, vb1);
                c02 = _mm512_dpbf16_ps(c02, va0, vb2); c03 = _mm512_dpbf16_ps(c03, va0, vb3);
                c10 = _mm512_dpbf16_ps(c10, va1, vb0); c11 = _mm512_dpbf16_ps(c11, va1, vb1);
                c12 = _mm512_dpbf16_ps(c12, va1, vb2); c13 = _mm512_dpbf16_ps(c13, va1, vb3);
                c20 = _mm512_dpbf16_ps(c20, va2, vb0); c21 = _mm512_dpbf16_ps(c21, va2, vb1);
                c22 = _mm512_dpbf16_ps(c22, va2, vb2); c23 = _mm512_dpbf16_ps(c23, va2, vb3);
                c30 = _mm512_dpbf16_ps(c30, va3, vb0); c31 = _mm512_dpbf16_ps(c31, va3, vb1);
                c32 = _mm512_dpbf16_ps(c32, va3, vb2); c33 = _mm512_dpbf16_ps(c33, va3, vb3);
            }
            C[(size_t) (m0 + 0) * N + n + 0] = _mm512_reduce_add_ps(c00);
            C[(size_t) (m0 + 0) * N + n + 1] = _mm512_reduce_add_ps(c01);
            C[(size_t) (m0 + 0) * N + n + 2] = _mm512_reduce_add_ps(c02);
            C[(size_t) (m0 + 0) * N + n + 3] = _mm512_reduce_add_ps(c03);
            if (mr > 1) {
                C[(size_t) (m0 + 1) * N + n + 0] = _mm512_reduce_add_ps(c10);
                C[(size_t) (m0 + 1) * N + n + 1] = _mm512_reduce_add_ps(c11);
                C[(size_t) (m0 + 1) * N + n + 2] = _mm512_reduce_add_ps(c12);
                C[(size_t) (m0 + 1) * N + n + 3] = _mm512_reduce_add_ps(c13);
            }
            if (mr > 2) {
                C[(size_t) (m0 + 2) * N + n + 0] = _mm512_reduce_add_ps(c20);
                C[(size_t) (m0 + 2) * N + n + 1] = _mm512_reduce_add_ps(c21);
                C[(size_t) (m0 + 2) * N + n + 2] = _mm512_reduce_add_ps(c22);
                C[(size_t) (m0 + 2) * N + n + 3] = _mm512_reduce_add_ps(c23);
            }
            if (mr > 3) {
                C[(size_t) (m0 + 3) * N + n + 0] = _mm512_reduce_add_ps(c30);
                C[(size_t) (m0 + 3) * N + n + 1] = _mm512_reduce_add_ps(c31);
                C[(size_t) (m0 + 3) * N + n + 2] = _mm512_reduce_add_ps(c32);
                C[(size_t) (m0 + 3) * N + n + 3] = _mm512_reduce_add_ps(c33);
            }
        }
#endif
        for (; n < N; ++n) {
            const uint16_t * bn = B + (size_t) n * K;
            for (int r = 0; r < mr; ++r) {
                C[(size_t) (m0 + r) * N + n] = dot_bf16_avx512(A + (size_t) (m0 + r) * K, bn, K);
            }
        }
    }
}

// Fast RMSNorm on row of length D: dst[i] = src[i] * rstd * w[i] (supports in-place src == dst)
static inline void rms_norm_row(const float * src, const float * __restrict w, float * dst, int D, float eps) {
    __m512 sumv = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 x = _mm512_loadu_ps(src + i);
        sumv = _mm512_fmadd_ps(x, x, sumv);
    }
    float ss = _mm512_reduce_add_ps(sumv);
    for (; i < D; ++i) ss += src[i] * src[i];
    const float rstd = 1.0f / std::sqrt(ss / (float) D + eps);
    const __m512 vr = _mm512_set1_ps(rstd);
    i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 x = _mm512_loadu_ps(src + i);
        __m512 gw = _mm512_loadu_ps(w + i);
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(x, vr), gw));
    }
    for (; i < D; ++i) dst[i] = src[i] * rstd * w[i];
}

static inline void rms_norm_row_fp16(const uint16_t * src, const float * __restrict w, float * dst, int D, float eps) {
    __m512 sumv = _mm512_setzero_ps();
    for (int i = 0; i < D; i += 16) {
        __m512 x = fp16_load16(src + i);
        sumv = _mm512_fmadd_ps(x, x, sumv);
    }
    const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(sumv) / (float) D + eps));
    for (int i = 0; i < D; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_mul_ps(fp16_load16(src + i), vr), _mm512_loadu_ps(w + i)));
    }
}

// Fast L2 norm matching llama.cpp build_gdn_l2_norm: x / sqrt(sum(x^2) + eps)
static inline void gdn_l2_norm_128(float * __restrict x, float eps) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    for (int i = 0; i < 128; i += 32) {
        __m512 a = _mm512_loadu_ps(x + i);
        __m512 b = _mm512_loadu_ps(x + i + 16);
        s0 = _mm512_fmadd_ps(a, a, s0);
        s1 = _mm512_fmadd_ps(b, b, s1);
    }
    const float ss = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(ss + eps));
    for (int i = 0; i < 128; i += 16) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), inv));
    }
}

// Fast IMRoPE (NeoX half-split over first n_rot dims, dims n_rot..head_dim-1 untouched!)
struct RopeCache {
    int n_rot = 64;
    float freq_base = 1e7f;
    float freq_scale = 1.0f;
    float inv_freq[64]; // up to n_rot/2
    int32_t tab_base = 0;
    int32_t tab_len  = 0;
    std::vector<float> cos_tab; // [tab_len, half]
    std::vector<float> sin_tab; // [tab_len, half]

    void init(int n_rot_, float freq_base_, float freq_scale_, int32_t min_pos, int32_t max_pos, int n_threads) {
        n_rot = n_rot_;
        freq_base = freq_base_;
        freq_scale = freq_scale_;
        const int half = n_rot / 2;
        const double theta_scale = std::pow((double) freq_base, -2.0 / (double) n_rot);
        double f = 1.0;
        for (int i = 0; i < half; ++i) {
            inv_freq[i] = (float) (f * (double) freq_scale);
            f *= theta_scale;
        }
        if (max_pos >= min_pos && (int64_t) max_pos - (int64_t) min_pos + 1 <= 65536) {
            tab_base = min_pos;
            tab_len  = max_pos - min_pos + 1;
            cos_tab.resize((size_t) tab_len * half);
            sin_tab.resize((size_t) tab_len * half);
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int32_t p = 0; p < tab_len; ++p) {
                const float pf = (float) (tab_base + p);
                float * cp = cos_tab.data() + (size_t) p * half;
                float * sp = sin_tab.data() + (size_t) p * half;
                for (int i = 0; i < half; ++i) {
                    const float th = pf * inv_freq[i];
                    cp[i] = std::cos(th);
                    sp[i] = std::sin(th);
                }
            }
        } else {
            tab_base = 0;
            tab_len  = 0;
        }
    }

    inline void apply_vec(float * __restrict v, int32_t pos) const {
        const int half = n_rot / 2;
        const int32_t rel = pos - tab_base;
        if (__builtin_expect((uint32_t) rel < (uint32_t) tab_len, 1)) {
            const float * cp = cos_tab.data() + (size_t) rel * half;
            const float * sp = sin_tab.data() + (size_t) rel * half;
            int i = 0;
            for (; i + 16 <= half; i += 16) {
                __m512 x0 = _mm512_loadu_ps(v + i);
                __m512 x1 = _mm512_loadu_ps(v + i + half);
                __m512 vc = _mm512_loadu_ps(cp + i);
                __m512 vs = _mm512_loadu_ps(sp + i);
                _mm512_storeu_ps(v + i,        _mm512_fnmadd_ps(x1, vs, _mm512_mul_ps(x0, vc)));
                _mm512_storeu_ps(v + i + half, _mm512_fmadd_ps(x1, vc, _mm512_mul_ps(x0, vs)));
            }
            for (; i < half; ++i) {
                const float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * cp[i] - x1 * sp[i];
                v[i + half] = x0 * sp[i] + x1 * cp[i];
            }
            return;
        }
        const float pf = (float) pos;
        for (int i = 0; i < half; ++i) {
            const float th = pf * inv_freq[i];
            const float c = std::cos(th);
            const float s = std::sin(th);
            const float x0 = v[i];
            const float x1 = v[i + half];
            v[i]        = x0 * c - x1 * s;
            v[i + half] = x0 * s + x1 * c;
        }
    }
};

// Aligned host buffer (64-byte aligned, avoids CMA/XRT BO bloat for 17.1 GB cold MoE weights!)
struct AlignedBuf {
    uint8_t * ptr = nullptr;
    size_t sz = 0;
    AlignedBuf() = default;
    ~AlignedBuf() { if (ptr) std::free(ptr); }
    AlignedBuf(const AlignedBuf &) = delete;
    AlignedBuf & operator=(const AlignedBuf &) = delete;
    AlignedBuf(AlignedBuf && o) noexcept : ptr(o.ptr), sz(o.sz) { o.ptr = nullptr; o.sz = 0; }
    AlignedBuf & operator=(AlignedBuf && o) noexcept {
        if (this != &o) {
            if (ptr) std::free(ptr);
            ptr = o.ptr; sz = o.sz; o.ptr = nullptr; o.sz = 0;
        }
        return *this;
    }
    void alloc(size_t bytes) {
        if (ptr && sz == bytes) return;
        if (ptr) std::free(ptr);
        const size_t pad = (bytes + 63u) & ~size_t(63u);
        if (posix_memalign(reinterpret_cast<void **>(&ptr), 64, std::max<size_t>(pad, 64)) != 0) {
            ptr = nullptr;
            sz = 0;
            throw std::bad_alloc();
        }
        sz = bytes;
    }
    // Grow-only: keep a larger (already touched) buffer instead of freeing it and faulting in a new one.
    void reserve(size_t bytes) {
        if (ptr && sz >= bytes) return;
        alloc(bytes);
    }
};

// -----------------------------------------------------------------------------
// Config, Kernel Slots, and Per-Layer Packed Weight Store
// -----------------------------------------------------------------------------

struct FullCfg {
    bool enabled = false;
    bool profile = false;
    bool no_disk_cache = false;
    uint32_t min_m = 512;
    uint32_t max_ubatch = 21504;
    int n_threads = 16;
    std::string elf_path;
    std::string cache_dir;
    std::string dump_dir;
    // MoE diagnostics (off by default): 1 = per-bucket timing in the normal overlapped schedule,
    // 2 = serialized (NPU wait right after start, CPU prep timed alone) to get un-overlapped costs.
    int moe_trace = 0;
    std::string moe_trace_file;
    bool moe_route_uniform = false; // timing experiment only: balanced fake routing (garbage output)
    // MoE host schedule: 0 = V16 (repack + W_dn copy in Phase B), 1 = GU->DN repack runs in Phase A (CPU slack)
    int moe_sched = 1;
    // MoE bucket planner: 0 = V16 tier ladder, 2 = split experts in full chunks + DP over tiers with the NPU cost model,
    // 3 = planner 2 + launch order that hides the first bucket's prep (default)
    int moe_plan = 3;
    // HC step: 0 = one run over all tokens, 1 = 3 token chunks on the P = 32 kernels, the CPU steps of one chunk overlap the NPU runs of another (P = 84 calls with more than 64 passes; same results as 0). LLAMA_XDNA_HC_PIPE=0 turns it off.
    // 2 / 3 (V18 ELF, P = 84 calls): the gated mean (post step) runs on the NPU, fused into hc_up (hc_upgm, writes the
    // next op's dense A); 2 = one run over all tokens, 3 = 28-pass chunks with the CPU steps overlapping the NPU runs (default).
    // Without the V18 kernels in the ELF, modes 2 / 3 run as mode 1.
    int hc_pipe = 3;
    // HC mode 3 runs hc_upgml (V22 ELF): the post cores get the sigmoid tables by DMA from a 16 KiB BO instead of as
    // initialized data in the PDI that every launch rewrites. Same results. LLAMA_XDNA_HC_LS=0 turns it off.
    int hc_ls = 1;
    // MoE DN rows staged for the combine: 0 = BF16 (4,096 B per row), 1 = the NPU BFP16 blocks (2,304 B per row).
    // Both hold the same values (BFP16 -> BF16 is exact), so the combine results are the same. LLAMA_XDNA_MOE_FLAT_BFP=0 turns it off.
    int moe_flat_bfp = 1;
    // Router logits and shared-expert gate from the shexp GEMM (w8_shexp_rtr_gu, V19 ELF) instead of the CPU:
    // 1 = P = 84 calls (there the CPU router also reads the BFP16 HC output: 12K PPL +0.04%), 2 = every call (P <= 32
    // reads exact HC outputs on the CPU: 32 x 512 PPL +0.5% without rescoring), 0 = off. LLAMA_XDNA_RTR_NPU;
    // LLAMA_XDNA_RTR_CTL names a file with the value read per call (A/B).
    int rtr_npu = 1;
    // > 0: the NPU logits pick this many candidates per token and the CPU recomputes their logits (and the shared-expert
    // gate) from cur_bf16, so the top-8 and its weights match the CPU router. LLAMA_XDNA_RTR_RESCORE.
    int rtr_rescore = 0;
    // QSA: decode/norm/RoPE Q inside the FA hex pack, gate unpack during the FA run (LLAMA_XDNA_QSA_FUSED_Q;
    // LLAMA_XDNA_QSA_CTL names a file with 0 / 1 read per call)
    int qsa_fused_q = 1;
    // MTP drafter prompt catch-up on the NPU (LLAMA_XDNA_MTP_NPU; LLAMA_XDNA_MTP_CTL names a file with 0 / 1 per call)
    int mtp_npu = 1;
    // GDN output gate on the NPU (V20 ELF): w8_gdn_qkvz drains Z in the ZI layout, gdn_onorm reads O (bo_go) and Z
    // (bo_qkv_y) and writes the w8_out2k A. 1 = gdn_wy, gdn_onorm and w8_out2k queued back to back, 2 = the same
    // with a host wait after each run (check), 3 = 1 with gdn_onorml (V21 ELF: sigmoid tables by DMA, not in the PDI;
    // runs as 1 without it), 0 = CPU. LLAMA_XDNA_GDN_ONORM; LLAMA_XDNA_GDN_CTL names a file with the value read per
    // call (A/B).
    int gdn_onorm = 3;
};

static const FullCfg & get_cfg() {
    static FullCfg c = []() {
        FullCfg cfg;
        const char * en = std::getenv("LLAMA_XDNA_FULL_PREFILL");
        cfg.enabled = (en && en[0] == '1');
        if (const char * v = std::getenv("LLAMA_XDNA_FULL_PREFILL_MIN_M")) {
            int m = std::atoi(v);
            if (m >= 64) cfg.min_m = (uint32_t) m;
        }
        if (const char * v = std::getenv("LLAMA_XDNA_FULL_PREFILL_MAX_UBATCH")) {
            int u = std::atoi(v);
            if (u >= 512 && u <= 21504) cfg.max_ubatch = (uint32_t) u;
        }
        if (const char * v = std::getenv("LLAMA_XDNA_THREADS")) {
            int t = std::atoi(v);
            if (t >= 1 && t <= 32) cfg.n_threads = t;
        }
        if (const char * v = std::getenv("LLAMA_XDNA_PROFILE")) {
            cfg.profile = (v[0] == '1');
        }
        if (const char * v = std::getenv("LLAMA_XDNA_NO_CACHE")) {
            cfg.no_disk_cache = (v[0] == '1');
        }
        if (const char * v = std::getenv("LLAMA_XDNA_DUMP_DIR"); v && v[0] != '\0') {
            cfg.dump_dir = v;
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MOE_TRACE"); v && v[0] != '\0') {
            cfg.moe_trace = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MOE_TRACE_FILE"); v && v[0] != '\0') {
            cfg.moe_trace_file = v;
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MOE_ROUTE"); v && std::strcmp(v, "uniform") == 0) {
            cfg.moe_route_uniform = true;
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MOE_SCHED"); v && v[0] != '\0') {
            cfg.moe_sched = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MOE_PLAN"); v && v[0] != '\0') {
            cfg.moe_plan = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_HC_PIPE"); v && v[0] != '\0') {
            cfg.hc_pipe = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_HC_LS"); v && v[0] != '\0') {
            cfg.hc_ls = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MOE_FLAT_BFP"); v && v[0] != '\0') {
            cfg.moe_flat_bfp = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_RTR_NPU"); v && v[0] != '\0') {
            cfg.rtr_npu = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_MTP_NPU"); v && v[0] != '\0') {
            cfg.mtp_npu = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_QSA_FUSED_Q"); v && v[0] != '\0') {
            cfg.qsa_fused_q = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_GDN_ONORM"); v && v[0] != '\0') {
            cfg.gdn_onorm = std::atoi(v);
        }
        if (const char * v = std::getenv("LLAMA_XDNA_RTR_RESCORE"); v && v[0] != '\0') {
            cfg.rtr_rescore = std::max(0, std::min(N_EXP, std::atoi(v)));
        }
        const char * home = std::getenv("HOME");
        std::string hdir = home ? std::string(home) : std::string("/home/chihmin");
        if (const char * v = std::getenv("LLAMA_XDNA_FULL_ELF"); v && v[0] != '\0') {
            cfg.elf_path = v;
        } else {
            // newest built kernel set: V22 (+ HC post with streamed tables), V21 (+ GDN output gate with streamed
            // tables), V20 (+ GDN output gate), V19 (+ router GEMM), V18a (+ HC post, LUT sigmoid), V16
            const char * elfs[] = {
                "/.cache/qwen4-npu-prefill/qwen4_llama_v22_elf/qwen4_llama_v22.elf",
                "/.cache/qwen4-npu-prefill/qwen4_llama_v21_elf/qwen4_llama_v21.elf",
                "/.cache/qwen4-npu-prefill/qwen4_llama_v20_elf/qwen4_llama_v20.elf",
                "/.cache/qwen4-npu-prefill/qwen4_llama_v19_elf/qwen4_llama_v19.elf",
                "/.cache/qwen4-npu-prefill/qwen4_llama_v18a_elf/qwen4_llama_v18a.elf",
                "/.cache/qwen4-npu-prefill/qwen4_llama_prefill_v16_elf/qwen4_llama_prefill_v16.elf",
            };
            for (const char * e : elfs) {
                cfg.elf_path = hdir + e;
                if (fs::exists(cfg.elf_path)) break;
            }
        }
        if (const char * v = std::getenv("LLAMA_XDNA_CACHE_DIR"); v && v[0] != '\0') {
            cfg.cache_dir = v;
        } else {
            cfg.cache_dir = hdir + "/.cache/qwen4-npu-prefill/llama_weights";
        }
        return cfg;
    }();
    return c;
}

static std::string sanitize_fn(const std::string & s) {
    std::string r;
    r.reserve(s.size());
    for (char ch : s) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
            r.push_back(ch);
        } else {
            r.push_back('_');
        }
    }
    return r;
}

struct KernelSlot {
    xrt::kernel kernel;
    xrt::run    run;
    std::vector<size_t> bo_sizes;
};

struct BoBuf {
    xrt::bo   bo;
    uint8_t * ptr = nullptr;
    size_t    sz  = 0;
};

struct LayerWeights {
    int  il = -1;
    bool is_recr = false;
    bool is_ple  = false;

    // Dense W8 XRT host_only BOs (read directly by NPU Shim DMA)
    xrt::bo w_hc_attn_down;
    xrt::bo w_hc_attn_up;
    xrt::bo w_hc_ffn_down;
    xrt::bo w_hc_ffn_up;
    xrt::bo w_hc_attn_upgm; // hc_upgm (V18 ELF only): W_up rows permuted, * 0.5, KB=32 CH=1
    xrt::bo w_hc_ffn_upgm;
    xrt::bo w_out2k;
    xrt::bo w_shexp_gu;
    xrt::bo w_shexp_rtr_gu;    // V19 ELF: rows [gate 512 | up 512 | router 256 | shexp gate 1 | zero 63]
    bool    has_shexp_rtr = false;
    xrt::bo w_shexp_dn;
    xrt::bo w_gdn_qkv;   // GDN only
    xrt::bo w_qsa_q;     // QSA only
    xrt::bo w_qsa_kvi;   // QSA only (fused K[512]|V[512]|idxQ[512]|idxK[128]|pad[384])

    // MoE W4 cold weights in 64B-aligned host RAM (ZERO CMA/XRT BO bloat; NT-copied per active bucket!)
    AlignedBuf moe_gu[2]; // each [8 col, 128 exp, 32 nw, 4352 B] = 142.6 MB
    AlignedBuf moe_dn[2]; // each [8 col, 128 exp, 32 nw, 2176 B] =  71.3 MB

    // Small CPU F32 / BF16 weights
    std::vector<float>    hc_attn_norm;       // [8192]
    std::vector<float>    hc_ffn_norm;        // [8192]
    std::vector<uint16_t> router_bf16;        // [256, 2048]
    std::vector<float>    shexp_gate_w;       // [2048]
    std::vector<uint16_t> shexp_gate_w_bf16;  // [2048]

    // GDN small CPU weights
    std::vector<float>    ssm_conv1d;         // [8192, 4] (row = channel, col = k=0..3)
    std::vector<float>    ssm_conv1d_t;       // [4, 8192] transposed for 16-wide AVX-512 conv1d!
    std::vector<float>    ssm_dt;             // [32]
    std::vector<float>    ssm_a;              // [32]
    std::vector<float>    ssm_norm;           // [128]
    std::vector<uint16_t> ssm_ba_bf16;        // [64, 2048] (0..31 beta, 32..63 alpha)

    // QSA small CPU weights
    std::vector<float>    attn_q_norm;        // [256]
    std::vector<float>    attn_k_norm;        // [256]
    std::vector<float>    idx_q_norm;         // [128]
    std::vector<float>    idx_k_norm;         // [128]

    // PLE (layer 1 only — NPU W8 BOs via w8_qsa_q / w8_qsa_kvi!)
    xrt::bo               w_ple_key;          // [8192, 2048] packed as w8_qsa_q
    xrt::bo               w_ple_val;          // [2048, 2048] packed as w8_qsa_kvi
    std::vector<float>    ple_norm_key;       // [8192]
    std::vector<float>    ple_norm_query;     // [8192]
    std::vector<float>    ple_norm_conv;      // [8192]
    std::vector<float>    ple_conv1d;         // [8192, 4]
    std::vector<float>    ple_conv1d_t;       // [4, 8192] transposed for 16-wide AVX-512 conv1d!
};

struct ModelWeightPack {
    const llama_model * model_ptr = nullptr;
    std::array<LayerWeights, N_LAYER> layers;

    // Embedding & Head weights cached on host (0% GPU shaders!)
    std::vector<uint8_t> tok_embd_raw;
    ggml_type            tok_embd_type = GGML_TYPE_COUNT;
    size_t               tok_embd_nb1  = 0;

    std::vector<float>   hc_head_norm; // [8192]
    std::vector<float>   hc_head_down; // [256, 8192]
    std::vector<float>   hc_head_up;   // [8192, 256]

    std::vector<uint8_t> output_raw;
    ggml_type            output_type = GGML_TYPE_COUNT;
    size_t               output_nb1  = 0;
    int64_t              n_vocab     = 0;
};

// MTP block (blk.40) weights for the prompt catch-up: only what its KV and indexer caches depend on
struct MtpWeightPack {
    const llama_model * model_ptr = nullptr;
    LayerWeights       lw;         // hc_attn_* (norm, down, up, upgm), w_qsa_kvi, attn_k_norm, idx_k_norm
    xrt::bo            w_eh_e;     // eh_proj columns 0..2047 (enorm(e) half), w8_qsa_kvi shape (K 2048 -> N 2048)
    xrt::bo            w_eh_h;     // eh_proj columns 2048..4095 (hnorm(h_s) half)
    std::vector<float> enorm;      // [2048]
    std::vector<float> hnorm;      // [4][2048]
};

struct FullStats {
    uint64_t calls = 0;
    uint64_t tokens = 0;
    double total_ms = 0.0;
    double emb_ple_ms = 0.0;
    double emb_ms = 0.0;
    double ple_gather_ms = 0.0;
    double ple_npu_ms = 0.0;
    double ple_post_ms = 0.0;
    double hc_ms = 0.0;
    double hc_prep_ms = 0.0;
    double hc_npu_dn_ms = 0.0;
    double hc_mid_ms = 0.0;
    double hc_npu_up_ms = 0.0;
    double hc_post_ms = 0.0;
    double gdn_qkv_ms = 0.0;
    double gdn_prep_ms = 0.0;
    double gdn_wy_ms = 0.0;
    double gdn_out_ms = 0.0;
    double qsa_kvi_q_ms = 0.0;
    double qsa_kvi_unpack_ms = 0.0;
    double qsa_kv_pack_ms = 0.0;
    double qsa_idx_ms = 0.0;
    double qsa_idx_top_ms = 0.0;
    double qsa_fa_ms = 0.0;
    double qsa_fa_pack_ms = 0.0;
    double qsa_fa_npu_ms = 0.0;
    double qsa_fa_unpack_ms = 0.0;
    double qsa_out_ms = 0.0;
    double ffn_shexp_rtr_ms = 0.0;
    double ffn_rtr_ms = 0.0;      // router logits + shared-expert gate (CPU GEMM, or NPU wait + decode)
    double ffn_top_ms = 0.0;      // softmax + top-8
    double ffn_plan_ms = 0.0;     // counting sort + bucket plan
    double ffn_sgu_wait_ms = 0.0; // wait for w8_shexp_gu
    double ffn_swi_ms = 0.0;      // SwiGLU + w8_shexp_dn launch
    double moe_gu_ms = 0.0;
    double moe_gu_wait_ms = 0.0;
    double moe_dn_ms = 0.0;
    double moe_dn_wait_ms = 0.0;
    double moe_combine_ms = 0.0;
    double head_ms = 0.0;
    uint64_t mtp_calls = 0;
    double mtp_ms = 0.0;
    double w_load_ms = 0.0;
    uint64_t moe_tier_cnt[10] = { 0 }; // b8p8, b16p6, b16p4, b32p3, b64p2, b32p2, b64p1, b64rp4, b16rp4, b64rp2
    uint64_t qsa_flg_cnt[3]   = { 0 }; // flg=0 (skip), flg=1 (dense ASM), flg=2 (masked)
    uint64_t qsa_pair_cnt[4]  = { 0 }; // 0, 1, 2, 3 active pairs in flg=2

    void dump() const {
        if (calls == 0 || !get_cfg().profile) return;
        std::fprintf(stderr,
            "\n[XDNA-FULL-PREFILL PROFILE] calls=%llu tokens=%llu total=%.1f ms (%.1f tok/s) | w_load=%.1f ms\n"
            "  emb+ple=%.1f (emb=%.1f gath=%.1f npu=%.1f post=%.1f) | hc=%.1f (prep=%.1f dn=%.1f mid=%.1f up=%.1f post=%.1f)\n"
            "  gdn(qkv=%.1f prep=%.1f wy=%.1f out=%.1f)\n"
            "  qsa(kvi+q+idx=%.1f [unp=%.1f kvp=%.1f idx=%.1f top=%.1f] fa=%.1f [pack=%.1f npu=%.1f unp=%.1f] out=%.1f)\n"
            "  qsa_masks(flg0=%llu flg1=%llu flg2=%llu | p1=%llu p2=%llu p3=%llu)\n"
            "  ffn(shexp+rtr=%.1f moe_gu=%.1f [wait=%.1f] moe_dn=%.1f [wait=%.1f] comb=%.1f) | head=%.1f\n"
            "  moe_buckets(b8p8=%llu b16p6=%llu b16p4=%llu b32p3=%llu b64p2=%llu b32p2=%llu b64p1=%llu b64rp4=%llu b16rp4=%llu b64rp2=%llu)\n",
            (unsigned long long) calls, (unsigned long long) tokens, total_ms,
            total_ms > 0.0 ? (tokens * 1000.0 / total_ms) : 0.0, w_load_ms,
            emb_ple_ms, emb_ms, ple_gather_ms, ple_npu_ms, ple_post_ms,
            hc_ms, hc_prep_ms, hc_npu_dn_ms, hc_mid_ms, hc_npu_up_ms, hc_post_ms,
            gdn_qkv_ms, gdn_prep_ms, gdn_wy_ms, gdn_out_ms,
            qsa_kvi_q_ms, qsa_kvi_unpack_ms, qsa_kv_pack_ms, qsa_idx_ms, qsa_idx_top_ms,
            qsa_fa_ms, qsa_fa_pack_ms, qsa_fa_npu_ms, qsa_fa_unpack_ms, qsa_out_ms,
            (unsigned long long) qsa_flg_cnt[0], (unsigned long long) qsa_flg_cnt[1], (unsigned long long) qsa_flg_cnt[2],
            (unsigned long long) qsa_pair_cnt[1], (unsigned long long) qsa_pair_cnt[2], (unsigned long long) qsa_pair_cnt[3],
            ffn_shexp_rtr_ms, moe_gu_ms, moe_gu_wait_ms, moe_dn_ms, moe_dn_wait_ms, moe_combine_ms, head_ms,
            (unsigned long long) moe_tier_cnt[0], (unsigned long long) moe_tier_cnt[1],
            (unsigned long long) moe_tier_cnt[2], (unsigned long long) moe_tier_cnt[3],
            (unsigned long long) moe_tier_cnt[4], (unsigned long long) moe_tier_cnt[5],
            (unsigned long long) moe_tier_cnt[6], (unsigned long long) moe_tier_cnt[7],
            (unsigned long long) moe_tier_cnt[8], (unsigned long long) moe_tier_cnt[9]);
    }
};

// -----------------------------------------------------------------------------
// Tensor Download & Packing Helpers
// -----------------------------------------------------------------------------

static void download_tensor_bytes(const ggml_tensor * t, std::vector<uint8_t> & dst) {
    const size_t nb = ggml_nbytes(t);
    dst.resize(nb);
    ggml_backend_tensor_get(t, dst.data(), 0, nb);
}

static void download_tensor_f32(const ggml_tensor * t, std::vector<float> & dst) {
    const int64_t ne = ggml_nelements(t);
    dst.resize((size_t) ne);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst.data(), 0, (size_t) ne * sizeof(float));
        return;
    }
    std::vector<uint8_t> raw;
    download_tensor_bytes(t, raw);
    const auto * tr = ggml_get_type_traits(t->type);
    GGML_ASSERT(t->type == GGML_TYPE_F32 || (tr && tr->to_float));
    const int64_t nrows = ggml_nrows(t);
    const int64_t ncols = t->ne[0];
    for (int64_t r = 0; r < nrows; ++r) {
        tr->to_float(raw.data() + (size_t) r * t->nb[1], dst.data() + (size_t) r * ncols, ncols);
    }
}

static void download_tensor_bf16(const ggml_tensor * t, std::vector<uint16_t> & dst, int n_threads) {
    const int64_t nrows = ggml_nrows(t);
    const int64_t ncols = t->ne[0];
    dst.resize((size_t) nrows * ncols);
    std::vector<uint8_t> raw;
    download_tensor_bytes(t, raw);
    if (t->type == GGML_TYPE_BF16) {
        std::memcpy(dst.data(), raw.data(), (size_t) nrows * ncols * sizeof(uint16_t));
        return;
    }
    const auto * tr = ggml_get_type_traits(t->type);
    GGML_ASSERT(t->type == GGML_TYPE_F32 || (tr && tr->to_float));
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int64_t r = 0; r < nrows; ++r) {
        std::vector<float> tmp((size_t) ncols);
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(tmp.data(), raw.data() + (size_t) r * t->nb[1], (size_t) ncols * sizeof(float));
        } else {
            tr->to_float(raw.data() + (size_t) r * t->nb[1], tmp.data(), ncols);
        }
        f32_to_bf16_row(tmp.data(), dst.data() + (size_t) r * ncols, (int) ncols);
    }
}

static bool read_file_exact(const std::string & path, uint8_t * dst, size_t bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    if ((size_t) f.tellg() != bytes) return false;
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char *>(dst), (std::streamsize) bytes);
    return (bool) f;
}

static void write_file_atomic(const std::string & path, const uint8_t * src, size_t bytes) {
    if (get_cfg().no_disk_cache) return;
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    std::ofstream f(tmp, std::ios::binary);
    if (f) {
        f.write(reinterpret_cast<const char *>(src), (std::streamsize) bytes);
        f.close();
        if (f) {
            std::error_code ec;
            fs::rename(tmp, path, ec);
        }
    }
}

// Pack Dense W8-g32 matrix rows [N_off .. N_off + N_valid - 1] (zero-padding rows >= N_valid up to N_slice)
static void pack_dense_w8_slice_f32rows(const float * rows_f32, // [N_valid, K_total]
                                        int N_valid, int N_slice,
                                        int K_off, int K_total,
                                        int KB, int CH,
                                        uint8_t * dst_col_major,
                                        int nc_stride_objs,
                                        int nc_idx,
                                        int n_threads) {
    const int nt = NCOL / CH;
    const int NW_tot = N_slice / (nt * 32);
    const int G = KB / 4;
    const size_t mant_bytes = (size_t) 2 * KB * 2 * 64;
    const size_t exp_bytes  = (size_t) 2 * G * 2 * 8;
    const size_t W_OBJ      = mant_bytes + exp_bytes;

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int nw = 0; nw < NW_tot; ++nw) {
        int8_t m32[32];
        std::vector<float> zero_row((size_t) K_total, 0.0f);
        for (int nt_i = 0; nt_i < nt; ++nt_i) {
            for (int q = 0; q < 2; ++q) {
                for (int j = 0; j < 2; ++j) {
                    for (int nl = 0; nl < 8; ++nl) {
                        const int row = (nt_i * NW_tot + nw) * 32 + (q * 2 + j) * 8 + nl;
                        const float * rp = (row < N_valid) ? (rows_f32 + (size_t) row * K_total) : zero_row.data();
                        for (int ch_c = 0; ch_c < CH; ++ch_c) {
                            const int col = nt_i * CH + ch_c;
                            uint8_t * obj = dst_col_major + ((size_t) col * nc_stride_objs + (size_t) nc_idx * NW_tot + nw) * W_OBJ;
                            uint8_t * mp  = obj;
                            uint8_t * ep  = obj + mant_bytes;
                            for (int g = 0; g < G; ++g) {
                                uint8_t eb = int8_g32_encode_32(rp + K_off + ch_c * KB * 8 + g * 32, m32);
                                ep[((q * G + g) * 2 + j) * 8 + nl] = eb;
                                for (int sk = 0; sk < 4; ++sk) {
                                    const int kb = g * 4 + sk;
                                    std::memcpy(mp + (((q * KB + kb) * 2 + j) * 8 + nl) * 8, m32 + sk * 8, 8);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Engine Singleton (XRT Device, Persistent ELF, Shared Scratch BOs, Weight Cache)
// -----------------------------------------------------------------------------

struct TokBucketRef {
    uint8_t  bi;
    uint8_t  e_loc;
    uint16_t slot;
    float    w;
};

struct MoeDnLayout {
    const uint8_t * md_y = nullptr;
    int RP = 0;
    int rows_per_p = 0;
    size_t pair_bytes = 0, rpj_bytes = 0, nw_bytes = 0, p_bytes = 0, e_bytes = 0, ys_bytes = 0, nt_bytes = 0;

    inline void init(const uint8_t * ptr, int NC, int RP_, int P) {
        md_y       = ptr;
        RP         = RP_;
        rows_per_p = 32 * RP_;
        const int n_pairs = RP_ / 2;
        pair_bytes = (size_t) 8 * 72;
        rpj_bytes  = (size_t) n_pairs * pair_bytes;
        nw_bytes   = (size_t) 2 * rpj_bytes;
        p_bytes    = (size_t) 32 * nw_bytes;
        e_bytes    = (size_t) P * p_bytes;
        ys_bytes   = (size_t) NC * e_bytes;
        nt_bytes   = (size_t) 2 * ys_bytes;
    }

    inline size_t slot_off(int e_loc, int s) const {
        const int p     = s / rows_per_p;
        const int rem   = s % rows_per_p;
        const int rcore = rem / (8 * RP);
        const int ys    = rcore >> 1;
        const int rpj   = rcore & 1;
        const int in_c  = rem % (8 * RP);
        const int pp    = in_c >> 4;
        const int r2    = (in_c >> 3) & 1;
        const int r8    = in_c & 7;
        return (size_t) ys * ys_bytes
             + (size_t) e_loc * e_bytes
             + (size_t) p * p_bytes
             + (size_t) rpj * rpj_bytes
             + (size_t) pp * pair_bytes
             + (size_t) r2 * 72
             + (size_t) r8 * 9;
    }
};

struct FullEngine {
    std::mutex mu;
    bool init_attempted = false;
    bool init_ok        = false;
    xrt::device     dev;
    xrt::elf        elf;
    xrt::hw_context hw_ctx;
    std::unordered_map<std::string, KernelSlot> kernels;
    std::unordered_map<std::string, BoBuf>      scratch_bos;
    std::unique_ptr<ModelWeightPack>            weights;
    std::unique_ptr<MtpWeightPack>              mtp;
    FullStats stats;
    int hc_pipe_zero_m = -1; // M for which the padded tiles of the HC chunk A buffers hold zeros
    int hc_upgm_zero_m = -1; // same for the 28-pass chunk buffers of HC mode 3
    int hc_pipe_cur    = 0;  // HC mode of the current call (cfg.hc_pipe or LLAMA_XDNA_HC_CTL)
    int hc_ls_cur      = 0;  // cfg.hc_ls or the 3rd LLAMA_XDNA_HC_CTL field for the current call
    int rtr_npu_cur    = 0;  // router on the NPU in the last FFN of the current call
    int qsa_fused_cur  = 1;  // cfg.qsa_fused_q, or the LLAMA_XDNA_QSA_CTL file, for the current call
    // ple_normed rows [0, hn_host_m) = h_nextn_dev rows [0, hn_host_m) written by the last trunk call (for the MTP catch-up)
    bool                hn_host_valid = false;
    int                 hn_host_m     = 0;
    const ggml_tensor * hn_host_t     = nullptr;
    bool moe_flat_bfp_cur = false; // moe_y_flat row format of the current call (cfg.moe_flat_bfp or LLAMA_XDNA_HC_CTL)

    // Reusable host scratch buffers (grown on demand, zero per-call heap churn!)
    AlignedBuf            res_hc;        // [M, 8192] FP16 (2x less DRAM bandwidth across 80 HC adds; Layer 39 flushes directly to FP32 ple_normed!)
    AlignedBuf            ple_normed;    // [M, 8192] F32 (Layer-1 PLE conv input + final Layer-39 FP32 residual for hc_head / h_nextn_dev!)
    AlignedBuf            ple_val;       // [M, 2048] F32
    AlignedBuf            moe_y_flat;    // [M * 8, 2048] BF16 (Architecture Z: 100% lossless BFP16->BF16 4 KiB pure-NT unpack, ZERO RMW!)
    std::vector<float>    inject;        // [M, 4]
    std::vector<float>    cur_f32;       // [M, 2048] (used only for Layer-1 PLE emb gather)
    std::vector<uint16_t> cur_bf16;      // [M, 2048]
    std::vector<uint16_t> z_bf16;        // [M, 4096] (GDN Z or QSA gate)
    // LUT sigmoid tables (16 KiB: lut_sig_ab, lut_sig_cd of lut_sig_tab.h) for the kernels that receive them by DMA
    // instead of as initialized data in their PDI; loaded from lut_sig_tab.bin next to the ELF
    std::vector<uint8_t> lut_sig_tab;
    const uint8_t * onl_meta_filled = nullptr;   // META BO of gdn_onorml whose table part is written
    const uint8_t * hc_lut_filled   = nullptr;   // table BO of hc_upgml that holds lut_sig_tab
    std::vector<float>    qsa_q_f32;     // [M, 4096]
    std::vector<float>    qsa_k_f32;     // [M, 512]
    std::vector<float>    qsa_v_f32;     // [M, 512]
    std::vector<float>    qsa_idxq_f32;  // [M, 512]
    std::vector<float>    qsa_idxk_f32;  // [M, 128]
    std::vector<uint16_t> qsa_idxq_bf16; // [M, 512]
    std::vector<uint16_t> qsa_pk_bf16;   // [max_pools, 128]
    std::vector<float>    gdn_ba_f32;    // [M, 64]
    std::vector<float>    gdn_g;         // [32, M_pad]
    std::vector<float>    gdn_beta;      // [32, M_pad]
    std::vector<float>    gdn_state;     // [32, 128, 128]
    std::vector<float>    rtr_logits;    // [M, 256]
    std::vector<float>    shexp_gate;    // [M]
    std::vector<int32_t>  top_ids;       // [M * 8]
    std::vector<float>    top_ws;        // [M * 8]
    std::vector<int32_t>  flat_toks;     // [M * 8]
    std::vector<int32_t>  flat_slot;     // [M * 8] (t * 8 + k unique row in moe_y_flat!)
    std::vector<float>    pooled_new_f32;// [n_new * 128]
    std::vector<uint64_t> pool_keep_bits;// [M * n_pool_words]
    std::vector<int32_t>  ple_idx;       // [M * n_heads] precomputed in Stage 0 for async PLE prefetch!
    AlignedBuf            x_bfp_scratch; // [8, M, 32, 9]

    inline uint16_t * res_hc_ptr() { return reinterpret_cast<uint16_t *>(res_hc.ptr); }
    inline const uint16_t * res_hc_ptr() const { return reinterpret_cast<const uint16_t *>(res_hc.ptr); }
    inline uint16_t * moe_y_flat_ptr() { return reinterpret_cast<uint16_t *>(moe_y_flat.ptr); }
    inline const uint16_t * moe_y_flat_ptr() const { return reinterpret_cast<const uint16_t *>(moe_y_flat.ptr); }

    // Tiny host ggml buffer for calling llama_memory_hybrid_idx_context::set_input_kpool directly!
    ggml_backend_buffer_t kpool_host_buf = nullptr;
    size_t                kpool_host_cap = 0;

    ~FullEngine() {
        stats.dump();
        if (kpool_host_buf) {
            ggml_backend_buffer_free(kpool_host_buf);
            kpool_host_buf = nullptr;
        }
    }

    bool ensure_init() {
        if (init_attempted) return init_ok;
        init_attempted = true;
        const auto & cfg = get_cfg();
        if (!cfg.enabled) return false;
        if (!fs::exists(cfg.elf_path)) {
            std::fprintf(stderr, "[XDNA-FULL-PREFILL] ELF not found: %s\n", cfg.elf_path.c_str());
            return false;
        }
        std::string mpath = fs::path(cfg.elf_path).parent_path().string() + "/manifest.json";
        if (!fs::exists(mpath)) {
            std::fprintf(stderr, "[XDNA-FULL-PREFILL] manifest.json not found: %s\n", mpath.c_str());
            return false;
        }
        try {
            std::error_code ec;
            fs::create_directories(cfg.cache_dir, ec);
            dev    = xrt::device(0);
            elf    = xrt::elf(cfg.elf_path);
            hw_ctx = xrt::hw_context(dev, elf);

            // Minimal manifest.json parser: extracts `"kernel_name": { ... "bo_sizes": [ ... ] }`
            std::ifstream mf(mpath);
            std::string txt((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
            size_t pos = txt.find("\"kernels\"");
            if (pos == std::string::npos) throw std::runtime_error("manifest missing kernels");
            while (true) {
                size_t bp = txt.find("\"bo_sizes\"", pos);
                if (bp == std::string::npos) break;
                // Walk backwards to find kernel name key `"<name>": {` before `"kind"`
                size_t kp = txt.rfind("\"kind\"", bp);
                if (kp == std::string::npos) break;
                size_t brace = txt.rfind('{', kp);
                size_t colon = txt.rfind(':', brace);
                size_t q2 = txt.rfind('"', colon);
                size_t q1 = txt.rfind('"', q2 - 1);
                std::string kname = txt.substr(q1 + 1, q2 - q1 - 1);

                size_t lb = txt.find('[', bp);
                size_t rb = txt.find(']', lb);
                std::string arr = txt.substr(lb + 1, rb - lb - 1);
                std::vector<size_t> szs;
                const char * p = arr.c_str();
                while (*p) {
                    while (*p && (*p < '0' || *p > '9')) ++p;
                    if (!*p) break;
                    char * endp = nullptr;
                    szs.push_back((size_t) std::strtoull(p, &endp, 10));
                    p = endp;
                }
                KernelSlot slot;
                slot.kernel   = xrt::ext::kernel(hw_ctx, kname + ":sequence");
                slot.run      = xrt::run(slot.kernel);
                slot.bo_sizes = std::move(szs);
                kernels.emplace(kname, std::move(slot));
                pos = rb + 1;
            }
            init_ok = !kernels.empty();
            // sigmoid tables for the kernels that stream them in (written next to the ELF by the build)
            {
                const std::string tpath = fs::path(cfg.elf_path).parent_path().string() + "/lut_sig_tab.bin";
                std::vector<uint8_t> t(16384);
                if (FILE * tf = std::fopen(tpath.c_str(), "rb")) {
                    if (std::fread(t.data(), 1, t.size(), tf) == t.size()) lut_sig_tab = std::move(t);
                    std::fclose(tf);
                }
            }
            std::fprintf(stderr,
                "[XDNA-FULL-PREFILL] Initialized AMD XDNA2 Full-Trunk V16 Engine (%zu kernels from %s) | min_m=%u | max_ubatch=%u | threads=%d | lut_sig_tab=%s | 0%% GPU prefill\n",
                kernels.size(), cfg.elf_path.c_str(), cfg.min_m, cfg.max_ubatch, cfg.n_threads,
                lut_sig_tab.empty() ? "no" : "yes");
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[XDNA-FULL-PREFILL] Init failed: %s\n", e.what());
            init_ok = false;
        }
        return init_ok;
    }

    BoBuf & get_bo(const std::string & name, size_t min_bytes) {
        auto & b = scratch_bos[name];
        if (b.sz < min_bytes) {
            b.bo  = xrt::bo(dev, min_bytes, xrt::bo::flags::host_only, 0);
            b.ptr = b.bo.map<uint8_t *>();
            b.sz  = min_bytes;
        }
        return b;
    }

    xrt::bo load_or_pack_w8_bo(const std::string & cache_key, size_t bo_bytes,
                               const std::function<void(uint8_t *)> & pack_fn) {
        const auto & cfg = get_cfg();
        std::string fpath = cfg.cache_dir + "/" + cache_key + ".bin";
        xrt::bo bo(dev, bo_bytes, xrt::bo::flags::host_only, 0);
        uint8_t * ptr = bo.map<uint8_t *>();
        if (!cfg.no_disk_cache && read_file_exact(fpath, ptr, bo_bytes)) {
            bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            return bo;
        }
        pack_fn(ptr);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        write_file_atomic(fpath, ptr, bo_bytes);
        return bo;
    }

    // hc_down_inject (K=8192 -> N=260 padded to 288, NC=4, NW=9, KB=32, CH=8, SPLIT_K=1)
    xrt::bo pack_hc_down_bo(const ggml_tensor * t_di, const ggml_tensor * t_d, const ggml_tensor * t_i) {
        const auto & cfg = get_cfg();
        const ggml_tensor * key_t = t_di ? t_di : t_d;
        std::string ck = "w8_v16_" + sanitize_fn(key_t->name) + "_t" + std::to_string((int) key_t->type) + "_hcdown";
        const size_t W_OBJ = 8448;
        const size_t bo_bytes = (size_t) NCOL * 4 * 9 * W_OBJ;
        return load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
            std::vector<float> mat;
            if (t_di) {
                download_tensor_f32(t_di, mat); // [260, 8192]
            } else {
                std::vector<float> md, mi;
                download_tensor_f32(t_d, md);
                download_tensor_f32(t_i, mi);
                mat.resize((size_t) 260 * HC_DIM);
                std::memcpy(mat.data(), md.data(), (size_t) 256 * HC_DIM * sizeof(float));
                std::memcpy(mat.data() + (size_t) 256 * HC_DIM, mi.data(), (size_t) 4 * HC_DIM * sizeof(float));
            }
            for (int s = 0; s < 4; ++s) {
                pack_dense_w8_slice_f32rows(mat.data(), 260, 288, s * 2048, HC_DIM, 32, 8, dst, 4 * 9, s, cfg.n_threads);
            }
        });
    }

    // simple dense W8 (cache file names shared with the earlier llama_weights packs)
    xrt::bo pack_simple_w8_bo(const ggml_tensor * t, int KB, int CH, int NC, int NW) {
        const auto & cfg = get_cfg();
        std::string ck = "w8_" + sanitize_fn(t->name) + "_t" + std::to_string((int) t->type) + "_b0";
        const size_t W_OBJ = (size_t) 2 * KB * 2 * 64 + (size_t) 2 * (KB / 4) * 2 * 8;
        const size_t bo_bytes = (size_t) NCOL * NC * NW * W_OBJ;
        return load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
            std::vector<float> mat;
            download_tensor_f32(t, mat);
            pack_dense_w8_slice_f32rows(mat.data(), (int) t->ne[1], (int) t->ne[1], 0, (int) t->ne[0], KB, CH, dst, NC * NW, 0, cfg.n_threads);
        });
    }

    // hc_upgm: column c, W tile t = dblk * 4 + s holds W_up rows s * 2048 + 256 c + 32 dblk + [0, 32), so the 4 tiles
    // of each 32-dim output block reach the post core back to back; * 0.5 (exact) makes the GEMM give gate / 2.
    xrt::bo pack_upgm_bo(const ggml_tensor * t) {
        const auto & cfg = get_cfg();
        std::string ck = "w8_" + sanitize_fn(t->name) + "_t" + std::to_string((int) t->type) + "_upgm";
        const size_t bo_bytes = (size_t) NCOL * 32 * 8448;
        return load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
            std::vector<float> mat;
            download_tensor_f32(t, mat); // [8192 rows, 256]
            GGML_ASSERT(t->ne[0] == HC_LR && t->ne[1] == HC_DIM);
            std::vector<float> perm((size_t) HC_DIM * HC_LR);
            for (int c = 0; c < 8; ++c) {
                for (int db = 0; db < 8; ++db) {
                    for (int s = 0; s < 4; ++s) {
                        for (int i = 0; i < 32; ++i) {
                            const size_t np = (size_t) ((c * 32 + db * 4 + s) * 32 + i);
                            const size_t n  = (size_t) (s * D_MODEL + c * 256 + db * 32 + i);
                            for (int k = 0; k < HC_LR; ++k) perm[np * HC_LR + k] = 0.5f * mat[n * HC_LR + k];
                        }
                    }
                }
            }
            pack_dense_w8_slice_f32rows(perm.data(), HC_DIM, HC_DIM, 0, HC_LR, 32, 1, dst, 32, 0, cfg.n_threads);
        });
    }

    // Fused K[512] | V[512] | idxQ[512] | idxK[128] | pad[384] = 2048 rows (NC=2, NW=32)
    xrt::bo pack_qsa_kvi_bo(const llama_layer & ml, int il) {
        const auto & cfg = get_cfg();
        std::string ck = "w8_v16_blk_" + std::to_string(il) + "_qsa_kvi";
        const size_t bo_bytes = (size_t) NCOL * 2 * 32 * 8448;
        return load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
            std::vector<float> mk, mv, miq, mik;
            download_tensor_f32(ml.wk, mk);
            download_tensor_f32(ml.wv, mv);
            download_tensor_f32(ml.index_q_proj, miq);
            download_tensor_f32(ml.index_k_proj, mik);
            std::vector<float> fused((size_t) 2048 * 2048, 0.0f);
            std::memcpy(fused.data() + (size_t)    0 * 2048, mk.data(),  (size_t) 512 * 2048 * sizeof(float));
            std::memcpy(fused.data() + (size_t)  512 * 2048, mv.data(),  (size_t) 512 * 2048 * sizeof(float));
            std::memcpy(fused.data() + (size_t) 1024 * 2048, miq.data(), (size_t) 512 * 2048 * sizeof(float));
            std::memcpy(fused.data() + (size_t) 1536 * 2048, mik.data(), (size_t) 128 * 2048 * sizeof(float));
            pack_dense_w8_slice_f32rows(fused.data(), 2048, 2048, 0, 2048, 32, 8, dst, 2 * 32, 0, cfg.n_threads);
        });
    }

    bool ensure_mtp_weights(const llama_model & model) {
        if (mtp && mtp->model_ptr == &model) return true;
        const auto & hp = model.hparams;
        const int il = (int) hp.n_layer();
        if (hp.n_layer_nextn != 1 || (int) model.layers.size() <= il) return false;
        const auto & ml = model.layers[il];
        if (!ml.nextn.eh_proj || !ml.nextn.enorm || !ml.nextn.hnorm || !ml.hc_attn_norm || !ml.hc_attn_up ||
            !ml.wk || !ml.wv || !ml.index_q_proj || !ml.index_k_proj || !ml.attn_k_norm || !ml.index_k_norm) {
            return false;
        }
        if (ml.nextn.eh_proj->ne[0] != 2 * D_MODEL || ml.nextn.eh_proj->ne[1] != D_MODEL ||
            ml.nextn.hnorm->ne[0] != D_MODEL || ggml_nelements(ml.nextn.hnorm) != HC_DIM) {
            return false;
        }
        const double t0 = now_ms();
        auto m = std::make_unique<MtpWeightPack>();
        m->model_ptr = &model;
        auto & lw = m->lw;
        lw.il = il;
        download_tensor_f32(ml.hc_attn_norm, lw.hc_attn_norm);
        lw.w_hc_attn_down = pack_hc_down_bo(ml.hc_attn_down_inject, ml.hc_attn_down, ml.hc_attn_inject);
        lw.w_hc_attn_up   = pack_simple_w8_bo(ml.hc_attn_up, 8, 4, 4, 32);
        if (kernels.count("hc_upgm_p84")) lw.w_hc_attn_upgm = pack_upgm_bo(ml.hc_attn_up);
        lw.w_qsa_kvi = pack_qsa_kvi_bo(ml, il);
        download_tensor_f32(ml.attn_k_norm,  lw.attn_k_norm);
        download_tensor_f32(ml.index_k_norm, lw.idx_k_norm);
        const size_t bo_bytes = (size_t) NCOL * 2 * 32 * 8448;
        const std::string ck = "w8_" + sanitize_fn(ml.nextn.eh_proj->name) + "_t" + std::to_string((int) ml.nextn.eh_proj->type);
        for (int half = 0; half < 2; ++half) {
            (half ? m->w_eh_h : m->w_eh_e) = load_or_pack_w8_bo(ck + (half ? "_h" : "_e"), bo_bytes, [&](uint8_t * dst) {
                std::vector<float> mat;
                download_tensor_f32(ml.nextn.eh_proj, mat); // [2048 rows][4096]
                pack_dense_w8_slice_f32rows(mat.data(), D_MODEL, D_MODEL, half * D_MODEL, 2 * D_MODEL, 32, 8, dst, 2 * 32, 0,
                                            get_cfg().n_threads);
            });
        }
        download_tensor_f32(ml.nextn.enorm, m->enorm);
        download_tensor_f32(ml.nextn.hnorm, m->hnorm);
        mtp = std::move(m);
        std::fprintf(stderr, "[XDNA-MTP-PREFILL] blk.%d weights ready in %.1f ms\n", il, now_ms() - t0);
        return true;
    }

    bool ensure_weights(const llama_model & model) {
        if (weights && weights->model_ptr == &model) return true;
        const double t0 = now_ms();
        const auto & cfg = get_cfg();
        const auto & hp  = model.hparams;
        if (hp.n_layer() != N_LAYER || hp.n_embd != D_MODEL || hp.dsv4_hc_mult != HC || hp.hc_low_rank != HC_LR) {
            std::fprintf(stderr, "[XDNA-FULL-PREFILL] Unsupported model shape (L=%u D=%u HC=%u)\n",
                         hp.n_layer(), hp.n_embd, hp.dsv4_hc_mult);
            return false;
        }

        auto wp = std::make_unique<ModelWeightPack>();
        wp->model_ptr = &model;

        // 1. Host copy of tok_embd, hc_head, output (0% GPU shaders!)
        wp->tok_embd_type = model.tok_embd->type;
        wp->tok_embd_nb1  = model.tok_embd->nb[1];
        download_tensor_bytes(model.tok_embd, wp->tok_embd_raw);

        download_tensor_f32(model.hc_head_norm, wp->hc_head_norm);
        download_tensor_f32(model.hc_head_down, wp->hc_head_down);
        download_tensor_f32(model.hc_head_up,   wp->hc_head_up);

        wp->output_type = model.output->type;
        wp->output_nb1  = model.output->nb[1];
        wp->n_vocab     = model.output->ne[1];
        download_tensor_bytes(model.output, wp->output_raw);

        // 2. Pack/Load all 40 trunk layers
        static constexpr size_t GU_HALF_BYTES = (size_t) 8 * 128 * 32 * 4352;
        static constexpr size_t DN_HALF_BYTES = (size_t) 8 * 128 * 32 * 2176;

        for (int il = 0; il < N_LAYER; ++il) {
            const auto & ml = model.layers[il];
            auto & lw = wp->layers[il];
            lw.il      = il;
            lw.is_recr = hp.is_recr(il);
            lw.is_ple  = hp.is_ple(il);

            // HC norms
            download_tensor_f32(ml.hc_attn_norm, lw.hc_attn_norm);
            download_tensor_f32(ml.hc_ffn_norm,  lw.hc_ffn_norm);

            lw.w_hc_attn_down = pack_hc_down_bo(ml.hc_attn_down_inject, ml.hc_attn_down, ml.hc_attn_inject);
            lw.w_hc_ffn_down  = pack_hc_down_bo(ml.hc_ffn_down_inject,  ml.hc_ffn_down,  ml.hc_ffn_inject);

            auto pack_simple_w8 = [&](const ggml_tensor * t, int KB, int CH, int NC, int NW) -> xrt::bo {
                return pack_simple_w8_bo(t, KB, CH, NC, NW);
            };
            lw.w_hc_attn_up = pack_simple_w8(ml.hc_attn_up, 8, 4, 4, 32);
            lw.w_hc_ffn_up  = pack_simple_w8(ml.hc_ffn_up,  8, 4, 4, 32);
            // hc_upgm: column c, W tile t = dblk * 4 + s holds W_up rows s * 2048 + 256 c + 32 dblk + [0, 32), so the 4 tiles
            // of each 32-dim output block reach the post core back to back; * 0.5 (exact) makes the GEMM give gate / 2.
            if (kernels.count("hc_upgm_p84")) {
                lw.w_hc_attn_upgm = pack_upgm_bo(ml.hc_attn_up);
                lw.w_hc_ffn_upgm  = pack_upgm_bo(ml.hc_ffn_up);
            }
            lw.w_shexp_dn   = pack_simple_w8(ml.ffn_down_shexp, 16, 4, 1, 32);

            // Fused shexp Gate+Up (reuses existing cache key: w8_<up>_<gate>_t<type>_b0.bin!)
            {
                std::string ck = "w8_" + sanitize_fn(ml.ffn_up_shexp->name) + "_" +
                                 sanitize_fn(ml.ffn_gate_shexp->name) + "_t" +
                                 std::to_string((int) ml.ffn_up_shexp->type) + "_b0";
                const size_t bo_bytes = (size_t) NCOL * 1 * 32 * 8448;
                lw.w_shexp_gu = load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
                    std::vector<float> mg, mu;
                    download_tensor_f32(ml.ffn_gate_shexp, mg);
                    download_tensor_f32(ml.ffn_up_shexp, mu);
                    pack_dense_w8_slice_f32rows(mg.data(), 512, 512, 0, 2048, 32, 8, dst, 32, 0, cfg.n_threads);
                    pack_dense_w8_slice_f32rows(mu.data(), 512, 512, 0, 2048, 32, 8, dst, 32, 1, cfg.n_threads);
                });
            }

            // shexp Gate+Up + router + shexp gate in one W8 GEMM (V19 ELF): 42 objects of 32 rows
            if (kernels.count("w8_shexp_rtr_gu_p84")) {
                std::string ck = "w8_" + sanitize_fn(ml.ffn_up_shexp->name) + "_rtr_t" +
                                 std::to_string((int) ml.ffn_up_shexp->type) + "_b0";
                const size_t bo_bytes = (size_t) NCOL * 42 * 8448;
                GGML_ASSERT(kernels.at("w8_shexp_rtr_gu_p84").bo_sizes[1] == bo_bytes);
                lw.w_shexp_rtr_gu = load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
                    std::vector<float> mg, mu, mr, mgs;
                    download_tensor_f32(ml.ffn_gate_shexp, mg);
                    download_tensor_f32(ml.ffn_up_shexp, mu);
                    download_tensor_f32(ml.ffn_gate_inp, mr);
                    download_tensor_f32(ml.ffn_gate_inp_shexp, mgs);
                    pack_dense_w8_slice_f32rows(mg.data(),  512, 512, 0, 2048, 32, 8, dst, 42, 0,  cfg.n_threads);  // objects 0..15
                    pack_dense_w8_slice_f32rows(mu.data(),  512, 512, 0, 2048, 32, 8, dst, 42, 1,  cfg.n_threads);  // 16..31
                    pack_dense_w8_slice_f32rows(mr.data(),  256, 256, 0, 2048, 32, 8, dst, 42, 4,  cfg.n_threads);  // 32..39
                    pack_dense_w8_slice_f32rows(mgs.data(), 1,   32,  0, 2048, 32, 8, dst, 42, 40, cfg.n_threads);  // 40
                    pack_dense_w8_slice_f32rows(mgs.data(), 0,   32,  0, 2048, 32, 8, dst, 42, 41, cfg.n_threads);  // 41 (zero)
                });
                lw.has_shexp_rtr = true;
            }

            // Attention / SSM output projection (SPLIT_K=2, reuses _w2k.bin cache!)
            {
                const ggml_tensor * t_out = lw.is_recr ? ml.ssm_out : ml.wo;
                std::string ck = "w8_" + sanitize_fn(t_out->name) + "_t" + std::to_string((int) t_out->type) + "_w2k";
                const size_t bo_bytes = (size_t) NCOL * 4 * 32 * 8448;
                lw.w_out2k = load_or_pack_w8_bo(ck, bo_bytes, [&](uint8_t * dst) {
                    std::vector<float> mat;
                    download_tensor_f32(t_out, mat);
                    pack_dense_w8_slice_f32rows(mat.data(),                  1024, 1024,    0, 4096, 32, 8, dst, 4 * 32, 0, cfg.n_threads);
                    pack_dense_w8_slice_f32rows(mat.data(),                  1024, 1024, 2048, 4096, 32, 8, dst, 4 * 32, 1, cfg.n_threads);
                    pack_dense_w8_slice_f32rows(mat.data() + 1024 * 4096ULL, 1024, 1024,    0, 4096, 32, 8, dst, 4 * 32, 2, cfg.n_threads);
                    pack_dense_w8_slice_f32rows(mat.data() + 1024 * 4096ULL, 1024, 1024, 2048, 4096, 32, 8, dst, 4 * 32, 3, cfg.n_threads);
                });
            }

            if (lw.is_recr) {
                // GDN layer
                GGML_ASSERT(ml.wqkv_z != nullptr && ml.ssm_beta_alpha_cat != nullptr);
                lw.w_gdn_qkv = pack_simple_w8(ml.wqkv_z, 32, 8, 12, 32);
                download_tensor_f32(ml.ssm_conv1d, lw.ssm_conv1d);
                lw.ssm_conv1d_t.resize((size_t) 4 * 8192);
                for (int c = 0; c < 8192; ++c) {
                    for (int k = 0; k < 4; ++k) {
                        lw.ssm_conv1d_t[(size_t) k * 8192 + c] = lw.ssm_conv1d[(size_t) c * 4 + k];
                    }
                }
                download_tensor_f32(ml.ssm_dt,     lw.ssm_dt);
                download_tensor_f32(ml.ssm_a,      lw.ssm_a);
                download_tensor_f32(ml.ssm_norm,   lw.ssm_norm);
                download_tensor_bf16(ml.ssm_beta_alpha_cat, lw.ssm_ba_bf16, cfg.n_threads);
            } else {
                // QSA full-attention layer
                lw.w_qsa_q = pack_simple_w8(ml.wq, 32, 8, 8, 32);
                lw.w_qsa_kvi = pack_qsa_kvi_bo(ml, il);
                download_tensor_f32(ml.attn_q_norm,  lw.attn_q_norm);
                download_tensor_f32(ml.attn_k_norm,  lw.attn_k_norm);
                download_tensor_f32(ml.index_q_norm, lw.idx_q_norm);
                download_tensor_f32(ml.index_k_norm, lw.idx_k_norm);
            }

            if (lw.is_ple) {
                lw.w_ple_key = pack_simple_w8(ml.ple_key,   32, 8, 8, 32);
                lw.w_ple_val = pack_simple_w8(ml.ple_value, 32, 8, 2, 32);
                download_tensor_f32(ml.ple_norm_key,   lw.ple_norm_key);
                download_tensor_f32(ml.ple_norm_query, lw.ple_norm_query);
                download_tensor_f32(ml.ple_norm_conv,  lw.ple_norm_conv);
                download_tensor_f32(ml.ple_conv1d,     lw.ple_conv1d);
                const int kern = (int) hp.ple_conv_kernel;
                lw.ple_conv1d_t.resize((size_t) kern * HC_DIM);
                for (int c = 0; c < HC_DIM; ++c) {
                    for (int k = 0; k < kern; ++k) {
                        lw.ple_conv1d_t[(size_t) k * HC_DIM + c] = lw.ple_conv1d[(size_t) c * kern + k];
                    }
                }
            }

            // Router & Shared-expert gate
            download_tensor_bf16(ml.ffn_gate_inp, lw.router_bf16, cfg.n_threads);
            download_tensor_f32(ml.ffn_gate_inp_shexp, lw.shexp_gate_w);
            lw.shexp_gate_w_bf16.resize(D_MODEL);
            f32_to_bf16_row(lw.shexp_gate_w.data(), lw.shexp_gate_w_bf16.data(), D_MODEL);

            // MoE W4 cold weights in 64B-aligned host RAM (reuses existing llama_weights/moe_* cache!)
            for (int h = 0; h < 2; ++h) {
                lw.moe_gu[h].alloc(GU_HALF_BYTES);
                lw.moe_dn[h].alloc(DN_HALF_BYTES);
            }
            const ggml_tensor * t_up = ml.ffn_up_exps;
            const ggml_tensor * t_gt = ml.ffn_gate_exps;
            const ggml_tensor * t_dn = ml.ffn_down_exps;
            GGML_ASSERT(t_up && t_gt && t_dn);
            std::string bnm = sanitize_fn(t_up->name);
            std::string f_gu0 = cfg.cache_dir + "/moe_" + bnm + "_t" + std::to_string((int) t_up->type) + "_gu0.bin";
            std::string f_gu1 = cfg.cache_dir + "/moe_" + bnm + "_t" + std::to_string((int) t_up->type) + "_gu1.bin";
            std::string f_dn0 = cfg.cache_dir + "/moe_" + bnm + "_t" + std::to_string((int) t_dn->type) + "_dn0.bin";
            std::string f_dn1 = cfg.cache_dir + "/moe_" + bnm + "_t" + std::to_string((int) t_dn->type) + "_dn1.bin";

            bool loaded = !cfg.no_disk_cache &&
                read_file_exact(f_gu0, lw.moe_gu[0].ptr, GU_HALF_BYTES) &&
                read_file_exact(f_gu1, lw.moe_gu[1].ptr, GU_HALF_BYTES) &&
                read_file_exact(f_dn0, lw.moe_dn[0].ptr, DN_HALF_BYTES) &&
                read_file_exact(f_dn1, lw.moe_dn[1].ptr, DN_HALF_BYTES);

            if (!loaded) {
                std::vector<uint8_t> raw_up, raw_gt, raw_dn;
                download_tensor_bytes(t_up, raw_up);
                download_tensor_bytes(t_gt, raw_gt);
                download_tensor_bytes(t_dn, raw_dn);
                const auto * tr_up = ggml_get_type_traits(t_up->type);
                const auto * tr_dn = ggml_get_type_traits(t_dn->type);
                const size_t exp_stride_gu = t_up->nb[2];
                const size_t row_stride_gu = t_up->nb[1];
                const size_t exp_stride_dn = t_dn->nb[2];
                const size_t row_stride_dn = t_dn->nb[1];

                for (int h = 0; h < 2; ++h) {
                    uint8_t * out_gu = lw.moe_gu[h].ptr;
                    #pragma omp parallel for num_threads(cfg.n_threads) schedule(static)
                    for (int e_loc = 0; e_loc < 128; ++e_loc) {
                        const int e = h * 128 + e_loc;
                        const uint8_t * g_exp = raw_gt.data() + (size_t) e * exp_stride_gu;
                        const uint8_t * u_exp = raw_up.data() + (size_t) e * exp_stride_gu;
                        float row_f[2048];
                        int8_t m32[32];
                        for (int nw = 0; nw < 32; ++nw) {
                            for (int cb = 0; cb < 4; ++cb) {
                                const uint8_t * base_e = (cb >= 2) ? u_exp : g_exp;
                                const int sub8 = (cb & 1) * 8;
                                for (int nl = 0; nl < 8; ++nl) {
                                    const int row = nw * 16 + sub8 + nl;
                                    tr_up->to_float(base_e + (size_t) row * row_stride_gu, row_f, 2048);
                                    for (int col = 0; col < 8; ++col) {
                                        uint8_t * obj   = out_gu + (((size_t) col * 128 + e_loc) * 32 + nw) * 4352;
                                        uint8_t * codes = obj;
                                        uint8_t * exps  = obj + 4096;
                                        for (int g = 0; g < 8; ++g) {
                                            uint8_t eb = mx4_g32_encode_32(row_f + col * 256 + g * 32, m32);
                                            exps[(g * 4 + cb) * 8 + nl] = eb;
                                            for (int sk = 0; sk < 4; ++sk) {
                                                const int kb = g * 4 + sk;
                                                uint8_t * cd = codes + ((kb * 4 + cb) * 32 + nl * 4);
                                                const int8_t * mp = m32 + sk * 8;
                                                for (int b = 0; b < 4; ++b) {
                                                    cd[b] = (uint8_t) ((mp[2 * b] & 0xF) | ((mp[2 * b + 1] & 0xF) << 4));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    uint8_t * out_dn = lw.moe_dn[h].ptr;
                    #pragma omp parallel for num_threads(cfg.n_threads) schedule(static)
                    for (int e_loc = 0; e_loc < 128; ++e_loc) {
                        const int e = h * 128 + e_loc;
                        const uint8_t * d_exp = raw_dn.data() + (size_t) e * exp_stride_dn;
                        float row_f[512];
                        int8_t m32[32];
                        for (int nt_i = 0; nt_i < 2; ++nt_i) {
                            for (int nw = 0; nw < 32; ++nw) {
                                for (int cb = 0; cb < 4; ++cb) {
                                    for (int nl = 0; nl < 8; ++nl) {
                                        const int row = nt_i * 1024 + nw * 32 + cb * 8 + nl;
                                        tr_dn->to_float(d_exp + (size_t) row * row_stride_dn, row_f, 512);
                                        for (int ch_c = 0; ch_c < 4; ++ch_c) {
                                            const int col = nt_i * 4 + ch_c;
                                            uint8_t * obj   = out_dn + (((size_t) col * 128 + e_loc) * 32 + nw) * 2176;
                                            uint8_t * codes = obj;
                                            uint8_t * exps  = obj + 2048;
                                            for (int g = 0; g < 4; ++g) {
                                                uint8_t eb = mx4_g32_encode_32(row_f + ch_c * 128 + g * 32, m32);
                                                exps[(g * 4 + cb) * 8 + nl] = eb;
                                                for (int sk = 0; sk < 4; ++sk) {
                                                    const int kb = g * 4 + sk;
                                                    uint8_t * cd = codes + ((kb * 4 + cb) * 32 + nl * 4);
                                                    const int8_t * mp = m32 + sk * 8;
                                                    for (int b = 0; b < 4; ++b) {
                                                        cd[b] = (uint8_t) ((mp[2 * b] & 0xF) | ((mp[2 * b + 1] & 0xF) << 4));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                write_file_atomic(f_gu0, lw.moe_gu[0].ptr, GU_HALF_BYTES);
                write_file_atomic(f_gu1, lw.moe_gu[1].ptr, GU_HALF_BYTES);
                write_file_atomic(f_dn0, lw.moe_dn[0].ptr, DN_HALF_BYTES);
                write_file_atomic(f_dn1, lw.moe_dn[1].ptr, DN_HALF_BYTES);
            }
        }

        weights = std::move(wp);

        // Pre-allocate ALL P=84 (21.5K) scratch BOs & host buffers ONCE during warmup (eliminates ~1.5 s cold BO/page-fault tax on first 21K call!)
        {
            const int max_m = (int) std::min<uint32_t>(cfg.max_ubatch, 21504u);
            const std::string ps = (max_m <= 512) ? "_p2" : ((max_m <= 4096) ? "_p16" : ((max_m <= 8192) ? "_p32" : "_p84"));
            const std::string gs = (max_m <= 512) ? "gdn_wy_c32" : ((max_m <= 4096) ? "gdn_wy_c256" : ((max_m <= 8192) ? "gdn_wy_c512" : "gdn_wy_c1344"));
            const std::string qs = (max_m <= 576) ? "qsa_fa_h6"  : ((max_m <= 4128) ? "qsa_fa_h43"  : ((max_m <= 8256) ? "qsa_fa_h86"  : "qsa_fa_h224"));
            auto pre_bo = [&](const std::string & nm, size_t sz) { if (sz > 0) (void) get_bo(nm, sz); };
            if (kernels.count("w8_gdn_qkv" + ps)) pre_bo("cur_dense_a", kernels.at("w8_gdn_qkv" + ps).bo_sizes[0]);
            if (kernels.count("w8_hc_down" + ps)) {
                pre_bo("shared_198a", kernels.at("w8_hc_down" + ps).bo_sizes[0]);
                pre_bo("hcd_y",       kernels.at("w8_hc_down" + ps).bo_sizes[2]);
            }
            if (kernels.count("w8_hc_up" + ps)) {
                pre_bo("hcu_a",       kernels.at("w8_hc_up" + ps).bo_sizes[0]);
                pre_bo("shared_198b", kernels.at("w8_hc_up" + ps).bo_sizes[2]);
            }
            if (cfg.hc_pipe && ps == "_p84" && kernels.count("w8_hc_down_p32") && kernels.count("w8_hc_up_p32")) {
                const auto & sd = kernels.at("w8_hc_down_p32").bo_sizes;
                const auto & su = kernels.at("w8_hc_up_p32").bo_sizes;
                for (int k = 0; k < 3; ++k) pre_bo("hcp_a" + std::to_string(k), sd[0]);
                for (int k = 0; k < 2; ++k) {
                    pre_bo("hcp_dy" + std::to_string(k), sd[2]);
                    pre_bo("hcp_ua" + std::to_string(k), su[0]);
                    pre_bo("hcp_uy" + std::to_string(k), su[2]);
                }
            }
            if (cfg.hc_pipe == 3 && ps == "_p84" && kernels.count("w8_hc_down2_p28") && kernels.count("hc_upgm_p28_o0")) {
                const auto & sd = kernels.at("w8_hc_down2_p28").bo_sizes;
                const auto & su = kernels.at("hc_upgm_p28_o0").bo_sizes;
                for (int k = 0; k < 3; ++k) pre_bo("hcq_a" + std::to_string(k), sd[0]);
                for (int k = 0; k < 2; ++k) {
                    pre_bo("hcq_dy" + std::to_string(k), sd[2]);
                    pre_bo("hcq_ua" + std::to_string(k), su[0]);
                }
            }
            if (kernels.count("w8_gdn_qkv" + ps)) pre_bo("dense_y_big", kernels.at("w8_gdn_qkv" + ps).bo_sizes[2]);
            if (kernels.count("w8_qsa_kvi" + ps)) pre_bo("qsa_kvi_y",   kernels.at("w8_qsa_kvi" + ps).bo_sizes[2]);
            if (kernels.count("w8_out2k"   + ps)) {
                pre_bo("shared_100a", kernels.at("w8_out2k" + ps).bo_sizes[0]);
                pre_bo("out2k_y",     kernels.at("w8_out2k" + ps).bo_sizes[2]);
            }
            if (kernels.count("w8_shexp_gu" + ps)) pre_bo("shexp_gu_y", kernels.at("w8_shexp_gu" + ps).bo_sizes[2]);
            if (kernels.count(gs)) {
                const auto & s = kernels.at(gs).bo_sizes;
                pre_bo("gdn_qk", s[0]); pre_bo("gdn_vb", s[1]); pre_bo("gdn_si", s[2]); pre_bo("gdn_o", s[3]); pre_bo("gdn_so", s[4]);
            }
            if (kernels.count(qs)) {
                const auto & s = kernels.at(qs).bo_sizes;
                pre_bo("qsa_kv", s[0]); pre_bo("shared_254", s[1]); pre_bo("shared_198b", s[2]);
            }
            size_t max_ga = 0, max_gw = 0, max_da = 0, max_dw = 0, max_dy = 0, max_gy = 0;
            for (const auto & kv : kernels) {
                if (kv.first.rfind("moe_gu_", 0) == 0) {
                    max_ga = std::max(max_ga, kv.second.bo_sizes[0]);
                    max_gw = std::max(max_gw, kv.second.bo_sizes[1]);
                    if (kv.first == "moe_gu_b8_rp10_p8" || kv.first == "moe_gu_b16_rp10_p6" || kv.first == "moe_gu_b32_rp10_p3") {
                        max_gy = std::max(max_gy, kv.second.bo_sizes[2]);
                    }
                } else if (kv.first.rfind("moe_dn_", 0) == 0) {
                    max_da = std::max(max_da, kv.second.bo_sizes[0]);
                    max_dw = std::max(max_dw, kv.second.bo_sizes[1]);
                    max_dy = std::max(max_dy, kv.second.bo_sizes[2]);
                }
            }
            pre_bo("moe_ga0", max_ga); pre_bo("moe_ga1", max_ga);
            pre_bo("moe_gw0", max_gw); pre_bo("moe_gw1", max_gw);
            pre_bo("moe_da0", max_da); pre_bo("moe_da1", max_da);
            pre_bo("moe_dw0", max_dw); pre_bo("moe_dw1", max_dw);
            pre_bo("moe_dy0", max_dy); pre_bo("moe_dy1", max_dy);
            for (int bi = 0; bi < 10; ++bi) pre_bo("moe_gy_" + std::to_string(bi), max_gy);

            // Pre-touch large persistent host buffers in parallel (eliminates first-call Linux page-fault storm!)
            res_hc.alloc((size_t) max_m * HC_DIM * sizeof(uint16_t));
            moe_y_flat.alloc((size_t) max_m * TOP_K * (cfg.moe_flat_bfp ? MOE_ROW_BFP_B : MOE_ROW_BF16_B));
            ple_normed.alloc((size_t) max_m * HC_DIM * sizeof(float));
            ple_val.alloc((size_t) max_m * D_MODEL * sizeof(float));
            x_bfp_scratch.alloc((size_t) 8 * max_m * 32 * 9);
            auto touch_buf = [&](AlignedBuf & ab) {
                #pragma omp parallel for num_threads(cfg.n_threads) schedule(static)
                for (size_t o = 0; o < ab.sz; o += 4096) ab.ptr[o] = 0;
            };
            touch_buf(res_hc); touch_buf(moe_y_flat); touch_buf(ple_normed); touch_buf(ple_val); touch_buf(x_bfp_scratch);
            qsa_q_f32.resize((size_t) max_m * 4096);
            z_bf16.resize((size_t) max_m * 4096);
            cur_f32.resize((size_t) max_m * D_MODEL);
            cur_bf16.resize((size_t) max_m * D_MODEL);
        }

        stats.w_load_ms += (now_ms() - t0);
        std::fprintf(stderr, "[XDNA-FULL-PREFILL] Loaded/packed all 40 trunk layers + pre-allocated scratch BOs in %.1f ms\n", now_ms() - t0);
        return true;
    }

    uint8_t * ensure_kpool_host_buf(size_t bytes) {
        if (kpool_host_cap < bytes) {
            if (kpool_host_buf) ggml_backend_buffer_free(kpool_host_buf);
            kpool_host_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), bytes);
            kpool_host_cap = bytes;
        }
        return reinterpret_cast<uint8_t *>(ggml_backend_buffer_get_base(kpool_host_buf));
    }
};

static FullEngine & get_engine() {
    static FullEngine eng;
    return eng;
}

// -----------------------------------------------------------------------------
// Native BFP16EBS8 Dense W8 Pack / Unpack Helpers (64B NT-store!)
// -----------------------------------------------------------------------------

// Pack F32 [M, CH*KB*8] into Dense W8 A BO: [col(8)][p(P)][rcore(4)][rp(4)][kb(KB)][r16(16)][9 B]
static void pack_dense_a_f32(const float * x, int M, int row_stride, int k_off,
                             int P, int KB, int CH, uint8_t * dst_a, int n_threads) {
    const size_t tile_bytes = (size_t) KB * 16 * 9;
    const size_t a_obj      = (size_t) 4 * tile_bytes;
    const size_t col_stride = (size_t) P * 4 * a_obj;
    const int n_tiles = P * 16;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int p     = ti >> 4;
            const int rcore = (ti >> 2) & 3;
            const int rp    = ti & 3;
            const int m_base = p * 256 + rcore * 64 + rp * 16;
            const size_t off_in_col = ((size_t) p * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;
            alignas(64) uint8_t tile[4608];

            if (m_base >= M) {
                for (int c = 0; c < CH; ++c) {
                    stream_zero_64(dst_a + (size_t) c * col_stride + off_in_col, tile_bytes);
                    if (CH == 4) stream_zero_64(dst_a + (size_t) (c + 4) * col_stride + off_in_col, tile_bytes);
                }
                continue;
            }
            const int r_lim = std::min(16, M - m_base);
            for (int c = 0; c < CH; ++c) {
                const int kc = k_off + c * KB * 8;
                if (r_lim < 16) std::memset(tile, 0, tile_bytes);
                for (int kb = 0; kb < KB; ++kb) {
                    uint8_t * dk = tile + (size_t) kb * 144;
                    const int k0 = kc + kb * 8;
                    for (int r = 0; r < r_lim; ++r) {
                        quant_f32_block8(_mm256_loadu_ps(x + (size_t) (m_base + r) * row_stride + k0), dk + r * 9);
                    }
                }
                uint8_t * d0 = dst_a + (size_t) c * col_stride + off_in_col;
                if (CH == 4) {
                    stream_copy_64_dup(d0, dst_a + (size_t) (c + 4) * col_stride + off_in_col, tile, tile_bytes);
                } else {
                    stream_copy_64(d0, tile, tile_bytes);
                }
            }
        }
        _mm_sfence();
    }
}

// Dense A (KB = 32, CH = 8, K = 2048) of rms_norm(row(t)[k_off, k_off + 2048)) * w, where row(0) = row0 and
// row(t) = x + (t - 1) * row_stride for t > 0 (the MTP block reads the h of the previous token).
static void pack_dense_a_rmsnorm_shift1(const float * row0, const float * x, int M, int row_stride, int k_off,
                                        const float * w, float eps, int P, uint8_t * dst_a, int n_threads) {
    const size_t tile_bytes = (size_t) 32 * 16 * 9;
    const size_t a_obj      = (size_t) 4 * tile_bytes;
    const size_t col_stride = (size_t) P * 4 * a_obj;
    const int n_tiles = P * 16;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ti = 0; ti < n_tiles; ++ti) {
            const int p     = ti >> 4;
            const int rcore = (ti >> 2) & 3;
            const int rp    = ti & 3;
            const int m_base = p * 256 + rcore * 64 + rp * 16;
            const size_t off_in_col = ((size_t) p * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;
            alignas(64) uint8_t tile[4608];

            if (m_base >= M) {
                for (int c = 0; c < 8; ++c) stream_zero_64(dst_a + (size_t) c * col_stride + off_in_col, tile_bytes);
                continue;
            }
            const int r_lim = std::min(16, M - m_base);
            const float * src[16];
            float rs[16];
            for (int r = 0; r < r_lim; ++r) {
                const int t = m_base + r;
                src[r] = (t == 0 ? row0 : x + (size_t) (t - 1) * row_stride) + k_off;
                __m512 sv = _mm512_setzero_ps();
                for (int d = 0; d < D_MODEL; d += 16) {
                    const __m512 v = _mm512_loadu_ps(src[r] + d);
                    sv = _mm512_fmadd_ps(v, v, sv);
                }
                rs[r] = 1.0f / std::sqrt(_mm512_reduce_add_ps(sv) / (float) D_MODEL + eps);
            }
            for (int c = 0; c < 8; ++c) {
                if (r_lim < 16) std::memset(tile, 0, tile_bytes);
                for (int kb = 0; kb < 32; ++kb) {
                    uint8_t * dk = tile + (size_t) kb * 144;
                    const int k0 = c * 256 + kb * 8;
                    const __m256 wv = _mm256_loadu_ps(w + k0);
                    for (int r = 0; r < r_lim; ++r) {
                        const __m256 v = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(src[r] + k0), _mm256_set1_ps(rs[r])), wv);
                        quant_f32_block8(v, dk + r * 9);
                    }
                }
                stream_copy_64(dst_a + (size_t) c * col_stride + off_in_col, tile, tile_bytes);
            }
        }
        _mm_sfence();
    }
}

// Helper: compute base byte offset in Dense W8 OUT_BFP=1 output Y for token `t`, chunk `nc`, tile `nt_i`, `nw`
// Y shape: [nt][YS][NC][P][NW][RPJ][rp=4][q=2][cb=2][r2=2][r8=8][9 B]
// For a fixed (nt_i, nc, nw, t), the 4 consecutive 8-col blocks (c8=0..3) are at offsets +0, +144, +288, +432!
struct DenseYLayout {
    int nt, YS, NC, P, NW, RPJ;
    size_t rpj_bytes, nw_bytes, p_bytes, nc_bytes, ys_bytes, nt_bytes;

    DenseYLayout(int CH, int YS_, int NC_, int P_, int NW_)
        : nt(8 / CH), YS(YS_), NC(NC_), P(P_), NW(NW_), RPJ(4 / YS_) {
        rpj_bytes = (size_t) 4 * 8 * 72;   // 2,304 B
        nw_bytes  = (size_t) RPJ * rpj_bytes;
        p_bytes   = (size_t) NW * nw_bytes;
        nc_bytes  = (size_t) P * p_bytes;
        ys_bytes  = (size_t) NC * nc_bytes;
        nt_bytes  = (size_t) YS * ys_bytes;
    }

    inline size_t row_off(int t) const {
        const int p     = t >> 8;
        const int rem   = t & 255;
        const int rcore = rem >> 6;
        const int ys    = rcore / RPJ;
        const int rpj   = rcore % RPJ;
        const int in_c  = rem & 63;
        const int rp    = in_c >> 4;
        const int r2    = (in_c >> 3) & 1;
        const int r8    = in_c & 7;
        return (size_t) ys * ys_bytes
             + (size_t) p * p_bytes
             + (size_t) rpj * rpj_bytes
             + (size_t) rp * 576
             + (size_t) r2 * 72
             + (size_t) r8 * 9;
    }

    inline size_t tile_off(int p, int rcore, int rp) const {
        const int ys  = rcore / RPJ;
        const int rpj = rcore % RPJ;
        return (size_t) ys * ys_bytes
             + (size_t) p * p_bytes
             + (size_t) rpj * rpj_bytes
             + (size_t) rp * 576;
    }

    inline const uint8_t * ptr(const uint8_t * y_base, int nt_i, int nc, int nw, size_t r_off) const {
        return y_base + (size_t) nt_i * nt_bytes + (size_t) nc * nc_bytes + (size_t) nw * nw_bytes + r_off;
    }
};

// -----------------------------------------------------------------------------
// MoE W4 AVX-512 Host Glue (Exact Dynamic Capacity-Bucketed Stage C!)
// -----------------------------------------------------------------------------

struct TokSlotRef {
    int32_t e_loc;
    int32_t slot;
    float   w;
};

static void quant_x_to_moe_scratch(const float * x_f32, uint8_t * x_bfp_scratch, int M, int n_threads) {
    static constexpr int KB = 32;
    static constexpr size_t tok_col_bytes = KB * 9;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const float * row = x_f32 + (size_t) t * D_MODEL;
        for (int c = 0; c < 8; ++c) {
            uint8_t * dst = x_bfp_scratch + ((size_t) c * M + t) * tok_col_bytes;
            const float * rp = row + c * 256;
            for (int kb = 0; kb < KB; ++kb) {
                quant_f32_block8(_mm256_loadu_ps(rp + kb * 8), dst + kb * 9);
            }
        }
    }
}

static void gather_moe_gu_nc(const int32_t * tok_idx, const int * exp_lens,
                             const uint8_t * x_bfp_scratch,
                             uint8_t * a_out, int M, int NC, int RP, int P, int n_threads) {
    static const uint8_t ZERO_ROW[32 * 9] = { 0 };
    static constexpr int KB = 32;
    const int rows_per_p = 32 * RP;
    const int cap = P * rows_per_p;
    const int n_pairs = RP / 2;
    const size_t pair_bytes = (size_t) 2 * KB * 72;
    const size_t a_obj = (size_t) n_pairs * pair_bytes;
    const size_t p_bytes = (size_t) 4 * a_obj;
    const size_t exp_bytes = (size_t) P * p_bytes;
    const size_t col_stride = (size_t) NC * exp_bytes;
    const size_t tok_col_bytes = (size_t) KB * 9;

    // Parallelize across (e, p) with dynamic load-balancing + per-thread _mm_sfence()!
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int e = 0; e < NC; ++e) {
            for (int p = 0; p < P; ++p) {
                const int elen = exp_lens[e];
                const int p_row0 = p * rows_per_p;
                if (p_row0 >= elen) {
                    for (int c = 0; c < 8; ++c) {
                        stream_zero_64(a_out + (size_t) c * col_stride + (size_t) e * exp_bytes + (size_t) p * p_bytes, p_bytes);
                    }
                    continue;
                }
                const int32_t * etoks = tok_idx + (size_t) e * cap;
                alignas(64) uint8_t tile[4608];
                for (int c = 0; c < 8; ++c) {
                    const uint8_t * c_base = x_bfp_scratch + (size_t) c * M * tok_col_bytes;
                    uint8_t * dst_p = a_out + (size_t) c * col_stride + (size_t) e * exp_bytes + (size_t) p * p_bytes;
                    for (int rcore = 0; rcore < 4; ++rcore) {
                        uint8_t * dst_r = dst_p + (size_t) rcore * a_obj;
                        for (int pp = 0; pp < n_pairs; ++pp) {
                            uint8_t * dst = dst_r + (size_t) pp * pair_bytes;
                            const int base_r = p_row0 + rcore * (8 * RP) + pp * 16;
                            if (base_r >= elen) {
                                stream_zero_64(dst, 4608);
                                continue;
                            }
                            const uint8_t * ptrs[16];
                            for (int r = 0; r < 16; ++r) {
                                int ti = etoks[base_r + r];
                                ptrs[r] = (ti >= 0) ? (c_base + (size_t) ti * tok_col_bytes) : ZERO_ROW;
                            }
                            for (int r = 0; r < 16; ++r) {
                                const uint8_t * src_r = ptrs[r];
                                if (r + 2 < 16) {
                                    _mm_prefetch((const char *) ptrs[r + 2], _MM_HINT_T0);
                                    _mm_prefetch((const char *) (ptrs[r + 2] + 128), _MM_HINT_T0);
                                    _mm_prefetch((const char *) (ptrs[r + 2] + 256), _MM_HINT_T0);
                                }
                                uint8_t * d = tile + (size_t) r * 9;
                                for (int kb = 0; kb < KB; ++kb) {
                                    copy9(d + (size_t) kb * 144, src_r + (size_t) kb * 9);
                                }
                            }
                            stream_copy_64(dst, tile, 4608);
                        }
                    }
                }
            }
        }
        _mm_sfence();
    }
}

static void copy_bucket_w_gu_nt(const int * job_exp_ids, int n_jobs, int NC_b,
                                const LayerWeights & lw, uint8_t * w_gu_dst, int n_threads) {
    static constexpr size_t GU_EXP_COL = (size_t) 32 * 4352;
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for collapse(2) schedule(static)
        for (int col = 0; col < 8; ++col) {
            for (int j = 0; j < n_jobs; ++j) {
                const int e  = job_exp_ids[j];
                const int h  = (e >= 128) ? 1 : 0;
                const int el = e - h * 128;
                const uint8_t * sg = lw.moe_gu[h].ptr + ((size_t) col * 128 + el) * GU_EXP_COL;
                uint8_t       * dg = w_gu_dst         + ((size_t) col * NC_b + j) * GU_EXP_COL;
                stream_copy_64(dg, sg, GU_EXP_COL);
            }
        }
        _mm_sfence();
    }
}

static void copy_bucket_w_dn_nt(const int * job_exp_ids, int n_jobs, int NC_b,
                                const LayerWeights & lw, uint8_t * w_dn_dst, int n_threads) {
    static constexpr size_t DN_EXP_COL = (size_t) 32 * 2176;
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for collapse(2) schedule(static)
        for (int col = 0; col < 8; ++col) {
            for (int j = 0; j < n_jobs; ++j) {
                const int e  = job_exp_ids[j];
                const int h  = (e >= 128) ? 1 : 0;
                const int el = e - h * 128;
                const uint8_t * sd = lw.moe_dn[h].ptr + ((size_t) col * 128 + el) * DN_EXP_COL;
                uint8_t       * dd = w_dn_dst         + ((size_t) col * NC_b + j) * DN_EXP_COL;
                stream_copy_64(dd, sd, DN_EXP_COL);
            }
        }
        _mm_sfence();
    }
}

static void repack_gu_bf16_to_dn_bfp_nc(const uint16_t * mg_y, const int * exp_lens, uint8_t * md_a,
                                        int NC, int RP, int P, int n_threads) {
    const int n_pairs = RP / 2;
    const int rows_per_p = 32 * RP;
    const size_t pair_bfp_bytes = (size_t) 16 * 16 * 9;
    const size_t a_obj = (size_t) n_pairs * pair_bfp_bytes;
    const size_t p_a_bytes = (size_t) 4 * a_obj;
    const size_t exp_a_bytes = (size_t) P * p_a_bytes;
    const size_t col_a_stride = (size_t) NC * exp_a_bytes;

    const size_t y_pair_elems = (size_t) 2 * 2 * 8 * 8;
    const size_t y_nw_elems   = (size_t) n_pairs * y_pair_elems;
    const size_t y_p_elems    = (size_t) 32 * y_nw_elems;
    const size_t y_e_elems    = (size_t) P * y_p_elems;
    const size_t y_rc_elems   = (size_t) NC * y_e_elems;

    // Parallelize across (e, p) with dynamic load-balancing + per-thread _mm_sfence()!
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int e = 0; e < NC; ++e) {
            for (int p = 0; p < P; ++p) {
                const int elen = exp_lens[e];
                const int p_row0 = p * rows_per_p;
                if (p_row0 >= elen) {
                    for (int c_dn = 0; c_dn < 4; ++c_dn) {
                        const size_t off_p = (size_t) e * exp_a_bytes + (size_t) p * p_a_bytes;
                        stream_zero_64(md_a + (size_t) c_dn * col_a_stride + off_p, p_a_bytes);
                        stream_zero_64(md_a + (size_t) (c_dn + 4) * col_a_stride + off_p, p_a_bytes);
                    }
                    continue;
                }
                alignas(64) uint8_t tile[2304];
                for (int rcore = 0; rcore < 4; ++rcore) {
                    const uint16_t * y_base = mg_y + (size_t) rcore * y_rc_elems + (size_t) e * y_e_elems + (size_t) p * y_p_elems;
                    for (int pp = 0; pp < n_pairs; ++pp) {
                        const size_t a_off_in_col = (size_t) e * exp_a_bytes + ((size_t) p * 4 + rcore) * a_obj + (size_t) pp * pair_bfp_bytes;
                        const int base_r = p_row0 + rcore * (8 * RP) + pp * 16;
                        if (base_r >= elen) {
                            for (int c_dn = 0; c_dn < 4; ++c_dn) {
                                stream_zero_64(md_a + (size_t) c_dn * col_a_stride + a_off_in_col, 2304);
                                stream_zero_64(md_a + (size_t) (c_dn + 4) * col_a_stride + a_off_in_col, 2304);
                            }
                            continue;
                        }
                        for (int c_dn = 0; c_dn < 4; ++c_dn) {
                            const int nw0 = c_dn * 8;
                            for (int nw_sub = 0; nw_sub < 8; ++nw_sub) {
                                const uint16_t * yp = y_base + (size_t) (nw0 + nw_sub) * y_nw_elems + (size_t) pp * y_pair_elems;
                                for (int c2 = 0; c2 < 2; ++c2) {
                                    const int kb = nw_sub * 2 + c2;
                                    uint8_t * dst_kb = tile + (size_t) kb * 144;
                                    const uint16_t * s0 = yp + (size_t) c2 * 64;
                                    for (int r8 = 0; r8 < 8; r8 += 2) {
                                        quant_bf16_pair8(s0 + r8 * 8, dst_kb + r8 * 9, dst_kb + (r8 + 1) * 9);
                                    }
                                    const uint16_t * s1 = yp + (size_t) (2 + c2) * 64;
                                    for (int r8 = 0; r8 < 8; r8 += 2) {
                                        quant_bf16_pair8(s1 + r8 * 8, dst_kb + (8 + r8) * 9, dst_kb + (9 + r8) * 9);
                                    }
                                }
                            }
                            uint8_t * d0 = md_a + (size_t) c_dn * col_a_stride + a_off_in_col;
                            uint8_t * d1 = md_a + (size_t) (c_dn + 4) * col_a_stride + a_off_in_col;
                            stream_copy_64_dup(d0, d1, tile, 2304);
                        }
                    }
                }
            }
        }
        _mm_sfence();
    }
}

// Architecture Z: Zero-RMW sequential unpack of one MoE DN bucket into compact FP16 moe_y_flat [M * 8, 2048]!
// Each (e, p, rcore, pp) tile decodes 16 rows x 2048 dims in a 64 KiB L1/L2 scratch buffer and flushes 16 unique
// 4 KiB FP16 rows via 64B NT-stores (ZERO RFO reads, ZERO L3 thrashing, ZERO races, 100% hidden behind moe_dn!).
static void unpack_moe_dn_to_flat(const uint8_t * md_y,
                                  const int32_t * tslots,
                                  const int * exp_lens, int nj,
                                  uint8_t * moe_y_flat_u8,
                                  int NC, int RP, int P, int n_threads, bool bfp_rows = false) {
    const int n_pairs = RP / 2;
    const int rows_per_p = 32 * RP;
    const int cap = P * rows_per_p;
    const size_t pair_bytes = (size_t) 8 * 72;
    const size_t rpj_bytes  = (size_t) n_pairs * pair_bytes;
    const size_t nw_bytes   = (size_t) 2 * rpj_bytes;
    const size_t p_bytes    = (size_t) 32 * nw_bytes;
    const size_t e_bytes    = (size_t) P * p_bytes;
    const size_t ys_bytes   = (size_t) NC * e_bytes;
    const size_t nt_bytes   = (size_t) 2 * ys_bytes;

    #pragma omp parallel num_threads(n_threads)
    {
        alignas(64) uint16_t blk16[16][D_MODEL];
        uint8_t (*blk8)[MOE_ROW_BFP_B] = reinterpret_cast<uint8_t (*)[MOE_ROW_BFP_B]>(&blk16[0][0]);
        #pragma omp for collapse(2) schedule(dynamic, 1)
        for (int e = 0; e < nj; ++e) {
            for (int p = 0; p < P; ++p) {
                const int elen = exp_lens[e];
                const int p_row0 = p * rows_per_p;
                if (p_row0 >= elen) continue;
                const int32_t * eslots = tslots + (size_t) e * cap;
                for (int rcore = 0; rcore < 4; ++rcore) {
                    const int rc_row0 = p_row0 + rcore * (8 * RP);
                    if (rc_row0 >= elen) break;
                    const int ys  = rcore >> 1;
                    const int rpj = rcore & 1;
                    const size_t ep_off = (size_t) ys * ys_bytes + (size_t) e * e_bytes + (size_t) p * p_bytes + (size_t) rpj * rpj_bytes;
                    for (int pp = 0; pp < n_pairs; ++pp) {
                        const int pp_row0 = rc_row0 + pp * 16;
                        if (pp_row0 >= elen) break;
                        const int r_lim = std::min(16, elen - pp_row0);
                        const size_t pp_off = ep_off + (size_t) pp * pair_bytes;
                        if (bfp_rows) {
                            // Copy the 4 blocks of each 32-value group in value order: d0..+7, +8..15, +16..23, +24..31.
                            for (int nt_i = 0; nt_i < 2; ++nt_i) {
                                const uint8_t * base_nt = md_y + (size_t) nt_i * nt_bytes + pp_off;
                                for (int nw = 0; nw < 32; ++nw) {
                                    const uint8_t * bp = base_nt + (size_t) nw * nw_bytes;
                                    const size_t go = (size_t) (nt_i * 32 + nw) * 36;
                                    for (int r = 0; r < r_lim; ++r) {
                                        const uint8_t * p0 = bp + (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                                        uint8_t * dg = blk8[r] + go;
                                        copy9(dg +  0, p0 +   0);
                                        copy9(dg +  9, p0 + 288);
                                        copy9(dg + 18, p0 + 144);
                                        copy9(dg + 27, p0 + 432);
                                    }
                                }
                            }
                            for (int r = 0; r < r_lim; ++r) {
                                const int32_t slot = eslots[pp_row0 + r];
                                stream_copy_64_cpu(moe_y_flat_u8 + (size_t) slot * MOE_ROW_BFP_B, blk8[r], MOE_ROW_BFP_B);
                            }
                            continue;
                        }
                        for (int nt_i = 0; nt_i < 2; ++nt_i) {
                            const uint8_t * base_nt = md_y + (size_t) nt_i * nt_bytes + pp_off;
                            const int d_nt = nt_i * 1024;
                            for (int nw = 0; nw < 32; ++nw) {
                                const uint8_t * bp = base_nt + (size_t) nw * nw_bytes;
                                const int d0 = d_nt + nw * 32;
                                for (int r = 0; r < r_lim; ++r) {
                                    const uint8_t * p0 = bp + (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                                    bf16_store32(blk16[r] + d0,
                                                 decode_bfp8_16(p0 +   0, p0 + 288),
                                                 decode_bfp8_16(p0 + 144, p0 + 432));
                                }
                            }
                        }
                        for (int r = 0; r < r_lim; ++r) {
                            const int32_t slot = eslots[pp_row0 + r];
                            stream_copy_64_cpu(moe_y_flat_u8 + (size_t) slot * (D_MODEL * sizeof(uint16_t)),
                                               reinterpret_cast<const uint8_t *>(blk16[r]), D_MODEL * sizeof(uint16_t));
                        }
                    }
                }
            }
        }
        _mm_sfence();
    }
}

// -----------------------------------------------------------------------------
// Recurrent Conv State (r_l / p_l) Read & Write Helpers (Both rs_replay & plain!)
// -----------------------------------------------------------------------------

static void load_conv_hist(const ggml_tensor * t_conv,
                           int32_t cell_src, int32_t rs_z,
                           bool rs_replay, uint32_t rs_rep, uint32_t n_rs_seq,
                           int n_conv, int channels,
                           std::vector<float> & hist_out /* [n_conv, channels] channels-inner */) {
    hist_out.assign((size_t) n_conv * channels, 0.0f);
    if (cell_src < 0 || cell_src == rs_z) return;
    const size_t row_bytes = t_conv->nb[1];
    std::vector<float> raw((size_t) t_conv->ne[0]);
    ggml_backend_tensor_get(t_conv, raw.data(), (size_t) cell_src * row_bytes, (size_t) t_conv->ne[0] * sizeof(float));
    if (rs_replay) {
        // Channels-first: [channels, n_hist], window starts at column rs_rep
        for (int k = 0; k < n_conv; ++k) {
            std::memcpy(hist_out.data() + (size_t) k * channels,
                        raw.data() + (size_t) (rs_rep + k) * channels,
                        (size_t) channels * sizeof(float));
        }
    } else {
        // Time-first: [n_conv, channels] -> raw[ch * n_conv + k]
        for (int ch = 0; ch < channels; ++ch) {
            for (int k = 0; k < n_conv; ++k) {
                hist_out[(size_t) k * channels + ch] = raw[(size_t) ch * n_conv + k];
            }
        }
    }
    (void) n_rs_seq;
}

static void save_conv_hist(ggml_tensor * t_conv,
                           uint32_t cell_dst, bool rs_replay,
                           int n_conv, int channels,
                           const std::vector<float> & hist_new /* [n_conv, channels] */) {
    const size_t row_bytes = t_conv->nb[1];
    if (rs_replay) {
        // Commit last n_conv columns at [0 .. n_conv-1], channels-first
        ggml_backend_tensor_set(t_conv, hist_new.data(), (size_t) cell_dst * row_bytes,
                                (size_t) n_conv * channels * sizeof(float));
    } else {
        // Time-first: [n_conv, channels]
        std::vector<float> dst((size_t) n_conv * channels);
        for (int ch = 0; ch < channels; ++ch) {
            for (int k = 0; k < n_conv; ++k) {
                dst[(size_t) ch * n_conv + k] = hist_new[(size_t) k * channels + ch];
            }
        }
        ggml_backend_tensor_set(t_conv, dst.data(), (size_t) cell_dst * row_bytes,
                                (size_t) n_conv * channels * sizeof(float));
    }
}

// -----------------------------------------------------------------------------
// Helper: Select Dense W8 / GDN / QSA Kernel Suffix for M
// -----------------------------------------------------------------------------

static int select_dense_p(int M) {
    if (M <= 512)   return 2;
    if (M <= 4096)  return 16;
    if (M <= 8192)  return 32;
    return 84;
}

static const char * select_gdn_kernel(int M, int & out_nchunks) {
    if (M <= 512)  { out_nchunks = 32;   return "gdn_wy_c32";   }
    if (M <= 4096) { out_nchunks = 256;  return "gdn_wy_c256";  }
    if (M <= 8192) { out_nchunks = 512;  return "gdn_wy_c512";  }
    out_nchunks = 1344;
    return "gdn_wy_c1344";
}

static const char * select_qsa_kernel(int M, int & out_nhex) {
    if (M <= 576)  { out_nhex = 6;   return "qsa_fa_h6";   }
    if (M <= 4128) { out_nhex = 43;  return "qsa_fa_h43";  }
    if (M <= 8256) { out_nhex = 86;  return "qsa_fa_h86";  }
    out_nhex = 224;
    return "qsa_fa_h224";
}

// -----------------------------------------------------------------------------
// Stage 1: Hyper-Connections Mix & Combine (NPU w8_hc_down + w8_hc_up!)
// -----------------------------------------------------------------------------

enum CombineKind { COMB_NONE = 0, COMB_OUT2K = 1, COMB_MOE_FLAT = 2 };

struct PendingCombine {
    CombineKind     kind      = COMB_NONE;
    const uint8_t * y_ptr     = nullptr; // bo_out_y (OUT2K) or bo_sdn_y (MOE_FLAT)
};

static constexpr uint8_t CUR_NEED_BF16 = 1u;
static constexpr uint8_t CUR_NEED_XMOE = 2u;

// Buffers of one HC token chunk. The chunk covers passes [p0, p0 + pc) of the P-pass dense layout.
// The w8_hc kernels of the chunk run with P = pc on these buffers.
struct HcChunk {
    int       p0    = 0;
    int       pc    = 0;
    uint8_t * hcd_a = nullptr; // w8_hc_down A: BFP16 xn, [s][c][pc][rcore][rp][tile]
    uint8_t * hcd_y = nullptr; // w8_hc_down Y: split-K partials of lo | inject
    uint8_t * hcu_a = nullptr; // w8_hc_up A: BFP16 silu(lo)
    uint8_t * hcu_y = nullptr; // w8_hc_up Y: gates
    bool      slay  = false;   // hcd_a in the HC layout [c][pc][rcore][rp][s][tile] (w8_hc_down2 / hc_upgm)
    bool      up32  = false;   // hcu_a as one KB=32 copy [pc][rcore][rp][tile] (hc_upgm)
};

static constexpr size_t HC_TILE_B    = (size_t) 32 * 16 * 9; // 4,608 B
static constexpr size_t HC_A_OBJ     = (size_t) 4 * HC_TILE_B;
static constexpr size_t HC_UP_TILE_B = (size_t) 8 * 16 * 9;  // 1,152 B
static constexpr size_t HC_UP_A_OBJ  = (size_t) 4 * HC_UP_TILE_B;

// HC step 1: pending combine into FP16 res_hc + grouped RMS norm -> BFP16 xn in the w8_hc_down A buffer.
// Tiles [ti0, ti1) of the chunk. P is the pass count of the block outputs. zero_pad = false skips padded tiles.
static void hc_step_prep(FullEngine & eng, int M, int P, float eps, const std::vector<float> & w_norm,
                         const PendingCombine & comb, const HcChunk & ch, int ti0, int ti1,
                         bool zero_pad, int n_threads) {
    const size_t tile_bytes   = HC_TILE_B;
    const size_t a_obj        = HC_A_OBJ;
    const size_t col_stride   = (size_t) ch.pc * 4 * a_obj;
    const size_t stream_bytes = (size_t) 8 * col_stride;
    const DenseYLayout yo(8, 4, 4, P, 32);
    const DenseYLayout ysd(4, 2, 1, P, 32);
    uint16_t * res_hc_base = eng.res_hc_ptr();
    const uint16_t * moe_flat_base = eng.moe_y_flat_ptr();
    const bool flat_bfp = eng.moe_flat_bfp_cur;
    uint8_t * hcd_a = ch.hcd_a;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ti = ti0; ti < ti1; ++ti) {
            const int pl    = ti >> 4;
            const int p     = ch.p0 + pl;
            const int rcore = (ti >> 2) & 3;
            const int rp    = ti & 3;
            const int m_base = p * 256 + rcore * 64 + rp * 16;
            const size_t off_in_col = ((size_t) pl * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;
            const size_t off_slay   = (((size_t) pl * 4 + rcore) * 4 + rp) * 4 * tile_bytes;
            auto xn_dst = [&](int s, int c) -> uint8_t * {
                return ch.slay ? (hcd_a + (size_t) c * 4 * col_stride + off_slay + (size_t) s * tile_bytes)
                               : (hcd_a + (size_t) s * stream_bytes + (size_t) c * col_stride + off_in_col);
            };
            alignas(64) uint8_t tile[4608];

            if (m_base >= M) {
                if (zero_pad) {
                    for (int s = 0; s < 4; ++s) {
                        for (int c = 0; c < 8; ++c) {
                            stream_zero_64(xn_dst(s, c), tile_bytes);
                        }
                    }
                }
                continue;
            }
            const int r_lim = std::min(16, M - m_base);
            alignas(64) float comb_blk[16][D_MODEL];
            float w_inj[16][4];
            if (comb.kind != COMB_NONE) {
                for (int r = 0; r < r_lim; ++r) {
                    const float * inj = eng.inject.data() + (size_t) (m_base + r) * 4;
                    w_inj[r][0] = 2.0f * fast_sigmoid(inj[0]);
                    w_inj[r][1] = 2.0f * fast_sigmoid(inj[1]);
                    w_inj[r][2] = 2.0f * fast_sigmoid(inj[2]);
                    w_inj[r][3] = 2.0f * fast_sigmoid(inj[3]);
                }
                if (comb.kind == COMB_OUT2K) {
                    const size_t y_toff = yo.tile_off(p, rcore, rp);
                    for (int half = 0; half < 2; ++half) {
                        const int nc0 = half * 2, nc1 = nc0 + 1;
                        for (int nw = 0; nw < 32; ++nw) {
                            const uint8_t * pa = yo.ptr(comb.y_ptr, 0, nc0, nw, y_toff);
                            const uint8_t * pb = yo.ptr(comb.y_ptr, 0, nc1, nw, y_toff);
                            const int d0 = half * 1024 + nw * 32;
                            for (int r = 0; r < r_lim; ++r) {
                                const size_t ro = (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                                _mm512_store_ps(comb_blk[r] + d0 +  0, _mm512_add_ps(decode_bfp8_16(pa + ro +   0, pa + ro + 144), decode_bfp8_16(pb + ro +   0, pb + ro + 144)));
                                _mm512_store_ps(comb_blk[r] + d0 + 16, _mm512_add_ps(decode_bfp8_16(pa + ro + 288, pa + ro + 432), decode_bfp8_16(pb + ro + 288, pb + ro + 432)));
                            }
                        }
                    }
                } else {
                    // Architecture Z: shexp_dn (bo_sdn_y * shexp_gate) + 8 contiguous 4 KiB FP16 rows per token!
                    const size_t y_toff = ysd.tile_off(p, rcore, rp);
                    for (int nt_i = 0; nt_i < 2; ++nt_i) {
                        for (int nw = 0; nw < 32; ++nw) {
                            const uint8_t * ps = ysd.ptr(comb.y_ptr, nt_i, 0, nw, y_toff);
                            const int d0 = nt_i * 1024 + nw * 32;
                            for (int r = 0; r < r_lim; ++r) {
                                const size_t ro = (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                                const __m512 vg = _mm512_set1_ps(eng.shexp_gate[m_base + r]);
                                _mm512_store_ps(comb_blk[r] + d0 +  0, _mm512_mul_ps(decode_bfp8_16(ps + ro +   0, ps + ro + 144), vg));
                                _mm512_store_ps(comb_blk[r] + d0 + 16, _mm512_mul_ps(decode_bfp8_16(ps + ro + 288, ps + ro + 432), vg));
                            }
                        }
                    }
                    for (int r = 0; r < r_lim; ++r) {
                        const int t = m_base + r;
                        const uint16_t * ym0 = moe_flat_base + (size_t) t * TOP_K * D_MODEL;
                        const float * ws = eng.top_ws.data() + (size_t) t * TOP_K;
                        const __m512 w0 = _mm512_set1_ps(ws[0]), w1 = _mm512_set1_ps(ws[1]);
                        const __m512 w2 = _mm512_set1_ps(ws[2]), w3 = _mm512_set1_ps(ws[3]);
                        const __m512 w4 = _mm512_set1_ps(ws[4]), w5 = _mm512_set1_ps(ws[5]);
                        const __m512 w6 = _mm512_set1_ps(ws[6]), w7 = _mm512_set1_ps(ws[7]);
                        float * cb = comb_blk[r];
                        if (flat_bfp) {
                            const uint8_t * yb = reinterpret_cast<const uint8_t *>(moe_flat_base) + (size_t) t * TOP_K * MOE_ROW_BFP_B;
                            for (int d = 0; d < D_MODEL; d += 16) {
                                const size_t o = (size_t) (d >> 5) * 36 + (size_t) ((d >> 4) & 1) * 18;
                                __m512 acc = _mm512_load_ps(cb + d);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 0 * MOE_ROW_BFP_B + o, yb + 0 * MOE_ROW_BFP_B + o + 9), w0, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 1 * MOE_ROW_BFP_B + o, yb + 1 * MOE_ROW_BFP_B + o + 9), w1, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 2 * MOE_ROW_BFP_B + o, yb + 2 * MOE_ROW_BFP_B + o + 9), w2, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 3 * MOE_ROW_BFP_B + o, yb + 3 * MOE_ROW_BFP_B + o + 9), w3, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 4 * MOE_ROW_BFP_B + o, yb + 4 * MOE_ROW_BFP_B + o + 9), w4, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 5 * MOE_ROW_BFP_B + o, yb + 5 * MOE_ROW_BFP_B + o + 9), w5, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 6 * MOE_ROW_BFP_B + o, yb + 6 * MOE_ROW_BFP_B + o + 9), w6, acc);
                                acc = _mm512_fmadd_ps(decode_bfp8_16(yb + 7 * MOE_ROW_BFP_B + o, yb + 7 * MOE_ROW_BFP_B + o + 9), w7, acc);
                                _mm512_store_ps(cb + d, acc);
                            }
                            continue;
                        }
                        for (int d = 0; d < D_MODEL; d += 16) {
                            __m512 acc = _mm512_load_ps(cb + d);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 0 * D_MODEL + d), w0, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 1 * D_MODEL + d), w1, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 2 * D_MODEL + d), w2, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 3 * D_MODEL + d), w3, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 4 * D_MODEL + d), w4, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 5 * D_MODEL + d), w5, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 6 * D_MODEL + d), w6, acc);
                            acc = _mm512_fmadd_ps(bf16_load16(ym0 + 7 * D_MODEL + d), w7, acc);
                            _mm512_store_ps(cb + d, acc);
                        }
                    }
                }
            }

            alignas(64) float xn_blk[16][D_MODEL];
            for (int s = 0; s < 4; ++s) {
                const float * ws = w_norm.data() + (size_t) s * D_MODEL;
                if (comb.kind != COMB_NONE) {
                    for (int r = 0; r < r_lim; ++r) {
                        const int t = m_base + r;
                        uint16_t * rh = res_hc_base + (size_t) t * HC_DIM + s * D_MODEL;
                        const float * co = comb_blk[r];
                        const __m512 vw = _mm512_set1_ps(w_inj[r][s]);
                        __m512 sumv = _mm512_setzero_ps();
                        float * xd = xn_blk[r];
                        for (int d = 0; d < D_MODEL; d += 16) {
                            __m512 nv = _mm512_fmadd_ps(_mm512_load_ps(co + d), vw, fp16_load16(rh + d));
                            fp16_store16(rh + d, nv);
                            _mm512_store_ps(xd + d, nv);
                            sumv = _mm512_fmadd_ps(nv, nv, sumv);
                        }
                        const __m512 vr = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(sumv) / (float) D_MODEL + eps));
                        for (int d = 0; d < D_MODEL; d += 16) {
                            _mm512_store_ps(xd + d, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(xd + d), vr), _mm512_loadu_ps(ws + d)));
                        }
                    }
                } else {
                    for (int r = 0; r < r_lim; ++r) {
                        const int t = m_base + r;
                        rms_norm_row_fp16(res_hc_base + (size_t) t * HC_DIM + s * D_MODEL, ws, xn_blk[r], D_MODEL, eps);
                    }
                }
                for (int c = 0; c < 8; ++c) {
                    if (r_lim < 16) std::memset(tile, 0, tile_bytes);
                    const int c_off = c * 256;
                    for (int r = 0; r < r_lim; ++r) {
                        const float * xr = xn_blk[r] + c_off;
                        uint8_t * dr = tile + (size_t) r * 9;
                        for (int kb = 0; kb < 32; kb += 2) {
                            __m512 v16 = _mm512_load_ps(xr + kb * 8);
                            quant_f32_block8(_mm512_castps512_ps256(v16),    dr + (size_t) (kb + 0) * 144);
                            quant_f32_block8(_mm512_extractf32x8_ps(v16, 1), dr + (size_t) (kb + 1) * 144);
                        }
                    }
                    stream_copy_64(xn_dst(s, c), tile, tile_bytes);
                }
            }
        }
        _mm_sfence();
    }
}

// HC step 3: sum the 4 split-K partials * 0.25 -> inject[M, 4] + silu(lo[M, 256]) -> BFP16 w8_hc_up A
// (written to both column halves). Tiles [ti0, ti1) of the chunk.
static void hc_step_mid(FullEngine & eng, int M, const HcChunk & ch, int ti0, int ti1, int n_threads) {
    const DenseYLayout yd(8, 4, 4, ch.pc, 9);
    const size_t up_tile_b  = HC_UP_TILE_B;
    const size_t up_a_obj   = HC_UP_A_OBJ;
    const size_t up_cstride = (size_t) ch.pc * 4 * up_a_obj;
    const uint8_t * hcd_y = ch.hcd_y;
    uint8_t * hcu_a = ch.hcu_a;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ti = ti0; ti < ti1; ++ti) {
            const int pl    = ti >> 4;
            const int p     = ch.p0 + pl;
            const int rcore = (ti >> 2) & 3;
            const int rp    = ti & 3;
            const int m_base = p * 256 + rcore * 64 + rp * 16;
            const size_t off_in_col = ((size_t) pl * 4 + rcore) * up_a_obj + (size_t) rp * up_tile_b;
            const size_t off_up32   = (((size_t) pl * 4 + rcore) * 4 + rp) * HC_TILE_B;

            if (m_base >= M) {
                if (ch.up32) {
                    stream_zero_64(hcu_a + off_up32, HC_TILE_B);
                    continue;
                }
                for (int c = 0; c < 8; ++c) {
                    stream_zero_64(hcu_a + (size_t) c * up_cstride + off_in_col, up_tile_b);
                }
                continue;
            }
            const int r_lim = std::min(16, M - m_base);
            const size_t t_off = yd.tile_off(pl, rcore, rp);
            alignas(64) float lo_blk[16][256];
            for (int nw = 0; nw < 8; ++nw) {
                const uint8_t * b0 = yd.ptr(hcd_y, 0, 0, nw, t_off);
                const uint8_t * b1 = yd.ptr(hcd_y, 0, 1, nw, t_off);
                const uint8_t * b2 = yd.ptr(hcd_y, 0, 2, nw, t_off);
                const uint8_t * b3 = yd.ptr(hcd_y, 0, 3, nw, t_off);
                for (int r = 0; r < r_lim; ++r) {
                    const size_t ro = (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                    __m256 a0 = fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(_mm256_setzero_ps(), b0 + ro +   0, 0.25f), b1 + ro +   0, 0.25f), b2 + ro +   0, 0.25f), b3 + ro +   0, 0.25f);
                    __m256 a1 = fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(_mm256_setzero_ps(), b0 + ro + 144, 0.25f), b1 + ro + 144, 0.25f), b2 + ro + 144, 0.25f), b3 + ro + 144, 0.25f);
                    __m256 a2 = fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(_mm256_setzero_ps(), b0 + ro + 288, 0.25f), b1 + ro + 288, 0.25f), b2 + ro + 288, 0.25f), b3 + ro + 288, 0.25f);
                    __m256 a3 = fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(_mm256_setzero_ps(), b0 + ro + 432, 0.25f), b1 + ro + 432, 0.25f), b2 + ro + 432, 0.25f), b3 + ro + 432, 0.25f);
                    __m512 v01 = _mm512_insertf32x8(_mm512_castps256_ps512(a0), a1, 1);
                    __m512 v23 = _mm512_insertf32x8(_mm512_castps256_ps512(a2), a3, 1);
                    _mm512_store_ps(lo_blk[r] + nw * 32 +  0, fast_silu_avx512(v01));
                    _mm512_store_ps(lo_blk[r] + nw * 32 + 16, fast_silu_avx512(v23));
                }
            }
            {
                const uint8_t * b0 = yd.ptr(hcd_y, 0, 0, 8, t_off);
                const uint8_t * b1 = yd.ptr(hcd_y, 0, 1, 8, t_off);
                const uint8_t * b2 = yd.ptr(hcd_y, 0, 2, 8, t_off);
                const uint8_t * b3 = yd.ptr(hcd_y, 0, 3, 8, t_off);
                for (int r = 0; r < r_lim; ++r) {
                    const size_t ro = (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                    __m256 inj = fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(fmadd_bfp8(_mm256_setzero_ps(), b0 + ro, 0.25f), b1 + ro, 0.25f), b2 + ro, 0.25f), b3 + ro, 0.25f);
                    alignas(32) float inj8[8];
                    _mm256_store_ps(inj8, inj);
                    std::memcpy(eng.inject.data() + (size_t) (m_base + r) * 4, inj8, 4 * sizeof(float));
                }
            }

            if (ch.up32) {
                alignas(64) uint8_t tile32[4608];
                if (r_lim < 16) std::memset(tile32, 0, HC_TILE_B);
                for (int kb = 0; kb < 32; ++kb) {
                    uint8_t * dk = tile32 + (size_t) kb * 144;
                    for (int r = 0; r < r_lim; ++r) {
                        quant_f32_block8(_mm256_loadu_ps(lo_blk[r] + kb * 8), dk + r * 9);
                    }
                }
                stream_copy_64(hcu_a + off_up32, tile32, HC_TILE_B);
                continue;
            }
            alignas(64) uint8_t tile[1152];
            for (int c = 0; c < 4; ++c) {
                if (r_lim < 16) std::memset(tile, 0, up_tile_b);
                for (int kb = 0; kb < 8; ++kb) {
                    uint8_t * dk = tile + (size_t) kb * 144;
                    const int k0 = c * 64 + kb * 8;
                    for (int r = 0; r < r_lim; ++r) {
                        quant_f32_block8(_mm256_loadu_ps(lo_blk[r] + k0), dk + r * 9);
                    }
                }
                uint8_t * d0 = hcu_a + (size_t) c * up_cstride + off_in_col;
                uint8_t * d1 = hcu_a + (size_t) (c + 4) * up_cstride + off_in_col;
                stream_copy_64_dup(d0, d1, tile, up_tile_b);
            }
        }
        _mm_sfence();
    }
}

// HC step 5: gated mean 0.25 * sum_s xn_s * sigmoid(gate_s) -> BFP16 dense A of the next op (P-pass layout),
// plus the BF16 copy (router) and the token-major BFP16 copy (MoE gather) when cur_flags asks. Tiles [ti0, ti1).
static void hc_step_post(FullEngine & eng, int M, int P, const HcChunk & ch, uint8_t * cur_a,
                         uint8_t cur_flags, int ti0, int ti1, int n_threads) {
    const size_t tile_bytes   = HC_TILE_B;
    const size_t a_obj        = HC_A_OBJ;
    const size_t col_stride   = (size_t) ch.pc * 4 * a_obj;
    const size_t stream_bytes = (size_t) 8 * col_stride;
    const size_t cur_cstride  = (size_t) P * 4 * a_obj;
    const DenseYLayout yu(4, 2, 4, ch.pc, 32);
    const __m512 vqtr = _mm512_set1_ps(0.25f);
    const bool need_bf16 = (cur_flags & CUR_NEED_BF16) != 0;
    const bool need_xmoe = (cur_flags & CUR_NEED_XMOE) != 0;
    static constexpr size_t TOK_COL_BYTES = 32 * 9;
    const uint8_t * hcd_a = ch.hcd_a;
    const uint8_t * hcu_y = ch.hcu_y;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ti = ti0; ti < ti1; ++ti) {
            const int pl    = ti >> 4;
            const int p     = ch.p0 + pl;
            const int rcore = (ti >> 2) & 3;
            const int rp    = ti & 3;
            const int m_base = p * 256 + rcore * 64 + rp * 16;
            const size_t off_in_col = ((size_t) pl * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;
            const size_t cur_off    = ((size_t) p  * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;

            if (m_base >= M) {
                if (p < P) {
                    for (int c = 0; c < 8; ++c) {
                        stream_zero_64(cur_a + (size_t) c * cur_cstride + cur_off, tile_bytes);
                    }
                }
                continue;
            }
            const int r_lim = std::min(16, M - m_base);
            const size_t t_off = yu.tile_off(pl, rcore, rp);
            alignas(64) uint8_t tile[4608];

            for (int c = 0; c < 8; ++c) {
                const int half = c >> 2;
                const int nw0  = (c & 3) * 8;
                const uint8_t * x_s0 = hcd_a + 0 * stream_bytes + (size_t) c * col_stride + off_in_col;
                const uint8_t * x_s1 = hcd_a + 1 * stream_bytes + (size_t) c * col_stride + off_in_col;
                const uint8_t * x_s2 = hcd_a + 2 * stream_bytes + (size_t) c * col_stride + off_in_col;
                const uint8_t * x_s3 = hcd_a + 3 * stream_bytes + (size_t) c * col_stride + off_in_col;
                uint8_t * xm_c = need_xmoe ? (eng.x_bfp_scratch.ptr + (size_t) c * M * TOK_COL_BYTES) : nullptr;
                if (r_lim < 16) std::memset(tile, 0, tile_bytes);

                for (int nws = 0; nws < 8; ++nws) {
                    const int nw = nw0 + nws;
                    const int d0 = half * 1024 + nw * 32;
                    const uint8_t * g_s0 = yu.ptr(hcu_y, 0, 0 + half, nw, t_off);
                    const uint8_t * g_s1 = yu.ptr(hcu_y, 0, 2 + half, nw, t_off);
                    const uint8_t * g_s2 = yu.ptr(hcu_y, 1, 0 + half, nw, t_off);
                    const uint8_t * g_s3 = yu.ptr(hcu_y, 1, 2 + half, nw, t_off);
                    const int kb0 = nws * 4;
                    const size_t xk0 = (size_t) (kb0 + 0) * 144;
                    const size_t xk1 = (size_t) (kb0 + 1) * 144;
                    const size_t xk2 = (size_t) (kb0 + 2) * 144;
                    const size_t xk3 = (size_t) (kb0 + 3) * 144;

                    for (int r = 0; r < r_lim; ++r) {
                        const size_t ro = (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                        const size_t xr = (size_t) r * 9;

                        __m512 a0 = _mm512_mul_ps(decode_bfp8_16(x_s0 + xk0 + xr, x_s0 + xk1 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s0 + ro +   0, g_s0 + ro + 144)));
                        __m512 a1 = _mm512_mul_ps(decode_bfp8_16(x_s0 + xk2 + xr, x_s0 + xk3 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s0 + ro + 288, g_s0 + ro + 432)));

                        a0 = _mm512_fmadd_ps(decode_bfp8_16(x_s1 + xk0 + xr, x_s1 + xk1 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s1 + ro +   0, g_s1 + ro + 144)), a0);
                        a1 = _mm512_fmadd_ps(decode_bfp8_16(x_s1 + xk2 + xr, x_s1 + xk3 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s1 + ro + 288, g_s1 + ro + 432)), a1);

                        a0 = _mm512_fmadd_ps(decode_bfp8_16(x_s2 + xk0 + xr, x_s2 + xk1 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s2 + ro +   0, g_s2 + ro + 144)), a0);
                        a1 = _mm512_fmadd_ps(decode_bfp8_16(x_s2 + xk2 + xr, x_s2 + xk3 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s2 + ro + 288, g_s2 + ro + 432)), a1);

                        a0 = _mm512_fmadd_ps(decode_bfp8_16(x_s3 + xk0 + xr, x_s3 + xk1 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s3 + ro +   0, g_s3 + ro + 144)), a0);
                        a1 = _mm512_fmadd_ps(decode_bfp8_16(x_s3 + xk2 + xr, x_s3 + xk3 + xr), fast_sigmoid_avx512(decode_bfp8_16(g_s3 + ro + 288, g_s3 + ro + 432)), a1);

                        a0 = _mm512_mul_ps(a0, vqtr);
                        a1 = _mm512_mul_ps(a1, vqtr);
                        if (need_bf16) {
#ifdef __AVX512BF16__
                            _mm512_storeu_si512((__m512i *) (eng.cur_bf16.data() + (size_t) (m_base + r) * D_MODEL + d0),
                                                (__m512i) _mm512_cvtne2ps_pbh(a1, a0));
#else
                            alignas(64) float tmp32[32];
                            _mm512_store_ps(tmp32, a0);
                            _mm512_store_ps(tmp32 + 16, a1);
                            f32_to_bf16_row(tmp32, eng.cur_bf16.data() + (size_t) (m_base + r) * D_MODEL + d0, 32);
#endif
                        }
                        uint8_t * t0p = tile + xk0 + xr;
                        uint8_t * t1p = tile + xk1 + xr;
                        uint8_t * t2p = tile + xk2 + xr;
                        uint8_t * t3p = tile + xk3 + xr;
                        quant_f32_block8(_mm512_castps512_ps256(a0),    t0p);
                        quant_f32_block8(_mm512_extractf32x8_ps(a0, 1), t1p);
                        quant_f32_block8(_mm512_castps512_ps256(a1),    t2p);
                        quant_f32_block8(_mm512_extractf32x8_ps(a1, 1), t3p);
                        if (need_xmoe) {
                            uint8_t * xd = xm_c + (size_t) (m_base + r) * TOK_COL_BYTES + (size_t) kb0 * 9;
                            copy9(xd +  0, t0p);
                            copy9(xd +  9, t1p);
                            copy9(xd + 18, t2p);
                            copy9(xd + 27, t3p);
                        }
                    }
                }
                stream_copy_64(cur_a + (size_t) c * cur_cstride + cur_off, tile, tile_bytes);
            }
        }
        _mm_sfence();
    }
}

// Write zeros to passes [p_from, p_to) of a dense A buffer with P passes (passes that hold no tokens).
static void hc_zero_cur_passes(uint8_t * cur_a, int P, int p_from, int p_to, int n_threads) {
    if (p_from >= p_to) return;
    const size_t pass_b  = (size_t) 4 * HC_A_OBJ;
    const size_t cstride = (size_t) P * pass_b;
    const size_t span    = (size_t) (p_to - p_from) * pass_b;
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int c = 0; c < 8; ++c) {
            stream_zero_64(cur_a + (size_t) c * cstride + (size_t) p_from * pass_b, span);
        }
        _mm_sfence();
    }
}

// Invalidate the first n_pass passes of a dense Y buffer (layout [nt][ys][nc][p][nw][rpj]).
static void invalidate_y_passes(uint8_t * base, const DenseYLayout & y, int n_pass, int n_threads) {
    const int    n_seg = y.nt * y.YS * y.NC;
    const size_t n_ln  = (size_t) n_pass * y.p_bytes / 64;
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for collapse(2) schedule(static)
        for (int sg = 0; sg < n_seg; ++sg) {
            for (size_t ln = 0; ln < n_ln; ++ln) {
                _mm_clflushopt(base + (size_t) sg * y.nc_bytes + ln * 64);
            }
        }
        _mm_sfence();
    }
}

static bool run_hc_mix_pipe(FullEngine & eng, int M, int P, float eps,
                            const std::vector<float> & w_norm,
                            xrt::bo & w_down, xrt::bo & w_up,
                            BoBuf & bo_cur_dense_a,
                            const PendingCombine & comb,
                            uint8_t cur_flags,
                            int n_threads);

static bool run_hc_mix_upgm(FullEngine & eng, int M, int P, float eps,
                            const std::vector<float> & w_norm,
                            xrt::bo & w_down, xrt::bo & w_upgm,
                            BoBuf & bo_cur_dense_a,
                            const PendingCombine & comb,
                            uint8_t cur_flags,
                            int n_threads);

static bool run_hc_mix_upgm_pipe(FullEngine & eng, int M, int P, float eps,
                                 const std::vector<float> & w_norm,
                                 xrt::bo & w_down, xrt::bo & w_upgm,
                                 BoBuf & bo_cur_dense_a,
                                 const PendingCombine & comb,
                                 uint8_t cur_flags,
                                 int n_threads);

static bool run_hc_mix(FullEngine & eng, int M, int P, float eps,
                       const std::vector<float> & w_norm,
                       xrt::bo & w_down, xrt::bo & w_up, xrt::bo & w_upgm,
                       BoBuf & bo_cur_dense_a,
                       const PendingCombine & comb,
                       uint8_t cur_flags,
                       int n_threads) {
    // HC modes 2 / 3: post step on the NPU (V18 ELF kernels; P = 84 calls only)
    if (P == 84 && eng.hc_pipe_cur >= 2 && eng.kernels.count("hc_upgm_p84") && eng.kernels.count("w8_hc_down2_p84")) {
        if (eng.hc_pipe_cur == 3 && eng.kernels.count("w8_hc_down2_p28") && eng.kernels.count("hc_upgm_p28_o0") &&
            eng.kernels.count("hc_upgm_p28_o28") && eng.kernels.count("hc_upgm_p28_o56")) {
            return run_hc_mix_upgm_pipe(eng, M, P, eps, w_norm, w_down, w_upgm, bo_cur_dense_a, comb, cur_flags, n_threads);
        }
        return run_hc_mix_upgm(eng, M, P, eps, w_norm, w_down, w_upgm, bo_cur_dense_a, comb, cur_flags, n_threads);
    }
    // 3-chunk schedule only (more than 64 passes): the 2-chunk variant (8,193..16,384 tokens) is not verified yet
    if (P == 84 && eng.hc_pipe_cur && (M + 255) / 256 > 64 &&
        eng.kernels.count("w8_hc_down_p32") && eng.kernels.count("w8_hc_up_p32")) {
        return run_hc_mix_pipe(eng, M, P, eps, w_norm, w_down, w_up, bo_cur_dense_a, comb, cur_flags, n_threads);
    }
    const double t0 = now_ms();
    const std::string p_suf = "_p" + std::to_string(P);
    auto & k_dn = eng.kernels.at("w8_hc_down" + p_suf);
    auto & k_up = eng.kernels.at("w8_hc_up"   + p_suf);

    auto & bo_hcd_a = eng.get_bo("shared_198a", k_dn.bo_sizes[0]);
    auto & bo_hcd_y = eng.get_bo("hcd_y",       k_dn.bo_sizes[2]);
    auto & bo_hcu_a = eng.get_bo("hcu_a",       k_up.bo_sizes[0]);
    auto & bo_hcu_y = eng.get_bo("shared_198b", k_up.bo_sizes[2]);

    HcChunk ch;
    ch.p0    = 0;
    ch.pc    = P;
    ch.hcd_a = bo_hcd_a.ptr;
    ch.hcd_y = bo_hcd_y.ptr;
    ch.hcu_a = bo_hcu_a.ptr;
    ch.hcu_y = bo_hcu_y.ptr;
    const int n_tiles = P * 16;

    // Step 1: pending combine into res_hc + grouped RMS norm -> bo_hcd_a
    hc_step_prep(eng, M, P, eps, w_norm, comb, ch, 0, n_tiles, true, n_threads);
    const double t1 = now_ms();
    eng.stats.hc_prep_ms += (t1 - t0);

    // Step 2: NPU w8_hc_down + invalidate
    k_dn.run.set_arg(0, bo_hcd_a.bo);
    k_dn.run.set_arg(1, w_down);
    k_dn.run.set_arg(2, bo_hcd_y.bo);
    k_dn.run.start();
    if (k_dn.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_hcd_y.ptr, k_dn.bo_sizes[2], n_threads);
    const double t2 = now_ms();
    eng.stats.hc_npu_dn_ms += (t2 - t1);

    // Step 3: inject + silu(lo) -> bo_hcu_a
    hc_step_mid(eng, M, ch, 0, n_tiles, n_threads);
    const double t3 = now_ms();
    eng.stats.hc_mid_ms += (t3 - t2);

    // Step 4: NPU w8_hc_up + invalidate
    k_up.run.set_arg(0, bo_hcu_a.bo);
    k_up.run.set_arg(1, w_up);
    k_up.run.set_arg(2, bo_hcu_y.bo);
    k_up.run.start();
    if (k_up.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_hcu_y.ptr, k_up.bo_sizes[2], n_threads);
    const double t4 = now_ms();
    eng.stats.hc_npu_up_ms += (t4 - t3);

    // Step 5: gated mean -> bo_cur_dense_a (+ cur_bf16 / x_bfp_scratch)
    hc_step_post(eng, M, P, ch, bo_cur_dense_a.ptr, cur_flags, 0, n_tiles, n_threads);
    eng.stats.hc_post_ms += (now_ms() - t4);
    return true;
}

// Same math as run_hc_mix (same per-token results, bit for bit): the tokens are cut into chunks of 32 passes
// (8,192 tokens) that run on the P = 32 kernels, and the CPU steps of one chunk run while the NPU runs w8_hc_down
// or w8_hc_up of another chunk. One NPU run is in flight at a time. Chunk buffers: xn A x3, the others x2.
static bool run_hc_mix_pipe(FullEngine & eng, int M, int P, float eps,
                            const std::vector<float> & w_norm,
                            xrt::bo & w_down, xrt::bo & w_up,
                            BoBuf & bo_cur_dense_a,
                            const PendingCombine & comb,
                            uint8_t cur_flags,
                            int n_threads) {
    constexpr int PC = 32;
    constexpr int T_CH = PC * 16;
    auto & k_dn = eng.kernels.at("w8_hc_down_p32");
    auto & k_up = eng.kernels.at("w8_hc_up_p32");
    const int n_pass = (M + 255) / 256;
    const int n_ch   = (n_pass + PC - 1) / PC;
    GGML_ASSERT(n_ch >= 2 && n_ch <= 3);

    BoBuf * a_bo[3];
    BoBuf * dy_bo[2];
    BoBuf * ua_bo[2];
    BoBuf * uy_bo[2];
    for (int k = 0; k < 3; ++k) a_bo[k] = &eng.get_bo("hcp_a" + std::to_string(k), k_dn.bo_sizes[0]);
    for (int k = 0; k < 2; ++k) {
        dy_bo[k] = &eng.get_bo("hcp_dy" + std::to_string(k), k_dn.bo_sizes[2]);
        ua_bo[k] = &eng.get_bo("hcp_ua" + std::to_string(k), k_up.bo_sizes[0]);
        uy_bo[k] = &eng.get_bo("hcp_uy" + std::to_string(k), k_up.bo_sizes[2]);
    }
    HcChunk ch[3];
    int vt[3] = { 0, 0, 0 }; // tiles of the chunk that hold tokens (tile ti holds tokens p0 * 256 + 16 * ti ..)
    int vp[3] = { 0, 0, 0 }; // passes of the chunk that hold tokens
    for (int k = 0; k < n_ch; ++k) {
        ch[k].p0    = k * PC;
        ch[k].pc    = PC;
        ch[k].hcd_a = a_bo[k]->ptr;
        ch[k].hcd_y = dy_bo[k & 1]->ptr;
        ch[k].hcu_a = ua_bo[k & 1]->ptr;
        ch[k].hcu_y = uy_bo[k & 1]->ptr;
        vt[k] = std::min(T_CH, (M - ch[k].p0 * 256 + 15) / 16);
        vp[k] = std::min(PC, n_pass - ch[k].p0);
    }
    // The padded tiles of the chunk A buffers are zeroed by the first HC of a call with a new M, then kept.
    // The NPU rows are independent, so the old data of a padded row only changes that (unused) row.
    const bool zero_pad = (eng.hc_pipe_zero_m != M);
    const DenseYLayout yd(8, 4, 4, PC, 9);
    const DenseYLayout yu(4, 2, 4, PC, 32);

    xrt::run * in_flight = nullptr;
    double * in_flight_stat = nullptr;
    auto start_dn = [&](int k) {
        k_dn.run.set_arg(0, a_bo[k]->bo);
        k_dn.run.set_arg(1, w_down);
        k_dn.run.set_arg(2, dy_bo[k & 1]->bo);
        k_dn.run.start();
        in_flight = &k_dn.run;
        in_flight_stat = &eng.stats.hc_npu_dn_ms;
    };
    auto start_up = [&](int k) {
        k_up.run.set_arg(0, ua_bo[k & 1]->bo);
        k_up.run.set_arg(1, w_up);
        k_up.run.set_arg(2, uy_bo[k & 1]->bo);
        k_up.run.start();
        in_flight = &k_up.run;
        in_flight_stat = &eng.stats.hc_npu_up_ms;
    };
    auto wait_npu = [&]() -> bool {
        const double tw = now_ms();
        const bool ok = in_flight->wait() == ERT_CMD_STATE_COMPLETED;
        *in_flight_stat += now_ms() - tw;
        in_flight = nullptr;
        return ok;
    };
    // Tile ranges hold tokens only, so the static OpenMP split stays balanced; padded tiles are done apart.
    auto prep = [&](int k, int ti0, int ti1) {
        const double t = now_ms();
        hc_step_prep(eng, M, P, eps, w_norm, comb, ch[k], ti0, ti1, true, n_threads);
        if (ti1 == vt[k] && zero_pad && vt[k] < T_CH) {
            hc_step_prep(eng, M, P, eps, w_norm, comb, ch[k], vt[k], T_CH, true, n_threads);
        }
        eng.stats.hc_prep_ms += now_ms() - t;
    };
    auto mid = [&](int k) {
        const double t = now_ms();
        invalidate_y_passes(ch[k].hcd_y, yd, vp[k], n_threads);
        const double t1 = now_ms();
        eng.stats.hc_npu_dn_ms += t1 - t;
        hc_step_mid(eng, M, ch[k], 0, vt[k], n_threads);
        if (zero_pad && vt[k] < T_CH) hc_step_mid(eng, M, ch[k], vt[k], T_CH, n_threads);
        eng.stats.hc_mid_ms += now_ms() - t1;
    };
    auto inv_up = [&](int k) {
        const double t = now_ms();
        invalidate_y_passes(ch[k].hcu_y, yu, vp[k], n_threads);
        eng.stats.hc_npu_up_ms += now_ms() - t;
    };
    auto post = [&](int k, int ti0, int ti1) {
        const double t = now_ms();
        hc_step_post(eng, M, P, ch[k], bo_cur_dense_a.ptr, cur_flags, ti0, ti1, n_threads);
        eng.stats.hc_post_ms += now_ms() - t;
    };

    if (n_ch == 3) {
        // NPU order dn0 dn1 up0 dn2 up1 up2; prep2 and post0 are cut in two to fill the NPU runs.
        const int h2 = vt[2] / 2;
        const int h0 = vt[0] / 2;
        prep(0, 0, vt[0]);
        start_dn(0); prep(1, 0, vt[1]);                       if (!wait_npu()) return false;
        start_dn(1); mid(0); prep(2, 0, h2);                  if (!wait_npu()) return false;
        start_up(0); prep(2, h2, vt[2]);                      if (!wait_npu()) return false;
        start_dn(2); inv_up(0); mid(1); post(0, 0, h0);       if (!wait_npu()) return false;
        start_up(1); mid(2); post(0, h0, vt[0]);              if (!wait_npu()) return false;
        start_up(2); inv_up(1); post(1, 0, vt[1]);            if (!wait_npu()) return false;
        inv_up(2); post(2, 0, vt[2]);
    } else {
        prep(0, 0, vt[0]);
        start_dn(0); prep(1, 0, vt[1]);                       if (!wait_npu()) return false;
        start_dn(1); mid(0);                                  if (!wait_npu()) return false;
        start_up(0); mid(1);                                  if (!wait_npu()) return false;
        start_up(1); inv_up(0); post(0, 0, vt[0]);            if (!wait_npu()) return false;
        inv_up(1); post(1, 0, vt[1]);
    }
    // Next-op dense A: zero the tiles of the last chunk past the tokens, and the passes past the last chunk.
    {
        const double t = now_ms();
        const int kl = n_ch - 1;
        const int t_end = std::min(T_CH, (P - ch[kl].p0) * 16);
        if (vt[kl] < t_end) hc_step_post(eng, M, P, ch[kl], bo_cur_dense_a.ptr, cur_flags, vt[kl], t_end, n_threads);
        hc_zero_cur_passes(bo_cur_dense_a.ptr, P, n_ch * PC, P, n_threads);
        eng.stats.hc_post_ms += now_ms() - t;
    }
    eng.hc_pipe_zero_m = M;
    return true;
}

// HC step 5 when the post step ran on the NPU (hc_upgm wrote the BFP16 dense A of the next op): the BF16 copy
// (router / GDN beta-g / shexp gate) and the token-major BFP16 copy (MoE gather) of tiles [ti0, ti1) of cur_a
// (tile ti = pass * 16 + rcore * 4 + rp), decoded from the NPU BFP16 blocks. The caller invalidates cur_a first.
static void hc_derive_cur(FullEngine & eng, int M, int P, const uint8_t * cur_a, uint8_t cur_flags,
                          int ti0, int ti1, int n_threads) {
    const size_t cur_cstride = (size_t) P * 4 * HC_A_OBJ;
    const bool need_bf16 = (cur_flags & CUR_NEED_BF16) != 0;
    const bool need_xmoe = (cur_flags & CUR_NEED_XMOE) != 0;
    static constexpr size_t TOK_COL_BYTES = 32 * 9;
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ti = ti0; ti < ti1; ++ti) {
            const int p     = ti >> 4;
            const int rcore = (ti >> 2) & 3;
            const int rp    = ti & 3;
            const int m_base = p * 256 + rcore * 64 + rp * 16;
            if (m_base >= M) continue;
            const int r_lim = std::min(16, M - m_base);
            const size_t cur_off = ((size_t) p * 4 + rcore) * HC_A_OBJ + (size_t) rp * HC_TILE_B;
            for (int c = 0; c < 8; ++c) {
                const uint8_t * tile = cur_a + (size_t) c * cur_cstride + cur_off;
                uint8_t * xm_c = need_xmoe ? (eng.x_bfp_scratch.ptr + (size_t) c * M * TOK_COL_BYTES) : nullptr;
                for (int r = 0; r < r_lim; ++r) {
                    const int t = m_base + r;
                    const uint8_t * tr = tile + (size_t) r * 9;
                    if (need_xmoe) {
                        uint8_t * xd = xm_c + (size_t) t * TOK_COL_BYTES;
                        for (int kb = 0; kb < 32; ++kb) copy9(xd + kb * 9, tr + (size_t) kb * 144);
                    }
                    if (need_bf16) {
                        uint16_t * bd = eng.cur_bf16.data() + (size_t) t * D_MODEL + c * 256;
                        for (int kb = 0; kb < 32; kb += 4) {
                            const __m512 a0 = decode_bfp8_16(tr + (size_t) (kb + 0) * 144, tr + (size_t) (kb + 1) * 144);
                            const __m512 a1 = decode_bfp8_16(tr + (size_t) (kb + 2) * 144, tr + (size_t) (kb + 3) * 144);
#ifdef __AVX512BF16__
                            _mm512_storeu_si512((__m512i *) (bd + kb * 8), (__m512i) _mm512_cvtne2ps_pbh(a1, a0));
#else
                            alignas(64) float tmp32[32];
                            _mm512_store_ps(tmp32, a0);
                            _mm512_store_ps(tmp32 + 16, a1);
                            f32_to_bf16_row(tmp32, bd + kb * 8, 32);
#endif
                        }
                    }
                }
            }
        }
    }
}

// Invalidate passes [p0, p0 + np) of the 8 columns of a P-pass dense A buffer (written by the NPU, read by the CPU next).
static void invalidate_cur_passes(uint8_t * cur_a, int P, int p0, int np, int n_threads) {
    const size_t pass_b  = (size_t) 4 * HC_A_OBJ;
    const size_t cstride = (size_t) P * pass_b;
    const size_t n_ln    = (size_t) np * pass_b / 64;
    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for collapse(2) schedule(static)
        for (int c = 0; c < 8; ++c) {
            for (size_t ln = 0; ln < n_ln; ++ln) {
                _mm_clflushopt(cur_a + (size_t) c * cstride + (size_t) p0 * pass_b + ln * 64);
            }
        }
        _mm_sfence();
    }
}

// HC mode 2: prep -> NPU w8_hc_down2 -> mid -> NPU hc_upgm (up + gated mean, writes the next op's dense A) -> derive.
static bool run_hc_mix_upgm(FullEngine & eng, int M, int P, float eps,
                            const std::vector<float> & w_norm,
                            xrt::bo & w_down, xrt::bo & w_upgm,
                            BoBuf & bo_cur_dense_a,
                            const PendingCombine & comb,
                            uint8_t cur_flags,
                            int n_threads) {
    const double t0 = now_ms();
    auto & k_dn = eng.kernels.at("w8_hc_down2_p84");
    auto & k_up = eng.kernels.at("hc_upgm_p84");
    auto & bo_hcd_a = eng.get_bo("shared_198a", k_dn.bo_sizes[0]);
    auto & bo_hcd_y = eng.get_bo("hcd_y",       k_dn.bo_sizes[2]);
    auto & bo_hcu_a = eng.get_bo("hcu_a",       k_up.bo_sizes[0]);
    GGML_ASSERT(bo_cur_dense_a.sz >= k_up.bo_sizes[3]);

    HcChunk ch;
    ch.p0    = 0;
    ch.pc    = P;
    ch.hcd_a = bo_hcd_a.ptr;
    ch.hcd_y = bo_hcd_y.ptr;
    ch.hcu_a = bo_hcu_a.ptr;
    ch.slay  = true;
    ch.up32  = true;
    const int n_tiles = P * 16;

    hc_step_prep(eng, M, P, eps, w_norm, comb, ch, 0, n_tiles, true, n_threads);
    const double t1 = now_ms();
    eng.stats.hc_prep_ms += (t1 - t0);

    k_dn.run.set_arg(0, bo_hcd_a.bo);
    k_dn.run.set_arg(1, w_down);
    k_dn.run.set_arg(2, bo_hcd_y.bo);
    k_dn.run.start();
    if (k_dn.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_hcd_y.ptr, k_dn.bo_sizes[2], n_threads);
    const double t2 = now_ms();
    eng.stats.hc_npu_dn_ms += (t2 - t1);

    hc_step_mid(eng, M, ch, 0, n_tiles, n_threads);
    const double t3 = now_ms();
    eng.stats.hc_mid_ms += (t3 - t2);

    k_up.run.set_arg(0, bo_hcu_a.bo);
    k_up.run.set_arg(1, w_upgm);
    k_up.run.set_arg(2, bo_hcd_a.bo);
    k_up.run.set_arg(3, bo_cur_dense_a.bo);
    k_up.run.start();
    if (k_up.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    const double t4 = now_ms();
    eng.stats.hc_npu_up_ms += (t4 - t3);

    if (cur_flags) {
        const int n_pass = (M + 255) / 256;
        invalidate_cur_passes(bo_cur_dense_a.ptr, P, 0, n_pass, n_threads);
        hc_derive_cur(eng, M, P, bo_cur_dense_a.ptr, cur_flags, 0, (M + 15) / 16, n_threads);
    }
    eng.stats.hc_post_ms += (now_ms() - t4);
    return true;
}

// HC mode 3: mode 2 on 28-pass chunks (84 = 3 x 28; each hc_upgm_p28_o<p0> writes passes [p0, p0 + 28) of the 84-pass
// dense A). One NPU run in flight, in the order dn0 up0 dn1 up1 dn2 up2. The CPU runs prep in pieces and polls the NPU
// between pieces: mid(k) as soon as dn(k) is done (it gates up(k)), then prep, then derive(k) once up(k) is done.
static bool run_hc_mix_upgm_pipe(FullEngine & eng, int M, int P, float eps,
                                 const std::vector<float> & w_norm,
                                 xrt::bo & w_down, xrt::bo & w_upgm,
                                 BoBuf & bo_cur_dense_a,
                                 const PendingCombine & comb,
                                 uint8_t cur_flags,
                                 int n_threads) {
    constexpr int PC = 28;
    constexpr int T_CH = PC * 16;
    constexpr int N_SUB = 8;
    auto & k_dn = eng.kernels.at("w8_hc_down2_p28");
    const bool ls = eng.hc_ls_cur && eng.lut_sig_tab.size() == 16384 && eng.kernels.count("hc_upgml_p28_o0") &&
                    eng.kernels.count("hc_upgml_p28_o28") && eng.kernels.count("hc_upgml_p28_o56");
    const std::string up_name = ls ? "hc_upgml_p28_o" : "hc_upgm_p28_o";
    KernelSlot * k_up[3] = { &eng.kernels.at(up_name + "0"), &eng.kernels.at(up_name + "28"),
                             &eng.kernels.at(up_name + "56") };
    BoBuf * lut_bo = nullptr;
    if (ls) {
        lut_bo = &eng.get_bo("hc_lut_tab", 16384);
        if (eng.hc_lut_filled != lut_bo->ptr) {
            stream_copy_64(lut_bo->ptr, eng.lut_sig_tab.data(), 16384);
            _mm_sfence();
            eng.hc_lut_filled = lut_bo->ptr;
        }
    }
    const int n_pass = (M + 255) / 256;
    const int n_ch   = (n_pass + PC - 1) / PC;
    GGML_ASSERT(P == 84 && n_ch >= 1 && n_ch <= 3);
    GGML_ASSERT(bo_cur_dense_a.sz >= k_up[0]->bo_sizes[3]);

    BoBuf * a_bo[3];
    BoBuf * dy_bo[2];
    BoBuf * ua_bo[2];
    for (int k = 0; k < 3; ++k) a_bo[k] = &eng.get_bo("hcq_a" + std::to_string(k), k_dn.bo_sizes[0]);
    for (int k = 0; k < 2; ++k) {
        dy_bo[k] = &eng.get_bo("hcq_dy" + std::to_string(k), k_dn.bo_sizes[2]);
        ua_bo[k] = &eng.get_bo("hcq_ua" + std::to_string(k), k_up[0]->bo_sizes[0]);
    }
    HcChunk ch[3];
    int vt[3] = { 0, 0, 0 };
    int vp[3] = { 0, 0, 0 };
    for (int k = 0; k < n_ch; ++k) {
        ch[k].p0    = k * PC;
        ch[k].pc    = PC;
        ch[k].hcd_a = a_bo[k]->ptr;
        ch[k].hcd_y = dy_bo[k & 1]->ptr;
        ch[k].hcu_a = ua_bo[k & 1]->ptr;
        ch[k].slay  = true;
        ch[k].up32  = true;
        vt[k] = std::min(T_CH, (M - ch[k].p0 * 256 + 15) / 16);
        vp[k] = std::min(PC, n_pass - ch[k].p0);
    }
    const bool zero_pad = (eng.hc_upgm_zero_m != M);
    const DenseYLayout yd(8, 4, 4, PC, 9);

    int  prep_sub[3] = { 0, 0, 0 };
    bool dn_done[3]  = { false, false, false };
    bool mid_done[3] = { false, false, false };
    bool up_done[3]  = { false, false, false };
    bool der_done[3] = { false, false, false };
    const int n_jobs = 2 * n_ch;
    int next_job  = 0;
    int in_flight = -1;

    auto job_ready = [&](int j) -> bool {
        const int k = j >> 1;
        return (j & 1) ? mid_done[k] : (prep_sub[k] == N_SUB);
    };
    auto run_of = [&](int j) -> xrt::run & { return (j & 1) ? k_up[j >> 1]->run : k_dn.run; };
    auto start_job = [&](int j) {
        const int k = j >> 1;
        if (j & 1) {
            xrt::run & r = k_up[k]->run;
            r.set_arg(0, ua_bo[k & 1]->bo);
            r.set_arg(1, w_upgm);
            r.set_arg(2, a_bo[k]->bo);
            r.set_arg(3, bo_cur_dense_a.bo);
            if (lut_bo) r.set_arg(4, lut_bo->bo);
            r.start();
        } else {
            k_dn.run.set_arg(0, a_bo[k]->bo);
            k_dn.run.set_arg(1, w_down);
            k_dn.run.set_arg(2, dy_bo[k & 1]->bo);
            k_dn.run.start();
        }
        in_flight = j;
    };
    // block = false: poll; returns false only on an NPU error
    auto settle = [&](bool block) -> bool {
        if (in_flight < 0) return true;
        xrt::run & r = run_of(in_flight);
        ert_cmd_state st;
        if (block) {
            const double tw = now_ms();
            st = r.wait();
            ((in_flight & 1) ? eng.stats.hc_npu_up_ms : eng.stats.hc_npu_dn_ms) += now_ms() - tw;
        } else {
            st = r.state();
            if (st == ERT_CMD_STATE_NEW || st == ERT_CMD_STATE_QUEUED || st == ERT_CMD_STATE_RUNNING ||
                st == ERT_CMD_STATE_SUBMITTED) {
                return true;
            }
            if (st == ERT_CMD_STATE_COMPLETED) st = r.wait();
        }
        if (st != ERT_CMD_STATE_COMPLETED) return false;
        const int k = in_flight >> 1;
        if (in_flight & 1) up_done[k] = true; else dn_done[k] = true;
        in_flight = -1;
        return true;
    };
    auto do_prep = [&](int k, int sub) {
        const double t = now_ms();
        const int a = (int) ((int64_t) vt[k] * sub / N_SUB);
        const int b = (int) ((int64_t) vt[k] * (sub + 1) / N_SUB);
        if (b > a) hc_step_prep(eng, M, P, eps, w_norm, comb, ch[k], a, b, true, n_threads);
        if (sub == N_SUB - 1 && zero_pad && vt[k] < T_CH) {
            hc_step_prep(eng, M, P, eps, w_norm, comb, ch[k], vt[k], T_CH, true, n_threads);
        }
        eng.stats.hc_prep_ms += now_ms() - t;
    };
    auto do_mid = [&](int k) {
        const double t = now_ms();
        invalidate_y_passes(ch[k].hcd_y, yd, vp[k], n_threads);
        const double t1 = now_ms();
        eng.stats.hc_npu_dn_ms += t1 - t;
        hc_step_mid(eng, M, ch[k], 0, vt[k], n_threads);
        if (zero_pad && vt[k] < T_CH) hc_step_mid(eng, M, ch[k], vt[k], T_CH, n_threads);
        eng.stats.hc_mid_ms += now_ms() - t1;
    };
    auto do_derive = [&](int k) {
        const double t = now_ms();
        invalidate_cur_passes(bo_cur_dense_a.ptr, P, ch[k].p0, vp[k], n_threads);
        hc_derive_cur(eng, M, P, bo_cur_dense_a.ptr, cur_flags, ch[k].p0 * 16, ch[k].p0 * 16 + vt[k], n_threads);
        eng.stats.hc_post_ms += now_ms() - t;
    };

    for (;;) {
        if (!settle(false)) return false;
        if (in_flight < 0 && next_job < n_jobs && job_ready(next_job)) {
            start_job(next_job);
            ++next_job;
        }
        int k_sel = -1;
        for (int k = 0; k < n_ch && k_sel < 0; ++k) if (dn_done[k] && !mid_done[k]) k_sel = k;
        if (k_sel >= 0) { do_mid(k_sel); mid_done[k_sel] = true; continue; }
        for (int k = 0; k < n_ch && k_sel < 0; ++k) if (prep_sub[k] < N_SUB) k_sel = k;
        if (k_sel >= 0) { do_prep(k_sel, prep_sub[k_sel]); ++prep_sub[k_sel]; continue; }
        if (cur_flags) {
            for (int k = 0; k < n_ch && k_sel < 0; ++k) if (up_done[k] && !der_done[k]) k_sel = k;
            if (k_sel >= 0) { do_derive(k_sel); der_done[k_sel] = true; continue; }
        }
        if (in_flight >= 0) { if (!settle(true)) return false; continue; }
        if (next_job < n_jobs) {
            GGML_ASSERT(job_ready(next_job) && "hc_upgm pipe: next NPU job has unmet inputs");
            continue;
        }
        break;
    }
    // Passes past the last chunk hold no tokens: zero them in the next op's dense A.
    if (n_ch * PC < P) {
        const double t = now_ms();
        hc_zero_cur_passes(bo_cur_dense_a.ptr, P, n_ch * PC, P, n_threads);
        eng.stats.hc_post_ms += now_ms() - t;
    }
    eng.hc_upgm_zero_m = M;
    return true;
}

// Flush Architecture Z (bo_sdn_y * shexp_gate + 8x moe_y_flat * top_ws) into FP16 res_hc (or directly to FP32 out_f32 on Layer 39!)
static void hc_combine_moe_flat(FullEngine & eng, const uint8_t * bo_sdn_y, int M, int P, int n_threads,
                                float * out_f32 = nullptr) {
    const DenseYLayout ysd(4, 2, 1, P, 32);
    uint16_t * res_hc_base = eng.res_hc_ptr();
    const uint16_t * moe_flat_base = eng.moe_y_flat_ptr();
    const bool flat_bfp = eng.moe_flat_bfp_cur;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const float * inj = eng.inject.data() + (size_t) t * 4;
        const __m512 iw0 = _mm512_set1_ps(2.0f * fast_sigmoid(inj[0]));
        const __m512 iw1 = _mm512_set1_ps(2.0f * fast_sigmoid(inj[1]));
        const __m512 iw2 = _mm512_set1_ps(2.0f * fast_sigmoid(inj[2]));
        const __m512 iw3 = _mm512_set1_ps(2.0f * fast_sigmoid(inj[3]));
        const __m512 vg  = _mm512_set1_ps(eng.shexp_gate[t]);
        const size_t r_off = ysd.row_off(t);
        const uint16_t * ym0 = moe_flat_base + (size_t) t * TOP_K * D_MODEL;
        const uint8_t * yb = reinterpret_cast<const uint8_t *>(moe_flat_base) + (size_t) t * TOP_K * MOE_ROW_BFP_B;
        auto ldk = [&](int k, int d, int h) -> __m512 {
            if (flat_bfp) {
                const uint8_t * g = yb + (size_t) k * MOE_ROW_BFP_B + (size_t) (d >> 5) * 36 + (size_t) h * 18;
                return decode_bfp8_16(g, g + 9);
            }
            return bf16_load16(ym0 + (size_t) k * D_MODEL + d + h * 16);
        };
        const float * ws = eng.top_ws.data() + (size_t) t * TOP_K;
        const __m512 w0 = _mm512_set1_ps(ws[0]), w1 = _mm512_set1_ps(ws[1]);
        const __m512 w2 = _mm512_set1_ps(ws[2]), w3 = _mm512_set1_ps(ws[3]);
        const __m512 w4 = _mm512_set1_ps(ws[4]), w5 = _mm512_set1_ps(ws[5]);
        const __m512 w6 = _mm512_set1_ps(ws[6]), w7 = _mm512_set1_ps(ws[7]);
        uint16_t * r0 = res_hc_base + (size_t) t * HC_DIM;
        uint16_t * r1 = r0 + D_MODEL;
        uint16_t * r2 = r1 + D_MODEL;
        uint16_t * r3 = r2 + D_MODEL;
        float * o0 = out_f32 ? (out_f32 + (size_t) t * HC_DIM) : nullptr;
        float * o1 = o0 ? (o0 + D_MODEL) : nullptr;
        float * o2 = o0 ? (o1 + D_MODEL) : nullptr;
        float * o3 = o0 ? (o2 + D_MODEL) : nullptr;
        for (int nt_i = 0; nt_i < 2; ++nt_i) {
            for (int nw = 0; nw < 32; ++nw) {
                const uint8_t * ps = ysd.ptr(bo_sdn_y, nt_i, 0, nw, r_off);
                const int d = nt_i * 1024 + nw * 32;
                __m512 v0 = _mm512_mul_ps(decode_bfp8_16(ps +   0, ps + 144), vg);
                __m512 v1 = _mm512_mul_ps(decode_bfp8_16(ps + 288, ps + 432), vg);
                v0 = _mm512_fmadd_ps(ldk(0, d, 0), w0, v0);
                v0 = _mm512_fmadd_ps(ldk(1, d, 0), w1, v0);
                v0 = _mm512_fmadd_ps(ldk(2, d, 0), w2, v0);
                v0 = _mm512_fmadd_ps(ldk(3, d, 0), w3, v0);
                v0 = _mm512_fmadd_ps(ldk(4, d, 0), w4, v0);
                v0 = _mm512_fmadd_ps(ldk(5, d, 0), w5, v0);
                v0 = _mm512_fmadd_ps(ldk(6, d, 0), w6, v0);
                v0 = _mm512_fmadd_ps(ldk(7, d, 0), w7, v0);

                v1 = _mm512_fmadd_ps(ldk(0, d, 1), w0, v1);
                v1 = _mm512_fmadd_ps(ldk(1, d, 1), w1, v1);
                v1 = _mm512_fmadd_ps(ldk(2, d, 1), w2, v1);
                v1 = _mm512_fmadd_ps(ldk(3, d, 1), w3, v1);
                v1 = _mm512_fmadd_ps(ldk(4, d, 1), w4, v1);
                v1 = _mm512_fmadd_ps(ldk(5, d, 1), w5, v1);
                v1 = _mm512_fmadd_ps(ldk(6, d, 1), w6, v1);
                v1 = _mm512_fmadd_ps(ldk(7, d, 1), w7, v1);

                const __m512 n0a = _mm512_fmadd_ps(v0, iw0, fp16_load16(r0 + d +  0));
                const __m512 n0b = _mm512_fmadd_ps(v1, iw0, fp16_load16(r0 + d + 16));
                const __m512 n1a = _mm512_fmadd_ps(v0, iw1, fp16_load16(r1 + d +  0));
                const __m512 n1b = _mm512_fmadd_ps(v1, iw1, fp16_load16(r1 + d + 16));
                const __m512 n2a = _mm512_fmadd_ps(v0, iw2, fp16_load16(r2 + d +  0));
                const __m512 n2b = _mm512_fmadd_ps(v1, iw2, fp16_load16(r2 + d + 16));
                const __m512 n3a = _mm512_fmadd_ps(v0, iw3, fp16_load16(r3 + d +  0));
                const __m512 n3b = _mm512_fmadd_ps(v1, iw3, fp16_load16(r3 + d + 16));
                if (o0) {
                    _mm512_store_ps(o0 + d +  0, n0a); _mm512_store_ps(o0 + d + 16, n0b);
                    _mm512_store_ps(o1 + d +  0, n1a); _mm512_store_ps(o1 + d + 16, n1b);
                    _mm512_store_ps(o2 + d +  0, n2a); _mm512_store_ps(o2 + d + 16, n2b);
                    _mm512_store_ps(o3 + d +  0, n3a); _mm512_store_ps(o3 + d + 16, n3b);
                } else {
                    fp16_store16(r0 + d +  0, n0a); fp16_store16(r0 + d + 16, n0b);
                    fp16_store16(r1 + d +  0, n1a); fp16_store16(r1 + d + 16, n1b);
                    fp16_store16(r2 + d +  0, n2a); fp16_store16(r2 + d + 16, n2b);
                    fp16_store16(r3 + d +  0, n3a); fp16_store16(r3 + d + 16, n3b);
                }
            }
        }
    }
}

// 8-thread parallel madvise(MADV_WILLNEED) for lazy-mmap per_layer_tok_embd (~650 ms -> ~80 ms, 100% hidden behind Layer 0!)
static void prefetch_ple_rows_parallel(const ggml_tensor * t, const std::vector<int32_t> & idx) {
    if (!t || !t->data || idx.empty()) return;
    const size_t page_sz = (size_t) ::sysconf(_SC_PAGESIZE);
    const uintptr_t base = reinterpret_cast<uintptr_t>(t->data);
    const size_t nb1 = t->nb[1];
    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(idx.size());
    for (int32_t r : idx) {
        if (r < 0) continue;
        const uintptr_t a0 = (base + (size_t) r * nb1) & ~(page_sz - 1);
        const uintptr_t a1 = (base + (size_t) r * nb1 + nb1 + page_sz - 1) & ~(page_sz - 1);
        ranges.push_back({ a0, a1 });
    }
    if (ranges.empty()) return;
    std::sort(ranges.begin(), ranges.end());
    size_t n_merged = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (n_merged > 0 && ranges[i].first <= ranges[n_merged - 1].second) {
            if (ranges[i].second > ranges[n_merged - 1].second) {
                ranges[n_merged - 1].second = ranges[i].second;
            }
        } else {
            ranges[n_merged++] = ranges[i];
        }
    }
    ranges.resize(n_merged);
    constexpr int N_ADV_THR = 8;
    const int n_thr = (int) std::min<size_t>(N_ADV_THR, n_merged);
    std::vector<std::thread> workers;
    workers.reserve((size_t) n_thr);
    for (int tid = 0; tid < n_thr; ++tid) {
        const size_t i0 = (n_merged * (size_t) tid) / (size_t) n_thr;
        const size_t i1 = (n_merged * (size_t) (tid + 1)) / (size_t) n_thr;
        workers.emplace_back([&ranges, i0, i1]() {
            for (size_t i = i0; i < i1; ++i) {
                ::madvise(reinterpret_cast<void *>(ranges[i].first),
                          ranges[i].second - ranges[i].first, MADV_WILLNEED);
            }
        });
    }
    for (auto & w : workers) w.join();
}

// -----------------------------------------------------------------------------
// Stage 2: Layer-1 PLE (Per-Layer N-Gram Hash Embedding + Dilated Conv1d)
// -----------------------------------------------------------------------------

static void compute_ple_indices(const llama_model & model,
                                const llama_ubatch & ubatch,
                                const llama_kv_cache_context * mctx_attn,
                                std::vector<int32_t> & idx, int n_threads) {
    const auto & hp = model.hparams;
    const int M = (int) ubatch.n_tokens;
    const int n_gram   = (int) hp.ple_ngram_size;
    const int n_heads  = (int) hp.ple_n_heads;
    const int per_gram = (int) hp.ple_heads_per_ngram;
    const int64_t eos  = (int64_t) hp.ple_eos_token_id;
    const int n_prev   = n_gram - 1;

    std::vector<llama_token> prev;
    mctx_attn->get_prev_tokens(ubatch, (uint32_t) n_prev, prev);

    idx.resize((size_t) M * n_heads);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < M; ++i) {
        int64_t ctx_tok[8];
        ctx_tok[0] = (int64_t) ubatch.token[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[(size_t) i * n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx_tok[s] = cut ? eos : (int64_t) t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx_tok[0] * hp.ple_layer_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx_tok[j] * hp.ple_layer_multipliers[j];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h_i = base + g;
                idx[(size_t) i * n_heads + h_i] =
                    (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
    }
}

static bool run_layer_ple(FullEngine & eng, const llama_model & model,
                          const llama_ubatch & ubatch,
                          const llama_kv_cache_context * mctx_attn,
                          const llama_memory_recurrent_context * mctx_recr,
                          const llama_cparams & cparams,
                          int il, int P, BoBuf & bo_cur_dense_a, int n_threads) {
    const auto & hp = model.hparams;
    const auto & lw = eng.weights->layers[il];
    const int M = (int) ubatch.n_tokens;
    const int n_gram   = (int) hp.ple_ngram_size;
    const int n_heads  = (int) hp.ple_n_heads;
    const int head_dim = (int) hp.ple_head_dim;

    const double tp_g0 = now_ms();
    // 1. Reuse precomputed eng.ple_idx (already prefetched via background llama_prefetch_rows during Layer 0!)
    if (eng.ple_idx.size() != (size_t) M * n_heads) {
        compute_ple_indices(model, ubatch, mctx_attn, eng.ple_idx, n_threads);
    }
    const auto & idx = eng.ple_idx;

    // 2. Gather rows from CPU per_layer_tok_embd -> cur_f32 [M, 2048] -> NT-pack into bo_cur_dense_a!
    const ggml_tensor * ple_t = model.per_layer_tok_embd;
    const auto * tr = ggml_get_type_traits(ple_t->type);
    GGML_ASSERT(tr && tr->to_float && ggml_backend_buffer_is_host(ple_t->buffer));
    const uint8_t * ple_base = reinterpret_cast<const uint8_t *>(ple_t->data);
    const size_t ple_nb1 = ple_t->nb[1];
    const float ple_scale = model.per_layer_tok_embd_s ? model.per_layer_tok_embd_scale : 1.0f;

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < M; ++i) {
        float * row = eng.cur_f32.data() + (size_t) i * D_MODEL;
        for (int h = 0; h < n_heads; ++h) {
            const int32_t r = idx[(size_t) i * n_heads + h];
            float * dst = row + h * head_dim;
            tr->to_float(ple_base + (size_t) r * ple_nb1, dst, head_dim);
            if (ple_scale != 1.0f) {
                for (int d = 0; d < head_dim; ++d) dst[d] *= ple_scale;
            }
        }
    }
    pack_dense_a_f32(eng.cur_f32.data(), M, D_MODEL, 0, P, 32, 8, bo_cur_dense_a.ptr, n_threads);
    const double tp_n0 = now_ms();
    eng.stats.ple_gather_ms += (tp_n0 - tp_g0);

    // 3. Offload BOTH ple_val (2048->2048 via w8_qsa_kvi) and ple_key (2048->8192 via w8_qsa_q) to NPU! (~21 ms total!)
    const std::string p_suf = "_p" + std::to_string(P);
    auto & k_val = eng.kernels.at("w8_qsa_kvi" + p_suf);
    auto & k_key = eng.kernels.at("w8_qsa_q"   + p_suf);
    auto & bo_val_y = eng.get_bo("qsa_kvi_y",   k_val.bo_sizes[2]);
    auto & bo_key_y = eng.get_bo("dense_y_big", k_key.bo_sizes[2]);

    k_val.run.set_arg(0, bo_cur_dense_a.bo);
    k_val.run.set_arg(1, const_cast<xrt::bo &>(lw.w_ple_val));
    k_val.run.set_arg(2, bo_val_y.bo);
    k_val.run.start();
    if (k_val.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_val_y.ptr, k_val.bo_sizes[2], n_threads);

    // Launch ple_key ASYNC while CPU unpacks ple_val & loads p_hist!
    k_key.run.set_arg(0, bo_cur_dense_a.bo);
    k_key.run.set_arg(1, const_cast<xrt::bo &>(lw.w_ple_key));
    k_key.run.set_arg(2, bo_key_y.bo);
    k_key.run.start();

    eng.ple_val.alloc((size_t) M * D_MODEL * sizeof(float));
    float * ple_val_p = reinterpret_cast<float *>(eng.ple_val.ptr);
    {
        const DenseYLayout yv(8, 4, 2, P, 32);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            const size_t r_off = yv.row_off(t);
            float * vp = ple_val_p + (size_t) t * D_MODEL;
            for (int nc = 0; nc < 2; ++nc) {
                for (int nw = 0; nw < 32; ++nw) {
                    const uint8_t * pv = yv.ptr(bo_val_y.ptr, 0, nc, nw, r_off);
                    const int d0 = (nc * 32 + nw) * 32;
                    _mm512_store_ps(vp + d0 +  0, decode_bfp8_16(pv +   0, pv + 144));
                    _mm512_store_ps(vp + d0 + 16, decode_bfp8_16(pv + 288, pv + 432));
                }
            }
        }
    }

    const int kern = (int) hp.ple_conv_kernel;
    const int dil  = n_gram;
    const int hist = (kern - 1) * dil;
    ggml_tensor * p_l = mctx_recr->get_p_l(il);
    std::vector<float> p_hist;
    load_conv_hist(p_l, mctx_recr->s_copy(0), mctx_recr->get_rs_z(),
                   cparams.rs_replay, mctx_recr->get_rs_rep(0), cparams.n_rs_seq,
                   hist, HC_DIM, p_hist);

    if (k_key.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_key_y.ptr, k_key.bo_sizes[2], n_threads);
    const double tp_p0 = now_ms();
    eng.stats.ple_npu_ms += (tp_p0 - tp_n0);

    // 4. Unpack ple_key on the fly -> accumulate gated directly into FP16 res_hc + store normed into AlignedBuf eng.ple_normed!
    const float eps = hp.f_norm_rms_eps;
    const float inv_sqrt_d = 1.0f / std::sqrt((float) D_MODEL);
    const DenseYLayout yk(8, 4, 8, P, 32);
    eng.ple_normed.alloc((size_t) M * HC_DIM * sizeof(float));
    float * pn = reinterpret_cast<float *>(eng.ple_normed.ptr);
    uint16_t * res_hc_base = eng.res_hc_ptr();

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        alignas(64) float kraw[D_MODEL], kn[D_MODEL], qn[D_MODEL], gd[D_MODEL];
        const size_t r_off = yk.row_off(t);
        const float * val_t = ple_val_p + (size_t) t * D_MODEL;
        for (int s = 0; s < HC; ++s) {
            for (int h2 = 0; h2 < 2; ++h2) {
                const int nc = s * 2 + h2;
                for (int nw = 0; nw < 32; ++nw) {
                    const uint8_t * pk = yk.ptr(bo_key_y.ptr, 0, nc, nw, r_off);
                    const int d0 = h2 * 1024 + nw * 32;
                    _mm512_store_ps(kraw + d0 +  0, decode_bfp8_16(pk +   0, pk + 144));
                    _mm512_store_ps(kraw + d0 + 16, decode_bfp8_16(pk + 288, pk + 432));
                }
            }
            uint16_t * rh_s = res_hc_base + (size_t) t * HC_DIM + s * D_MODEL;
            rms_norm_row(kraw, lw.ple_norm_key.data() + s * D_MODEL, kn, D_MODEL, eps);
            rms_norm_row_fp16(rh_s, lw.ple_norm_query.data() + s * D_MODEL, qn, D_MODEL, eps);
            __m512 dp = _mm512_setzero_ps();
            for (int d = 0; d < D_MODEL; d += 16) {
                dp = _mm512_fmadd_ps(_mm512_load_ps(kn + d), _mm512_load_ps(qn + d), dp);
            }
            float sc = _mm512_reduce_add_ps(dp) * inv_sqrt_d;
            float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            const __m512 vg = _mm512_set1_ps(fast_sigmoid(sgn * mag));

            for (int d = 0; d < D_MODEL; d += 16) {
                __m512 gv = _mm512_mul_ps(_mm512_load_ps(val_t + d), vg);
                _mm512_store_ps(gd + d, gv);
                fp16_store16(rh_s + d, _mm512_add_ps(fp16_load16(rh_s + d), gv));
            }
            rms_norm_row(gd, lw.ple_norm_conv.data() + s * D_MODEL,
                         pn + (size_t) t * HC_DIM + s * D_MODEL, D_MODEL, eps);
        }
    }

    // 5. Save p_l state & AVX-512 vectorized dilated causal depthwise conv1d + SiLU!
    std::vector<float> new_hist((size_t) hist * HC_DIM);
    for (int k = 0; k < hist; ++k) {
        const int idx_src = M + k;
        if (idx_src < hist) {
            std::memcpy(new_hist.data() + (size_t) k * HC_DIM, p_hist.data() + (size_t) idx_src * HC_DIM, HC_DIM * sizeof(float));
        } else {
            std::memcpy(new_hist.data() + (size_t) k * HC_DIM, pn + (size_t) (idx_src - hist) * HC_DIM, HC_DIM * sizeof(float));
        }
    }
    save_conv_hist(p_l, mctx_recr->get_head(), cparams.rs_replay, hist, HC_DIM, new_hist);

    const float * cwt = lw.ple_conv1d_t.data();
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const float * xk[4];
        for (int k = 0; k < kern; ++k) {
            const int src_i = t + k * dil;
            xk[k] = (src_i < hist) ? (p_hist.data() + (size_t) src_i * HC_DIM)
                                   : (pn + (size_t) (src_i - hist) * HC_DIM);
        }
        uint16_t * rh = res_hc_base + (size_t) t * HC_DIM;
        if (kern == 4) {
            const float * w0 = cwt + 0 * HC_DIM;
            const float * w1 = cwt + 1 * HC_DIM;
            const float * w2 = cwt + 2 * HC_DIM;
            const float * w3 = cwt + 3 * HC_DIM;
            for (int c = 0; c < HC_DIM; c += 16) {
                __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(w0 + c), _mm512_loadu_ps(xk[0] + c));
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + c), _mm512_loadu_ps(xk[1] + c), s0);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + c), _mm512_loadu_ps(xk[2] + c), s0);
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + c), _mm512_loadu_ps(xk[3] + c), s0);
                fp16_store16(rh + c, _mm512_add_ps(fp16_load16(rh + c), fast_silu_avx512(s0)));
            }
        } else {
            const float * cw = lw.ple_conv1d.data();
            for (int c = 0; c < HC_DIM; ++c) {
                float sum = 0.0f;
                for (int k = 0; k < kern; ++k) sum += cw[(size_t) c * kern + k] * xk[k][c];
                rh[c] = ggml_fp32_to_fp16(ggml_fp16_to_fp32(rh[c]) + fast_silu(sum));
            }
        }
    }
    eng.stats.ple_post_ms += (now_ms() - tp_p0);
    return true;
}

// -----------------------------------------------------------------------------
// Stage 3: 30 GDN Layers (NPU w8_gdn_qkv + Stateful gdn_wy_v16 + w8_out2k!)
// -----------------------------------------------------------------------------

// GDN output gate on the NPU for this call: 0 = CPU, 1 = queued runs, 2 = host wait after each run (check),
// 3 = queued runs of gdn_onorml (sigmoid tables streamed in with META instead of carried in the PDI).
// 3 runs as 1 without gdn_onorml or lut_sig_tab.bin, 1 / 2 as 0 without the V20 kernels. `name` = the kernel to run.
static int gdn_onorm_mode(const FullEngine & eng, int P, std::string & name) {
    int on = get_cfg().gdn_onorm;
    if (const char * ctl = std::getenv("LLAMA_XDNA_GDN_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int a = 0;
            if (std::fscanf(cf, "%d", &a) == 1) on = a;
            std::fclose(cf);
        }
    }
    const std::string ps = "_p" + std::to_string(P);
    if (on <= 0 || !eng.kernels.count("w8_gdn_qkvz" + ps)) return 0;
    if (on >= 3) {
        name = "gdn_onorml" + ps;
        if (eng.kernels.count(name) && eng.lut_sig_tab.size() == 16384) return 3;
        on = 1;
    }
    name = "gdn_onorm" + ps;
    if (!eng.kernels.count(name)) return 0;
    return on >= 2 ? 2 : 1;
}

static bool run_layer_gdn(FullEngine & eng, const LayerWeights & lw,
                          const llama_memory_recurrent_context * mctx_recr,
                          const llama_cparams & cparams,
                          int il, int M, int P, float eps,
                          BoBuf & bo_cur_dense_a, PendingCombine & pending, int n_threads) {
    const std::string p_suf = "_p" + std::to_string(P);
    // onorm: w8_gdn_qkvz (Z in the ZI layout) + gdn_onorm on the NPU replace the Z stash, the bo_go invalidate
    // and the CPU Step 4
    std::string on_name;
    const int onorm = gdn_onorm_mode(eng, P, on_name);
    auto & k_qkv = eng.kernels.at((onorm ? "w8_gdn_qkvz" : "w8_gdn_qkv") + p_suf);
    auto & k_out = eng.kernels.at("w8_out2k"   + p_suf);

    int nchunks = 0;
    const char * gdn_nm = select_gdn_kernel(M, nchunks);
    const int T_gdn = nchunks * 16;
    auto & k_wy = eng.kernels.at(gdn_nm);

    auto & bo_qkv_y = eng.get_bo("dense_y_big", k_qkv.bo_sizes[2]);
    auto & bo_qk    = eng.get_bo("shared_254",  k_wy.bo_sizes[0]);
    auto & bo_vb    = eng.get_bo("shared_198a", k_wy.bo_sizes[1]);
    auto & bo_si    = eng.get_bo("gdn_si",      k_wy.bo_sizes[2]);
    auto & bo_go    = eng.get_bo("shared_198b", k_wy.bo_sizes[3]);
    auto & bo_so    = eng.get_bo("gdn_so",      k_wy.bo_sizes[4]);
    auto & bo_out_a = eng.get_bo("shared_100a", k_out.bo_sizes[0]);
    auto & bo_out_y = eng.get_bo("out2k_y",     k_out.bo_sizes[2]);
    // gdn_onorm meta: ssm_norm (128 f32), eps, M; NT stores, so the NPU reads it without a sync.
    // gdn_onorml: + the two sigmoid tables at 9,216 and 18,432 (written once per BO)
    auto & bo_on_meta = eng.get_bo(onorm == 3 ? "gdn_onl_meta" : "gdn_on_meta", onorm == 3 ? 3 * 9216 : 9216);
    if (onorm == 3 && eng.onl_meta_filled != bo_on_meta.ptr) {
        stream_copy_64(bo_on_meta.ptr + 9216, eng.lut_sig_tab.data(), 8192);
        stream_copy_64(bo_on_meta.ptr + 2 * 9216, eng.lut_sig_tab.data() + 8192, 8192);
        _mm_sfence();
        eng.onl_meta_filled = bo_on_meta.ptr;
    }
    if (onorm) {
        alignas(64) uint8_t meta[576] = {};
        std::memcpy(meta, lw.ssm_norm.data(), 128 * sizeof(float));
        std::memcpy(meta + 512, &eps, sizeof(float));
        const int32_t m32 = M;
        std::memcpy(meta + 516, &m32, sizeof(int32_t));
        stream_copy_64(bo_on_meta.ptr, meta, sizeof(meta));
        _mm_sfence();
    }

    // Step 1: Launch NPU w8_gdn_qkv ASYNC!
    const double t0 = now_ms();
    k_qkv.run.set_arg(0, bo_cur_dense_a.bo);
    k_qkv.run.set_arg(1, lw.w_gdn_qkv);
    k_qkv.run.set_arg(2, bo_qkv_y.bo);
    k_qkv.run.start();

    // OVERLAPPED ON CPU BEHIND NPU w8_gdn_qkv (~25 ms @ 21.5K):
    //   1a. Compute beta & g from cur_bf16 @ ssm_ba_bf16^T!
    eng.gdn_ba_f32.resize((size_t) M * 64);
    gemm_bf16_avx512(eng.cur_bf16.data(), lw.ssm_ba_bf16.data(), eng.gdn_ba_f32.data(), M, 64, D_MODEL, n_threads);
    eng.gdn_g.assign((size_t) 32 * T_gdn, 0.0f);    // Padded tail has g=0, beta=0 -> exact S preservation!
    eng.gdn_beta.assign((size_t) 32 * T_gdn, 0.0f);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const float * ba = eng.gdn_ba_f32.data() + (size_t) t * 64;
        for (int vh = 0; vh < 32; ++vh) {
            eng.gdn_beta[(size_t) vh * T_gdn + t] = fast_sigmoid(ba[vh]);
            eng.gdn_g[(size_t) vh * T_gdn + t]    = fast_softplus(ba[32 + vh] + lw.ssm_dt[vh]) * lw.ssm_a[vh];
        }
    }

    //   1b. Load initial GDN state S_init [32, 128(V), 128(K)] & replay any pending rs_rep tokens!
    ggml_tensor * s_l = mctx_recr->get_s_l(il);
    const int32_t s_src = mctx_recr->s_copy(0);
    const int32_t rs_z  = mctx_recr->get_rs_z();
    eng.gdn_state.assign((size_t) 32 * 128 * 128, 0.0f);
    if (s_src >= 0 && s_src != rs_z) {
        ggml_backend_tensor_get(s_l, eng.gdn_state.data(), (size_t) s_src * s_l->nb[1],
                                (size_t) 32 * 128 * 128 * sizeof(float));
        if (cparams.rs_replay) {
            const uint32_t rs_rep = mctx_recr->get_rs_rep(0);
            if (rs_rep > 0) {
                const uint32_t n_pend = cparams.n_rs_seq + 1;
                ggml_tensor * spk  = mctx_recr->get_spk_l(il);
                ggml_tensor * spv  = mctx_recr->get_spv_l(il);
                ggml_tensor * spgb = mctx_recr->get_spgb_l(il);
                std::vector<float> pk((size_t) 128 * 16 * n_pend);
                std::vector<float> pv((size_t) 128 * 32 * n_pend);
                std::vector<float> pgb((size_t) 32 * 2 * n_pend);
                ggml_backend_tensor_get(spk,  pk.data(),  (size_t) s_src * spk->nb[1],  pk.size()  * sizeof(float));
                ggml_backend_tensor_get(spv,  pv.data(),  (size_t) s_src * spv->nb[1],  pv.size()  * sizeof(float));
                ggml_backend_tensor_get(spgb, pgb.data(), (size_t) s_src * spgb->nb[1], pgb.size() * sizeof(float));
                // Replay rs_rep pending tokens into eng.gdn_state (M[v*128 + k])
                for (uint32_t rt = 0; rt < rs_rep; ++rt) {
                    for (int vh = 0; vh < 32; ++vh) {
                        const int kh = vh % 16;
                        const float * kv = pk.data() + ((size_t) rt * 16 + kh) * 128;
                        const float * vv = pv.data() + ((size_t) rt * 32 + vh) * 128;
                        const float eg   = std::exp(pgb[(size_t) rt * 32 + vh]);
                        const float bt   = pgb[(size_t) (n_pend + rt) * 32 + vh];
                        float * Sv = eng.gdn_state.data() + (size_t) vh * 128 * 128;
                        for (int v = 0; v < 128; ++v) {
                            float * row = Sv + v * 128;
                            float u = 0.0f;
                            for (int k = 0; k < 128; ++k) {
                                row[k] *= eg;
                                u += row[k] * kv[k];
                            }
                            const float d = bt * (vv[v] - u);
                            for (int k = 0; k < 128; ++k) row[k] += d * kv[k];
                        }
                    }
                }
            }
        }
    }

    //   1c. Pack S_init into gdn_si BO: [8 col][2 pass][8 si_blk][4 row][2304 B]
    {
        static constexpr size_t SI_BLK_B = 2304;
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for collapse(2) schedule(static)
            for (int c = 0; c < 8; ++c) {
                for (int p = 0; p < 2; ++p) {
                    const int kh = p * 8 + c;
                    for (int r = 0; r < 4; ++r) {
                        const int vh  = kh + (r >= 2 ? 16 : 0);
                        const int dv0 = (r & 1) ? 64 : 0;
                        const float * Sv = eng.gdn_state.data() + (size_t) vh * 128 * 128;
                        alignas(64) uint8_t st_buf[18432]; // [8 nb][16 kb][2 (Sh, Sl)][8 v][9 B]
                        for (int nb = 0; nb < 8; ++nb) {
                            for (int kb = 0; kb < 16; ++kb) {
                                uint8_t * bh = st_buf + ((nb * 16 + kb) * 2 + 0) * 72;
                                uint8_t * bl = bh + 72;
                                for (int v = 0; v < 8; ++v) {
                                    __m256 x = _mm256_loadu_ps(Sv + (dv0 + nb * 8 + v) * 128 + kb * 8);
                                    quant_f32_block8(x, bh + v * 9);
                                    __m256 xh = decode_bfp8(bh + v * 9);
                                    quant_f32_block8(_mm256_sub_ps(x, xh), bl + v * 9);
                                }
                            }
                        }
                        for (int bi = 0; bi < 8; ++bi) {
                            uint8_t * dst = bo_si.ptr + ((((size_t) c * 2 + p) * 8 + bi) * 4 + r) * SI_BLK_B;
                            stream_copy_64(dst, st_buf + bi * SI_BLK_B, SI_BLK_B);
                        }
                    }
                }
            }
            _mm_sfence();
        }
    }

    //   1d. Load conv1d history [3, 8192] from r_l
    ggml_tensor * r_l = mctx_recr->get_r_l(il);
    std::vector<float> conv_hist;
    load_conv_hist(r_l, s_src, rs_z, cparams.rs_replay, mctx_recr->get_rs_rep(0), cparams.n_rs_seq, 3, 8192, conv_hist);

    // Wait for NPU w8_gdn_qkv!
    if (k_qkv.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_qkv_y.ptr, k_qkv.bo_sizes[2], n_threads);
    const double t1 = now_ms();
    eng.stats.gdn_qkv_ms += (t1 - t0);

    // Step 2: Unpack qkv -> 16-wide AVX-512 conv1d_k4 + SiLU + L2_norm + NT-pack gdn_qk & gdn_vb!
    // (Z stash & r_l conv save are deferred to overlap 100% behind NPU gdn_wy_v16!)
    const DenseYLayout yq(8, 4, 12, P, 32);

    const float * cwt0 = lw.ssm_conv1d_t.data() + 0 * 8192;
    const float * cwt1 = lw.ssm_conv1d_t.data() + 1 * 8192;
    const float * cwt2 = lw.ssm_conv1d_t.data() + 2 * 8192;
    const float * cwt3 = lw.ssm_conv1d_t.data() + 3 * 8192;
    const size_t qk_chunk_b = 8192; // 2 * 2 * 16 * 64 * 2
    const size_t vb_chunk_b = 4 * 2304;
    const size_t qk_pass_b  = (size_t) nchunks * qk_chunk_b;
    const size_t qk_col_b   = 2 * qk_pass_b;
    const size_t vb_pass_b  = (size_t) nchunks * vb_chunk_b;
    const size_t vb_col_b   = 2 * vb_pass_b;

    #pragma omp parallel num_threads(n_threads)
    {
        #pragma omp for schedule(static)
        for (int ch = 0; ch < nchunks; ++ch) {
        const int t0_ch = ch * 16;
        const size_t t_off_cur = (t0_ch < M) ? yq.tile_off(t0_ch >> 8, (t0_ch >> 6) & 3, (t0_ch >> 4) & 3) : 0;
        alignas(64) float win[19][128];
        alignas(64) float h16[16][128];
        alignas(64) uint16_t row_bf[128];
        alignas(64) uint16_t qk_buf[4096];
        alignas(64) uint8_t  vb_row0[2304];
        alignas(64) uint8_t  vb_row1[2304];

        // 1. Pack Q (nc 0..1) and K (nc 2..3) for all 16 k-heads directly into bo_qk via NT-stores!
        for (int kh = 0; kh < 16; ++kh) {
            const int c_col = kh & 7;
            const int p_idx = kh >> 3;
            uint8_t * qk_dst = bo_qk.ptr + (size_t) c_col * qk_col_b + (size_t) p_idx * qk_pass_b + (size_t) ch * qk_chunk_b;

            if (t0_ch >= M) {
                stream_zero_64(qk_dst, qk_chunk_b);
                continue;
            }
            const int dt_lim = std::min(16, M - t0_ch);

            for (int is_k = 0; is_k < 2; ++is_k) {
                const int ch_base = is_k * 2048 + kh * 128;
                const int nc_base = ch_base >> 10;
                const int nw_base = (ch_base & 1023) >> 5;
                // Load 3 history tokens [t0_ch-3 .. t0_ch-1]
                for (int dt = -3; dt < 0; ++dt) {
                    const int ti = t0_ch + dt;
                    float * wd = win[dt + 3];
                    if (ti < 0) {
                        std::memcpy(wd, conv_hist.data() + (size_t) (3 + ti) * 8192 + ch_base, 128 * sizeof(float));
                    } else {
                        const size_t r_off = yq.row_off(ti);
                        for (int nw = 0; nw < 4; ++nw) {
                            const uint8_t * p0 = yq.ptr(bo_qkv_y.ptr, 0, nc_base, nw_base + nw, r_off);
                            _mm256_storeu_ps(wd + nw * 32 + 0,  decode_bfp8(p0 + 0));
                            _mm256_storeu_ps(wd + nw * 32 + 8,  decode_bfp8(p0 + 144));
                            _mm256_storeu_ps(wd + nw * 32 + 16, decode_bfp8(p0 + 288));
                            _mm256_storeu_ps(wd + nw * 32 + 24, decode_bfp8(p0 + 432));
                        }
                    }
                }
                // Load 16 current chunk tokens sequentially per nw (576B tile hot in L1!)
                for (int nw = 0; nw < 4; ++nw) {
                    const uint8_t * pt = yq.ptr(bo_qkv_y.ptr, 0, nc_base, nw_base + nw, t_off_cur);
                    for (int dt = 0; dt < dt_lim; ++dt) {
                        const uint8_t * p0 = pt + (size_t) (dt >> 3) * 72 + (size_t) (dt & 7) * 9;
                        float * wd = win[dt + 3] + nw * 32;
                        _mm256_storeu_ps(wd + 0,  decode_bfp8(p0 + 0));
                        _mm256_storeu_ps(wd + 8,  decode_bfp8(p0 + 144));
                        _mm256_storeu_ps(wd + 16, decode_bfp8(p0 + 288));
                        _mm256_storeu_ps(wd + 24, decode_bfp8(p0 + 432));
                    }
                }
                // 16-wide AVX-512 conv1d k=4 + fast_silu_avx512 + L2 norm!
                const float * w0 = cwt0 + ch_base;
                const float * w1 = cwt1 + ch_base;
                const float * w2 = cwt2 + ch_base;
                const float * w3 = cwt3 + ch_base;
                for (int dt = 0; dt < dt_lim; ++dt) {
                    const float * x0 = win[dt + 0];
                    const float * x1 = win[dt + 1];
                    const float * x2 = win[dt + 2];
                    const float * x3 = win[dt + 3];
                    for (int d = 0; d < 128; d += 16) {
                        __m512 sum = _mm512_mul_ps(_mm512_loadu_ps(w0 + d), _mm512_load_ps(x0 + d));
                        sum = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + d), _mm512_load_ps(x1 + d), sum);
                        sum = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + d), _mm512_load_ps(x2 + d), sum);
                        sum = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + d), _mm512_load_ps(x3 + d), sum);
                        _mm512_store_ps(h16[dt] + d, fast_silu_avx512(sum));
                    }
                    gdn_l2_norm_128(h16[dt], eps);
                }
                for (int dt = dt_lim; dt < 16; ++dt) std::memset(h16[dt], 0, 128 * sizeof(float));

                // AVX-512 BF16 pack [16, 128] -> [2 rb, 16 nb, 8 r, 8 c] into L1 qk_buf
                uint16_t * dst_part = qk_buf + is_k * 2048;
                for (int rb = 0; rb < 2; ++rb) {
                    for (int r = 0; r < 8; ++r) {
                        f32_to_bf16_row(h16[rb * 8 + r], row_bf, 128);
                        for (int nb = 0; nb < 16; ++nb) {
                            std::memcpy(dst_part + (rb * 16 + nb) * 64 + r * 8, row_bf + nb * 8, 16);
                        }
                    }
                }
            }
            stream_copy_64(qk_dst, reinterpret_cast<const uint8_t *>(qk_buf), qk_chunk_b);
        }

        // 2. Pack V (nc 4..7) + WY headers for all 32 v-heads directly into bo_vb via NT-stores!
        const int dt_lim = std::max(0, std::min(16, M - t0_ch));
        for (int vh = 0; vh < 32; ++vh) {
            const int kh    = vh & 15;
            const int c_col = kh & 7;
            const int p_idx = kh >> 3;
            const int r_hi  = (vh >= 16) ? 2 : 0;

            if (dt_lim > 0) {
                const int ch_base = 4096 + vh * 128;
                const int nc_base = ch_base >> 10;
                const int nw_base = (ch_base & 1023) >> 5;
                for (int dt = -3; dt < 0; ++dt) {
                    const int ti = t0_ch + dt;
                    float * wd = win[dt + 3];
                    if (ti < 0) {
                        std::memcpy(wd, conv_hist.data() + (size_t) (3 + ti) * 8192 + ch_base, 128 * sizeof(float));
                    } else {
                        const size_t r_off = yq.row_off(ti);
                        for (int nw = 0; nw < 4; ++nw) {
                            const uint8_t * p0 = yq.ptr(bo_qkv_y.ptr, 0, nc_base, nw_base + nw, r_off);
                            _mm256_storeu_ps(wd + nw * 32 + 0,  decode_bfp8(p0 + 0));
                            _mm256_storeu_ps(wd + nw * 32 + 8,  decode_bfp8(p0 + 144));
                            _mm256_storeu_ps(wd + nw * 32 + 16, decode_bfp8(p0 + 288));
                            _mm256_storeu_ps(wd + nw * 32 + 24, decode_bfp8(p0 + 432));
                        }
                    }
                }
                for (int nw = 0; nw < 4; ++nw) {
                    const uint8_t * pt = yq.ptr(bo_qkv_y.ptr, 0, nc_base, nw_base + nw, t_off_cur);
                    for (int dt = 0; dt < dt_lim; ++dt) {
                        const uint8_t * p0 = pt + (size_t) (dt >> 3) * 72 + (size_t) (dt & 7) * 9;
                        float * wd = win[dt + 3] + nw * 32;
                        _mm256_storeu_ps(wd + 0,  decode_bfp8(p0 + 0));
                        _mm256_storeu_ps(wd + 8,  decode_bfp8(p0 + 144));
                        _mm256_storeu_ps(wd + 16, decode_bfp8(p0 + 288));
                        _mm256_storeu_ps(wd + 24, decode_bfp8(p0 + 432));
                    }
                }
                const float * w0 = cwt0 + ch_base;
                const float * w1 = cwt1 + ch_base;
                const float * w2 = cwt2 + ch_base;
                const float * w3 = cwt3 + ch_base;
                for (int dt = 0; dt < dt_lim; ++dt) {
                    const float * x0 = win[dt + 0];
                    const float * x1 = win[dt + 1];
                    const float * x2 = win[dt + 2];
                    const float * x3 = win[dt + 3];
                    for (int d = 0; d < 128; d += 16) {
                        __m512 sum = _mm512_mul_ps(_mm512_loadu_ps(w0 + d), _mm512_load_ps(x0 + d));
                        sum = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + d), _mm512_load_ps(x1 + d), sum);
                        sum = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + d), _mm512_load_ps(x2 + d), sum);
                        sum = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + d), _mm512_load_ps(x3 + d), sum);
                        _mm512_store_ps(h16[dt] + d, fast_silu_avx512(sum));
                    }
                }
                for (int dt = dt_lim; dt < 16; ++dt) std::memset(h16[dt], 0, 128 * sizeof(float));
            } else {
                std::memset(h16, 0, sizeof(h16));
            }

            // Build 256-byte WY header for this (vh, ch)
            const float * gc = eng.gdn_g.data()    + (size_t) vh * T_gdn + t0_ch;
            const float * bc = eng.gdn_beta.data() + (size_t) vh * T_gdn + t0_ch;
            float G[16], eG[16];
            float acc = 0.0f;
            for (int i = 0; i < 16; ++i) {
                acc += gc[i];
                G[i] = acc;
                eG[i] = std::exp(acc);
            }
            uint16_t hdr[128] = { 0 };
            for (int i = 0; i < 16; ++i) {
                hdr[0  + i] = f32_to_bf16_u16(eG[i]);
                hdr[16 + i] = f32_to_bf16_u16(bc[i] * eG[i]);
                hdr[32 + i] = f32_to_bf16_u16(bc[i]);
                hdr[48 + i] = f32_to_bf16_u16(std::exp(G[15] - G[i]));
                hdr[64 + i] = f32_to_bf16_u16(G[i] * LOG2E);
            }
            const float eg_last = eG[15];
            const uint16_t egh = f32_to_bf16_u16(eg_last);
            const uint16_t egl = f32_to_bf16_u16(eg_last - bf16_u16_to_f32(egh));
            hdr[80] = egh;
            hdr[81] = egl;

            uint16_t * vdst0 = reinterpret_cast<uint16_t *>(vb_row0);
            uint16_t * vdst1 = reinterpret_cast<uint16_t *>(vb_row1);
            if (dt_lim > 0) {
                for (int rb = 0; rb < 2; ++rb) {
                    for (int r = 0; r < 8; ++r) {
                        f32_to_bf16_row(h16[rb * 8 + r], row_bf, 128);
                        for (int nb = 0; nb < 8; ++nb) {
                            std::memcpy(vdst0 + (rb * 8 + nb) * 64 + r * 8, row_bf + nb * 8, 16);
                            std::memcpy(vdst1 + (rb * 8 + nb) * 64 + r * 8, row_bf + (8 + nb) * 8, 16);
                        }
                    }
                }
            } else {
                std::memset(vb_row0, 0, 2048);
                std::memset(vb_row1, 0, 2048);
            }
            std::memcpy(vb_row0 + 2048, hdr, 256);
            std::memcpy(vb_row1 + 2048, hdr, 256);

            uint8_t * dst_base = bo_vb.ptr + (size_t) c_col * vb_col_b + (size_t) p_idx * vb_pass_b
                               + (size_t) ch * vb_chunk_b + (size_t) r_hi * 2304;
            stream_copy_64(dst_base,        vb_row0, 2304);
            stream_copy_64(dst_base + 2304, vb_row1, 2304);
        }
        }
        _mm_sfence();
    }
    const double t2 = now_ms();
    eng.stats.gdn_prep_ms += (t2 - t1);

    // Step 3: Launch Stateful NPU gdn_wy_v16 ASYNC — overlap Z stash + r_l conv state save behind NPU (11.5 ms free!)
    k_wy.run.set_arg(0, bo_qk.bo);
    k_wy.run.set_arg(1, bo_vb.bo);
    k_wy.run.set_arg(2, bo_si.bo);
    k_wy.run.set_arg(3, bo_go.bo);
    k_wy.run.set_arg(4, bo_so.bo);
    k_wy.run.start();

    // onorm: gdn_onorm (O from bo_go, Z from bo_qkv_y -> w8_out2k A) and w8_out2k run right behind gdn_wy on the
    // NPU queue (mode 1); mode 2 starts them after a host wait instead
    KernelSlot * k_on = onorm ? &eng.kernels.at(on_name) : nullptr;
    auto start_onorm_out = [&]() {
        k_on->run.set_arg(0, bo_go.bo);
        k_on->run.set_arg(1, bo_qkv_y.bo);
        k_on->run.set_arg(2, bo_on_meta.bo);
        k_on->run.set_arg(3, bo_out_a.bo);
        k_on->run.start();
        if (onorm == 2 && k_on->run.wait() != ERT_CMD_STATE_COMPLETED) return false;
        k_out.run.set_arg(0, bo_out_a.bo);
        k_out.run.set_arg(1, lw.w_out2k);
        k_out.run.set_arg(2, bo_out_y.bo);
        k_out.run.start();
        return true;
    };
    if ((onorm == 1 || onorm == 3) && !start_onorm_out()) return false;

    // OVERLAPPED BEHIND NPU gdn_wy_v16:
    //   3a. Stash Z (nc 8..11 -> 4096 dims) from bo_qkv_y (dense_y_big, untouched by gdn_wy!) into eng.z_bf16
    if (!onorm) {
        const int n_ch_live = (M + 15) / 16;
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int ch = 0; ch < n_ch_live; ++ch) {
            const int t0_ch = ch * 16;
            const int dt_lim = std::min(16, M - t0_ch);
            const size_t t_off_cur = yq.tile_off(t0_ch >> 8, (t0_ch >> 6) & 3, (t0_ch >> 4) & 3);
            for (int nc = 8; nc < 12; ++nc) {
                for (int nw = 0; nw < 32; ++nw) {
                    const uint8_t * pt = yq.ptr(bo_qkv_y.ptr, 0, nc, nw, t_off_cur);
                    const int z_col = ((nc - 8) * 32 + nw) * 32;
                    for (int dt = 0; dt < dt_lim; ++dt) {
                        const uint8_t * p0 = pt + (size_t) (dt >> 3) * 72 + (size_t) (dt & 7) * 9;
                        __m512 z0 = _mm512_insertf32x8(_mm512_castps256_ps512(decode_bfp8(p0 +   0)), decode_bfp8(p0 + 144), 1);
                        __m512 z1 = _mm512_insertf32x8(_mm512_castps256_ps512(decode_bfp8(p0 + 288)), decode_bfp8(p0 + 432), 1);
                        uint16_t * zd = eng.z_bf16.data() + (size_t) (t0_ch + dt) * 4096 + z_col;
#ifdef __AVX512BF16__
                        _mm512_storeu_si512((__m512i *) zd, (__m512i) _mm512_cvtne2ps_pbh(z1, z0));
#else
                        alignas(64) float z32[32];
                        _mm512_store_ps(z32, z0);
                        _mm512_store_ps(z32 + 16, z1);
                        f32_to_bf16_row(z32, zd, 32);
#endif
                    }
                }
            }
        }
    }
    //   3b. Save last 3 raw pre-conv columns [M-3, M-2, M-1] into r_l[kv_head]
    {
        std::vector<float> new_chist((size_t) 3 * 8192, 0.0f);
        for (int k = 0; k < 3; ++k) {
            const int src_t = M - 3 + k;
            float * dst = new_chist.data() + (size_t) k * 8192;
            if (src_t < 0) {
                std::memcpy(dst, conv_hist.data() + (size_t) (3 + src_t) * 8192, 8192 * sizeof(float));
            } else {
                const size_t r_off = yq.row_off(src_t);
                for (int nc = 0; nc < 8; ++nc) {
                    for (int nw = 0; nw < 32; ++nw) {
                        const uint8_t * p0 = yq.ptr(bo_qkv_y.ptr, 0, nc, nw, r_off);
                        const int ch0 = (nc * 32 + nw) * 32;
                        _mm256_storeu_ps(dst + ch0 + 0,  decode_bfp8(p0 + 0));
                        _mm256_storeu_ps(dst + ch0 + 8,  decode_bfp8(p0 + 144));
                        _mm256_storeu_ps(dst + ch0 + 16, decode_bfp8(p0 + 288));
                        _mm256_storeu_ps(dst + ch0 + 24, decode_bfp8(p0 + 432));
                    }
                }
            }
        }
        save_conv_hist(r_l, mctx_recr->get_head(), cparams.rs_replay, 3, 8192, new_chist);
    }

    if (k_wy.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    if (!onorm) invalidate_from_device(bo_go.ptr, k_wy.bo_sizes[3], n_threads);
    invalidate_from_device(bo_so.ptr, k_wy.bo_sizes[4], n_threads);
    const double t3 = now_ms();
    eng.stats.gdn_wy_ms += (t3 - t2);
    if (onorm == 2 && !start_onorm_out()) return false;

    // Step 4: Fused unpack(gdn_o) -> per-head RMSNorm(128, ssm_norm) * sigmoid(Z) -> NT-pack w8_out2k A BO (SPLIT_K=2)!
    // (S_final unpack + SDMA write is overlapped behind NPU w8_out2k below!)
    if (!onorm) {
        const size_t tile_bytes = (size_t) 32 * 16 * 9; // 4,608 B
        const size_t a_obj      = (size_t) 4 * tile_bytes;
        const size_t col_stride = (size_t) P * 4 * a_obj;
        const size_t half_bytes = (size_t) 8 * col_stride;
        const size_t o_pass_b   = (size_t) nchunks * 4 * 2048;
        const size_t o_col_b    = 2 * o_pass_b;
        const int n_tiles = P * 16;

        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for schedule(static)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int p     = ti >> 4;
                const int rcore = (ti >> 2) & 3;
                const int rp    = ti & 3;
                const int m_base = p * 256 + rcore * 64 + rp * 16;
                const size_t off_in_col = ((size_t) p * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;

                if (m_base >= M) {
                    for (int ak = 0; ak < 2; ++ak) {
                        uint8_t * ab = bo_out_a.ptr + (size_t) ak * half_bytes;
                        for (int c = 0; c < 8; ++c) {
                            stream_zero_64(ab + (size_t) c * col_stride + off_in_col, tile_bytes);
                        }
                    }
                    continue;
                }
                const int ch = m_base >> 4; // exact 16-token GDN chunk!
                const int r_lim = std::min(16, M - m_base);
                alignas(64) float blk4k[16][4096];

                for (int vh = 0; vh < 32; ++vh) {
                    const int kh    = vh & 15;
                    const int c_col = kh & 7;
                    const int p_idx = kh >> 3;
                    const int r_hi  = (vh >= 16) ? 2 : 0;
                    const uint16_t * o0 = reinterpret_cast<const uint16_t *>(
                        bo_go.ptr + (size_t) c_col * o_col_b + (size_t) p_idx * o_pass_b + (size_t) ch * 8192 + (size_t) (r_hi + 0) * 2048);
                    const uint16_t * o1 = reinterpret_cast<const uint16_t *>(
                        bo_go.ptr + (size_t) c_col * o_col_b + (size_t) p_idx * o_pass_b + (size_t) ch * 8192 + (size_t) (r_hi + 1) * 2048);

                    for (int r = 0; r < r_lim; ++r) {
                        const int rb = r >> 3;
                        const int r8 = r & 7;
                        alignas(64) float h_raw[128], h_norm[128];
                        for (int nb = 0; nb < 8; nb += 2) {
                            __m128i a0 = _mm_loadu_si128((const __m128i *) (o0 + (rb * 8 + nb + 0) * 64 + r8 * 8));
                            __m128i a1 = _mm_loadu_si128((const __m128i *) (o0 + (rb * 8 + nb + 1) * 64 + r8 * 8));
                            __m256i a16 = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
                            _mm512_store_ps(h_raw + nb * 8, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(a16), 16)));

                            __m128i b0 = _mm_loadu_si128((const __m128i *) (o1 + (rb * 8 + nb + 0) * 64 + r8 * 8));
                            __m128i b1 = _mm_loadu_si128((const __m128i *) (o1 + (rb * 8 + nb + 1) * 64 + r8 * 8));
                            __m256i b16 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
                            _mm512_store_ps(h_raw + 64 + nb * 8, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b16), 16)));
                        }
                        rms_norm_row(h_raw, lw.ssm_norm.data(), h_norm, 128, eps);
                        const uint16_t * zv = eng.z_bf16.data() + (size_t) (m_base + r) * 4096 + vh * 128;
                        float * dst_v = blk4k[r] + vh * 128;
                        for (int d = 0; d < 128; d += 16) {
                            __m256i z16 = _mm256_loadu_si256((const __m256i *) (zv + d));
                            __m512 zf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(z16), 16));
                            _mm512_storeu_ps(dst_v + d, _mm512_mul_ps(_mm512_load_ps(h_norm + d), fast_sigmoid_avx512(zf)));
                        }
                    }
                }

                alignas(64) uint8_t tile[4608];
                for (int ak = 0; ak < 2; ++ak) {
                    uint8_t * ab = bo_out_a.ptr + (size_t) ak * half_bytes;
                    for (int c = 0; c < 8; ++c) {
                        if (r_lim < 16) std::memset(tile, 0, tile_bytes);
                        for (int kb = 0; kb < 32; ++kb) {
                            uint8_t * dk = tile + (size_t) kb * 144;
                            const int k0 = ak * 2048 + c * 256 + kb * 8;
                            for (int r = 0; r < r_lim; ++r) {
                                quant_f32_block8(_mm256_loadu_ps(blk4k[r] + k0), dk + r * 9);
                            }
                        }
                        stream_copy_64(ab + (size_t) c * col_stride + off_in_col, tile, tile_bytes);
                    }
                }
            }
            _mm_sfence();
        }
    }

    // Step 5: Launch NPU w8_out2k ASYNC — overlap S_final unpack + SDMA write behind NPU (8.9 ms free!)
    // Defer hc_combine into the FFN run_hc_mix Step 1 (-16 GB res_hc DRAM saved!)
    if (!onorm) {
        k_out.run.set_arg(0, bo_out_a.bo);
        k_out.run.set_arg(1, lw.w_out2k);
        k_out.run.set_arg(2, bo_out_y.bo);
        k_out.run.start();
    }

    // OVERLAPPED BEHIND NPU w8_out2k: Unpack S_final from bo_so -> write to s_l[kv_head] via SDMA!
    {
        static constexpr size_t SO_BLK_B = 2048;
        #pragma omp parallel for collapse(2) num_threads(n_threads) schedule(static)
        for (int c = 0; c < 8; ++c) {
            for (int p = 0; p < 2; ++p) {
                const int kh = p * 8 + c;
                for (int r = 0; r < 4; ++r) {
                    const int vh  = kh + (r >= 2 ? 16 : 0);
                    const int dv0 = (r & 1) ? 64 : 0;
                    float * Sv = eng.gdn_state.data() + (size_t) vh * 128 * 128;
                    uint8_t st_buf[18432];
                    for (int bi = 0; bi < 9; ++bi) {
                        const uint8_t * src = bo_so.ptr + ((((size_t) c * 2 + p) * 10 + bi) * 4 + r) * SO_BLK_B;
                        std::memcpy(st_buf + bi * SO_BLK_B, src, SO_BLK_B);
                    }
                    for (int nb = 0; nb < 8; ++nb) {
                        for (int kb = 0; kb < 16; ++kb) {
                            const uint8_t * bh = st_buf + ((nb * 16 + kb) * 2 + 0) * 72;
                            const uint8_t * bl = bh + 72;
                            for (int v = 0; v < 8; ++v) {
                                __m256 x = _mm256_add_ps(decode_bfp8(bh + v * 9), decode_bfp8(bl + v * 9));
                                _mm256_storeu_ps(Sv + (dv0 + nb * 8 + v) * 128 + kb * 8, x);
                            }
                        }
                    }
                }
            }
        }
        ggml_backend_tensor_set(s_l, eng.gdn_state.data(), (size_t) mctx_recr->get_head() * s_l->nb[1],
                                (size_t) 32 * 128 * 128 * sizeof(float));
    }

    if (k_out.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    if (k_on && k_on->run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_out_y.ptr, k_out.bo_sizes[2], n_threads);
    pending = { COMB_OUT2K, bo_out_y.ptr };
    eng.stats.gdn_out_ms += (now_ms() - t3);
    return true;
}

// -----------------------------------------------------------------------------
// Stage 4: 10 QSA Full-Attention Layers (NPU kvi + q || AVX-512 BF16 Indexer + NPU qsa_fa_v13 + w8_out2k!)
// -----------------------------------------------------------------------------

struct KPoolMeta {
    std::vector<int64_t> k_idxs;        // [M] attention KV cell indices
    std::vector<int64_t> idx_k_idxs;    // [M] indexer raw cell indices
    std::vector<int32_t> pool_cells;    // [n_pool] pooled V-plane perm_rep rows
    std::vector<int32_t> pool_idxs;     // [n_pool * 4] member cells
    std::vector<ggml_fp16_t> pool_mask; // [M * n_pool], only when !is_prefix_contiguous (CPU attention fallback)
    std::vector<int32_t> tail_idxs;     // [M * 3]
    std::vector<int32_t> new_pool_idxs; // [n_new * 4]
    std::vector<int64_t> new_pool_rep;  // [n_new]
    std::vector<int32_t> new_pool_pos;  // [4 * n_new]
    uint32_t n_pool = 0;
    uint32_t n_new  = 0;
    uint32_t n_kv   = 0;
    int32_t  n_past = 0;
    int32_t  n_live = 0; // exact unpadded live token count = n_past + M!
    bool     is_cold_contiguous   = false; // n_past == 0, cells 0..M-1
    bool     is_prefix_contiguous = false; // n_past >= 0, n_live <= 21504, cells 0..n_live-1 contiguous!
};

static void extract_kpool_meta(FullEngine & eng,
                               const llama_memory_hybrid_idx_context * mctx_hyb,
                               const llama_ubatch & ubatch,
                               KPoolMeta & meta) {
    const auto * mctx_attn = mctx_hyb->get_attn();
    const auto * mctx_idx  = mctx_hyb->get_idx();
    const uint32_t M      = ubatch.n_tokens;
    const uint32_t kpool  = 4;
    meta.n_pool = mctx_hyb->get_n_kpool();
    meta.n_new  = mctx_hyb->get_n_kpool_new();
    meta.n_kv   = mctx_idx->get_n_kv();

  auto run_tables = [&](bool with_mask) {
    // Allocate one contiguous host ggml buffer for all temporary index tensors so set_input_kpool checks pass!
    const size_t s_k     = (size_t) M * sizeof(int64_t);
    const size_t s_ik    = (size_t) M * sizeof(int64_t);
    const size_t s_pc    = (size_t) meta.n_pool * sizeof(int32_t);
    const size_t s_pi    = (size_t) kpool * meta.n_pool * sizeof(int32_t);
    const size_t s_ti    = (size_t) (kpool - 1) * M * sizeof(int32_t);
    const size_t s_npi   = (size_t) kpool * meta.n_new * sizeof(int32_t);
    const size_t s_npr   = (size_t) meta.n_new * sizeof(int64_t);
    const size_t s_nppos = (size_t) 4 * meta.n_new * sizeof(int32_t);
    const size_t s_pm    = with_mask ? (size_t) meta.n_pool * M * sizeof(ggml_fp16_t) : 0;
    auto align64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };
    const size_t total = align64(s_k) + align64(s_ik) + align64(s_pc) + align64(s_pi) +
                         align64(s_ti) + align64(s_npi) + align64(s_npr) + align64(s_nppos) + align64(s_pm);

    uint8_t * base = eng.ensure_kpool_host_buf(total);
    size_t off = 0;
    auto mk_tensor = [&](ggml_type ty, int64_t ne0, int64_t ne1, size_t nbytes) {
        ggml_tensor t{};
        t.type   = ty;
        t.buffer = eng.kpool_host_buf;
        t.ne[0]  = ne0; t.ne[1] = ne1; t.ne[2] = 1; t.ne[3] = 1;
        t.nb[0]  = ggml_type_size(ty);
        t.nb[1]  = t.nb[0] * ne0;
        t.nb[2]  = t.nb[1] * ne1;
        t.nb[3]  = t.nb[2];
        t.data   = base + off;
        off += align64(nbytes);
        return t;
    };

    ggml_tensor t_k     = mk_tensor(GGML_TYPE_I64, M, 1, s_k);
    ggml_tensor t_ik    = mk_tensor(GGML_TYPE_I64, M, 1, s_ik);
    ggml_tensor t_pc    = mk_tensor(GGML_TYPE_I32, meta.n_pool, 1, s_pc);
    ggml_tensor t_pi    = mk_tensor(GGML_TYPE_I32, kpool, meta.n_pool, s_pi);
    ggml_tensor t_ti    = mk_tensor(GGML_TYPE_I32, kpool - 1, M, s_ti);
    ggml_tensor t_npi   = mk_tensor(GGML_TYPE_I32, kpool, meta.n_new, s_npi);
    ggml_tensor t_npr   = mk_tensor(GGML_TYPE_I64, meta.n_new, 1, s_npr);
    ggml_tensor t_nppos = mk_tensor(GGML_TYPE_I32, 4 * meta.n_new, 1, s_nppos);
    ggml_tensor t_pm    = mk_tensor(GGML_TYPE_F16, meta.n_pool, M, s_pm);

    mctx_attn->set_input_k_idxs(&t_k, &ubatch);
    mctx_idx->set_input_k_idxs(&t_ik, &ubatch);
    // the NPU path builds its own masks: the n_pool x M F16 pool mask (~0.2 GB at 21K) only for the CPU fallback
    mctx_hyb->set_input_kpool(&t_pc, &t_pi, with_mask ? &t_pm : nullptr, &t_ti, nullptr, &t_npi, &t_npr, &ubatch, &t_nppos);

    meta.k_idxs.assign((int64_t *) t_k.data, (int64_t *) t_k.data + M);
    meta.idx_k_idxs.assign((int64_t *) t_ik.data, (int64_t *) t_ik.data + M);
    meta.pool_cells.assign((int32_t *) t_pc.data, (int32_t *) t_pc.data + meta.n_pool);
    meta.pool_idxs.assign((int32_t *) t_pi.data, (int32_t *) t_pi.data + kpool * meta.n_pool);
    meta.tail_idxs.assign((int32_t *) t_ti.data, (int32_t *) t_ti.data + (size_t) (kpool - 1) * M);
    meta.new_pool_idxs.assign((int32_t *) t_npi.data, (int32_t *) t_npi.data + kpool * meta.n_new);
    meta.new_pool_rep.assign((int64_t *) t_npr.data, (int64_t *) t_npr.data + meta.n_new);
    meta.new_pool_pos.assign((int32_t *) t_nppos.data, (int32_t *) t_nppos.data + 4 * meta.n_new);
    if (with_mask) {
        meta.pool_mask.assign((ggml_fp16_t *) t_pm.data, (ggml_fp16_t *) t_pm.data + (size_t) meta.n_pool * M);
    } else {
        meta.pool_mask.clear();
    }
  };
  run_tables(false);

    // Check if prefix-contiguous: mctx_idx->get_n_kv() is padded up to 256, so use exact k_idxs[0] as n_past!
    meta.n_past = (M > 0) ? (int32_t) meta.k_idxs[0] : 0;
    meta.n_live = meta.n_past + (int32_t) M;
    meta.is_prefix_contiguous = (meta.n_past >= 0 && meta.n_live <= 21504 && meta.n_pool >= (uint32_t) (meta.n_live / 4));
    if (meta.is_prefix_contiguous) {
        for (uint32_t t = 0; t < M; ++t) {
            if (meta.k_idxs[t] != (int64_t) (meta.n_past + (int32_t) t) ||
                meta.idx_k_idxs[t] != (int64_t) (meta.n_past + (int32_t) t)) {
                meta.is_prefix_contiguous = false;
                break;
            }
        }
    }
    if (meta.is_prefix_contiguous) {
        const uint32_t n_pr = (uint32_t) (meta.n_live / 4);
        for (uint32_t p = 0; p < n_pr; ++p) {
            for (uint32_t m = 0; m < 4; ++m) {
                if (meta.pool_idxs[(size_t) p * 4 + m] != (int32_t) (p * 4 + m)) {
                    meta.is_prefix_contiguous = false;
                    break;
                }
            }
            if (!meta.is_prefix_contiguous) break;
        }
    }
    meta.is_cold_contiguous = (meta.is_prefix_contiguous && meta.n_past == 0);
    if (!meta.is_prefix_contiguous) {
        run_tables(true);   // same tables + the pool mask for the CPU attention fallback
    }
}

// Store [M, n_embd_gqa] F32 rows into KV cache tensor at idxs using run-coalesced SDMA transfers!
// Collapses 53,760 per-row hipMemcpy ioctls on padded idx_v_t (500 ms!) down to ~20 bulk transfers (~5 ms)!
static void write_kv_rows(ggml_tensor * kv_t, const float * src_f32, const int64_t * idxs, int M, int n_embd, int n_threads) {
    if (M <= 0) return;
    const ggml_type ty = kv_t->type;
    const size_t row_b = kv_t->nb[1];
    const auto * tr = ggml_get_type_traits(ty);

    std::vector<uint8_t> packed((size_t) M * row_b);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const float * sr = src_f32 + (size_t) t * n_embd;
        uint8_t * dr = packed.data() + (size_t) t * row_b;
        if (ty == GGML_TYPE_F32) {
            std::memcpy(dr, sr, (size_t) n_embd * sizeof(float));
        } else if (ty == GGML_TYPE_F16) {
            f32_to_fp16_row(sr, reinterpret_cast<uint16_t *>(dr), n_embd);
        } else {
            GGML_ASSERT(tr && tr->from_float_ref);
            tr->from_float_ref(sr, dr, n_embd);
        }
    }

    int t = 0;
    while (t < M) {
        int t1 = t + 1;
        while (t1 < M && idxs[t1] == idxs[t] + (t1 - t)) ++t1;
        ggml_backend_tensor_set(kv_t, packed.data() + (size_t) t * row_b,
                                (size_t) idxs[t] * row_b, (size_t) (t1 - t) * row_b);
        t = t1;
    }
}

// QSA K / V / indexer-K from the w8_qsa_kvi output: unpack, K norm + IMRoPE, raw and pooled cache writes
// (idxQ for the indexer only when want_idxq).
static void qsa_kvi_unpack_write(FullEngine & eng, const LayerWeights & lw,
                                 const llama_memory_hybrid_idx * mem_hyb,
                                 const llama_ubatch & ubatch, const KPoolMeta & km, const RopeCache & rope,
                                 int il, int M, int P, float eps, const uint8_t * kvi_y, bool want_idxq,
                                 int n_threads) {
    //   2a. Unpack K, V, idxQ, idxK from w8_qsa_kvi (CH=8, YS=4, NC=2, NW=32) + Norm + IMRoPE!
    const DenseYLayout yk(8, 4, 2, P, 32);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const size_t r_off = yk.row_off(t);
        const int32_t pos = ubatch.pos[t];
        float * kp  = eng.qsa_k_f32.data()    + (size_t) t * 512;
        float * vp  = eng.qsa_v_f32.data()    + (size_t) t * 512;
        float * iqp = eng.qsa_idxq_f32.data() + (size_t) t * 512;
        float * ikp = eng.qsa_idxk_f32.data() + (size_t) t * 128;

        // nc=0, nw=0..15 -> K[512]; nc=0, nw=16..31 -> V[512]
        for (int nw = 0; nw < 16; ++nw) {
            const uint8_t * pk = yk.ptr(kvi_y, 0, 0, nw, r_off);
            const uint8_t * pv = yk.ptr(kvi_y, 0, 0, 16 + nw, r_off);
            for (int c8 = 0; c8 < 4; ++c8) {
                _mm256_storeu_ps(kp + nw * 32 + c8 * 8, decode_bfp8(pk + c8 * 144));
                _mm256_storeu_ps(vp + nw * 32 + c8 * 8, decode_bfp8(pv + c8 * 144));
            }
        }
        // nc=1, nw=0..15 -> idxQ[512]; nc=1, nw=16..19 -> idxK[128]
        for (int nw = 0; nw < (want_idxq ? 16 : 0); ++nw) {
            const uint8_t * pq = yk.ptr(kvi_y, 0, 1, nw, r_off);
            for (int c8 = 0; c8 < 4; ++c8) {
                _mm256_storeu_ps(iqp + nw * 32 + c8 * 8, decode_bfp8(pq + c8 * 144));
            }
        }
        for (int nw = 0; nw < 4; ++nw) {
            const uint8_t * pk = yk.ptr(kvi_y, 0, 1, 16 + nw, r_off);
            for (int c8 = 0; c8 < 4; ++c8) {
                _mm256_storeu_ps(ikp + nw * 32 + c8 * 8, decode_bfp8(pk + c8 * 144));
            }
        }

        // K per-head RMSNorm(256) + IMRoPE
        for (int kh = 0; kh < 2; ++kh) {
            rms_norm_row(kp + kh * 256, lw.attn_k_norm.data(), kp + kh * 256, 256, eps);
            rope.apply_vec(kp + kh * 256, pos);
        }
        // idxQ per-head RMSNorm(128) + IMRoPE + convert to BF16 for AVX-512 scoring
        uint16_t * iq_bf = eng.qsa_idxq_bf16.data() + (size_t) t * 512;
        for (int h = 0; h < (want_idxq ? 4 : 0); ++h) {
            rms_norm_row(iqp + h * 128, lw.idx_q_norm.data(), iqp + h * 128, 128, eps);
            rope.apply_vec(iqp + h * 128, pos);
            f32_to_bf16_row(iqp + h * 128, iq_bf + h * 128, 128);
        }
    }

    //   2b. Write K, V to attention KV cache + raw idxK to Indexer K plane via SDMA!
    ggml_tensor * kv_k = mem_hyb->get_mem_attn()->get_k_storage(il);
    ggml_tensor * kv_v = mem_hyb->get_mem_attn()->get_v_storage(il);
    write_kv_rows(kv_k, eng.qsa_k_f32.data(), km.k_idxs.data(), M, 512, n_threads);
    write_kv_rows(kv_v, eng.qsa_v_f32.data(), km.k_idxs.data(), M, 512, n_threads);

    ggml_tensor * idx_k_t = mem_hyb->get_mem_idx()->get_k_storage(il);
    ggml_tensor * idx_v_t = mem_hyb->get_mem_idx()->get_v_storage(il);
    write_kv_rows(idx_k_t, eng.qsa_idxk_f32.data(), km.idx_k_idxs.data(), M, 128, n_threads);

    //   2c. Pool new_pool_idxs -> mean(4) -> index_k_norm -> IMRoPE(first_member_pos) -> write idx_v_t!
    const int n_new  = (int) km.n_new;
    const int n_kv   = km.is_prefix_contiguous ? km.n_live : (int) km.n_kv;
    const int n_past = km.n_past;
    eng.pooled_new_f32.resize((size_t) n_new * 128);
    auto & pooled_new_f32 = eng.pooled_new_f32;
    if (km.is_cold_contiguous) {
        // Fast path (n_past == 0): all raw idxK live right here in eng.qsa_idxk_f32!
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int p = 0; p < n_new; ++p) {
            float mean[128] = { 0 };
            for (int m = 0; m < 4; ++m) {
                const int c = km.new_pool_idxs[(size_t) p * 4 + m];
                if (c >= 0 && c < M) {
                    const float * rk = eng.qsa_idxk_f32.data() + (size_t) c * 128;
                    for (int d = 0; d < 128; ++d) mean[d] += rk[d] * 0.25f;
                }
            }
            float * dst = pooled_new_f32.data() + (size_t) p * 128;
            rms_norm_row(mean, lw.idx_k_norm.data(), dst, 128, eps);
            rope.apply_vec(dst, km.new_pool_pos[p]);
        }
    } else if (km.is_prefix_contiguous && n_past > 0) {
        // Prefix-contiguous fast path: read ONLY the n_past prefix rows from idx_k_t!
        const size_t row_b = idx_k_t->nb[1];
        std::vector<ggml_fp16_t> pre_raw((size_t) n_past * 128);
        ggml_backend_tensor_get(idx_k_t, pre_raw.data(), 0, (size_t) n_past * row_b);
        std::vector<float> pre_f32((size_t) n_past * 128);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int c = 0; c < n_past; ++c) {
            ggml_fp16_to_fp32_row(pre_raw.data() + (size_t) c * 128, pre_f32.data() + (size_t) c * 128, 128);
        }
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int p = 0; p < n_new; ++p) {
            float mean[128] = { 0 };
            for (int m = 0; m < 4; ++m) {
                const int c = km.new_pool_idxs[(size_t) p * 4 + m];
                const float * rk = nullptr;
                if (c >= 0 && c < n_past)       rk = pre_f32.data() + (size_t) c * 128;
                else if (c >= n_past && c < n_kv) rk = eng.qsa_idxk_f32.data() + (size_t) (c - n_past) * 128;
                if (rk) {
                    for (int d = 0; d < 128; ++d) mean[d] += rk[d] * 0.25f;
                }
            }
            float * dst = pooled_new_f32.data() + (size_t) p * 128;
            rms_norm_row(mean, lw.idx_k_norm.data(), dst, 128, eps);
            rope.apply_vec(dst, km.new_pool_pos[p]);
        }
    } else {
        // General continuation path: read raw idxK rows from idx_k_t (F16)
        const size_t row_b = idx_k_t->nb[1];
        std::vector<ggml_fp16_t> raw_all((size_t) n_kv * 128);
        ggml_backend_tensor_get(idx_k_t, raw_all.data(), 0, (size_t) n_kv * row_b);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int p = 0; p < n_new; ++p) {
            float mean[128] = { 0 };
            float tmp[128];
            for (int m = 0; m < 4; ++m) {
                const int c = km.new_pool_idxs[(size_t) p * 4 + m];
                if (c >= 0 && c < n_kv) {
                    ggml_fp16_to_fp32_row(raw_all.data() + (size_t) c * 128, tmp, 128);
                    for (int d = 0; d < 128; ++d) mean[d] += tmp[d] * 0.25f;
                }
            }
            float * dst = pooled_new_f32.data() + (size_t) p * 128;
            rms_norm_row(mean, lw.idx_k_norm.data(), dst, 128, eps);
            rope.apply_vec(dst, km.new_pool_pos[p]);
        }
    }
    write_kv_rows(idx_v_t, pooled_new_f32.data(), km.new_pool_rep.data(), n_new, 128, n_threads);
}

static bool run_layer_qsa(FullEngine & eng, const LayerWeights & lw,
                          const llama_memory_hybrid_idx * mem_hyb,
                          const llama_ubatch & ubatch,
                          const KPoolMeta & km,
                          const RopeCache & rope,
                          int il, int M, int P, float eps,
                          BoBuf & bo_cur_dense_a, PendingCombine & pending, int n_threads) {
    const std::string p_suf = "_p" + std::to_string(P);
    auto & k_kvi = eng.kernels.at("w8_qsa_kvi" + p_suf);
    auto & k_q   = eng.kernels.at("w8_qsa_q"   + p_suf);
    auto & k_out = eng.kernels.at("w8_out2k"   + p_suf);

    auto & bo_kvi_y = eng.get_bo("qsa_kvi_y",   k_kvi.bo_sizes[2]);
    auto & bo_q_y   = eng.get_bo("dense_y_big", k_q.bo_sizes[2]);
    auto & bo_out_a = eng.get_bo("shared_100a", k_out.bo_sizes[0]);
    auto & bo_out_y = eng.get_bo("out2k_y",     k_out.bo_sizes[2]);

    const double t0 = now_ms();

    // Step 1: Run NPU w8_qsa_kvi (fused K[512]|V[512]|idxQ[512]|idxK[128], ~4.5 ms @ 21.5K!)
    k_kvi.run.set_arg(0, bo_cur_dense_a.bo);
    k_kvi.run.set_arg(1, lw.w_qsa_kvi);
    k_kvi.run.set_arg(2, bo_kvi_y.bo);
    k_kvi.run.start();
    if (k_kvi.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_kvi_y.ptr, k_kvi.bo_sizes[2], n_threads);

    // Step 2: Launch NPU w8_qsa_q ASYNC (~17 ms @ 21.5K) using SAME bo_cur_dense_a!
    k_q.run.set_arg(0, bo_cur_dense_a.bo);
    k_q.run.set_arg(1, lw.w_qsa_q);
    k_q.run.set_arg(2, bo_q_y.bo);
    k_q.run.start();

    // OVERLAPPED ON CPU BEHIND NPU w8_qsa_q:
    const double t_unp0 = now_ms();
    qsa_kvi_unpack_write(eng, lw, mem_hyb, ubatch, km, rope, il, M, P, eps, bo_kvi_y.ptr, true, n_threads);
    ggml_tensor * kv_k    = mem_hyb->get_mem_attn()->get_k_storage(il);
    ggml_tensor * kv_v    = mem_hyb->get_mem_attn()->get_v_storage(il);
    ggml_tensor * idx_v_t = mem_hyb->get_mem_idx()->get_v_storage(il);
    const int n_new  = (int) km.n_new;
    const int n_kv   = km.is_prefix_contiguous ? km.n_live : (int) km.n_kv;
    const int n_past = km.n_past;
    auto & pooled_new_f32 = eng.pooled_new_f32;
    const double t_kvp0 = now_ms();
    eng.stats.qsa_kvi_unpack_ms += (t_kvp0 - t_unp0);

    //   2d. For ANY prefix-contiguous batch (n_past >= 0, n_live <= 21504): NT-pack bo_kv + top-512 QSA pool_keep!
    int nhex = 0;
    const char * fa_nm = select_qsa_kernel(n_kv, nhex);
    const int T_fa     = 96 * nhex;
    const int n_pools_real = n_kv / 4;
    const int n_pool_words = (T_fa / 4 + 63) / 64;
    auto & pool_keep_bits = eng.pool_keep_bits;

    if (km.is_prefix_contiguous) {
        auto & k_fa  = eng.kernels.at(fa_nm);
        auto & bo_kv = eng.get_bo("qsa_kv", k_fa.bo_sizes[0]);
        const int NTILES = 6 * nhex;
        const size_t kv_head_b = (size_t) NTILES * 9216;

        // If n_past > 0, download ONLY the n_past prefix KV rows (parallel FP16->FP32!)
        std::vector<float> prefix_k, prefix_v;
        if (n_past > 0) {
            const size_t kv_k_rb = kv_k->nb[1];
            const size_t kv_v_rb = kv_v->nb[1];
            std::vector<uint8_t> raw_pk((size_t) n_past * kv_k_rb);
            std::vector<uint8_t> raw_pv((size_t) n_past * kv_v_rb);
            ggml_backend_tensor_get(kv_k, raw_pk.data(), 0, raw_pk.size());
            ggml_backend_tensor_get(kv_v, raw_pv.data(), 0, raw_pv.size());
            prefix_k.resize((size_t) n_past * 512);
            prefix_v.resize((size_t) n_past * 512);
            const auto * tr_k = ggml_get_type_traits(kv_k->type);
            const auto * tr_v = ggml_get_type_traits(kv_v->type);
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int c = 0; c < n_past; ++c) {
                if (kv_k->type == GGML_TYPE_F32) std::memcpy(prefix_k.data() + (size_t) c * 512, raw_pk.data() + (size_t) c * kv_k_rb, 512 * 4);
                else if (kv_k->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *)(raw_pk.data() + (size_t) c * kv_k_rb), prefix_k.data() + (size_t) c * 512, 512);
                else tr_k->to_float(raw_pk.data() + (size_t) c * kv_k_rb, prefix_k.data() + (size_t) c * 512, 512);

                if (kv_v->type == GGML_TYPE_F32) std::memcpy(prefix_v.data() + (size_t) c * 512, raw_pv.data() + (size_t) c * kv_v_rb, 512 * 4);
                else if (kv_v->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *)(raw_pv.data() + (size_t) c * kv_v_rb), prefix_v.data() + (size_t) c * 512, 512);
                else tr_v->to_float(raw_pv.data() + (size_t) c * kv_v_rb, prefix_v.data() + (size_t) c * 512, 512);
            }
        }

        // Pack K and V [0..n_kv-1] into bo_kv via 64B NT-stores + per-thread _mm_sfence()!
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for collapse(2) schedule(static)
            for (int kh = 0; kh < 2; ++kh) {
                for (int tb = 0; tb < NTILES; ++tb) {
                    uint8_t * tile_dst = bo_kv.ptr + (size_t) kh * kv_head_b + (size_t) tb * 9216;
                    const int t_base = tb * 16;
                    if (t_base >= n_kv) {
                        stream_zero_64(tile_dst, 9216);
                        continue;
                    }
                    alignas(64) uint8_t kv_tile[9216];
                    uint8_t * kt = kv_tile;
                    uint8_t * vt = kv_tile + 4608;
                    for (int pb = 0; pb < 2; ++pb) {
                        for (int kb = 0; kb < 32; ++kb) {
                            uint8_t * dst = kt + (kb * 2 + pb) * 72;
                            for (int r = 0; r < 8; ++r) {
                                const int ti = t_base + pb * 8 + r;
                                if (ti < n_kv) {
                                    const float * kr = (ti < n_past)
                                        ? (prefix_k.data() + (size_t) ti * 512 + kh * 256 + kb * 8)
                                        : (eng.qsa_k_f32.data() + (size_t) (ti - n_past) * 512 + kh * 256 + kb * 8);
                                    quant_f32_block8(_mm256_loadu_ps(kr), dst + r * 9);
                                } else {
                                    std::memset(dst + r * 9, 0, 9);
                                }
                            }
                        }
                        for (int nb = 0; nb < 32; ++nb) {
                            uint8_t * dst = vt + (nb * 2 + pb) * 72;
                            alignas(32) float tr8[8][8];
                            for (int r = 0; r < 8; ++r) {
                                const int ti = t_base + pb * 8 + r;
                                if (ti < n_kv) {
                                    const float * vr = (ti < n_past)
                                        ? (prefix_v.data() + (size_t) ti * 512 + kh * 256 + nb * 8)
                                        : (eng.qsa_v_f32.data() + (size_t) (ti - n_past) * 512 + kh * 256 + nb * 8);
                                    for (int d = 0; d < 8; ++d) tr8[d][r] = vr[d];
                                } else {
                                    for (int d = 0; d < 8; ++d) tr8[d][r] = 0.0f;
                                }
                            }
                            for (int d = 0; d < 8; ++d) {
                                quant_f32_block8(_mm256_load_ps(tr8[d]), dst + d * 9);
                            }
                        }
                    }
                    stream_copy_64(tile_dst, kv_tile, 9216);
                }
            }
            _mm_sfence();
        }
        const double t_idx0 = now_ms();
        eng.stats.qsa_kv_pack_ms += (t_idx0 - t_kvp0);

        // QSA top-512 pool selection for n_kv > 2048 using Zen 5 AVX-512 BF16 vdpbf16ps + bit-exact 1024-bin Radix-Histogram!
        if (n_kv > 2048) {
            eng.qsa_pk_bf16.resize((size_t) n_pools_real * 128);
            const int n_old = n_past / 4;
            if (n_old > 0) {
                const size_t idx_v_rb = idx_v_t->nb[1];
                bool pc_contig = true;
                for (int p = 1; p < n_old; ++p) {
                    if (km.pool_cells[p] != km.pool_cells[0] + p) { pc_contig = false; break; }
                }
                std::vector<ggml_fp16_t> old_pk((size_t) n_old * 128);
                if (pc_contig) {
                    ggml_backend_tensor_get(idx_v_t, old_pk.data(), (size_t) km.pool_cells[0] * idx_v_rb, (size_t) n_old * idx_v_rb);
                } else {
                    for (int p = 0; p < n_old; ++p) {
                        ggml_backend_tensor_get(idx_v_t, old_pk.data() + (size_t) p * 128, (size_t) km.pool_cells[p] * idx_v_rb, idx_v_rb);
                    }
                }
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int p = 0; p < n_old; ++p) {
                    float tmp[128];
                    ggml_fp16_to_fp32_row(old_pk.data() + (size_t) p * 128, tmp, 128);
                    f32_to_bf16_row(tmp, eng.qsa_pk_bf16.data() + (size_t) p * 128, 128);
                }
            }
            bool new_in_order = (n_pools_real - n_old <= n_new);
            if (new_in_order) {
                for (int p = n_old; p < n_pools_real; ++p) {
                    if (km.new_pool_idxs[(size_t) (p - n_old) * 4] != p * 4) {
                        new_in_order = false;
                        break;
                    }
                }
            }
            if (new_in_order) {
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int p = n_old; p < n_pools_real; ++p) {
                    f32_to_bf16_row(pooled_new_f32.data() + (size_t) (p - n_old) * 128, eng.qsa_pk_bf16.data() + (size_t) p * 128, 128);
                }
            } else {
                const size_t idx_v_rb = idx_v_t->nb[1];
                std::vector<ggml_fp16_t> rem_pk((size_t) (n_pools_real - n_old) * 128);
                for (int p = n_old; p < n_pools_real; ++p) {
                    ggml_backend_tensor_get(idx_v_t, rem_pk.data() + (size_t) (p - n_old) * 128, (size_t) km.pool_cells[p] * idx_v_rb, idx_v_rb);
                }
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int p = n_old; p < n_pools_real; ++p) {
                    float tmp[128];
                    ggml_fp16_to_fp32_row(rem_pk.data() + (size_t) (p - n_old) * 128, tmp, 128);
                    f32_to_bf16_row(tmp, eng.qsa_pk_bf16.data() + (size_t) p * 128, 128);
                }
            }

            pool_keep_bits.assign((size_t) M * n_pool_words, 0ULL);
            double top_acc_ms = 0.0;
            const bool do_prof = get_cfg().profile;
            // 4-Query x 256-Pool L2-blocked AVX-512 BF16 Indexer + Bit-Exact 2048-Bin Fine Radix-Histogram Top-512!
            auto score_to_bin = [](uint32_t u) -> uint32_t {
                if (u <= 0x3C000000u) return 0u;
                const uint32_t b = (u - 0x3C000000u) >> 16;
                return (b < 2047u) ? b : 2047u;
            };
            #pragma omp parallel num_threads(n_threads) reduction(+:top_acc_ms)
            {
                std::vector<uint32_t> u_sc[4];
                for (int r = 0; r < 4; ++r) u_sc[r].resize((size_t) n_pools_real);
                std::vector<std::pair<uint32_t, int>> cand;
                cand.reserve(256);
                alignas(64) uint16_t hist[4][2048];

                #pragma omp for schedule(dynamic, 4)
                for (int q0 = 0; q0 < M; q0 += 4) {
                    const int mr = std::min(4, M - q0);
                    const int nv_last = (n_past + q0 + mr) / 4;

                    if (nv_last <= 512) {
                        for (int r = 0; r < mr; ++r) {
                            const int q = q0 + r;
                            const int g = n_past + q;
                            uint64_t * bits = pool_keep_bits.data() + (size_t) q * n_pool_words;
                            const int nv = (g + 1) / 4;
                            if ((g + 1) % 4 != 0) {
                                const int own = g / 4;
                                bits[own >> 6] |= (1ULL << (own & 63));
                            }
                            for (int p = 0; p < nv; ++p) bits[p >> 6] |= (1ULL << (p & 63));
                        }
                        continue;
                    }

                    int active_r[4], active_nv[4], n_act = 0;
                    for (int r = 0; r < mr; ++r) {
                        const int q = q0 + r;
                        const int g = n_past + q;
                        uint64_t * bits = pool_keep_bits.data() + (size_t) q * n_pool_words;
                        const int nv = (g + 1) / 4;
                        if ((g + 1) % 4 != 0) {
                            const int own = g / 4;
                            bits[own >> 6] |= (1ULL << (own & 63));
                        }
                        if (nv <= 512) {
                            for (int p = 0; p < nv; ++p) bits[p >> 6] |= (1ULL << (p & 63));
                        } else {
                            active_r[n_act] = r;
                            active_nv[n_act] = nv;
                            std::memset(hist[n_act], 0, sizeof(hist[0]));
                            n_act++;
                        }
                    }
                    if (n_act == 0) continue;

                    const int nv_max = active_nv[n_act - 1];
                    const uint16_t * qptrs[4];
                    for (int a = 0; a < 4; ++a) {
                        const int q_idx = q0 + active_r[std::min(a, n_act - 1)];
                        qptrs[a] = eng.qsa_idxq_bf16.data() + (size_t) q_idx * 512;
                    }

#ifdef __AVX512BF16__
                    static constexpr int PB = 256;
                    alignas(64) float sc4[PB][4];
                    const __m128 vzero = _mm_setzero_ps();
                    auto sum512_to_128 = [](__m512 v) -> __m128 {
                        __m256 t = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
                        return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
                    };

                    for (int p0 = 0; p0 < nv_max; p0 += PB) {
                        const int plen = std::min(PB, nv_max - p0);
                        std::memset(sc4, 0, (size_t) plen * 4 * sizeof(float));
                        for (int h = 0; h < 4; ++h) {
                            const int hoff = h * 128;
                            const __m512bh q0_0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[0] + hoff +  0));
                            const __m512bh q0_1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[0] + hoff + 32));
                            const __m512bh q0_2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[0] + hoff + 64));
                            const __m512bh q0_3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[0] + hoff + 96));
                            const __m512bh q1_0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[1] + hoff +  0));
                            const __m512bh q1_1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[1] + hoff + 32));
                            const __m512bh q1_2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[1] + hoff + 64));
                            const __m512bh q1_3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[1] + hoff + 96));
                            const __m512bh q2_0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[2] + hoff +  0));
                            const __m512bh q2_1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[2] + hoff + 32));
                            const __m512bh q2_2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[2] + hoff + 64));
                            const __m512bh q2_3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[2] + hoff + 96));
                            const __m512bh q3_0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[3] + hoff +  0));
                            const __m512bh q3_1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[3] + hoff + 32));
                            const __m512bh q3_2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[3] + hoff + 64));
                            const __m512bh q3_3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (qptrs[3] + hoff + 96));

                            const uint16_t * pk_base = eng.qsa_pk_bf16.data() + (size_t) p0 * 128;
                            for (int dp = 0; dp < plen; ++dp) {
                                const uint16_t * pk = pk_base + (size_t) dp * 128;
                                const __m512bh k0 = (__m512bh) _mm512_loadu_si512((const __m512i *) (pk +  0));
                                const __m512bh k1 = (__m512bh) _mm512_loadu_si512((const __m512i *) (pk + 32));
                                const __m512bh k2 = (__m512bh) _mm512_loadu_si512((const __m512i *) (pk + 64));
                                const __m512bh k3 = (__m512bh) _mm512_loadu_si512((const __m512i *) (pk + 96));
                                __m512 a0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k0), q0_1, k1), q0_2, k2), q0_3, k3);
                                __m512 a1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k0), q1_1, k1), q1_2, k2), q1_3, k3);
                                __m512 a2 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q2_0, k0), q2_1, k1), q2_2, k2), q2_3, k3);
                                __m512 a3 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q3_0, k0), q3_1, k1), q3_2, k2), q3_3, k3);
                                __m128 u0 = sum512_to_128(a0);
                                __m128 u1 = sum512_to_128(a1);
                                __m128 u2 = sum512_to_128(a2);
                                __m128 u3 = sum512_to_128(a3);
                                _MM_TRANSPOSE4_PS(u0, u1, u2, u3);
                                __m128 dots = _mm_add_ps(_mm_add_ps(u0, u1), _mm_add_ps(u2, u3));
                                __m128 rel  = _mm_max_ps(dots, vzero);
                                _mm_store_ps(sc4[dp], _mm_add_ps(_mm_load_ps(sc4[dp]), rel));
                            }
                        }
                        for (int a = 0; a < n_act; ++a) {
                            const int lim = std::min(plen, active_nv[a] - p0);
                            uint32_t * udst = u_sc[a].data() + p0;
                            uint16_t * ha   = hist[a];
                            for (int dp = 0; dp < lim; ++dp) {
                                uint32_t u;
                                std::memcpy(&u, &sc4[dp][a], 4);
                                udst[dp] = u;
                                ha[score_to_bin(u)]++;
                            }
                        }
                    }
#else
                    for (int a = 0; a < n_act; ++a) {
                        const uint16_t * qh = qptrs[a];
                        uint32_t * udst = u_sc[a].data();
                        uint16_t * ha   = hist[a];
                        for (int p = 0; p < active_nv[a]; ++p) {
                            const uint16_t * pk = eng.qsa_pk_bf16.data() + (size_t) p * 128;
                            float s = std::max(0.0f, dot_bf16_avx512(qh +   0, pk, 128))
                                    + std::max(0.0f, dot_bf16_avx512(qh + 128, pk, 128))
                                    + std::max(0.0f, dot_bf16_avx512(qh + 256, pk, 128))
                                    + std::max(0.0f, dot_bf16_avx512(qh + 384, pk, 128));
                            uint32_t u;
                            std::memcpy(&u, &s, 4);
                            udst[p] = u;
                            ha[score_to_bin(u)]++;
                        }
                    }
#endif
                    const double tt0 = do_prof ? now_ms() : 0.0;
                    for (int a = 0; a < n_act; ++a) {
                        const int nv = active_nv[a];
                        const uint16_t * ha = hist[a];
                        int cnt = 0;
                        int b_thr = 2047;
                        for (int b = 2047; b >= 0; --b) {
                            cnt += ha[b];
                            if (cnt >= 512) {
                                b_thr = b;
                                break;
                            }
                        }
                        const int n_above = cnt - ha[b_thr];
                        const int need    = 512 - n_above;
                        uint64_t * bits = pool_keep_bits.data() + (size_t) (q0 + active_r[a]) * n_pool_words;
                        const uint32_t * us = u_sc[a].data();
                        cand.clear();
                        const uint32_t thr_lo = (b_thr == 0) ? 0u : (0x3C000000u + ((uint32_t) b_thr << 16));
                        const uint32_t thr_hi = (b_thr == 2047) ? 0xFFFFFFFFu : (0x3C000000u + (((uint32_t) b_thr + 1u) << 16));
                        for (int p = 0; p < nv; ++p) {
                            const uint32_t u = us[p];
                            if (u >= thr_hi) {
                                bits[p >> 6] |= (1ULL << (p & 63));
                            } else if (u >= thr_lo) {
                                cand.push_back({ u, p });
                            }
                        }
                        if ((int) cand.size() > need) {
                            std::nth_element(cand.begin(), cand.begin() + need, cand.end(),
                                             [](const auto & x, const auto & y) {
                                                 return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
                                             });
                        }
                        const int lim_k = std::min(need, (int) cand.size());
                        for (int k = 0; k < lim_k; ++k) {
                            const int pid = cand[k].second;
                            bits[pid >> 6] |= (1ULL << (pid & 63));
                        }
                    }
                    if (do_prof) top_acc_ms += (now_ms() - tt0);
                }
            }
            eng.stats.qsa_idx_ms += (now_ms() - t_idx0);
            if (do_prof) eng.stats.qsa_idx_top_ms += (top_acc_ms / (double) n_threads);
        }
    }

    // Step 3: Wait for NPU w8_qsa_q!
    if (k_q.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_q_y.ptr, k_q.bo_sizes[2], n_threads);
    const double t1 = now_ms();
    eng.stats.qsa_kvi_q_ms += (t1 - t0);

    // Step 4: Unpack Q [M, 16, 256] + gate [M, 4096] BF16, apply attn_q_norm + IMRoPE.
    // The NPU FA path (prefix-contiguous) skips this: Q is decoded, normed and roped inside the hex pack, and the gate
    // is unpacked while the FA runs (only the FA output step reads it).
    const DenseYLayout yq(8, 4, 8, P, 32);
    const bool fused_q = km.is_prefix_contiguous && eng.qsa_fused_cur != 0;
    auto unpack_gate = [&]() {
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            const size_t r_off = yq.row_off(t);
            uint16_t * grow = eng.z_bf16.data() + (size_t) t * 4096;
            alignas(32) float g32[32];
            for (int qh = 0; qh < 16; ++qh) {
                const int nc  = qh >> 1;
                const int nw0 = (qh & 1) * 16;
                for (int nw = 0; nw < 8; ++nw) {
                    const uint8_t * pg = yq.ptr(bo_q_y.ptr, 0, nc, nw0 + 8 + nw, r_off);
                    for (int c8 = 0; c8 < 4; ++c8) _mm256_store_ps(g32 + c8 * 8, decode_bfp8(pg + c8 * 144));
                    f32_to_bf16_row(g32, grow + qh * 256 + nw * 32, 32);
                }
            }
        }
    };
    #pragma omp parallel for num_threads(n_threads) schedule(static) if (!fused_q)
    for (int t = 0; t < (fused_q ? 0 : M); ++t) {
        const size_t r_off = yq.row_off(t);
        const int32_t pos = ubatch.pos[t];
        float * qrow    = eng.qsa_q_f32.data() + (size_t) t * 4096;
        uint16_t * grow = eng.z_bf16.data()    + (size_t) t * 4096;
        alignas(32) float g32[32];
        for (int qh = 0; qh < 16; ++qh) {
            const int nc  = qh >> 1;
            const int nw0 = (qh & 1) * 16;
            float * qp = qrow + qh * 256;
            uint16_t * gp = grow + qh * 256;
            for (int nw = 0; nw < 8; ++nw) {
                const uint8_t * pq = yq.ptr(bo_q_y.ptr, 0, nc, nw0 + nw, r_off);
                const uint8_t * pg = yq.ptr(bo_q_y.ptr, 0, nc, nw0 + 8 + nw, r_off);
                for (int c8 = 0; c8 < 4; ++c8) {
                    _mm256_storeu_ps(qp + nw * 32 + c8 * 8, decode_bfp8(pq + c8 * 144));
                    _mm256_store_ps(g32 + c8 * 8, decode_bfp8(pg + c8 * 144));
                }
                f32_to_bf16_row(g32, gp + nw * 32, 32);
            }
            rms_norm_row(qp, lw.attn_q_norm.data(), qp, 256, eps);
            rope.apply_vec(qp, pos);
        }
    }

    // Step 5: Attention (100% NPU qsa_fa_v13_sparse for ANY n_past >= 0 with n_kv <= 21504 & contiguous!)
    if (km.is_prefix_contiguous) {
        auto & k_fa  = eng.kernels.at(fa_nm);
        auto & bo_kv = eng.get_bo("qsa_kv",      k_fa.bo_sizes[0]);
        auto & bo_qm = eng.get_bo("shared_254",  k_fa.bo_sizes[1]);
        auto & bo_fo = eng.get_bo("shared_198b", k_fa.bo_sizes[2]);

        const int QM_CHUNKS = 72 * nhex + (nhex * (nhex + 1)) / 2;
        const size_t qm_col_b = (size_t) QM_CHUNKS * 4 * 192;
        const float q_scale = LOG2E / 16.0f; // LOG2E / sqrt(256)
        const __m256 vqs = _mm256_set1_ps(q_scale);
        const bool is_dense = (n_kv <= 2048);

        // NT-Pack Q + per-6-tile sparse masks into bo_qm using 16-entry nibble LUT + per-thread _mm_sfence()!
        static constexpr uint32_t NIB_TO_U32[16] = {
            0x00000000u, 0x00000001u, 0x00000100u, 0x00000101u,
            0x00010000u, 0x00010001u, 0x00010100u, 0x00010101u,
            0x01000000u, 0x01000001u, 0x01000100u, 0x01000101u,
            0x01010000u, 0x01010001u, 0x01010100u, 0x01010101u,
        };
        const bool prof_masks = get_cfg().profile;
        uint64_t flg0_c = 0, flg1_c = 0, flg2_c = 0, p1_c = 0, p2_c = 0, p3_c = 0;
        #pragma omp parallel num_threads(n_threads) reduction(+:flg0_c,flg1_c,flg2_c,p1_c,p2_c,p3_c)
        {
            #pragma omp for schedule(dynamic, 2)
            for (int q_idx = 0; q_idx < nhex; ++q_idx) {
                const int ch_off = 72 * q_idx + (q_idx * (q_idx + 1)) / 2;
                const int ng = q_idx + 1;
                const int q_hex_start = 96 * q_idx;
                const int q_hex_end   = q_hex_start + 96;

                if (q_hex_end <= n_past || q_hex_start >= n_kv) {
                    const size_t total_hex_b = (size_t) (72 + ng) * 4 * 192;
                    for (int c = 0; c < 8; ++c) {
                        stream_zero_64(bo_qm.ptr + (size_t) c * qm_col_b + (size_t) ch_off * 4 * 192, total_hex_b);
                    }
                    continue;
                }

                // 5a. Pack Q_HEX (72 chunks of 192 B = 13,824 B) via NT-stores!
                alignas(64) uint8_t qhex[13824];
                for (int c = 0; c < 8; ++c) {
                    uint8_t * col_base = bo_qm.ptr + (size_t) c * qm_col_b;
                    for (int r = 0; r < 4; ++r) {
                        const int qh  = 2 * c + (r >> 1);
                        const int par = r & 1;
                        const int qb_base = 12 * q_idx + par;
                        if (fused_q) {
                            // decode -> attn_q_norm -> RoPE -> scale -> BFP16, same arithmetic as Step 4 + the pack
                            const int nc  = qh >> 1;
                            const int nw0 = (qh & 1) * 16;
                            alignas(64) float qv[256];
                            for (int pair = 0; pair < 3; ++pair) {
                                for (int ab = 0; ab < 2; ++ab) {
                                    const int qb = qb_base + 4 * pair + 2 * ab;
                                    for (int rr = 0; rr < 8; ++rr) {
                                        const int tg = qb * 8 + rr;
                                        uint8_t * d0 = qhex + ((size_t) pair * 64 + ab) * 72 + rr * 9;
                                        if (tg < n_past || tg >= n_kv) {
                                            for (int kb = 0; kb < 32; ++kb) std::memset(d0 + (size_t) kb * 144, 0, 9);
                                            continue;
                                        }
                                        const int t = tg - n_past;
                                        const size_t r_off = yq.row_off(t);
                                        for (int nw = 0; nw < 8; ++nw) {
                                            const uint8_t * pq = yq.ptr(bo_q_y.ptr, 0, nc, nw0 + nw, r_off);
                                            for (int c8 = 0; c8 < 4; ++c8) {
                                                _mm256_store_ps(qv + nw * 32 + c8 * 8, decode_bfp8(pq + c8 * 144));
                                            }
                                        }
                                        rms_norm_row(qv, lw.attn_q_norm.data(), qv, 256, eps);
                                        rope.apply_vec(qv, ubatch.pos[t]);
                                        for (int kb = 0; kb < 32; ++kb) {
                                            quant_f32_block8(_mm256_mul_ps(_mm256_load_ps(qv + kb * 8), vqs), d0 + (size_t) kb * 144);
                                        }
                                    }
                                }
                            }
                        }
                        for (int pair = 0; pair < 3 && !fused_q; ++pair) {
                            const int qbA = qb_base + 4 * pair;
                            const int qbB = qb_base + 4 * pair + 2;
                            for (int kb = 0; kb < 32; ++kb) {
                                uint8_t * dA = qhex + ((pair * 32 + kb) * 2 + 0) * 72;
                                uint8_t * dB = dA + 72;
                                for (int rr = 0; rr < 8; ++rr) {
                                    const int tA = qbA * 8 + rr;
                                    const int tB = qbB * 8 + rr;
                                    if (tA >= n_past && tA < n_kv) {
                                        quant_f32_block8(_mm256_mul_ps(_mm256_loadu_ps(eng.qsa_q_f32.data() + (size_t) (tA - n_past) * 4096 + qh * 256 + kb * 8), vqs), dA + rr * 9);
                                    } else {
                                        std::memset(dA + rr * 9, 0, 9);
                                    }
                                    if (tB >= n_past && tB < n_kv) {
                                        quant_f32_block8(_mm256_mul_ps(_mm256_loadu_ps(eng.qsa_q_f32.data() + (size_t) (tB - n_past) * 4096 + qh * 256 + kb * 8), vqs), dB + rr * 9);
                                    } else {
                                        std::memset(dB + rr * 9, 0, 9);
                                    }
                                }
                            }
                        }
                        for (int ci = 0; ci < 72; ++ci) {
                            stream_copy_64(col_base + ((size_t) (ch_off + ci) * 4 + r) * 192, qhex + ci * 192, 192);
                        }
                    }
                }

                // 5b. Pack (q_idx + 1) mask chunks of 6 tiles x 32 B using branchless nibble LUT!
                static constexpr int slot_offs[6] = { 0, 2, 4, 6, 8, 10 };
                alignas(64) uint32_t m_buf[2][48];
                for (int g = 0; g < ng; ++g) {
                    for (int par = 0; par < 2; ++par) {
                        const int qb_base = 12 * q_idx + par;
                        for (int dt = 0; dt < 6; ++dt) {
                            const int tb = g * 6 + dt;
                            uint32_t * row = m_buf[par] + dt * 8;
                            row[7] = 0u;
                            if (tb * 16 >= n_kv) {
                                std::memset(row, 0, 32);
                            } else if (is_dense) {
                                const bool diag = (tb >= 6 * q_idx);
                                for (int s = 0; s < 6; ++s) row[s] = 0xFFFFFFFFu;
                                row[6] = diag ? 2u : 1u;
                            } else {
                                const int w_idx = tb >> 4;
                                const int w_sh  = (tb & 15) * 4;
                                uint32_t or_all  = 0u;
                                uint32_t and_all = (tb < 6 * q_idx) ? 0xFFFFFFFFu : 0u;
                                for (int s = 0; s < 6; ++s) {
                                    const int qb = qb_base + slot_offs[s];
                                    uint32_t m32 = 0u;
                                    const int qg0 = qb * 8;
                                    if (qg0 >= n_past && qg0 + 8 <= n_kv) {
                                        const uint64_t * b0 = pool_keep_bits.data() + (size_t) (qg0 - n_past) * n_pool_words + w_idx;
                                        for (int r8 = 0; r8 < 8; ++r8) {
                                            const uint32_t nib = (uint32_t) ((b0[(size_t) r8 * n_pool_words] >> w_sh) & 0xFu);
                                            m32 |= NIB_TO_U32[nib] << r8;
                                        }
                                    } else {
                                        for (int r8 = 0; r8 < 8; ++r8) {
                                            const int qg = qg0 + r8;
                                            if (qg < n_past || qg >= n_kv) continue;
                                            const uint64_t w = pool_keep_bits[(size_t) (qg - n_past) * n_pool_words + w_idx];
                                            m32 |= NIB_TO_U32[(uint32_t) ((w >> w_sh) & 0xFu)] << r8;
                                        }
                                    }
                                    row[s] = m32;
                                    or_all  |= m32;
                                    and_all &= m32;
                                }
                                row[6] = (or_all == 0u) ? 0u : ((and_all == 0xFFFFFFFFu) ? 1u : 2u);
                            }
                            if (prof_masks && par == 0) {
                                const uint32_t fl = row[6];
                                if (fl == 0u) flg0_c++;
                                else if (fl == 1u) flg1_c++;
                                else {
                                    flg2_c++;
                                    const int np = ((row[0] | row[1]) != 0u) + ((row[2] | row[3]) != 0u) + ((row[4] | row[5]) != 0u);
                                    if (np == 1) p1_c++;
                                    else if (np == 2) p2_c++;
                                    else if (np == 3) p3_c++;
                                }
                            }
                        }
                    }
                    const uint8_t * m0 = reinterpret_cast<const uint8_t *>(m_buf[0]);
                    const uint8_t * m1 = reinterpret_cast<const uint8_t *>(m_buf[1]);
                    for (int c = 0; c < 8; ++c) {
                        uint8_t * dst = bo_qm.ptr + (size_t) c * qm_col_b + (size_t) (ch_off + 72 + g) * 4 * 192;
                        stream_copy_64(dst + 0 * 192, m0, 192);
                        stream_copy_64(dst + 1 * 192, m1, 192);
                        stream_copy_64(dst + 2 * 192, m0, 192);
                        stream_copy_64(dst + 3 * 192, m1, 192);
                    }
                }
            }
            _mm_sfence();
        }
        if (prof_masks) {
            eng.stats.qsa_flg_cnt[0] += flg0_c;
            eng.stats.qsa_flg_cnt[1] += flg1_c;
            eng.stats.qsa_flg_cnt[2] += flg2_c;
            eng.stats.qsa_pair_cnt[1] += p1_c;
            eng.stats.qsa_pair_cnt[2] += p2_c;
            eng.stats.qsa_pair_cnt[3] += p3_c;
        }
        const double t_p = now_ms();
        eng.stats.qsa_fa_pack_ms += (t_p - t1);

        // Run NPU qsa_fa_v13_sparse!
        k_fa.run.set_arg(0, bo_kv.bo);
        k_fa.run.set_arg(1, bo_qm.bo);
        k_fa.run.set_arg(2, bo_fo.bo);
        k_fa.run.start();
        if (fused_q) unpack_gate();   // CPU is idle while the FA runs
        if (k_fa.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
        invalidate_from_device(bo_fo.ptr, k_fa.bo_sizes[2], n_threads);

        const double t2 = now_ms();
        eng.stats.qsa_fa_npu_ms += (t2 - t_p);
        eng.stats.qsa_fa_ms     += (t2 - t1);

        // Unpack qsa_fa_v13 O at global row (n_past + t) * 16-wide AVX-512 sigmoid(gate) -> NT-pack w8_out2k A BO!
        const uint16_t * o_u16 = reinterpret_cast<const uint16_t *>(bo_fo.ptr);
        const size_t o_hex_e = (size_t) 6 * 2 * 4 * 1024;
        const size_t o_col_e = (size_t) nhex * o_hex_e;
        const size_t tile_bytes = (size_t) 32 * 16 * 9;
        const size_t a_obj      = (size_t) 4 * tile_bytes;
        const size_t col_stride = (size_t) P * 4 * a_obj;
        const size_t half_bytes = (size_t) 8 * col_stride;
        const int n_tiles = P * 16;

        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for schedule(static)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int p     = ti >> 4;
                const int rcore = (ti >> 2) & 3;
                const int rp    = ti & 3;
                const int m_base = p * 256 + rcore * 64 + rp * 16;
                const size_t off_in_col = ((size_t) p * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;

                if (m_base >= M) {
                    for (int ak = 0; ak < 2; ++ak) {
                        uint8_t * ab = bo_out_a.ptr + (size_t) ak * half_bytes;
                        for (int c = 0; c < 8; ++c) {
                            stream_zero_64(ab + (size_t) c * col_stride + off_in_col, tile_bytes);
                        }
                    }
                    continue;
                }
                const int r_lim = std::min(16, M - m_base);
                alignas(64) float blk4k[16][4096];
                for (int r = 0; r < r_lim; ++r) {
                    const int t  = m_base + r;
                    const int tg = n_past + t;
                    const int qb = tg >> 3;
                    const int r8 = tg & 7;
                    const int q_idx = qb / 12;
                    const int rem12 = qb % 12;
                    const int par   = rem12 & 1;
                    const int k_idx = rem12 >> 1;
                    const uint16_t * grow = eng.z_bf16.data() + (size_t) t * 4096;
                    for (int qh = 0; qh < 16; ++qh) {
                        const int c = qh >> 1;
                        const int row_id = (qh & 1) * 2 + par;
                        float * dst_h = blk4k[r] + qh * 256;
                        const uint16_t * gh = grow + qh * 256;
                        for (int hlf = 0; hlf < 2; ++hlf) {
                            const uint16_t * src = o_u16 + (size_t) c * o_col_e + (size_t) q_idx * o_hex_e
                                                 + (size_t) ((k_idx * 2 + hlf) * 4 + row_id) * 1024;
                            for (int nb = 0; nb < 16; nb += 2) {
                                const int d0 = hlf * 128 + nb * 8;
                                __m128i s0 = _mm_loadu_si128((const __m128i *) (src + (nb + 0) * 64 + r8 * 8));
                                __m128i s1 = _mm_loadu_si128((const __m128i *) (src + (nb + 1) * 64 + r8 * 8));
                                __m256i s16 = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
                                __m512 ov = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(s16), 16));
                                __m256i g16 = _mm256_loadu_si256((const __m256i *) (gh + d0));
                                __m512 gv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(g16), 16));
                                _mm512_storeu_ps(dst_h + d0, _mm512_mul_ps(ov, fast_sigmoid_avx512(gv)));
                            }
                        }
                    }
                }
                alignas(64) uint8_t tile[4608];
                for (int ak = 0; ak < 2; ++ak) {
                    uint8_t * ab = bo_out_a.ptr + (size_t) ak * half_bytes;
                    for (int c = 0; c < 8; ++c) {
                        if (r_lim < 16) std::memset(tile, 0, tile_bytes);
                        for (int kb = 0; kb < 32; ++kb) {
                            uint8_t * dk = tile + (size_t) kb * 144;
                            const int k0 = ak * 2048 + c * 256 + kb * 8;
                            for (int r = 0; r < r_lim; ++r) {
                                quant_f32_block8(_mm256_loadu_ps(blk4k[r] + k0), dk + r * 9);
                            }
                        }
                        stream_copy_64(ab + (size_t) c * col_stride + off_in_col, tile, tile_bytes);
                    }
                }
            }
            _mm_sfence();
        }
        eng.stats.qsa_fa_unpack_ms += (now_ms() - t2);
    } else {
        // Continuation path (n_past > 0): 100% Zen 5 16T AVX-512 BF16 sparse QSA (top_k=2048, 0% GPU shaders!)
        // Read K, V from KV cache and pooled indexer K from idx_v_t
        const int n_kv = (int) km.n_kv;
        const int n_pool = (int) km.n_pool;
        const size_t kv_k_rb = kv_k->nb[1];
        const size_t kv_v_rb = kv_v->nb[1];
        std::vector<uint8_t> raw_k((size_t) n_kv * kv_k_rb);
        std::vector<uint8_t> raw_v((size_t) n_kv * kv_v_rb);
        ggml_backend_tensor_get(kv_k, raw_k.data(), 0, raw_k.size());
        ggml_backend_tensor_get(kv_v, raw_v.data(), 0, raw_v.size());

        std::vector<float> all_k((size_t) n_kv * 512);
        std::vector<float> all_v((size_t) n_kv * 512);
        const auto * tr_k = ggml_get_type_traits(kv_k->type);
        const auto * tr_v = ggml_get_type_traits(kv_v->type);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int c = 0; c < n_kv; ++c) {
            if (kv_k->type == GGML_TYPE_F32) std::memcpy(all_k.data() + (size_t) c * 512, raw_k.data() + (size_t) c * kv_k_rb, 512 * 4);
            else if (kv_k->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *)(raw_k.data() + (size_t) c * kv_k_rb), all_k.data() + (size_t) c * 512, 512);
            else tr_k->to_float(raw_k.data() + (size_t) c * kv_k_rb, all_k.data() + (size_t) c * 512, 512);

            if (kv_v->type == GGML_TYPE_F32) std::memcpy(all_v.data() + (size_t) c * 512, raw_v.data() + (size_t) c * kv_v_rb, 512 * 4);
            else if (kv_v->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *)(raw_v.data() + (size_t) c * kv_v_rb), all_v.data() + (size_t) c * 512, 512);
            else tr_v->to_float(raw_v.data() + (size_t) c * kv_v_rb, all_v.data() + (size_t) c * 512, 512);
        }

        // Gather pooled indexer keys at km.pool_cells -> BF16 [n_pool, 128]
        const size_t idx_v_rb = idx_v_t->nb[1];
        const int64_t total_idx_rows = idx_v_t->ne[1] * idx_v_t->ne[2];
        std::vector<ggml_fp16_t> idx_v_all((size_t) total_idx_rows * 128);
        ggml_backend_tensor_get(idx_v_t, idx_v_all.data(), 0, (size_t) total_idx_rows * idx_v_rb);

        std::vector<uint16_t> pk_bf16((size_t) n_pool * 128);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int p = 0; p < n_pool; ++p) {
            float tmp[128];
            ggml_fp16_to_fp32_row(idx_v_all.data() + (size_t) km.pool_cells[p] * 128, tmp, 128);
            f32_to_bf16_row(tmp, pk_bf16.data() + (size_t) p * 128, 128);
        }

        std::vector<float> attn_gated((size_t) M * 4096);
        const float kq_scale = 1.0f / 16.0f;

        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 8)
        for (int q = 0; q < M; ++q) {
            // Find visible pools from km.pool_mask[q * n_pool + p] == 0.0f
            std::vector<std::pair<float, int>> sc;
            sc.reserve(n_pool);
            const ggml_fp16_t * pm = km.pool_mask.data() + (size_t) q * n_pool;
            const uint16_t * qh0 = eng.qsa_idxq_bf16.data() + (size_t) q * 512;
            for (int p = 0; p < n_pool; ++p) {
                if (ggml_fp16_to_fp32(pm[p]) > -1e10f) {
                    const uint16_t * pk = pk_bf16.data() + (size_t) p * 128;
                    float s = std::max(0.0f, dot_bf16_avx512(qh0 +   0, pk, 128))
                            + std::max(0.0f, dot_bf16_avx512(qh0 + 128, pk, 128))
                            + std::max(0.0f, dot_bf16_avx512(qh0 + 256, pk, 128))
                            + std::max(0.0f, dot_bf16_avx512(qh0 + 384, pk, 128));
                    sc.push_back({ s, p });
                }
            }
            if (sc.size() > 512) {
                std::nth_element(sc.begin(), sc.begin() + 512, sc.end(),
                                 [](const auto & a, const auto & b) {
                                     return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                 });
                sc.resize(512);
            }
            std::vector<int32_t> cells;
            cells.reserve(sc.size() * 4 + 3);
            for (const auto & pr : sc) {
                const int p = pr.second;
                for (int m = 0; m < 4; ++m) {
                    int32_t c = km.pool_idxs[(size_t) p * 4 + m];
                    if (c >= 0 && c < n_kv) cells.push_back(c);
                }
            }
            for (int k = 0; k < 3; ++k) {
                int32_t c = km.tail_idxs[(size_t) q * 3 + k];
                if (c >= 0 && c < n_kv) cells.push_back(c);
            }

            const float * qr = eng.qsa_q_f32.data() + (size_t) q * 4096;
            const uint16_t * gr = eng.z_bf16.data() + (size_t) q * 4096;
            float * out_q = attn_gated.data() + (size_t) q * 4096;
            std::vector<float> logits(cells.size());

            for (int qh = 0; qh < 16; ++qh) {
                const int kh = qh >> 3;
                const float * qv = qr + qh * 256;
                float mx = -1e30f;
                for (size_t ci = 0; ci < cells.size(); ++ci) {
                    const float * kv = all_k.data() + (size_t) cells[ci] * 512 + kh * 256;
                    __m512 dp = _mm512_setzero_ps();
                    for (int d = 0; d < 256; d += 16) dp = _mm512_fmadd_ps(_mm512_loadu_ps(qv + d), _mm512_loadu_ps(kv + d), dp);
                    float s = _mm512_reduce_add_ps(dp) * kq_scale;
                    logits[ci] = s;
                    if (s > mx) mx = s;
                }
                float lsum = 0.0f;
                alignas(64) float acc[256] = { 0 };
                for (size_t ci = 0; ci < cells.size(); ++ci) {
                    float w = std::exp(logits[ci] - mx);
                    lsum += w;
                    const __m512 vw = _mm512_set1_ps(w);
                    const float * vv = all_v.data() + (size_t) cells[ci] * 512 + kh * 256;
                    for (int d = 0; d < 256; d += 16) {
                        _mm512_store_ps(acc + d, _mm512_fmadd_ps(_mm512_loadu_ps(vv + d), vw, _mm512_load_ps(acc + d)));
                    }
                }
                const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
                float * dst_h = out_q + qh * 256;
                const uint16_t * gh = gr + qh * 256;
                for (int d = 0; d < 256; ++d) {
                    dst_h[d] = acc[d] * inv_l * fast_sigmoid(bf16_u16_to_f32(gh[d]));
                }
            }
        }
        const double t2 = now_ms();
        eng.stats.qsa_fa_ms += (t2 - t1);

        // Pack attn_gated into w8_out2k A BO (SPLIT_K=2, 100% NT-stored -> zero bo.sync!)
        const size_t half_bytes = k_out.bo_sizes[0] / 2;
        pack_dense_a_f32(attn_gated.data(), M, 4096,    0, P, 32, 8, bo_out_a.ptr,              n_threads);
        pack_dense_a_f32(attn_gated.data(), M, 4096, 2048, P, 32, 8, bo_out_a.ptr + half_bytes, n_threads);
    }

    // Step 6: Run NPU w8_out2k -> defer hc_combine into FFN run_hc_mix Step 1!
    const double t3 = now_ms();
    k_out.run.set_arg(0, bo_out_a.bo);
    k_out.run.set_arg(1, lw.w_out2k);
    k_out.run.set_arg(2, bo_out_y.bo);
    k_out.run.start();
    if (k_out.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_out_y.ptr, k_out.bo_sizes[2], n_threads);
    pending = { COMB_OUT2K, bo_out_y.ptr };
    eng.stats.qsa_out_ms += (now_ms() - t3);
    return true;
}

// -----------------------------------------------------------------------------
// Stage 5: 40 FFN Layers (Shared Expert W8 + Stage C Dynamic Capacity-Bucketed Pure-NPU MoE W4!)
// -----------------------------------------------------------------------------

// Router logits + shared-expert gate from w8_shexp_rtr_gu (V19 ELF) for this call?
static bool use_npu_router(const FullEngine & eng, const LayerWeights & lw, int P) {
    int on = get_cfg().rtr_npu;
    if (const char * ctl = std::getenv("LLAMA_XDNA_RTR_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int a = 0;
            if (std::fscanf(cf, "%d", &a) == 1) on = a;
            std::fclose(cf);
        }
    }
    return (on == 2 || (on == 1 && P == 84)) && lw.has_shexp_rtr && eng.kernels.count("w8_shexp_rtr_gu_p" + std::to_string(P));
}

static bool run_layer_ffn(FullEngine & eng, const LayerWeights & lw,
                          const llama_hparams & hp,
                          int M, int P,
                          BoBuf & bo_cur_dense_a,
                          bool defer_combine, PendingCombine & pending,
                          int n_threads,
                          float * final_f32_out = nullptr) {
    const double t0 = now_ms();
    const std::string p_suf = "_p" + std::to_string(P);
    const bool rtr = use_npu_router(eng, lw, P);
    auto & k_sgu = eng.kernels.at((rtr ? "w8_shexp_rtr_gu" : "w8_shexp_gu") + p_suf);
    auto & k_sdn = eng.kernels.at("w8_shexp_dn" + p_suf);

    auto & bo_sgu_y = eng.get_bo(rtr ? "shexp_rtr_y" : "shexp_gu_y", k_sgu.bo_sizes[2]);
    auto & bo_sdn_a = eng.get_bo("shared_100a", k_sdn.bo_sizes[0]);
    auto & bo_sdn_y = eng.get_bo("out2k_y",     k_sdn.bo_sizes[2]);

    // Step 1: Launch NPU w8_shexp_gu ASYNC!
    k_sgu.run.set_arg(0, bo_cur_dense_a.bo);
    k_sgu.run.set_arg(1, rtr ? lw.w_shexp_rtr_gu : lw.w_shexp_gu);
    k_sgu.run.set_arg(2, bo_sgu_y.bo);
    k_sgu.run.start();

    bool sgu_ready = false;
    eng.shexp_gate.resize((size_t) M);
    eng.rtr_logits.resize((size_t) M * N_EXP);
    if (rtr) {
        // Router logits (objects 32..39) and shared-expert gate (object 40, row 0) come from the GEMM output.
        if (k_sgu.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
        invalidate_from_device(bo_sgu_y.ptr, k_sgu.bo_sizes[2], n_threads);
        sgu_ready = true;
        const DenseYLayout yr(8, 4, 1, P, 42);
        const int n_cand = get_cfg().rtr_rescore;
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            const size_t ro = yr.row_off(t);
            float * lg = eng.rtr_logits.data() + (size_t) t * N_EXP;
            for (int j = 0; j < 8; ++j) {
                const uint8_t * pr = yr.ptr(bo_sgu_y.ptr, 0, 0, 32 + j, ro);
                _mm512_storeu_ps(lg + j * 32 +  0, decode_bfp8_16(pr +   0, pr + 144));
                _mm512_storeu_ps(lg + j * 32 + 16, decode_bfp8_16(pr + 288, pr + 432));
            }
            if (n_cand > 0) {
                const uint16_t * xr = eng.cur_bf16.data() + (size_t) t * D_MODEL;
                int idx[N_EXP];
                for (int e = 0; e < N_EXP; ++e) idx[e] = e;
                if (n_cand < N_EXP) {
                    std::nth_element(idx, idx + n_cand - 1, idx + N_EXP, [&](int a, int b) { return lg[a] > lg[b]; });
                }
                for (int c = 0; c < n_cand; ++c) {
                    lg[idx[c]] = dot_bf16_avx512(xr, lw.router_bf16.data() + (size_t) idx[c] * D_MODEL, D_MODEL);
                }
                eng.shexp_gate[t] = fast_sigmoid(dot_bf16_avx512(xr, lw.shexp_gate_w_bf16.data(), D_MODEL));
            } else {
                const uint8_t * pg = yr.ptr(bo_sgu_y.ptr, 0, 0, 40, ro);
                eng.shexp_gate[t] = fast_sigmoid((float) (int8_t) pg[1] * BFP_EXP_LUT[pg[0]]);
            }
        }
        static const bool rtr_check = std::getenv("LLAMA_XDNA_RTR_CHECK") != nullptr;
        if (rtr_check) {
            // Router logits + gate on the CPU as well: top-8 set agreement, logit error, gate error
            std::vector<float> ref((size_t) M * N_EXP);
            gemm_bf16_avx512(eng.cur_bf16.data(), lw.router_bf16.data(), ref.data(), M, N_EXP, D_MODEL, n_threads);
            double sxy = 0, sxx = 0, syy = 0, gerr = 0, gmax = 0;
            long same = 0, flips_tok = 0;
            for (int t = 0; t < M; ++t) {
                const float * a = eng.rtr_logits.data() + (size_t) t * N_EXP;
                const float * b = ref.data() + (size_t) t * N_EXP;
                int ia[N_EXP], ib[N_EXP];
                for (int e = 0; e < N_EXP; ++e) { ia[e] = e; ib[e] = e; sxy += (double) a[e] * b[e]; sxx += (double) a[e] * a[e]; syy += (double) b[e] * b[e]; }
                std::partial_sort(ia, ia + TOP_K, ia + N_EXP, [&](int x, int y) { return a[x] > a[y] || (a[x] == a[y] && x < y); });
                std::partial_sort(ib, ib + TOP_K, ib + N_EXP, [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); });
                int c = 0;
                for (int i = 0; i < TOP_K; ++i) for (int j = 0; j < TOP_K; ++j) c += ia[i] == ib[j];
                same += c;
                flips_tok += c < TOP_K;
                const float g_ref = fast_sigmoid(dot_bf16_avx512(eng.cur_bf16.data() + (size_t) t * D_MODEL,
                                                                 lw.shexp_gate_w_bf16.data(), D_MODEL));
                const double ge = std::fabs((double) g_ref - eng.shexp_gate[t]);
                gerr += ge; gmax = std::max(gmax, ge);
            }
            std::fprintf(stderr, "[RTR-CHECK] M=%d il=%d logit_cos=%.6f top8_same=%.4f tok_flip=%.4f gate_err=%.5f max=%.5f\n",
                         M, lw.il, sxy / std::sqrt(sxx * syy + 1e-30), (double) same / ((double) M * TOP_K),
                         (double) flips_tok / M, gerr / M, gmax);
        }
    } else {
        // OVERLAPPED ON CPU BEHIND NPU w8_shexp_gu:
        //   1a. Shared expert sigmoid gate via AVX-512 BF16 dot (ZERO cur_f32 needed!)
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            eng.shexp_gate[t] = fast_sigmoid(dot_bf16_avx512(
                eng.cur_bf16.data() + (size_t) t * D_MODEL, lw.shexp_gate_w_bf16.data(), D_MODEL));
        }
        //   1b. Router GEMM [M, 2048] @ [256, 2048]^T via Zen 5 AVX-512 BF16 + Softmax + Top-8 + Renorm!
        gemm_bf16_avx512(eng.cur_bf16.data(), lw.router_bf16.data(), eng.rtr_logits.data(), M, N_EXP, D_MODEL, n_threads);
    }
    const double t_rtr = now_ms();
    eng.stats.ffn_rtr_ms += t_rtr - t0;
    eng.rtr_npu_cur = rtr ? 1 : 0;

    eng.top_ids.resize((size_t) M * TOP_K);
    eng.top_ws.resize((size_t) M * TOP_K);
    auto & top_ids = eng.top_ids;
    auto & top_ws  = eng.top_ws;
    const float w_scale = (hp.expert_weights_scale != 0.0f && hp.expert_weights_scale != 1.0f) ? hp.expert_weights_scale : 1.0f;
    const float w_eps   = hp.expert_weights_norm_eps;

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const float * lg = eng.rtr_logits.data() + (size_t) t * N_EXP;
        __m512 vmx = _mm512_loadu_ps(lg);
        for (int e = 16; e < N_EXP; e += 16) vmx = _mm512_max_ps(vmx, _mm512_loadu_ps(lg + e));
        const __m512 vmx_b = _mm512_set1_ps(_mm512_reduce_max_ps(vmx));
        alignas(64) float probs[N_EXP];
        __m512 vsum = _mm512_setzero_ps();
        for (int e = 0; e < N_EXP; e += 16) {
            __m512 p = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(lg + e), vmx_b));
            _mm512_store_ps(probs + e, p);
            vsum = _mm512_add_ps(vsum, p);
        }
        const __m512 vinv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(vsum));
        for (int e = 0; e < N_EXP; e += 16) {
            _mm512_store_ps(probs + e, _mm512_mul_ps(_mm512_load_ps(probs + e), vinv));
        }

        // Top-8 selection (exact descending value, tie-break smaller index)
        int32_t best_e[TOP_K];
        float   best_v[TOP_K];
        for (int k = 0; k < TOP_K; ++k) { best_e[k] = -1; best_v[k] = -1.0f; }
        for (int e = 0; e < N_EXP; ++e) {
            float v = probs[e];
            if (v > best_v[TOP_K - 1]) {
                int pos = TOP_K - 1;
                while (pos > 0 && v > best_v[pos - 1]) {
                    best_v[pos] = best_v[pos - 1];
                    best_e[pos] = best_e[pos - 1];
                    --pos;
                }
                best_v[pos] = v;
                best_e[pos] = e;
            }
        }
        float ws = 0.0f;
        for (int k = 0; k < TOP_K; ++k) ws += best_v[k];
        const float denom = (w_eps > 0.0f) ? (ws + w_eps) : std::max(ws, 6.103515625e-5f);
        const float inv_w = w_scale / denom;
        for (int k = 0; k < TOP_K; ++k) {
            top_ids[(size_t) t * TOP_K + k] = best_e[k];
            top_ws[(size_t) t * TOP_K + k]  = best_v[k] * inv_w;
        }
    }

    const double t_top = now_ms();
    eng.stats.ffn_top_ms += t_top - t_rtr;
    const auto & mcfg = get_cfg();
    int moe_sched = mcfg.moe_sched;
    int moe_plan  = mcfg.moe_plan;
    if (const char * ctl = std::getenv("LLAMA_XDNA_MOE_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int a = 0, b = 0;
            if (std::fscanf(cf, "%d %d", &a, &b) == 2) { moe_sched = a; moe_plan = b; }
            std::fclose(cf);
        }
    }
    if (mcfg.moe_route_uniform) {
        // Timing experiment: perfectly balanced routing (every expert gets M*8/256 tokens).
        for (int t = 0; t < M; ++t) {
            for (int k = 0; k < TOP_K; ++k) {
                top_ids[(size_t) t * TOP_K + k] = (int32_t) (((size_t) t * TOP_K + k) % N_EXP);
                top_ws[(size_t) t * TOP_K + k]  = 1.0f / TOP_K;
            }
        }
    }

    //   1c. (x_bfp_scratch was ALREADY populated directly inside FFN run_hc_mix Step 5 — ZERO redundant quant!)

    //   1d. 16-thread parallel counting-sort per-expert token lists & plan Stage C Dynamic Capacity Buckets!
    eng.flat_toks.resize((size_t) M * TOP_K);
    eng.flat_slot.resize((size_t) M * TOP_K);
    auto & flat_toks = eng.flat_toks;
    auto & flat_slot = eng.flat_slot;
    const int n_thr_cs = std::min(n_threads, 16);
    uint32_t lcnt[16][N_EXP];
    std::memset(lcnt, 0, sizeof(lcnt));
    #pragma omp parallel num_threads(n_thr_cs)
    {
        const int tid = omp_get_thread_num();
        const int t0 = (M * tid) / n_thr_cs;
        const int t1 = (M * (tid + 1)) / n_thr_cs;
        uint32_t * lc = lcnt[tid];
        for (int t = t0; t < t1; ++t) {
            const int32_t * ids = top_ids.data() + (size_t) t * TOP_K;
            for (int k = 0; k < TOP_K; ++k) lc[ids[k]]++;
        }
    }
    uint32_t exp_cnt[N_EXP] = { 0 };
    uint32_t exp_off[N_EXP + 1];
    exp_off[0] = 0;
    uint32_t lcur[16][N_EXP];
    for (int e = 0; e < N_EXP; ++e) {
        uint32_t acc = exp_off[e];
        for (int tid = 0; tid < n_thr_cs; ++tid) {
            lcur[tid][e] = acc;
            acc += lcnt[tid][e];
        }
        exp_cnt[e] = acc - exp_off[e];
        exp_off[e + 1] = acc;
    }
    #pragma omp parallel num_threads(n_thr_cs)
    {
        const int tid = omp_get_thread_num();
        const int t0 = (M * tid) / n_thr_cs;
        const int t1 = (M * (tid + 1)) / n_thr_cs;
        uint32_t * lc = lcur[tid];
        for (int t = t0; t < t1; ++t) {
            const int32_t * ids = top_ids.data() + (size_t) t * TOP_K;
            const int32_t sbase = t * TOP_K;
            for (int k = 0; k < TOP_K; ++k) {
                const uint32_t pos = lc[ids[k]]++;
                flat_toks[pos] = t;
                flat_slot[pos] = sbase + k;
            }
        }
    }

    struct ExpChunk {
        int exp_id;
        size_t off;
        size_t len;
    };
    std::vector<ExpChunk> pool;
    pool.reserve(300);
    for (int e = 0; e < N_EXP; ++e) {
        const size_t n = exp_cnt[e];
        for (size_t off = 0; off < n; off += 2560) {
            pool.push_back({ e, exp_off[e] + off, std::min<size_t>(2560, n - off) });
        }
    }
    std::sort(pool.begin(), pool.end(), [](const ExpChunk & a, const ExpChunk & b) { return a.len > b.len; });

    // Planner 2: tier table (must match the kernels in the merged ELF) + measured NPU cost per launch [ms].
    struct TierDef { int NC, P, RP, idx; const char * gu; const char * dn; };
    static const TierDef k_tiers[] = {
        { 8, 8, 10, 0, "moe_gu_b8_rp10_p8",  "moe_dn_b8_rp10_p8"  },
        { 16, 6, 10, 1, "moe_gu_b16_rp10_p6", "moe_dn_b16_rp10_p6" },
        { 16, 4, 10, 2, "moe_gu_b16_rp10_p4", "moe_dn_b16_rp10_p4" },
        { 32, 3, 10, 3, "moe_gu_b32_rp10_p3", "moe_dn_b32_rp10_p3" },
        { 64, 2, 10, 4, "moe_gu_b64_rp10_p2", "moe_dn_b64_rp10_p2" },
        { 32, 2, 10, 5, "moe_gu_b32_rp10_p2", "moe_dn_b32_rp10_p2" },
        { 64, 1, 10, 6, "moe_gu_b64_rp10_p1", "moe_dn_b64_rp10_p1" },
        { 64, 1, 4,  7, "moe_gu_b64_rp4",     "moe_dn_b64_rp4"     },
        { 16, 1, 4,  8, "moe_gu_b16_rp4",     "moe_dn_b16_rp4"     },
        { 64, 1, 2,  9, "moe_gu_b64_rp2",     "moe_dn_b64_rp2"     },
    };
    constexpr int N_TIER = (int) (sizeof(k_tiers) / sizeof(k_tiers[0]));
    // NPU model fitted on silicon (GU + DN launch, incl. output invalidate): fixed + NC x max(compute, weight stream)
    auto tier_cost = [](const TierDef & t) {
        const double cap = (double) t.P * 32.0 * t.RP;
        const double cgu = cap * 0.11416e-3, cdn = cap * 0.05479e-3;
        const double gu  = 0.576 + t.NC * std::max(cgu, 0.0189 + 0.38 * cgu);
        const double dn  = 0.548 + t.NC * std::max(cdn + 0.00375, 0.0094 + 0.43 * cdn);
        const double inv = 0.0135 + 0.0387 + (double) t.NC * cap * (4.753e-6 + 1.0389e-5);
        return gu + dn + inv;
    };
    std::vector<int> plan_tiers;  // planner 2/3 output: tier per bucket, in DP order
    if (moe_plan >= 2) {
        double tc[N_TIER];
        for (int t = 0; t < N_TIER; ++t) tc[t] = tier_cost(k_tiers[t]);
        double best_cost = 1e30;
        std::vector<ExpChunk> best_pool;
        for (const size_t X : { (size_t) 640, (size_t) 960, (size_t) 1920, (size_t) 2560 }) {
            std::vector<ExpChunk> items;
            items.reserve(600);
            for (int e = 0; e < N_EXP; ++e) {
                size_t n = exp_cnt[e], off = exp_off[e];
                while (n > X) { items.push_back({ e, off, X }); off += X; n -= X; }
                if (n > 0) items.push_back({ e, off, n });
            }
            std::stable_sort(items.begin(), items.end(), [](const ExpChunk & a, const ExpChunk & b) { return a.len > b.len; });
            const int n_it = (int) items.size();
            std::vector<double> f(n_it + 1, 1e30);
            std::vector<int> ch(n_it + 1, -1);
            f[n_it] = 0.0;
            for (int i = n_it - 1; i >= 0; --i) {
                for (int t = 0; t < N_TIER; ++t) {
                    const size_t cap = (size_t) k_tiers[t].P * 32 * k_tiers[t].RP;
                    if (items[i].len > cap) continue;
                    const int j = std::min(n_it, i + k_tiers[t].NC);
                    if (tc[t] + f[j] < f[i]) { f[i] = tc[t] + f[j]; ch[i] = t; }
                }
            }
            if (n_it == 0 || f[0] >= best_cost) continue;
            best_cost = f[0];
            best_pool = std::move(items);
            plan_tiers.clear();
            for (int i = 0; i < n_it; i = std::min(n_it, i + k_tiers[ch[i]].NC)) plan_tiers.push_back(ch[i]);
        }
        pool = std::move(best_pool);
    }

    struct MoeBucket {
        int NC, P_b, RP, cap;
        int tier;
        KernelSlot * k_gu;
        KernelSlot * k_dn;
        int nj;
        int exps[64];
        int exp_lens[64];
        size_t ga_sz, gw_sz, gy_sz;
        size_t da_sz, dw_sz, dy_sz;
        std::vector<int32_t> tidx;
        std::vector<int32_t> tslots;
    };
    std::vector<MoeBucket> buckets;
    buckets.reserve(16);

    auto emit_bucket = [&](int NC_b, int P_b, int RP_b, int tier_idx, const char * kgu_nm, const char * kdn_nm) {
        eng.stats.moe_tier_cnt[tier_idx]++;
        const int cap_b = P_b * 32 * RP_b;
        const int nj = (int) std::min<size_t>((size_t) NC_b, pool.size());
        MoeBucket mb{};
        mb.NC = NC_b; mb.P_b = P_b; mb.RP = RP_b; mb.cap = cap_b; mb.tier = tier_idx;
        mb.k_gu = &eng.kernels.at(kgu_nm);
        mb.k_dn = &eng.kernels.at(kdn_nm);
        mb.nj = nj;
        std::memset(mb.exp_lens, 0, sizeof(mb.exp_lens));
        mb.ga_sz = mb.k_gu->bo_sizes[0];
        mb.gw_sz = mb.k_gu->bo_sizes[1];
        mb.gy_sz = mb.k_gu->bo_sizes[2];
        mb.da_sz = mb.k_dn->bo_sizes[0];
        mb.dw_sz = mb.k_dn->bo_sizes[1];
        mb.dy_sz = mb.k_dn->bo_sizes[2];
        mb.tidx.assign((size_t) NC_b * cap_b, -1);
        mb.tslots.assign((size_t) NC_b * cap_b, -1);

        for (int j = 0; j < nj; ++j) {
            const auto & ck = pool[j];
            mb.exps[j] = ck.exp_id;
            mb.exp_lens[j] = (int) ck.len;
            std::memcpy(mb.tidx.data()   + (size_t) j * cap_b, flat_toks.data() + ck.off, ck.len * sizeof(int32_t));
            std::memcpy(mb.tslots.data() + (size_t) j * cap_b, flat_slot.data() + ck.off, ck.len * sizeof(int32_t));
        }
        buckets.push_back(std::move(mb));
        pool.erase(pool.begin(), pool.begin() + nj);
    };

    auto split_pool_at = [&](size_t limit) {
        bool did = false;
        std::vector<ExpChunk> nxt;
        nxt.reserve(pool.size() + 16);
        for (const auto & c : pool) {
            if (c.len > limit) {
                for (size_t o = 0; o < c.len; o += limit) {
                    nxt.push_back({ c.exp_id, c.off + o, std::min(limit, c.len - o) });
                }
                did = true;
            } else {
                nxt.push_back(c);
            }
        }
        pool.swap(nxt);
        if (did) {
            std::sort(pool.begin(), pool.end(), [](const ExpChunk & a, const ExpChunk & b) { return a.len > b.len; });
        }
    };

    if (moe_plan >= 2) {
        for (const int t : plan_tiers) {
            const auto & td = k_tiers[t];
            emit_bucket(td.NC, td.P, td.RP, td.idx, td.gu, td.dn);
        }
    }

    // Tier 0: b8_rp10_p8 (cap=2560, 1x weight load per 2,560 tokens!)
    while (!pool.empty() && pool[0].len > 1920) {
        size_t cnt = 0;
        while (cnt < pool.size() && pool[cnt].len > 1920) ++cnt;
        if (cnt >= 3) emit_bucket(8, 8, 10, 0, "moe_gu_b8_rp10_p8", "moe_dn_b8_rp10_p8");
        else break;
    }
    split_pool_at(1920);

    // Tier 1: b16_rp10_p6 (cap=1920, 16 experts/launch, cuts 1281..1920 padding by 25% & launches by 50%!)
    while (!pool.empty() && pool[0].len > 1280) {
        size_t cnt = 0;
        while (cnt < pool.size() && pool[cnt].len > 1280) ++cnt;
        if (cnt >= 5) emit_bucket(16, 6, 10, 1, "moe_gu_b16_rp10_p6", "moe_dn_b16_rp10_p6");
        else break;
    }
    split_pool_at(1280);

    // Tier 2: b16_rp10_p4 (cap=1280, 1x weight load per 1,280 tokens!)
    while (!pool.empty() && pool[0].len > 960) {
        size_t cnt = 0;
        while (cnt < pool.size() && pool[cnt].len > 960) ++cnt;
        if (cnt >= 5) emit_bucket(16, 4, 10, 2, "moe_gu_b16_rp10_p4", "moe_dn_b16_rp10_p4");
        else break;
    }
    split_pool_at(960);

    // Tier 3: b32_rp10_p3 (cap=960, 32 experts/launch, cuts 641..960 padding by 25% & launches by 50%!)
    while (!pool.empty() && pool[0].len > 640) {
        size_t cnt = 0;
        while (cnt < pool.size() && pool[cnt].len > 640) ++cnt;
        if (cnt >= 9) emit_bucket(32, 3, 10, 3, "moe_gu_b32_rp10_p3", "moe_dn_b32_rp10_p3");
        else break;
    }
    split_pool_at(640);

    // Tier 4: b64_rp10_p2 / b32_rp10_p2 (cap=640, 1x weight load per 640 tokens!)
    while (!pool.empty() && pool[0].len > 320) {
        size_t cnt = 0;
        while (cnt < pool.size() && pool[cnt].len > 320) ++cnt;
        if (cnt >= 40 && pool.size() >= 48) {
            emit_bucket(64, 2, 10, 4, "moe_gu_b64_rp10_p2", "moe_dn_b64_rp10_p2");
        } else if (cnt >= 10) {
            emit_bucket(32, 2, 10, 5, "moe_gu_b32_rp10_p2", "moe_dn_b32_rp10_p2");
        } else {
            break;
        }
    }
    split_pool_at(320);

    // Tier 5..8: RP=10/4/2 single-pass buckets (cap=320, 128, 64)
    while (!pool.empty()) {
        if (pool[0].len > 128) {
            emit_bucket(64, 1, 10, 6, "moe_gu_b64_rp10_p1", "moe_dn_b64_rp10_p1");
        } else if (pool[0].len > 64) {
            if (pool.size() <= 16) emit_bucket(16, 1, 4, 8, "moe_gu_b16_rp4", "moe_dn_b16_rp4");
            else                   emit_bucket(64, 1, 4, 7, "moe_gu_b64_rp4", "moe_dn_b64_rp4");
        } else {
            if (pool.size() <= 16) emit_bucket(16, 1, 4, 8, "moe_gu_b16_rp4", "moe_dn_b16_rp4");
            else                   emit_bucket(64, 1, 2, 9, "moe_gu_b64_rp2", "moe_dn_b64_rp2");
        }
    }

    // Planner 3 = planner 2 + launch order. prep_gu(0) is exposed behind the short w8_shexp_dn and each
    // GU launch hides the next bucket's prep, so start with the cheapest prep and ramp up for two steps;
    // the rest keeps the DP order. Costs are the same fitted model as above (ms).
    if (moe_plan == 3 && buckets.size() > 2) {
        auto prep_ms = [](const MoeBucket & b) {
            double useful = 0.0;
            for (int j = 0; j < b.nj; ++j) useful += b.exp_lens[j];
            const double slots = (double) b.NC * b.cap;
            return 5.108e-6 * slots + 3.750e-5 * useful + 0.1223 + std::max(0.0, 0.01809 * b.nj - 0.0070);
        };
        auto gu_ms = [](const MoeBucket & b) {
            const double c = b.cap * 0.11416e-3;
            return 0.576 + b.NC * std::max(c, 0.0189 + 0.38 * c);
        };
        std::vector<int> rest;
        for (int i = 0; i < (int) buckets.size(); ++i) rest.push_back(i);
        std::vector<int> order;
        auto take = [&](size_t pos) { order.push_back(rest[pos]); rest.erase(rest.begin() + pos); };
        size_t first = 0;
        for (size_t i = 1; i < rest.size(); ++i) {
            if (prep_ms(buckets[rest[i]]) < prep_ms(buckets[rest[first]])) first = i;
        }
        take(first);
        for (int step = 0; step < 2 && !rest.empty(); ++step) {
            const double g = gu_ms(buckets[order.back()]);
            int best = -1;
            for (size_t i = 0; i < rest.size(); ++i) {
                if (1.04 * prep_ms(buckets[rest[i]]) > g) continue;
                if (best < 0 || gu_ms(buckets[rest[i]]) > gu_ms(buckets[rest[best]])) best = (int) i;
            }
            if (best < 0) {
                best = 0;
                for (size_t i = 1; i < rest.size(); ++i) {
                    if (prep_ms(buckets[rest[i]]) < prep_ms(buckets[rest[best]])) best = (int) i;
                }
            }
            take((size_t) best);
        }
        for (const int i : rest) order.push_back(i);
        std::vector<MoeBucket> reordered;
        reordered.reserve(buckets.size());
        for (const int i : order) reordered.push_back(std::move(buckets[i]));
        buckets.swap(reordered);
    }

    // Step 2: Wait NPU w8_shexp_gu -> 16-wide AVX-512 SwiGLU -> NT-pack w8_shexp_dn A BO -> Launch NPU w8_shexp_dn ASYNC!
    const double t_plan = now_ms();
    eng.stats.ffn_plan_ms += t_plan - t_top;
    if (!sgu_ready) {
        if (k_sgu.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
        invalidate_from_device(bo_sgu_y.ptr, k_sgu.bo_sizes[2], n_threads);
    }
    const double t_sgu = now_ms();
    eng.stats.ffn_sgu_wait_ms += t_sgu - t_plan;
    {
        const DenseYLayout ysgu(8, 4, 1, P, rtr ? 42 : 32);
        const size_t tile_b = (size_t) 16 * 16 * 9;
        const size_t a_obj  = (size_t) 4 * tile_b;
        const size_t c_str  = (size_t) P * 4 * a_obj;
        const int n_tiles   = P * 16;

        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for schedule(static)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int p     = ti >> 4;
                const int rcore = (ti >> 2) & 3;
                const int rp    = ti & 3;
                const int m_base = p * 256 + rcore * 64 + rp * 16;
                const size_t off_in_col = ((size_t) p * 4 + rcore) * a_obj + (size_t) rp * tile_b;

                if (m_base >= M) {
                    for (int c = 0; c < 8; ++c) {
                        stream_zero_64(bo_sdn_a.ptr + (size_t) c * c_str + off_in_col, tile_b);
                    }
                    continue;
                }
                const int r_lim = std::min(16, M - m_base);
                const size_t t_off = ysgu.tile_off(p, rcore, rp);
                alignas(64) uint8_t tile[2304];

                for (int c = 0; c < 4; ++c) {
                    if (r_lim < 16) std::memset(tile, 0, tile_b);
                    for (int nws = 0; nws < 4; ++nws) {
                        const int nw = c * 4 + nws;
                        const uint8_t * pg_t = ysgu.ptr(bo_sgu_y.ptr, 0, 0, nw, t_off);
                        const uint8_t * pu_t = ysgu.ptr(bo_sgu_y.ptr, 0, 0, 16 + nw, t_off);
                        const int kb0 = nws * 4;
                        for (int r = 0; r < r_lim; ++r) {
                            const size_t ro = (size_t) (r >> 3) * 72 + (size_t) (r & 7) * 9;
                            __m512 g0 = decode_bfp8_16(pg_t + ro +   0, pg_t + ro + 144);
                            __m512 g1 = decode_bfp8_16(pg_t + ro + 288, pg_t + ro + 432);
                            __m512 u0 = decode_bfp8_16(pu_t + ro +   0, pu_t + ro + 144);
                            __m512 u1 = decode_bfp8_16(pu_t + ro + 288, pu_t + ro + 432);
                            __m512 s0 = _mm512_mul_ps(fast_silu_avx512(g0), u0);
                            __m512 s1 = _mm512_mul_ps(fast_silu_avx512(g1), u1);
                            quant_f32_block8(_mm512_castps512_ps256(s0),    tile + (size_t) (kb0 + 0) * 144 + r * 9);
                            quant_f32_block8(_mm512_extractf32x8_ps(s0, 1), tile + (size_t) (kb0 + 1) * 144 + r * 9);
                            quant_f32_block8(_mm512_castps512_ps256(s1),    tile + (size_t) (kb0 + 2) * 144 + r * 9);
                            quant_f32_block8(_mm512_extractf32x8_ps(s1, 1), tile + (size_t) (kb0 + 3) * 144 + r * 9);
                        }
                    }
                    uint8_t * d0 = bo_sdn_a.ptr + (size_t) c * c_str + off_in_col;
                    uint8_t * d1 = bo_sdn_a.ptr + (size_t) (c + 4) * c_str + off_in_col;
                    stream_copy_64_dup(d0, d1, tile, tile_b);
                }
            }
            _mm_sfence();
        }
    }

    k_sdn.run.set_arg(0, bo_sdn_a.bo);
    k_sdn.run.set_arg(1, lw.w_shexp_dn);
    k_sdn.run.set_arg(2, bo_sdn_y.bo);
    k_sdn.run.start();
    eng.stats.ffn_swi_ms += now_ms() - t_sgu;

    // OVERLAPPED BEHIND NPU w8_shexp_dn: Prepare MoE Bucket 0 (GU weights ONLY — DN weights moved to Phase B!)
    const int n_b = (int) buckets.size();
    size_t max_ga = 0, max_gw = 0, max_da = 0, max_dw = 0, max_dy = 0;
    for (int bi = 0; bi < n_b; ++bi) {
        max_ga = std::max(max_ga, buckets[bi].ga_sz);
        max_gw = std::max(max_gw, buckets[bi].gw_sz);
        max_da = std::max(max_da, buckets[bi].da_sz);
        max_dw = std::max(max_dw, buckets[bi].dw_sz);
        max_dy = std::max(max_dy, buckets[bi].dy_sz);
    }
    auto & ga0 = eng.get_bo("moe_ga0", max_ga);
    auto & ga1 = eng.get_bo("moe_ga1", max_ga);
    auto & gw0 = eng.get_bo("moe_gw0", max_gw);
    auto & gw1 = eng.get_bo("moe_gw1", max_gw);
    auto & da0 = eng.get_bo("moe_da0", max_da);
    auto & da1 = eng.get_bo("moe_da1", max_da);
    auto & dw0 = eng.get_bo("moe_dw0", max_dw);
    auto & dw1 = eng.get_bo("moe_dw1", max_dw);
    auto & dy0 = eng.get_bo("moe_dy0", max_dy);
    auto & dy1 = eng.get_bo("moe_dy1", max_dy);
    std::vector<BoBuf *> gys(n_b);
    for (int bi = 0; bi < n_b; ++bi) {
        gys[bi] = &eng.get_bo("moe_gy_" + std::to_string(bi), buckets[bi].gy_sz);
    }

    // MoE diagnostics: per-bucket component times (all zero / unused when trace is off).
    const int trace = mcfg.moe_trace;
    struct BTrace {
        double gather = 0, wcopy_gu = 0, gu_npu = 0, gu_wait = 0, gu_inv = 0;
        double repack = 0, wcopy_dn = 0, dn_npu = 0, dn_wait = 0, dn_inv = 0, unpack = 0;
    };
    std::vector<BTrace> bt(trace ? buckets.size() : 0);

    auto prep_gu = [&](int bi) {
        const auto & mb = buckets[bi];
        auto & ga = (bi & 1) ? ga1 : ga0;
        auto & gw = (bi & 1) ? gw1 : gw0;
        const double ta = trace ? now_ms() : 0.0;
        gather_moe_gu_nc(mb.tidx.data(), mb.exp_lens, eng.x_bfp_scratch.ptr, ga.ptr, M, mb.NC, mb.RP, mb.P_b, n_threads);
        const double tb = trace ? now_ms() : 0.0;
        copy_bucket_w_gu_nt(mb.exps, mb.nj, mb.NC, lw, gw.ptr, n_threads);
        if (trace) { bt[bi].gather = tb - ta; bt[bi].wcopy_gu = now_ms() - tb; }
    };

    auto prep_dn = [&](int bi) {
        const auto & mb = buckets[bi];
        auto & da = (bi & 1) ? da1 : da0;
        auto & dw = (bi & 1) ? dw1 : dw0;
        const double ta = trace ? now_ms() : 0.0;
        repack_gu_bf16_to_dn_bfp_nc(reinterpret_cast<const uint16_t *>(gys[bi]->ptr), mb.exp_lens, da.ptr,
                                    mb.NC, mb.RP, mb.P_b, n_threads);
        const double tb = trace ? now_ms() : 0.0;
        copy_bucket_w_dn_nt(mb.exps, mb.nj, mb.NC, lw, dw.ptr, n_threads);
        if (trace) { bt[bi].repack = tb - ta; bt[bi].wcopy_dn = now_ms() - tb; }
    };

    if (n_b > 0) prep_gu(0);

    if (k_sdn.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_sdn_y.ptr, k_sdn.bo_sizes[2], n_threads);
    const double t1 = now_ms();
    eng.stats.ffn_shexp_rtr_ms += (t1 - t0);

    uint8_t * moe_flat_u8 = eng.moe_y_flat.ptr;
    bool dn0_prepped = false;

    double t2 = 0.0;
    if (moe_sched == 1 && n_b > 0) {
        // V17 schedule: the GU->DN repack of bucket bi-1 runs in Phase A behind NPU moe_gu(bi) (Phase A has
        // ~2x CPU slack; Phase B was CPU-bound on unpack + repack + W_dn copy). Needs one DN-A BO per bucket.
        std::vector<BoBuf *> das(n_b);
        for (int bi = 0; bi < n_b; ++bi) das[bi] = &eng.get_bo("moe_da_" + std::to_string(bi), buckets[bi].da_sz);
        auto repack_to = [&](int bi) {
            const auto & mb = buckets[bi];
            const double ta = trace ? now_ms() : 0.0;
            repack_gu_bf16_to_dn_bfp_nc(reinterpret_cast<const uint16_t *>(gys[bi]->ptr), mb.exp_lens, das[bi]->ptr,
                                        mb.NC, mb.RP, mb.P_b, n_threads);
            if (trace) bt[bi].repack = now_ms() - ta;
        };
        auto wcopy_dn = [&](int bi) {
            const auto & mb = buckets[bi];
            auto & dw = (bi & 1) ? dw1 : dw0;
            const double ta = trace ? now_ms() : 0.0;
            copy_bucket_w_dn_nt(mb.exps, mb.nj, mb.NC, lw, dw.ptr, n_threads);
            if (trace) bt[bi].wcopy_dn = now_ms() - ta;
        };
        // Phase A: NPU gu(bi) || CPU prep_gu(bi+1) + repack(bi-1) (+ W_dn copy of bucket 0 on the last step)
        for (int bi = 0; bi < n_b; ++bi) {
            const auto & mb = buckets[bi];
            auto & ga = (bi & 1) ? ga1 : ga0;
            auto & gw = (bi & 1) ? gw1 : gw0;
            auto & rg = mb.k_gu->run;
            rg.set_arg(0, ga.bo);
            rg.set_arg(1, gw.bo);
            rg.set_arg(2, gys[bi]->bo);
            rg.start();
            const double ts = now_ms();
            if (bi + 1 < n_b) prep_gu(bi + 1);
            if (bi >= 1) repack_to(bi - 1);
            if (bi == n_b - 1) wcopy_dn(0);
            const double tw0 = now_ms();
            if (rg.wait() != ERT_CMD_STATE_COMPLETED) return false;
            const double tw1 = now_ms();
            invalidate_from_device(gys[bi]->ptr, mb.gy_sz, n_threads);
            eng.stats.moe_gu_wait_ms += (now_ms() - tw0);
            if (trace) {
                bt[bi].gu_npu  = tw1 - ts;
                bt[bi].gu_wait = tw1 - tw0;
                bt[bi].gu_inv  = now_ms() - tw1;
            }
        }
        if (n_b == 1) repack_to(0);
        t2 = now_ms();
        eng.stats.moe_gu_ms += (t2 - t1);

        // Phase B: NPU dn(bi) || CPU unpack(bi-1) + W_dn copy(bi+1) (+ the last bucket's repack on bi=0)
        for (int bi = 0; bi < n_b; ++bi) {
            const auto & mb = buckets[bi];
            auto & dw = (bi & 1) ? dw1 : dw0;
            auto & dy = (bi & 1) ? dy1 : dy0;
            auto & rd = mb.k_dn->run;
            rd.set_arg(0, das[bi]->bo);
            rd.set_arg(1, dw.bo);
            rd.set_arg(2, dy.bo);
            rd.start();
            const double ts = now_ms();
            if (bi == 0 && n_b > 1) repack_to(n_b - 1);
            if (bi > 0) {
                const auto & prv = buckets[bi - 1];
                auto & prv_dy = ((bi - 1) & 1) ? dy1 : dy0;
                const double tu = trace ? now_ms() : 0.0;
                unpack_moe_dn_to_flat(prv_dy.ptr, prv.tslots.data(), prv.exp_lens,
                                      prv.nj, moe_flat_u8, prv.NC, prv.RP, prv.P_b, n_threads, eng.moe_flat_bfp_cur);
                if (trace) bt[bi - 1].unpack = now_ms() - tu;
            }
            if (bi + 1 < n_b) wcopy_dn(bi + 1);
            const double tw0 = now_ms();
            if (rd.wait() != ERT_CMD_STATE_COMPLETED) return false;
            const double tw1 = now_ms();
            invalidate_from_device(dy.ptr, mb.dy_sz, n_threads);
            eng.stats.moe_dn_wait_ms += (now_ms() - tw0);
            if (trace) {
                bt[bi].dn_npu  = tw1 - ts;
                bt[bi].dn_wait = tw1 - tw0;
                bt[bi].dn_inv  = now_ms() - tw1;
            }
        }
        const auto & lst = buckets[n_b - 1];
        auto & lst_dy = ((n_b - 1) & 1) ? dy1 : dy0;
        const double tu = trace ? now_ms() : 0.0;
        unpack_moe_dn_to_flat(lst_dy.ptr, lst.tslots.data(), lst.exp_lens,
                              lst.nj, moe_flat_u8, lst.NC, lst.RP, lst.P_b, n_threads, eng.moe_flat_bfp_cur);
        if (trace) bt[n_b - 1].unpack = now_ms() - tu;
    } else {
        // Step 3: Phase A — All MoE GU buckets (NPU(bi) || CPU prep_gu(bi+1) + prep_dn(0) behind bi=n_b-1!)
        for (int bi = 0; bi < n_b; ++bi) {
            const auto & mb = buckets[bi];
            auto & ga = (bi & 1) ? ga1 : ga0;
            auto & gw = (bi & 1) ? gw1 : gw0;
            auto & rg = mb.k_gu->run;
            rg.set_arg(0, ga.bo);
            rg.set_arg(1, gw.bo);
            rg.set_arg(2, gys[bi]->bo);
            rg.start();
            const double ts = now_ms();
            if (trace == 2) {
                if (rg.wait() != ERT_CMD_STATE_COMPLETED) return false;
                const double tw1 = now_ms();
                invalidate_from_device(gys[bi]->ptr, mb.gy_sz, n_threads);
                bt[bi].gu_npu = tw1 - ts;
                bt[bi].gu_inv = now_ms() - tw1;
            }
            if (bi + 1 < n_b) {
                prep_gu(bi + 1);
            } else if (n_b > 1) {
                // Overlap prep_dn(0) behind the final moe_gu(n_b-1)!
                prep_dn(0);
                dn0_prepped = true;
            }
            if (trace != 2) {
                const double tw0 = now_ms();
                if (rg.wait() != ERT_CMD_STATE_COMPLETED) return false;
                const double tw1 = now_ms();
                invalidate_from_device(gys[bi]->ptr, mb.gy_sz, n_threads);
                eng.stats.moe_gu_wait_ms += (now_ms() - tw0);
                if (trace) {
                    bt[bi].gu_npu  = tw1 - ts; // exact if gu_wait > 0, else an upper bound
                    bt[bi].gu_wait = tw1 - tw0;
                    bt[bi].gu_inv  = now_ms() - tw1;
                }
            }
        }
        t2 = now_ms();
        eng.stats.moe_gu_ms += (t2 - t1);

        // Step 4: Phase B — All MoE DN buckets (NPU(bi) || Architecture Z 4 KiB NT-store unpack(bi-1) + prep_dn(bi+1), ZERO RMW!)
        if (n_b > 0) {
            if (!dn0_prepped) prep_dn(0);
            for (int bi = 0; bi < n_b; ++bi) {
                const auto & mb = buckets[bi];
                auto & da = (bi & 1) ? da1 : da0;
                auto & dw = (bi & 1) ? dw1 : dw0;
                auto & dy = (bi & 1) ? dy1 : dy0;
                auto & rd = mb.k_dn->run;
                rd.set_arg(0, da.bo);
                rd.set_arg(1, dw.bo);
                rd.set_arg(2, dy.bo);
                rd.start();
                const double ts = now_ms();
                if (trace == 2) {
                    if (rd.wait() != ERT_CMD_STATE_COMPLETED) return false;
                    const double tw1 = now_ms();
                    invalidate_from_device(dy.ptr, mb.dy_sz, n_threads);
                    bt[bi].dn_npu = tw1 - ts;
                    bt[bi].dn_inv = now_ms() - tw1;
                }
                if (bi > 0) {
                    const auto & prv = buckets[bi - 1];
                    auto & prv_dy = ((bi - 1) & 1) ? dy1 : dy0;
                    const double tu = trace ? now_ms() : 0.0;
                    unpack_moe_dn_to_flat(prv_dy.ptr, prv.tslots.data(), prv.exp_lens,
                                          prv.nj, moe_flat_u8, prv.NC, prv.RP, prv.P_b, n_threads, eng.moe_flat_bfp_cur);
                    if (trace) bt[bi - 1].unpack = now_ms() - tu;
                }
                if (bi + 1 < n_b) {
                    prep_dn(bi + 1);
                }
                if (trace != 2) {
                    const double tw0 = now_ms();
                    if (rd.wait() != ERT_CMD_STATE_COMPLETED) return false;
                    const double tw1 = now_ms();
                    invalidate_from_device(dy.ptr, mb.dy_sz, n_threads);
                    eng.stats.moe_dn_wait_ms += (now_ms() - tw0);
                    if (trace) {
                        bt[bi].dn_npu  = tw1 - ts;
                        bt[bi].dn_wait = tw1 - tw0;
                        bt[bi].dn_inv  = now_ms() - tw1;
                    }
                }
            }
            // Unpack the tiny final tail bucket!
            const auto & lst = buckets[n_b - 1];
            auto & lst_dy = ((n_b - 1) & 1) ? dy1 : dy0;
            const double tu = trace ? now_ms() : 0.0;
            unpack_moe_dn_to_flat(lst_dy.ptr, lst.tslots.data(), lst.exp_lens,
                                  lst.nj, moe_flat_u8, lst.NC, lst.RP, lst.P_b, n_threads, eng.moe_flat_bfp_cur);
            if (trace) bt[n_b - 1].unpack = now_ms() - tu;
        }
    }

    // Step 5: Either defer sequential Architecture Z combine into next layer's Attn hc_prep, or flush now!
    const double t3 = now_ms();
    if (defer_combine) {
        pending = { COMB_MOE_FLAT, bo_sdn_y.ptr };
    } else {
        hc_combine_moe_flat(eng, bo_sdn_y.ptr, M, P, n_threads, final_f32_out);
        pending = { COMB_NONE, nullptr };
    }
    const double t4 = now_ms();
    eng.stats.moe_dn_ms      += (t3 - t2);
    eng.stats.moe_combine_ms += (t4 - t3);

    if (trace && !mcfg.moe_trace_file.empty()) {
        static int ffn_call = 0;
        const int layer = ffn_call % N_LAYER;
        const int pass  = ffn_call / N_LAYER;
        ++ffn_call;
        uint64_t yhash = 0;
        {
            const uint64_t * y64 = reinterpret_cast<const uint64_t *>(moe_flat_u8);
            const int64_t n_rows = (int64_t) M * TOP_K;  // one 4 KiB BF16 row (2048 x 2 B) per token slot
            #pragma omp parallel for num_threads(n_threads) reduction(^:yhash) schedule(static)
            for (int64_t r = 0; r < n_rows; ++r) {
                const uint64_t * line = eng.moe_flat_bfp_cur ? (y64 + (size_t) r * (MOE_ROW_BFP_B / 8) + (size_t) (r % 36) * 8)
                                                             : (y64 + (size_t) r * 512 + (size_t) (r % 64) * 8);
                uint64_t h = 1469598103934665603ULL ^ (uint64_t) r;
                for (int q = 0; q < 8; ++q) h = (h ^ line[q]) * 1099511628211ULL;
                h ^= h >> 31; h *= 0x9e3779b97f4a7c15ULL; h ^= h >> 29;
                yhash ^= h;
            }
        }
        if (FILE * f = std::fopen(mcfg.moe_trace_file.c_str(), "a")) {
            std::fprintf(f, "{\"pass\":%d,\"layer\":%d,\"M\":%d,\"mode\":%d,\"uniform\":%d,\"sched\":%d,\"plan\":%d,"
                            "\"yhash\":\"%016llx\",\"shexp_rtr_ms\":%.3f,\"gu_phase_ms\":%.3f,\"dn_phase_ms\":%.3f,\"cnt\":[",
                         pass, layer, M, trace, mcfg.moe_route_uniform ? 1 : 0, moe_sched, moe_plan,
                         (unsigned long long) yhash, t1 - t0, t2 - t1, t3 - t2);
            for (int e = 0; e < N_EXP; ++e) std::fprintf(f, "%s%u", e ? "," : "", exp_cnt[e]);
            std::fprintf(f, "],\"buckets\":[");
            for (int bi = 0; bi < n_b; ++bi) {
                const auto & mb = buckets[bi];
                long useful = 0;
                for (int j = 0; j < mb.nj; ++j) useful += mb.exp_lens[j];
                const auto & b = bt[bi];
                std::fprintf(f, "%s{\"tier\":%d,\"NC\":%d,\"P\":%d,\"RP\":%d,\"cap\":%d,\"nj\":%d,\"useful\":%ld,"
                                "\"gather\":%.3f,\"wcopy_gu\":%.3f,\"gu_npu\":%.3f,\"gu_wait\":%.3f,\"gu_inv\":%.3f,"
                                "\"repack\":%.3f,\"wcopy_dn\":%.3f,\"dn_npu\":%.3f,\"dn_wait\":%.3f,\"dn_inv\":%.3f,\"unpack\":%.3f}",
                             bi ? "," : "", mb.tier, mb.NC, mb.P_b, mb.RP, mb.cap, mb.nj, useful,
                             b.gather, b.wcopy_gu, b.gu_npu, b.gu_wait, b.gu_inv,
                             b.repack, b.wcopy_dn, b.dn_npu, b.dn_wait, b.dn_inv, b.unpack);
            }
            std::fprintf(f, "]}\n");
            std::fclose(f);
        }
    }
    return true;
}

// Optional layer-dump helper for bit-exact parity auditing against ggml-hip
static void maybe_dump_f32(const std::string & name, const float * data, size_t count) {
    const auto & dir = get_cfg().dump_dir;
    if (dir.empty()) return;
    std::error_code ec;
    fs::create_directories(dir, ec);
    std::ofstream f(dir + "/" + name + ".bin", std::ios::binary);
    if (f) f.write(reinterpret_cast<const char *>(data), (std::streamsize) (count * sizeof(float)));
}

} // namespace

// -----------------------------------------------------------------------------
// Public Entry Points
// -----------------------------------------------------------------------------

bool llama_xdna_full_prefill_is_enabled(const llama_model & model, const llama_cparams & cparams) {
    const auto & cfg = get_cfg();
    if (!cfg.enabled) return false;
    if (model.arch != LLM_ARCH_QWEN4EXP) return false;
    if (model.hparams.n_layer() != N_LAYER || model.hparams.n_embd != D_MODEL ||
        model.hparams.dsv4_hc_mult != HC || model.hparams.hc_low_rank != HC_LR) {
        return false;
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) return false;
    if (cparams.embeddings) return false;
    for (bool b : cparams.embeddings_layer_inp) {
        if (b) return false;
    }
    return true;
}

uint32_t llama_xdna_full_prefill_min_m() {
    return get_cfg().min_m;
}

uint32_t llama_xdna_full_prefill_max_ubatch() {
    return get_cfg().max_ubatch;
}

bool llama_xdna_full_prefill_run(
        llama_context & lctx,
        const llama_ubatch & ubatch,
        llama_memory_context_i * mctx_base,
        int32_t n_outputs,
        int64_t n_outputs_prev,
        int64_t n_tokens_prev,
        bool write_h_nextn,
        bool & out_extract_all_idxs) {
    out_extract_all_idxs = false;

    const auto & cfg = get_cfg();
    const int M = (int) ubatch.n_tokens;
    if (!cfg.enabled || M < (int) cfg.min_m || M > 21504 || ubatch.n_seqs != 1 || ubatch.token == nullptr) {
        return false;
    }

    auto * mem_hyb = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    auto * mctx_hyb = dynamic_cast<llama_memory_hybrid_idx_context *>(mctx_base);
    if (!mem_hyb || !mctx_hyb || !mem_hyb->get_mem_attn() || !mem_hyb->get_mem_recr() || !mem_hyb->get_mem_idx()) {
        return false;
    }
    // Require non-transposed V cache (-fa on) and no Hadamard KV rotation
    if (mem_hyb->get_mem_attn()->get_v_trans()) {
        return false;
    }
    const auto & k_rots = mem_hyb->get_mem_attn()->get_k_rot();
    const auto & v_rots = mem_hyb->get_mem_attn()->get_v_rot();
    for (auto * r : k_rots) if (r != nullptr) return false;
    for (auto * r : v_rots) if (r != nullptr) return false;

    auto & eng = get_engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    if (!eng.ensure_init() || !eng.ensure_weights(lctx.model)) {
        return false;
    }

    // Apply memory updates (commit slots & kpool layout) ONLY AFTER verifying we will execute on NPU!
    mctx_base->apply();

    const double t_all0 = now_ms();
    eng.hn_host_valid = false;
    const FullStats st0 = eng.stats;
    eng.hc_pipe_cur = cfg.hc_pipe;
    eng.hc_ls_cur = cfg.hc_ls;
    eng.moe_flat_bfp_cur = cfg.moe_flat_bfp != 0;
    if (const char * ctl = std::getenv("LLAMA_XDNA_HC_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int v = 0, w = 0, l = 0;
            const int n = std::fscanf(cf, "%d %d %d", &v, &w, &l);
            if (n >= 1) eng.hc_pipe_cur = v;
            if (n >= 2) eng.moe_flat_bfp_cur = (w != 0);
            if (n >= 3) eng.hc_ls_cur = l;
            std::fclose(cf);
        }
    }
    eng.qsa_fused_cur = cfg.qsa_fused_q;
    if (const char * ctl = std::getenv("LLAMA_XDNA_QSA_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int v = 0;
            if (std::fscanf(cf, "%d", &v) == 1) eng.qsa_fused_cur = v;
            std::fclose(cf);
        }
    }
    uint64_t logits_hash = 0;
    const auto & model = lctx.model;
    const auto & hp    = model.hparams;
    const auto & cp    = lctx.cparams;
    const auto & wp    = *eng.weights;
    const float eps    = hp.f_norm_rms_eps;
    const int n_threads = cfg.n_threads;
    const int P = select_dense_p(M);

    // Ensure host scratch allocations (already pre-allocated & pre-touched at P=84 in ensure_weights()!)
    eng.res_hc.alloc((size_t) M * HC_DIM * sizeof(uint16_t));
    eng.moe_y_flat.reserve((size_t) M * TOP_K * (eng.moe_flat_bfp_cur ? MOE_ROW_BFP_B : MOE_ROW_BF16_B));
    eng.inject.resize((size_t) M * HC);
    eng.cur_f32.resize((size_t) M * D_MODEL);
    eng.cur_bf16.resize((size_t) M * D_MODEL);
    eng.z_bf16.resize((size_t) M * 4096);
    eng.qsa_q_f32.resize((size_t) M * 4096);
    eng.qsa_k_f32.resize((size_t) M * 512);
    eng.qsa_v_f32.resize((size_t) M * 512);
    eng.qsa_idxq_f32.resize((size_t) M * 512);
    eng.qsa_idxk_f32.resize((size_t) M * 128);
    eng.qsa_idxq_bf16.resize((size_t) M * 512);
    eng.x_bfp_scratch.alloc((size_t) 8 * M * 32 * 9);

    // Shared Dense W8 input A BO for cur_f32 (2048 dims, P passes)
    auto & k_qkv_sz = eng.kernels.at("w8_gdn_qkv_p" + std::to_string(P));
    auto & bo_cur_dense_a = eng.get_bo("cur_dense_a", k_qkv_sz.bo_sizes[0]);

    // Extract QSA K-Pool metadata ONCE for all 10 QSA layers via llama.cpp's exact set_input_kpool!
    KPoolMeta kmeta;
    extract_kpool_meta(eng, mctx_hyb, ubatch, kmeta);

    // Precompute IMRoPE cos/sin table ONCE across [min_pos .. max_pos] (eliminates 150M std::cos/sin calls!)
    const llama_rope_params rp = model.get_rope_params(cp, 3);
    int32_t min_pos = ubatch.pos[0], max_pos = ubatch.pos[0];
    for (int t = 1; t < M; ++t) {
        if (ubatch.pos[t] < min_pos) min_pos = ubatch.pos[t];
        if (ubatch.pos[t] > max_pos) max_pos = ubatch.pos[t];
    }
    for (uint32_t p = 0; p < kmeta.n_new; ++p) {
        const int32_t pp = kmeta.new_pool_pos[p];
        if (pp < min_pos) min_pos = pp;
        if (pp > max_pos) max_pos = pp;
    }
    RopeCache rope;
    rope.init(rp.n_rot, rp.freq_base, rp.freq_scale, min_pos, max_pos, n_threads);

    // Stage 0: Token Embedding -> FP16 res_hc (broadcast to 4 streams, 10-bit mantissa + 2x less DRAM bandwidth!)
    const double t_emb0 = now_ms();
    {
        const auto * tr = ggml_get_type_traits(wp.tok_embd_type);
        GGML_ASSERT(tr && tr->to_float);
        uint16_t * res_hc_base = eng.res_hc_ptr();
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            const int32_t tok = ubatch.token[t];
            alignas(64) float tmp_f32[D_MODEL];
            if (wp.tok_embd_type == GGML_TYPE_F32) {
                std::memcpy(tmp_f32, wp.tok_embd_raw.data() + (size_t) tok * wp.tok_embd_nb1, D_MODEL * sizeof(float));
            } else {
                tr->to_float(wp.tok_embd_raw.data() + (size_t) tok * wp.tok_embd_nb1, tmp_f32, D_MODEL);
            }
            uint16_t * dst = res_hc_base + (size_t) t * HC_DIM;
            f32_to_fp16_row(tmp_f32, dst, D_MODEL);
            std::memcpy(dst + 1 * D_MODEL, dst, D_MODEL * sizeof(uint16_t));
            std::memcpy(dst + 2 * D_MODEL, dst, D_MODEL * sizeof(uint16_t));
            std::memcpy(dst + 3 * D_MODEL, dst, D_MODEL * sizeof(uint16_t));
        }
    }
    const auto * mctx_attn = mctx_hyb->get_attn();
    const auto * mctx_recr = mctx_hyb->get_recr();

    // Launch 8-thread parallel madvise(MADV_WILLNEED) for Layer-1 lazy-mmap per_layer_tok_embd BEFORE Layer 0 starts!
    // Finishes in ~80 ms — 100% hidden behind Layer 0 (~200 ms NPU execution -> 0 ms join stall)!
    std::thread ple_prefetch_thr;
    struct ThreadJoinGuard {
        std::thread & th;
        ~ThreadJoinGuard() { if (th.joinable()) th.join(); }
    } ple_join_guard{ ple_prefetch_thr };
    if (model.per_layer_tok_embd != nullptr) {
        compute_ple_indices(model, ubatch, mctx_attn, eng.ple_idx, n_threads);
        if (model.can_prefetch.count(model.per_layer_tok_embd) || ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer)) {
            ple_prefetch_thr = std::thread([&]() {
                prefetch_ple_rows_parallel(model.per_layer_tok_embd, eng.ple_idx);
            });
        }
    }
    const double emb_el = now_ms() - t_emb0;
    eng.stats.emb_ms     += emb_el;
    eng.stats.emb_ple_ms += emb_el;

    // Main 40-Layer Pure-NPU Trunk Loop (with fused hc_combine across 78 internal boundaries!)
    PendingCombine pending{};
    const bool has_dump = !cfg.dump_dir.empty();

    for (int il = 0; il < N_LAYER; ++il) {
        const auto & lw = wp.layers[il];

        if (lw.is_ple) {
            const double tp0 = now_ms();
            if (ple_prefetch_thr.joinable()) ple_prefetch_thr.join();
            if (!run_layer_ple(eng, model, ubatch, mctx_attn, mctx_recr, cp, il, P, bo_cur_dense_a, n_threads)) {
                return false;
            }
            eng.stats.emb_ple_ms += (now_ms() - tp0);
        }

        // 1. Attention HC Mix (fuses previous layer's FFN hc_combine when pending.kind != COMB_NONE!)
        {
            const double th0 = now_ms();
            const uint8_t attn_cur_flags = lw.is_recr ? CUR_NEED_BF16 : 0u;
            if (!run_hc_mix(eng, M, P, eps, lw.hc_attn_norm,
                            const_cast<xrt::bo &>(lw.w_hc_attn_down),
                            const_cast<xrt::bo &>(lw.w_hc_attn_up),
                            const_cast<xrt::bo &>(lw.w_hc_attn_upgm),
                            bo_cur_dense_a, pending, attn_cur_flags, n_threads)) {
                return false;
            }
            pending = { COMB_NONE, nullptr };
            eng.stats.hc_ms += (now_ms() - th0);
        }

        // 2. Token Mixer (30L GDN or 10L QSA) -> defers Attention HC Combine into FFN HC Mix!
        if (lw.is_recr) {
            if (!run_layer_gdn(eng, lw, mctx_recr, cp, il, M, P, eps, bo_cur_dense_a, pending, n_threads)) {
                return false;
            }
        } else {
            if (!run_layer_qsa(eng, lw, mem_hyb, ubatch, kmeta, rope, il, M, P, eps, bo_cur_dense_a, pending, n_threads)) {
                return false;
            }
        }

        // 3. FFN HC Mix (fuses Attention HC Combine + populates x_bfp_scratch directly!)
        {
            const double th0 = now_ms();
            if (!run_hc_mix(eng, M, P, eps, lw.hc_ffn_norm,
                            const_cast<xrt::bo &>(lw.w_hc_ffn_down),
                            const_cast<xrt::bo &>(lw.w_hc_ffn_up),
                            const_cast<xrt::bo &>(lw.w_hc_ffn_upgm),
                            bo_cur_dense_a, pending,
                            (uint8_t) (CUR_NEED_XMOE | (use_npu_router(eng, lw, P) && cfg.rtr_rescore == 0 &&
                                                        !std::getenv("LLAMA_XDNA_RTR_CHECK") ? 0u : CUR_NEED_BF16)),
                            n_threads)) {
                return false;
            }
            pending = { COMB_NONE, nullptr };
            eng.stats.hc_ms += (now_ms() - th0);
        }

        // 4. FFN (Shared Expert W8 + Dynamic Bucketed Pure-NPU MoE W4)
        //    Defer FFN HC Combine into next layer's Attn HC Mix unless next layer is PLE, end of trunk, or dumping!
        const bool next_is_ple = (il + 1 < N_LAYER) && wp.layers[il + 1].is_ple;
        const bool is_last     = (il == N_LAYER - 1);
        const bool need_flush  = next_is_ple || is_last ||
                                 (has_dump && (il == 0 || il == 1 || il == 3 || is_last));
        float * final_f32_out = nullptr;
        if (is_last) {
            eng.ple_normed.alloc((size_t) M * HC_DIM * sizeof(float));
            final_f32_out = reinterpret_cast<float *>(eng.ple_normed.ptr);
        }
        if (!run_layer_ffn(eng, lw, hp, M, P, bo_cur_dense_a, !need_flush, pending, n_threads, final_f32_out)) {
            return false;
        }

        if (has_dump && (il == 0 || il == 1 || il == 3 || is_last)) {
            if (is_last) {
                maybe_dump_f32("layer" + std::to_string(il), final_f32_out, (size_t) M * HC_DIM);
            } else {
                eng.ple_normed.alloc((size_t) M * HC_DIM * sizeof(float));
                float * df = reinterpret_cast<float *>(eng.ple_normed.ptr);
                const uint16_t * rh_u16 = eng.res_hc_ptr();
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int t = 0; t < M; ++t) fp16_to_f32_row(rh_u16 + (size_t) t * HC_DIM, df + (size_t) t * HC_DIM, HC_DIM);
                maybe_dump_f32("layer" + std::to_string(il), df, (size_t) M * HC_DIM);
            }
        }
    }

    // Stage 6: Final Outputs (Layer 39 already flushed directly to FP32 eng.ple_normed -> ZERO conversion!)
    const double thd0 = now_ms();
    const float * final_hc_f32 = reinterpret_cast<const float *>(eng.ple_normed.ptr);
    uint64_t out_hash = 0;
    if (cfg.profile) {
        // Hash of the trunk output (all rows, 64 B per row at a rotating offset) for bit-exact A/B checks.
        const uint64_t * f64 = reinterpret_cast<const uint64_t *>(final_hc_f32);
        #pragma omp parallel for num_threads(n_threads) reduction(^:out_hash) schedule(static)
        for (int t = 0; t < M; ++t) {
            const uint64_t * line = f64 + (size_t) t * (HC_DIM / 2) + (size_t) (t % (HC_DIM / 16)) * 8;
            uint64_t h = 1469598103934665603ULL ^ (uint64_t) t;
            for (int q = 0; q < 8; ++q) h = (h ^ line[q]) * 1099511628211ULL;
            h ^= h >> 31; h *= 0x9e3779b97f4a7c15ULL; h ^= h >> 29;
            out_hash ^= h;
        }
    }

    // 6a. Write h_nextn (MTP GPU Draft handoff — direct FP32 upload via run-coalesced SDMA!)
    if (write_h_nextn && lctx.h_nextn_dev != nullptr) {
        GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == (size_t) M);
        const auto & bidxs = ubatch.data->batch_idxs;
        const size_t row_b = (size_t) HC_DIM * sizeof(float);
        int i = 0;
        while (i < M) {
            int i1 = i + 1;
            while (i1 < M && bidxs[i1] == bidxs[i] + (i1 - i)) ++i1;
            ggml_backend_tensor_set(lctx.h_nextn_dev, final_hc_f32 + (size_t) i * HC_DIM,
                                    (size_t) bidxs[i] * lctx.h_nextn_dev->nb[1], (size_t) (i1 - i) * row_b);
            i = i1;
        }
        bool ident = true;
        for (int t = 0; t < M && ident; ++t) ident = (bidxs[t] == t);
        eng.hn_host_valid = ident;
        eng.hn_host_m     = M;
        eng.hn_host_t     = lctx.h_nextn_dev;
        out_extract_all_idxs = true;
    } else if (lctx.embd_nextn.data && cp.embeddings_nextn && cp.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        if (cp.embeddings_nextn_masked) {
            int64_t oidx = 0;
            for (int t = 0; t < M; ++t) {
                if (ubatch.output[t]) {
                    std::memcpy(lctx.embd_nextn.data + (n_outputs_prev + oidx) * HC_DIM,
                                final_hc_f32 + (size_t) t * HC_DIM, (size_t) HC_DIM * sizeof(float));
                    ++oidx;
                }
            }
        } else {
            std::memcpy(lctx.embd_nextn.data + n_tokens_prev * HC_DIM,
                        final_hc_f32, (size_t) M * HC_DIM * sizeof(float));
            out_extract_all_idxs = true;
        }
    }

    // 6b. hc_head + LM Head for the n_outputs active output rows!
    if (lctx.logits.data && n_outputs > 0) {
        std::vector<int> out_rows;
        out_rows.reserve((size_t) n_outputs);
        for (int t = 0; t < M; ++t) {
            if (ubatch.output[t]) out_rows.push_back(t);
        }
        GGML_ASSERT((int) out_rows.size() == n_outputs);

        std::vector<float> normed((size_t) n_outputs * D_MODEL);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int oi = 0; oi < n_outputs; ++oi) {
            const int t = out_rows[oi];
            alignas(64) float xn[HC_DIM];
            for (int s = 0; s < HC; ++s) {
                rms_norm_row(final_hc_f32 + (size_t) t * HC_DIM + s * D_MODEL,
                             wp.hc_head_norm.data() + s * D_MODEL, xn + s * D_MODEL, D_MODEL, eps);
            }
            float lo[HC_LR];
            for (int j = 0; j < HC_LR; ++j) {
                const float * wd = wp.hc_head_down.data() + (size_t) j * HC_DIM;
                __m512 acc = _mm512_setzero_ps();
                for (int d = 0; d < HC_DIM; d += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(xn + d), _mm512_loadu_ps(wd + d), acc);
                lo[j] = fast_silu(_mm512_reduce_add_ps(acc) * 0.25f);
            }
            float * dst = normed.data() + (size_t) oi * D_MODEL;
            for (int d = 0; d < D_MODEL; ++d) {
                float sum = 0.0f;
                for (int s = 0; s < HC; ++s) {
                    const float * wu = wp.hc_head_up.data() + (size_t) (s * D_MODEL + d) * HC_LR;
                    float g = 0.0f;
                    for (int j = 0; j < HC_LR; ++j) g += wu[j] * lo[j];
                    sum += xn[s * D_MODEL + d] * fast_sigmoid(g);
                }
                dst[d] = sum * 0.25f;
            }
        }

        // LM Head: normed [n_outputs, 2048] @ output [n_vocab, 2048]^T -> logits.data + n_outputs_prev * n_vocab
        float * logits_out = lctx.logits.data + n_outputs_prev * wp.n_vocab;
        const auto * tr_o  = ggml_get_type_traits(wp.output_type);
        const auto * tr_oc = ggml_get_type_traits_cpu(wp.output_type);

        // Fast quantized vec_dot path (Q8_0 / Q5_K / etc. via ggml CPU vec_dot!)
        if (tr_oc && tr_oc->vec_dot && tr_oc->vec_dot_type != GGML_TYPE_F32) {
            const auto * tr_q = ggml_get_type_traits_cpu(tr_oc->vec_dot_type);
            const size_t q_row_b = ggml_row_size(tr_oc->vec_dot_type, D_MODEL);
            std::vector<uint8_t> normed_q((size_t) n_outputs * q_row_b);
            for (int oi = 0; oi < n_outputs; ++oi) {
                tr_q->from_float(normed.data() + (size_t) oi * D_MODEL, normed_q.data() + (size_t) oi * q_row_b, D_MODEL);
            }
            if (n_outputs == 1) {
                const uint8_t * xq = normed_q.data();
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int64_t v = 0; v < wp.n_vocab; ++v) {
                    float s = 0.0f;
                    tr_oc->vec_dot(D_MODEL, &s, 0, wp.output_raw.data() + (size_t) v * wp.output_nb1, 0, xq, 0, 1);
                    logits_out[v] = s;
                }
            } else {
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int64_t v = 0; v < wp.n_vocab; ++v) {
                    const uint8_t * wv = wp.output_raw.data() + (size_t) v * wp.output_nb1;
                    for (int oi = 0; oi < n_outputs; ++oi) {
                        float s = 0.0f;
                        tr_oc->vec_dot(D_MODEL, &s, 0, wv, 0, normed_q.data() + (size_t) oi * q_row_b, 0, 1);
                        logits_out[(size_t) oi * wp.n_vocab + v] = s;
                    }
                }
            }
        } else {
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int64_t v = 0; v < wp.n_vocab; ++v) {
                float wrow[D_MODEL];
                if (wp.output_type == GGML_TYPE_F32) {
                    std::memcpy(wrow, wp.output_raw.data() + (size_t) v * wp.output_nb1, D_MODEL * sizeof(float));
                } else {
                    tr_o->to_float(wp.output_raw.data() + (size_t) v * wp.output_nb1, wrow, D_MODEL);
                }
                for (int oi = 0; oi < n_outputs; ++oi) {
                    const float * x = normed.data() + (size_t) oi * D_MODEL;
                    __m512 acc = _mm512_setzero_ps();
                    for (int d = 0; d < D_MODEL; d += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_loadu_ps(wrow + d), acc);
                    logits_out[(size_t) oi * wp.n_vocab + v] = _mm512_reduce_add_ps(acc);
                }
            }
        }

        if (n_outputs > 0) {
            maybe_dump_f32("logits_last", logits_out + (size_t) (n_outputs - 1) * wp.n_vocab, (size_t) wp.n_vocab);
            if (cfg.profile) {
                const uint32_t * lb = reinterpret_cast<const uint32_t *>(logits_out + (size_t) (n_outputs - 1) * wp.n_vocab);
                uint64_t h = 1469598103934665603ull;
                for (int64_t v = 0; v < wp.n_vocab; ++v) { h ^= lb[v]; h *= 1099511628211ull; }
                logits_hash = h;
            }
        }
    }

    const double t_end = now_ms();
    eng.stats.head_ms += (t_end - thd0);
    eng.stats.calls++;
    eng.stats.tokens += (uint64_t) M;
    eng.stats.total_ms += (t_end - t_all0);

    if (cfg.profile) {
        std::fprintf(stderr, "[XDNA-FULL-PREFILL] M=%d (P=%d n_past=%d npu_fa=%d) -> %.1f ms (%.1f tok/s, 0%% GPU)"
                     " | hc=%.1f (prep=%.1f dn=%.1f mid=%.1f up=%.1f post=%.1f) moe=%.1f | hc_pipe=%d hc_ls=%d out=%016llx logits=%016llx"
                     " | shx=%.1f [rtr=%.1f top=%.1f plan=%.1f sgu=%.1f swi=%.1f] rtr_npu=%d"
                     " gdn=%.1f [qkv=%.1f prep=%.1f wy=%.1f out=%.1f] qsa=%.1f [kvi=%.1f fa=%.1f out=%.1f]"
                     " emb=%.1f head=%.1f\n",
                     M, P, kmeta.n_past, (int) kmeta.is_prefix_contiguous, t_end - t_all0, M * 1000.0 / (t_end - t_all0),
                     eng.stats.hc_ms - st0.hc_ms, eng.stats.hc_prep_ms - st0.hc_prep_ms,
                     eng.stats.hc_npu_dn_ms - st0.hc_npu_dn_ms, eng.stats.hc_mid_ms - st0.hc_mid_ms,
                     eng.stats.hc_npu_up_ms - st0.hc_npu_up_ms, eng.stats.hc_post_ms - st0.hc_post_ms,
                     (eng.stats.moe_gu_ms + eng.stats.moe_dn_ms) - (st0.moe_gu_ms + st0.moe_dn_ms),
                     eng.hc_pipe_cur, eng.hc_ls_cur, (unsigned long long) out_hash, (unsigned long long) logits_hash,
                     eng.stats.ffn_shexp_rtr_ms - st0.ffn_shexp_rtr_ms,
                     eng.stats.ffn_rtr_ms - st0.ffn_rtr_ms, eng.stats.ffn_top_ms - st0.ffn_top_ms,
                     eng.stats.ffn_plan_ms - st0.ffn_plan_ms, eng.stats.ffn_sgu_wait_ms - st0.ffn_sgu_wait_ms,
                     eng.stats.ffn_swi_ms - st0.ffn_swi_ms, eng.rtr_npu_cur,
                     (eng.stats.gdn_qkv_ms + eng.stats.gdn_prep_ms + eng.stats.gdn_wy_ms + eng.stats.gdn_out_ms) -
                         (st0.gdn_qkv_ms + st0.gdn_prep_ms + st0.gdn_wy_ms + st0.gdn_out_ms),
                     eng.stats.gdn_qkv_ms - st0.gdn_qkv_ms, eng.stats.gdn_prep_ms - st0.gdn_prep_ms,
                     eng.stats.gdn_wy_ms - st0.gdn_wy_ms, eng.stats.gdn_out_ms - st0.gdn_out_ms,
                     (eng.stats.qsa_kvi_q_ms + eng.stats.qsa_fa_ms + eng.stats.qsa_out_ms) -
                         (st0.qsa_kvi_q_ms + st0.qsa_fa_ms + st0.qsa_out_ms),
                     eng.stats.qsa_kvi_q_ms - st0.qsa_kvi_q_ms, eng.stats.qsa_fa_ms - st0.qsa_fa_ms,
                     eng.stats.qsa_out_ms - st0.qsa_out_ms,
                     eng.stats.emb_ple_ms - st0.emb_ple_ms, eng.stats.head_ms - st0.head_ms);
    }
    return true;
}


bool llama_xdna_mtp_prefill_is_enabled(const llama_model & model, const llama_cparams & cparams, const llama_memory_i * mem,
                                       bool state_rows, size_t n_embd_state) {
    const auto & cfg = get_cfg();
    if (!cfg.enabled || !cfg.mtp_npu) return false;
    if (const char * ctl = std::getenv("LLAMA_XDNA_MTP_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int on = 1;
            const int n = std::fscanf(cf, "%d", &on);
            std::fclose(cf);
            if (n == 1 && on == 0) return false;
        }
    }
    if (model.arch != LLM_ARCH_QWEN4EXP) return false;
    const auto & hp = model.hparams;
    if (hp.n_layer() != N_LAYER || hp.n_embd != D_MODEL || hp.dsv4_hc_mult != HC || hp.hc_low_rank != HC_LR ||
        hp.n_layer_nextn != 1) {
        return false;
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || cparams.embeddings) return false;
    const auto * mem_hyb = dynamic_cast<const llama_memory_hybrid_idx *>(mem);
    if (!mem_hyb || !mem_hyb->get_mem_attn() || !mem_hyb->get_mem_idx() || mem_hyb->get_mem_attn()->get_v_trans()) return false;
    for (auto * r : mem_hyb->get_mem_attn()->get_k_rot()) if (r != nullptr) return false;
    for (auto * r : mem_hyb->get_mem_attn()->get_v_rot()) if (r != nullptr) return false;
    if (state_rows) {
        const ggml_tensor * h = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
        return h && h->type == GGML_TYPE_F32 && h->ne[0] == HC_DIM;
    }
    return n_embd_state == (size_t) HC_DIM;
}

bool llama_xdna_mtp_prefill_run(llama_context & lctx, const llama_ubatch & ubatch, llama_memory_context_i * mctx_base) {
    const auto & cfg = get_cfg();
    const int M = (int) ubatch.n_tokens;
    if (!cfg.enabled || !cfg.mtp_npu || M < (int) cfg.min_m || M > 21504 || ubatch.n_seqs != 1 || ubatch.token == nullptr) {
        return false;
    }

    auto * mem_hyb  = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    auto * mctx_hyb = dynamic_cast<llama_memory_hybrid_idx_context *>(mctx_base);
    if (!mem_hyb || !mctx_hyb || !mem_hyb->get_mem_attn() || !mem_hyb->get_mem_idx() || !mctx_hyb->get_idx()) {
        return false;
    }
    if (mem_hyb->get_mem_attn()->get_v_trans()) return false;
    for (auto * r : mem_hyb->get_mem_attn()->get_k_rot()) if (r != nullptr) return false;
    for (auto * r : mem_hyb->get_mem_attn()->get_v_rot()) if (r != nullptr) return false;

    // h rows: state rows of ctx_state_src's h_nextn device buffer, or host rows
    const auto & cp = lctx.cparams;
    const bool has_rows = ubatch.data && !ubatch.data->embd_state_row.empty();
    const ggml_tensor * h_src = (has_rows && cp.ctx_state_src) ? cp.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (has_rows) {
        if (!h_src || h_src->type != GGML_TYPE_F32 || h_src->ne[0] != HC_DIM ||
            ubatch.data->embd_state_row.size() != (size_t) M) {
            return false;
        }
    } else if (ubatch.embd_state == nullptr) {
        return false;
    }

    const auto & model = lctx.model;
    const auto & hp    = model.hparams;
    const int il = (int) hp.n_layer();
    const int P  = select_dense_p(M);

    auto & eng = get_engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    if (!eng.ensure_init() || !eng.ensure_weights(model) || !eng.ensure_mtp_weights(model)) {
        return false;
    }
    const std::string p_suf = "_p" + std::to_string(P);
    if (!eng.kernels.count("w8_qsa_kvi" + p_suf) || !eng.kernels.count("w8_gdn_qkv" + p_suf)) return false;

    mctx_base->apply();

    const double t0 = now_ms();
    const auto & mw = *eng.mtp;
    const auto & lw = mw.lw;
    const auto & wp = *eng.weights;
    const float eps = hp.f_norm_rms_eps;
    const int n_threads = cfg.n_threads;
    eng.hc_pipe_cur = cfg.hc_pipe;
    eng.hc_ls_cur = cfg.hc_ls;
    if (const char * ctl = std::getenv("LLAMA_XDNA_HC_CTL"); ctl && ctl[0] != '\0') {
        if (FILE * cf = std::fopen(ctl, "r")) {
            int v = 0, w = 0, l = 0;
            const int n = std::fscanf(cf, "%d %d %d", &v, &w, &l);
            if (n >= 1) eng.hc_pipe_cur = v;
            if (n >= 3) eng.hc_ls_cur = l;
            std::fclose(cf);
        }
    }

    eng.res_hc.reserve((size_t) M * HC_DIM * sizeof(uint16_t));
    eng.inject.resize((size_t) M * HC);
    eng.cur_f32.resize((size_t) M * D_MODEL);
    eng.cur_bf16.resize((size_t) M * D_MODEL);
    eng.qsa_k_f32.resize((size_t) M * 512);
    eng.qsa_v_f32.resize((size_t) M * 512);
    eng.qsa_idxq_f32.resize((size_t) M * 512);
    eng.qsa_idxk_f32.resize((size_t) M * 128);
    eng.qsa_idxq_bf16.resize((size_t) M * 512);
    eng.x_bfp_scratch.reserve((size_t) 8 * M * 32 * 9);
    eng.ple_normed.reserve((size_t) M * HC_DIM * sizeof(float));
    float * hbuf = reinterpret_cast<float *>(eng.ple_normed.ptr);

    KPoolMeta km;
    extract_kpool_meta(eng, mctx_hyb, ubatch, km);
    const llama_rope_params rp = model.get_rope_params(cp, il);
    int32_t min_pos = ubatch.pos[0], max_pos = ubatch.pos[0];
    for (int t = 1; t < M; ++t) {
        min_pos = std::min(min_pos, ubatch.pos[t]);
        max_pos = std::max(max_pos, ubatch.pos[t]);
    }
    for (uint32_t p = 0; p < km.n_new; ++p) {
        min_pos = std::min(min_pos, km.new_pool_pos[p]);
        max_pos = std::max(max_pos, km.new_pool_pos[p]);
    }
    RopeCache rope;
    rope.init(rp.n_rot, rp.freq_base, rp.freq_scale, min_pos, max_pos, n_threads);

    // 1. h rows. Token t > 0 reads the h of token t - 1: when the last trunk call left exactly those rows in ple_normed
    // (checked on two rows against the device), pack them from there; else read the device rows.
    std::vector<float> row0(HC_DIM);
    bool host_h = false;
    if (has_rows && eng.hn_host_valid && eng.hn_host_t == h_src && M - 1 <= eng.hn_host_m) {
        const int32_t * rows = ubatch.data->embd_state_row.data();
        bool shift = true;
        for (int t = 1; t < M && shift; ++t) shift = (rows[t] == t - 1);
        if (shift) {
            const size_t row_b = h_src->nb[1];
            std::vector<float> chk(2 * HC_DIM);
            const double tg0 = now_ms();
            ggml_backend_tensor_get(h_src, row0.data(), (size_t) rows[0] * row_b, (size_t) HC_DIM * sizeof(float));
            const double tg1 = now_ms();
            ggml_backend_tensor_get(h_src, chk.data(), 0, (size_t) HC_DIM * sizeof(float));
            const double tg2 = now_ms();
            ggml_backend_tensor_get(h_src, chk.data() + HC_DIM, (size_t) (M - 2) * row_b, (size_t) HC_DIM * sizeof(float));
            if (cfg.profile) {
                std::fprintf(stderr, "[XDNA-MTP-PREFILL] h row reads: %.2f %.2f %.2f ms\n", tg1 - tg0, tg2 - tg1, now_ms() - tg2);
            }
            host_h = std::memcmp(chk.data(), hbuf, (size_t) HC_DIM * sizeof(float)) == 0 &&
                     std::memcmp(chk.data() + HC_DIM, hbuf + (size_t) (M - 2) * HC_DIM, (size_t) HC_DIM * sizeof(float)) == 0;
        }
    }
    if (!host_h) eng.hn_host_valid = false;
    if (host_h) {
    } else if (has_rows) {
        const int32_t * rows = ubatch.data->embd_state_row.data();
        const size_t row_b = h_src->nb[1];
        int t = 0;
        while (t < M) {
            int t1 = t + 1;
            while (t1 < M && rows[t1] == rows[t] + (t1 - t)) ++t1;
            ggml_backend_tensor_get(h_src, hbuf + (size_t) t * HC_DIM, (size_t) rows[t] * row_b, (size_t) (t1 - t) * row_b);
            t = t1;
        }
    } else {
        std::memcpy(hbuf, ubatch.embd_state, (size_t) M * HC_DIM * sizeof(float));
    }
    const double t_h = now_ms();

    // 2. enorm(token embedding) -> cur_f32, hnorm per stream in place
    {
        const auto * tr = ggml_get_type_traits(wp.tok_embd_type);
        GGML_ASSERT(tr && tr->to_float);
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            alignas(64) float e[D_MODEL];
            const uint8_t * er = wp.tok_embd_raw.data() + (size_t) ubatch.token[t] * wp.tok_embd_nb1;
            if (wp.tok_embd_type == GGML_TYPE_F32) {
                std::memcpy(e, er, D_MODEL * sizeof(float));
            } else {
                tr->to_float(er, e, D_MODEL);
            }
            rms_norm_row(e, mw.enorm.data(), eng.cur_f32.data() + (size_t) t * D_MODEL, D_MODEL, eps);
            for (int s = 0; s < HC && !host_h; ++s) {
                float * hs = hbuf + (size_t) t * HC_DIM + (size_t) s * D_MODEL;
                rms_norm_row(hs, mw.hnorm.data() + (size_t) s * D_MODEL, hs, D_MODEL, eps);
            }
        }
    }
    const double t_norm = now_ms();

    // 3. eh_proj: res_hc_s = W_e enorm(e) + W_h hnorm(h_s), 5 GEMMs of the w8_qsa_kvi shape (K 2048 -> N 2048)
    auto & k_eh = eng.kernels.at("w8_qsa_kvi" + p_suf);
    BoBuf * a_bo[2] = { &eng.get_bo("mtp_a0", k_eh.bo_sizes[0]), &eng.get_bo("mtp_a1", k_eh.bo_sizes[0]) };
    BoBuf * yh_bo[2] = { &eng.get_bo("mtp_yh0", k_eh.bo_sizes[2]), &eng.get_bo("mtp_yh1", k_eh.bo_sizes[2]) };
    BoBuf & ye_bo = eng.get_bo("mtp_ye", k_eh.bo_sizes[2]);
    const DenseYLayout yk(8, 4, 2, P, 32);
    auto launch = [&](BoBuf & a, const xrt::bo & w, BoBuf & y) {
        k_eh.run.set_arg(0, a.bo);
        k_eh.run.set_arg(1, w);
        k_eh.run.set_arg(2, y.bo);
        k_eh.run.start();
    };
    auto finish = [&](BoBuf & y) -> bool {
        if (k_eh.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
        invalidate_from_device(y.ptr, k_eh.bo_sizes[2], n_threads);
        return true;
    };
    auto combine = [&](int s, const uint8_t * yh) {
        uint16_t * res = eng.res_hc_ptr();
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int t = 0; t < M; ++t) {
            const size_t ro = yk.row_off(t);
            uint16_t * dst = res + (size_t) t * HC_DIM + (size_t) s * D_MODEL;
            for (int nc = 0; nc < 2; ++nc) {
                for (int nw = 0; nw < 32; ++nw) {
                    const uint8_t * pe = yk.ptr(ye_bo.ptr, 0, nc, nw, ro);
                    const uint8_t * ph = yk.ptr(yh, 0, nc, nw, ro);
                    uint16_t * d = dst + nc * 1024 + nw * 32;
                    fp16_store16(d,      _mm512_add_ps(decode_bfp8_16(pe,       pe + 144), decode_bfp8_16(ph,       ph + 144)));
                    fp16_store16(d + 16, _mm512_add_ps(decode_bfp8_16(pe + 288, pe + 432), decode_bfp8_16(ph + 288, ph + 432)));
                }
            }
        }
    };
    auto pack_h = [&](int s, uint8_t * dst) {
        if (host_h) {
            pack_dense_a_rmsnorm_shift1(row0.data(), hbuf, M, HC_DIM, s * D_MODEL, mw.hnorm.data() + (size_t) s * D_MODEL,
                                        eps, P, dst, n_threads);
        } else {
            pack_dense_a_f32(hbuf, M, HC_DIM, s * D_MODEL, P, 32, 8, dst, n_threads);
        }
    };
    pack_dense_a_f32(eng.cur_f32.data(), M, D_MODEL, 0, P, 32, 8, a_bo[0]->ptr, n_threads);
    launch(*a_bo[0], mw.w_eh_e, ye_bo);
    pack_h(0, a_bo[1]->ptr);
    if (!finish(ye_bo)) return false;
    for (int s = 0; s < HC; ++s) {
        launch(*a_bo[(s + 1) & 1], mw.w_eh_h, *yh_bo[s & 1]);
        if (s + 1 < HC) pack_h(s + 1, a_bo[s & 1]->ptr);
        if (s > 0) combine(s - 1, yh_bo[(s - 1) & 1]->ptr);
        if (!finish(*yh_bo[s & 1])) return false;
    }
    combine(HC - 1, yh_bo[(HC - 1) & 1]->ptr);
    const double t_eh = now_ms();

    // 4. attention HC mix -> dense A of the attention input
    auto & bo_cur_dense_a = eng.get_bo("cur_dense_a", eng.kernels.at("w8_gdn_qkv" + p_suf).bo_sizes[0]);
    const PendingCombine none = { COMB_NONE, nullptr };
    if (!run_hc_mix(eng, M, P, eps, lw.hc_attn_norm,
                    const_cast<xrt::bo &>(lw.w_hc_attn_down), const_cast<xrt::bo &>(lw.w_hc_attn_up),
                    const_cast<xrt::bo &>(lw.w_hc_attn_upgm), bo_cur_dense_a, none, 0u, n_threads)) {
        return false;
    }
    const double t_hc = now_ms();

    // 5. K / V / indexer-K projection, cache writes
    auto & k_kvi    = eng.kernels.at("w8_qsa_kvi" + p_suf);
    auto & bo_kvi_y = eng.get_bo("qsa_kvi_y", k_kvi.bo_sizes[2]);
    k_kvi.run.set_arg(0, bo_cur_dense_a.bo);
    k_kvi.run.set_arg(1, lw.w_qsa_kvi);
    k_kvi.run.set_arg(2, bo_kvi_y.bo);
    k_kvi.run.start();
    if (k_kvi.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
    invalidate_from_device(bo_kvi_y.ptr, k_kvi.bo_sizes[2], n_threads);
    qsa_kvi_unpack_write(eng, lw, mem_hyb, ubatch, km, rope, il, M, P, eps, bo_kvi_y.ptr, false, n_threads);
    const double t_end = now_ms();

    eng.stats.mtp_calls++;
    eng.stats.mtp_ms += t_end - t0;
    if (cfg.profile) {
        std::fprintf(stderr, "[XDNA-MTP-PREFILL] M=%d (P=%d rows=%d host_h=%d) -> %.1f ms | h=%.1f norm=%.1f eh=%.1f hc=%.1f kv=%.1f\n",
                     M, P, (int) has_rows, (int) host_h, t_end - t0, t_h - t0, t_norm - t_h, t_eh - t_norm, t_hc - t_eh, t_end - t_hc);
    }
    return true;
}

void llama_xdna_mtp_dump_cache(const llama_model & model, const llama_memory_i * mem, uint32_t n_tokens) {
    const char * pre = std::getenv("LLAMA_XDNA_MTP_DUMP");
    if (!pre || pre[0] == '\0') return;
    const auto * mh = dynamic_cast<const llama_memory_hybrid_idx *>(mem);
    if (!mh || !mh->get_mem_attn()) return;
    static int n_dump = 0;
    const int il = (int) model.hparams.n_layer();
    const ggml_tensor * ts[4] = { mh->get_mem_attn()->get_k_storage(il), mh->get_mem_attn()->get_v_storage(il),
                                  mh->get_mem_idx() ? mh->get_mem_idx()->get_k_storage(il) : nullptr,
                                  mh->get_mem_idx() ? mh->get_mem_idx()->get_v_storage(il) : nullptr };
    const std::string path = std::string(pre) + "." + std::to_string(n_dump++) + ".bin";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    // per tensor: int64 type, ne0, ne1, nb1, then ne1 rows of nb1 bytes
    std::fwrite(&n_tokens, sizeof(n_tokens), 1, f);
    for (const ggml_tensor * t : ts) {
        int64_t hdr[4] = { t ? (int64_t) t->type : -1, t ? t->ne[0] : 0, t ? t->ne[1] : 0, t ? (int64_t) t->nb[1] : 0 };
        std::fwrite(hdr, sizeof(hdr), 1, f);
        if (!t) continue;
        std::vector<uint8_t> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        std::fwrite(buf.data(), 1, buf.size(), f);
    }
    std::fclose(f);
    std::fprintf(stderr, "[XDNA-MTP-PREFILL] dumped blk.%d caches (%u tokens) to %s\n", il, n_tokens, path.c_str());
}

#endif // GGML_HIP_XDNA_PREFILL
