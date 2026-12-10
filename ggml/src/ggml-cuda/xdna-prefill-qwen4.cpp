// xdna-prefill-qwen4.cpp — AMD XDNA2 (AIE2P 8x4) NPU Prefill Engine for Qwen4-35B-A3B inside ggml-hip.
//
// Hybrid architecture:
//   - Prefill (M >= LLAMA_XDNA_PREFILL_MIN_M, default 512): offloads Routed MoE W4 (Expert-Split Two-Half
//     NC=128 + pure-NPU virtual-expert overflow, 0% dropped tokens, 0% CPU GEMM) and Dense W8 Zero-QEY
//     projections onto the XDNA2 NPU via XRT C++ (xrt::elf, xrt::hw_context, xrt::ext::kernel, xrt::bo).
//   - Decode (M <= 32): 100% untouched! Flows straight into RDNA 3.5 GPU Decode (MXFP4 Decode Shadow +
//     Dec 7 MTP-3 + FlashHead + Hybrid Copy + 64-Wave SWPipe + Trie KV).

#include "xdna-prefill-qwen4.h"

#include "ggml-impl.h"

#include <hip/hip_runtime_api.h>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>

#include <immintrin.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

static constexpr int NCOL = 8;
static constexpr int NROW = 4;
static constexpr int E0   = 133; // AIE2P bfp16ebs8 exponent bias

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
    if (amax == 0.0f) {
        std::memset(out9, 0, 9);
        return;
    }
    float scaled = amax * (1.0f / 127.0f);
    uint32_t bits;
    std::memcpy(&bits, &scaled, 4);
    int exp_u = (int) ((bits >> 23) & 0xFF) - 127;
    if (bits & 0x7FFFFFu) {
        exp_u += 1;
    }
    int exp_b = exp_u + E0;
    if (exp_b < 0) exp_b = 0;
    if (exp_b > 255) exp_b = 255;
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

static inline __m256 fmadd_bfp8(__m256 acc, const uint8_t * __restrict blk9, float wk) {
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (blk9 + 1))));
    return _mm256_fmadd_ps(vf, _mm256_set1_ps(wk * BFP_EXP_LUT[blk9[0]]), acc);
}

// Encode 32 floats to mx4-g32: returns exp_u8 and writes 32 signed int8 in [-8, 7]
static inline uint8_t mx4_g32_encode_32(const float * x, int8_t * out32) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        std::memset(out32, 0, 32);
        return (uint8_t) E0;
    }
    float scaled = amax / 7.0f;
    uint32_t bits;
    std::memcpy(&bits, &scaled, 4);
    int s = (int) ((bits >> 23) & 0xFF) - 127;
    if (bits & 0x7FFFFFu) s += 1;
    int eb = s + E0;
    if (eb < 0) eb = 0;
    if (eb > 255) eb = 255;
    float inv_s = std::ldexp(1.0f, -(eb - E0));
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyintf(x[i] * inv_s);
        if (q < -8) q = -8;
        if (q > 7) q = 7;
        out32[i] = (int8_t) q;
    }
    return (uint8_t) eb;
}

// Encode 32 floats to int8-g32: returns exp_u8 and writes 32 signed int8 in [-128, 127]
static inline uint8_t int8_g32_encode_32(const float * x, int8_t * out32) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        std::memset(out32, 0, 32);
        return (uint8_t) E0;
    }
    float scaled = amax / 127.0f;
    uint32_t bits;
    std::memcpy(&bits, &scaled, 4);
    int s = (int) ((bits >> 23) & 0xFF) - 127;
    if (bits & 0x7FFFFFu) s += 1;
    int eb = s + E0;
    if (eb < 0) eb = 0;
    if (eb > 255) eb = 255;
    float inv_s = std::ldexp(1.0f, -(eb - E0));
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyintf(x[i] * inv_s);
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        out32[i] = (int8_t) q;
    }
    return (uint8_t) eb;
}

static std::string sanitize_filename(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    return out;
}

struct XdnaConfig {
    bool enabled   = false;
    bool op_moe    = false;
    bool op_qkv    = false;
    bool op_out    = false;
    bool op_shexp  = false;
    bool op_hc_up  = false;
    bool profile   = false;
    bool no_disk_cache = false;
    int  min_m     = 512;
    int  moe_rp    = 0;     // 0=auto (4 for M<=2048, 6 for M<=4096, 10_p2 for M>4096), or force 4/6/8
    int  n_threads = 16;
    double max_w_gib = 24.0;
    std::string elf_path;
    std::string cache_dir;
};

static XdnaConfig load_config() {
    XdnaConfig c;
    const char * en = std::getenv("LLAMA_XDNA_PREFILL");
    if (!en || en[0] == '\0' || en[0] == '0') {
        return c;
    }
    c.enabled = true;

    const char * ops = std::getenv("LLAMA_XDNA_PREFILL_OPS");
    std::string ops_s = (ops && ops[0] != '\0') ? std::string(ops) : std::string("moe,dense");
    auto has_tok = [&](const char * tok) -> bool {
        size_t pos = 0;
        const size_t tlen = std::strlen(tok);
        while (pos < ops_s.size()) {
            size_t comma = ops_s.find(',', pos);
            if (comma == std::string::npos) comma = ops_s.size();
            if (comma - pos == tlen && ops_s.compare(pos, tlen, tok) == 0) return true;
            pos = comma + 1;
        }
        return false;
    };
    const bool all_dense = has_tok("dense") || has_tok("all");
    c.op_moe   = has_tok("moe")   || has_tok("all");
    c.op_qkv   = all_dense || has_tok("qkv");
    c.op_out   = all_dense || has_tok("out");
    c.op_shexp = all_dense || has_tok("shexp");
    c.op_hc_up = has_tok("hc_up") || has_tok("all");

    if (const char * v = std::getenv("LLAMA_XDNA_PREFILL_MIN_M")) {
        int m = std::atoi(v);
        if (m >= 128) c.min_m = m;
    }
    if (const char * v = std::getenv("LLAMA_XDNA_MOE_RP")) {
        int rp = std::atoi(v);
        if (rp == 4 || rp == 6 || rp == 8) c.moe_rp = rp;
    }
    if (const char * v = std::getenv("LLAMA_XDNA_THREADS")) {
        int nt = std::atoi(v);
        if (nt >= 1 && nt <= 32) c.n_threads = nt;
    }
    if (const char * v = std::getenv("LLAMA_XDNA_MAX_W_GIB")) {
        double g = std::atof(v);
        if (g > 0.5) c.max_w_gib = g;
    }
    if (const char * v = std::getenv("LLAMA_XDNA_PROFILE")) {
        c.profile = (v[0] != '\0' && v[0] != '0');
    }
    if (const char * v = std::getenv("LLAMA_XDNA_NO_CACHE")) {
        c.no_disk_cache = (v[0] != '\0' && v[0] != '0');
    }
    if (const char * v = std::getenv("LLAMA_XDNA_ELF"); v && v[0] != '\0') {
        c.elf_path = v;
    } else {
        const char * home = std::getenv("HOME");
        c.elf_path = std::string(home ? home : "/home/chihmin") +
            "/.cache/qwen4-npu-prefill/qwen4_llama_prefill_elf/qwen4_llama_prefill.elf";
    }
    if (const char * v = std::getenv("LLAMA_XDNA_CACHE_DIR"); v && v[0] != '\0') {
        c.cache_dir = v;
    } else {
        const char * home = std::getenv("HOME");
        c.cache_dir = std::string(home ? home : "/home/chihmin") +
            "/.cache/qwen4-npu-prefill/gguf_weight_cache";
    }
    return c;
}

static const XdnaConfig & get_cfg() {
    static const XdnaConfig cfg = load_config();
    return cfg;
}

// Reusable pinned host buffer (hipHostMalloc -> fast SDMA D2H/H2D copy engine, 0% GPU shaders!)
struct PinnedHostBuf {
    void * ptr = nullptr;
    size_t cap = 0;

    void * ensure(size_t bytes) {
        if (bytes <= cap && ptr != nullptr) return ptr;
        if (ptr != nullptr) {
            (void) hipHostFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        size_t alloc_sz = ((bytes + 4095) / 4096) * 4096;
        hipError_t err = hipHostMalloc(&ptr, alloc_sz, hipHostMallocDefault);
        if (err != hipSuccess) {
            ptr = nullptr;
            cap = 0;
            return nullptr;
        }
        cap = alloc_sz;
        return ptr;
    }

    ~PinnedHostBuf() {
        if (ptr != nullptr) {
            (void) hipHostFree(ptr);
        }
    }
};

struct KernelSlot {
    xrt::kernel kern;
    xrt::run run;
};

struct MoeLayerWeights {
    xrt::bo w_gu[2]; // 142,606,336 B each (Half 0: e=0..127, Half 1: e=128..255)
    xrt::bo w_dn[2]; //  71,303,168 B each
    uint8_t * w_gu_p[2] = { nullptr, nullptr };
    uint8_t * w_dn_p[2] = { nullptr, nullptr };
};

struct DenseWeights {
    xrt::bo w_bo[2]; // [0] for single call, [0..1] for N=2048 SPLIT_K (attn_output/ssm_out)
    int n_bos = 1;
};

struct DenseOpStats {
    int calls = 0;
    int chunks = 0;
    int launches = 0;
    double gpu_prev_ms = 0.0;
    double pack_d2h_ms = 0.0;
    double nt_copy_ms = 0.0;
    double npu_run_ms = 0.0;
    double bo_sync_ms = 0.0;
    double copy_y_ms = 0.0;
    double h2d_unpack_ms = 0.0;
    double total_ms = 0.0;
};

struct ProfileStats {
    int moe_calls = 0;
    double moe_total_ms = 0.0;
    double moe_gpu_prev_ms = 0.0;
    double moe_d2h_h2d_ms = 0.0;
    double moe_part_ms = 0.0;
    double moe_quant_ms = 0.0;
    double moe_gather_h0_ms = 0.0;
    double moe_npu_gu0_ms = 0.0;
    double moe_npu_gu1_ms = 0.0;
    double moe_npu_dn0_ms = 0.0;
    double moe_npu_dn1_ms = 0.0;
    double moe_scatter_h1_ms = 0.0;
    double moe_ov_plan_ms = 0.0;
    double moe_ov_gu_ms = 0.0;
    double moe_ov_dn_ms = 0.0;
    uint64_t moe_ov_jobs = 0;
    uint64_t moe_ov_batches = 0;
    uint64_t moe_ov_tier_batches[5] = { 0 }; // hot16_p4, hot32_p2, ov32_rp8, ov16_rp8, ov16_rp4
    uint64_t moe_total_pairs = 0;
    uint64_t moe_overflow_pairs = 0;
    int moe_max_exp_load = 0;
    // Expert load histogram: [0], [1..32], [33..64], [65..128], [129..256], [257..512], [513..1024], [1025..2048], [2049+]
    uint64_t moe_load_hist[9] = { 0 };
    uint64_t moe_load_pairs[9] = { 0 };

    int dense_calls = 0;
    double dense_total_ms = 0.0;
    double dense_gpu_prev_ms = 0.0;
    double dense_pack_ms = 0.0;
    double dense_nt_copy_ms = 0.0;
    double dense_npu_run_ms = 0.0;
    double dense_bo_sync_ms = 0.0;
    double dense_copy_y_ms = 0.0;
    double dense_unpack_ms = 0.0;
    std::map<std::string, DenseOpStats> dense_by_op;

    int w_cache_hits = 0;
    int w_cache_misses = 0;
    double w_load_ms = 0.0;

    // Exact gap tracker between consecutive NPU hook exit -> next NPU hook entry (excluding weight loads)
    double last_exit_ms = 0.0;
    std::string last_op;
    std::map<std::string, std::pair<int, double>> gap_by_trans;

    void record_gap(const char * cur_op, double enter_ms, double wload_delta_ms) {
        if (last_exit_ms > 0.0) {
            double g = (enter_ms - last_exit_ms) - wload_delta_ms;
            if (g > 0.0 && g < 2000.0) { // ignore idle pauses between separate HTTP requests
                auto & e = gap_by_trans[last_op + "->" + cur_op];
                e.first++;
                e.second += g;
            }
        }
    }
    void mark_exit(const char * cur_op, double exit_ms) {
        last_op = cur_op;
        last_exit_ms = exit_ms;
    }
};

struct XdnaEngine {
    std::mutex mu;
    bool initialized = false;
    bool ok = false;

    xrt::device dev;
    xrt::elf elf;
    xrt::hw_context ctx;
    std::unordered_map<std::string, KernelSlot> kernels;

    // Reusable activation/output XRT BOs (100% Pure-NPU + Zen 5 AVX-512 NT-Store host coherence; ZERO GPU shaders!)
    struct BoBuf {
        xrt::bo bo;
        uint8_t * ptr = nullptr;
        size_t size = 0;
    };
    std::unordered_map<std::string, BoBuf> scratch_bos;

    // Reusable pinned host staging buffers (SDMA D2H/H2D copy engine ONLY; 0% GPU shaders!)
    PinnedHostBuf h_x, h_g, h_rms, h_ids, h_w, h_es, h_out;
    std::vector<int32_t> tok_idx_h0, tok_idx_h1;
    std::vector<uint8_t> rcnt_scratch;
    std::vector<uint8_t> x_bfp_scratch; // [8 * M * 32 * 9]

    // Weight caches keyed by GPU tensor pointer (stable for model lifetime!)
    std::unordered_map<const void *, std::unique_ptr<MoeLayerWeights>> moe_w_cache;
    std::unordered_map<const void *, std::unique_ptr<DenseWeights>> dense_w_cache;
    size_t total_w_bytes = 0;

    ProfileStats stats;

    ~XdnaEngine() {
        if (get_cfg().profile && (stats.moe_calls > 0 || stats.dense_calls > 0)) {
            const double moe_npu_main = stats.moe_npu_gu0_ms + stats.moe_npu_gu1_ms + stats.moe_npu_dn0_ms + stats.moe_npu_dn1_ms;
            const double moe_ov_tot   = stats.moe_ov_plan_ms + stats.moe_ov_gu_ms + stats.moe_ov_dn_ms;
            std::fprintf(stderr,
                "\n[XDNA-PREFILL PROFILE]\n"
                "  Weight cache: hits=%d misses=%d load=%.1f ms total_w=%.2f GiB\n"
                "  MoE  calls=%d total=%.1f ms (gpu_prev=%.1f d2h+h2d=%.1f part=%.1f quant=%.1f gath0=%.1f | main=%.1f [gu0=%.1f gu1=%.1f dn0=%.1f dn1=%.1f] sc1=%.1f | ov=%.1f [plan=%.1f gu=%.1f dn=%.1f jobs=%llu batches=%llu])\n"
                "       pairs=%llu overflow=%llu (%.3f%%) max_exp_load=%d\n",
                stats.w_cache_hits, stats.w_cache_misses, stats.w_load_ms, total_w_bytes / (1024.0 * 1024.0 * 1024.0),
                stats.moe_calls, stats.moe_total_ms, stats.moe_gpu_prev_ms, stats.moe_d2h_h2d_ms,
                stats.moe_part_ms, stats.moe_quant_ms, stats.moe_gather_h0_ms,
                moe_npu_main, stats.moe_npu_gu0_ms, stats.moe_npu_gu1_ms, stats.moe_npu_dn0_ms, stats.moe_npu_dn1_ms,
                stats.moe_scatter_h1_ms, moe_ov_tot, stats.moe_ov_plan_ms, stats.moe_ov_gu_ms, stats.moe_ov_dn_ms,
                (unsigned long long) stats.moe_ov_jobs, (unsigned long long) stats.moe_ov_batches,
                (unsigned long long) stats.moe_total_pairs, (unsigned long long) stats.moe_overflow_pairs,
                stats.moe_total_pairs ? (100.0 * stats.moe_overflow_pairs / stats.moe_total_pairs) : 0.0,
                stats.moe_max_exp_load);
            if (stats.moe_calls > 0) {
                static const char * kLabels[9] = { "0", "1..32", "33..64", "65..128", "129..256", "257..512", "513..1024", "1025..2048", "2049+" };
                std::fprintf(stderr, "       exp_load_hist:");
                for (int b = 0; b < 9; ++b) {
                    std::fprintf(stderr, " [%s]=%llu(%.1f%%p)", kLabels[b],
                        (unsigned long long) stats.moe_load_hist[b],
                        stats.moe_total_pairs ? (100.0 * stats.moe_load_pairs[b] / stats.moe_total_pairs) : 0.0);
                }
                std::fprintf(stderr, "\n       ov_tiers: hot16_p4=%llu hot32_p2=%llu ov32_rp8=%llu ov16_rp8=%llu ov16_rp4=%llu\n",
                    (unsigned long long) stats.moe_ov_tier_batches[0],
                    (unsigned long long) stats.moe_ov_tier_batches[1],
                    (unsigned long long) stats.moe_ov_tier_batches[2],
                    (unsigned long long) stats.moe_ov_tier_batches[3],
                    (unsigned long long) stats.moe_ov_tier_batches[4]);
            }
            std::fprintf(stderr,
                "  Dense calls=%d total=%.1f ms (gpu_prev=%.1f pack+d2h=%.1f nt_cp=%.1f npu_run=%.1f bo_sync=%.1f cp_y=%.1f h2d+unpk=%.1f)\n",
                stats.dense_calls, stats.dense_total_ms, stats.dense_gpu_prev_ms, stats.dense_pack_ms,
                stats.dense_nt_copy_ms, stats.dense_npu_run_ms, stats.dense_bo_sync_ms,
                stats.dense_copy_y_ms, stats.dense_unpack_ms);
            for (const auto & kv : stats.dense_by_op) {
                const auto & s = kv.second;
                std::fprintf(stderr,
                    "    %-12s calls=%4d lnch=%4d tot=%7.1f (prev=%6.1f pack=%5.1f nt=%5.1f npu=%6.1f sync=%5.1f cpy=%5.1f unpk=%5.1f)\n",
                    kv.first.c_str(), s.calls, s.launches, s.total_ms,
                    s.gpu_prev_ms, s.pack_d2h_ms, s.nt_copy_ms, s.npu_run_ms, s.bo_sync_ms, s.copy_y_ms, s.h2d_unpack_ms);
            }
            if (!stats.gap_by_trans.empty()) {
                double tot_gap = 0.0;
                for (const auto & kv : stats.gap_by_trans) tot_gap += kv.second.second;
                std::fprintf(stderr, "  Between-hook host/CPU gaps (total=%.1f ms):\n", tot_gap);
                for (const auto & kv : stats.gap_by_trans) {
                    if (kv.second.second >= 5.0) {
                        std::fprintf(stderr, "    %-24s n=%4d tot=%7.1f ms (avg=%.2f ms)\n",
                            kv.first.c_str(), kv.second.first, kv.second.second, kv.second.second / kv.second.first);
                    }
                }
            }
        }
    }

    bool ensure_init() {
        if (initialized) return ok;
        initialized = true;
        const auto & cfg = get_cfg();
        if (!cfg.enabled) return false;
        try {
            if (!fs::exists(cfg.elf_path)) {
                std::fprintf(stderr, "[XDNA-PREFILL] ELF not found: %s (falling back to GPU)\n", cfg.elf_path.c_str());
                return false;
            }
            if (!cfg.no_disk_cache) {
                fs::create_directories(cfg.cache_dir);
            }
            dev = xrt::device(0);
            elf = xrt::elf(cfg.elf_path);
            ctx = xrt::hw_context(dev, elf);
            for (const auto & ek : elf.get_kernels()) {
                std::string nm = ek.get_name();
                KernelSlot ks;
                ks.kern = xrt::ext::kernel(ctx, nm + ":sequence");
                ks.run  = xrt::run(ks.kern);
                kernels.emplace(nm, std::move(ks));
            }
            ok = true;
            std::fprintf(stderr,
                "[XDNA-PREFILL] Initialized AMD XDNA2 NPU (%zu kernels from %s) | ops: moe=%d qkv=%d out=%d shexp=%d hc_up=%d | min_m=%d | threads=%d | pure_npu_cpu_glue=1 (0%% GPU shaders)\n",
                kernels.size(), cfg.elf_path.c_str(),
                (int) cfg.op_moe, (int) cfg.op_qkv, (int) cfg.op_out, (int) cfg.op_shexp, (int) cfg.op_hc_up,
                cfg.min_m, cfg.n_threads);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "[XDNA-PREFILL] Init failed: %s (falling back to GPU)\n", e.what());
            ok = false;
        }
        return ok;
    }

    BoBuf & get_scratch_bo(const std::string & tag, size_t bytes) {
        auto & b = scratch_bos[tag];
        if (b.size < bytes) {
            b.bo   = xrt::bo(dev, bytes, xrt::bo::flags::host_only, 0);
            b.ptr  = b.bo.map<uint8_t *>();
            b.size = bytes;
            // Pre-fault & flush ALL 4 KiB pages ONCE at allocation so subsequent AVX-512 NT-stores
            // never trigger Linux kernel demand-paging cached zero-fills!
            std::memset(b.ptr, 0, bytes);
            b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        return b;
    }

    bool read_file_into_bo(const std::string & path, xrt::bo & bo, size_t expected_bytes) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.seekg(0, std::ios::end);
        if ((size_t) f.tellg() != expected_bytes) return false;
        f.seekg(0, std::ios::beg);
        uint8_t * p = bo.map<uint8_t *>();
        f.read(reinterpret_cast<char *>(p), (std::streamsize) expected_bytes);
        if (!f) return false;
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return true;
    }

    void write_bo_to_file(const std::string & path, const uint8_t * p, size_t bytes) {
        if (get_cfg().no_disk_cache) return;
        std::string tmp = path + ".tmp." + std::to_string(::getpid());
        std::ofstream f(tmp, std::ios::binary);
        if (f) {
            f.write(reinterpret_cast<const char *>(p), (std::streamsize) bytes);
            f.close();
            if (f) {
                std::error_code ec;
                fs::rename(tmp, path, ec);
            }
        }
    }

    // Load or pack MoE W4 weights (Two-Half Expert-Split: H0=0..127, H1=128..255)
    MoeLayerWeights * get_moe_weights(const ggml_tensor * src0_up,
                                      const ggml_tensor * src0_gate,
                                      const ggml_tensor * src0_down) {
        auto it = moe_w_cache.find(src0_up->data);
        if (it != moe_w_cache.end()) {
            return it->second.get();
        }
        static constexpr size_t GU_HALF_BYTES = (size_t) 8 * 128 * 32 * 4352; // 142,606,336 B
        static constexpr size_t DN_HALF_BYTES = (size_t) 8 * 128 * 32 * 2176; //  71,303,168 B
        static constexpr size_t LAYER_BYTES   = 2 * GU_HALF_BYTES + 2 * DN_HALF_BYTES; // 427.8 MB
        if ((total_w_bytes + LAYER_BYTES) > (size_t) (get_cfg().max_w_gib * 1024.0 * 1024.0 * 1024.0)) {
            return nullptr;
        }

        const double t0 = now_ms();
        const auto & cfg = get_cfg();
        std::string base_nm = sanitize_filename(std::string(src0_up->name));
        std::string f_gu0 = cfg.cache_dir + "/moe_" + base_nm + "_t" + std::to_string((int) src0_up->type) + "_gu0.bin";
        std::string f_gu1 = cfg.cache_dir + "/moe_" + base_nm + "_t" + std::to_string((int) src0_up->type) + "_gu1.bin";
        std::string f_dn0 = cfg.cache_dir + "/moe_" + base_nm + "_t" + std::to_string((int) src0_down->type) + "_dn0.bin";
        std::string f_dn1 = cfg.cache_dir + "/moe_" + base_nm + "_t" + std::to_string((int) src0_down->type) + "_dn1.bin";

        auto mw = std::make_unique<MoeLayerWeights>();
        for (int h = 0; h < 2; ++h) {
            mw->w_gu[h] = xrt::bo(dev, GU_HALF_BYTES, xrt::bo::flags::host_only, 0);
            mw->w_dn[h] = xrt::bo(dev, DN_HALF_BYTES, xrt::bo::flags::host_only, 0);
            mw->w_gu_p[h] = mw->w_gu[h].map<uint8_t *>();
            mw->w_dn_p[h] = mw->w_dn[h].map<uint8_t *>();
        }

        bool loaded = !cfg.no_disk_cache &&
            read_file_into_bo(f_gu0, mw->w_gu[0], GU_HALF_BYTES) &&
            read_file_into_bo(f_gu1, mw->w_gu[1], GU_HALF_BYTES) &&
            read_file_into_bo(f_dn0, mw->w_dn[0], DN_HALF_BYTES) &&
            read_file_into_bo(f_dn1, mw->w_dn[1], DN_HALF_BYTES);

        if (loaded) {
            stats.w_cache_hits++;
        } else {
            stats.w_cache_misses++;
            const auto * tr_up = ggml_get_type_traits(src0_up->type);
            const auto * tr_dn = ggml_get_type_traits(src0_down->type);
            if (!tr_up || !tr_up->to_float || !tr_dn || !tr_dn->to_float) {
                return nullptr;
            }
            const size_t nb_up = ggml_nbytes(src0_up);
            const size_t nb_gt = ggml_nbytes(src0_gate);
            const size_t nb_dn = ggml_nbytes(src0_down);
            std::vector<uint8_t> raw_up(nb_up), raw_gt(nb_gt), raw_dn(nb_dn);
            if (hipMemcpy(raw_up.data(), src0_up->data, nb_up, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(raw_gt.data(), src0_gate->data, nb_gt, hipMemcpyDeviceToHost) != hipSuccess ||
                hipMemcpy(raw_dn.data(), src0_down->data, nb_dn, hipMemcpyDeviceToHost) != hipSuccess) {
                return nullptr;
            }
            const size_t exp_stride_gu = src0_up->nb[2];
            const size_t row_stride_gu = src0_up->nb[1];
            const size_t exp_stride_dn = src0_down->nb[2];
            const size_t row_stride_dn = src0_down->nb[1];

            // Pack Gate+Up (interleaved per nw: cb0=gate[0..7], cb1=gate[8..15], cb2=up[0..7], cb3=up[8..15])
            for (int h = 0; h < 2; ++h) {
                uint8_t * out_gu = mw->w_gu_p[h];
                #pragma omp parallel for num_threads(cfg.n_threads) schedule(static)
                for (int e_loc = 0; e_loc < 128; ++e_loc) {
                    const int e = h * 128 + e_loc;
                    const uint8_t * g_exp = raw_gt.data() + (size_t) e * exp_stride_gu;
                    const uint8_t * u_exp = raw_up.data() + (size_t) e * exp_stride_gu;
                    float row_f[2048];
                    int8_t m32[32];
                    for (int nw = 0; nw < 32; ++nw) {
                        for (int cb = 0; cb < 4; ++cb) {
                            const bool is_up = (cb >= 2);
                            const int sub8   = (cb & 1) * 8;
                            const uint8_t * base_e = is_up ? u_exp : g_exp;
                            for (int nl = 0; nl < 8; ++nl) {
                                const int row = nw * 16 + sub8 + nl;
                                tr_up->to_float(base_e + (size_t) row * row_stride_gu, row_f, 2048);
                                for (int col = 0; col < 8; ++col) {
                                    uint8_t * obj = out_gu + (((size_t) col * 128 + e_loc) * 32 + nw) * 4352;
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
                                                uint8_t lo = (uint8_t) (mp[2 * b] & 0xF);
                                                uint8_t hi = (uint8_t) (mp[2 * b + 1] & 0xF);
                                                cd[b] = (uint8_t) (lo | (hi << 4));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                mw->w_gu[h].sync(XCL_BO_SYNC_BO_TO_DEVICE);

                // Pack Down (CH=4, nt=2, KB=16, NW=32, W_OBJ=2176)
                uint8_t * out_dn = mw->w_dn_p[h];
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
                                        uint8_t * obj = out_dn + (((size_t) col * 128 + e_loc) * 32 + nw) * 2176;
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
                                                    uint8_t lo = (uint8_t) (mp[2 * b] & 0xF);
                                                    uint8_t hi = (uint8_t) (mp[2 * b + 1] & 0xF);
                                                    cd[b] = (uint8_t) (lo | (hi << 4));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                mw->w_dn[h].sync(XCL_BO_SYNC_BO_TO_DEVICE);
            }
            write_bo_to_file(f_gu0, mw->w_gu_p[0], GU_HALF_BYTES);
            write_bo_to_file(f_gu1, mw->w_gu_p[1], GU_HALF_BYTES);
            write_bo_to_file(f_dn0, mw->w_dn_p[0], DN_HALF_BYTES);
            write_bo_to_file(f_dn1, mw->w_dn_p[1], DN_HALF_BYTES);
        }

        stats.w_load_ms += (now_ms() - t0);
        total_w_bytes += LAYER_BYTES;
        auto * ret = mw.get();
        moe_w_cache.emplace(src0_up->data, std::move(mw));
        return ret;
    }

    // Pack Dense W8-g32 matrix [N_slice, K_slice] into [col(8)][NW_tot][mants | exps]
    void pack_dense_w8_slice(const uint8_t * raw_src,
                             size_t row_stride,
                             ggml_type wtype,
                             int N_off, int N_slice,
                             int K_off, int K_total,
                             int KB, int CH,
                             uint8_t * dst_col_major,
                             int nc_stride_objs,
                             int nc_idx) {
        const auto * tr = ggml_get_type_traits(wtype);
        const int nt = NCOL / CH;
        const int NW_tot = N_slice / (nt * 32);
        const int G = KB / 4;
        const size_t mant_bytes = (size_t) 2 * KB * 2 * 64;
        const size_t exp_bytes  = (size_t) 2 * G * 2 * 8;
        const size_t W_OBJ      = mant_bytes + exp_bytes;
        const int n_threads     = get_cfg().n_threads;

        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int nw = 0; nw < NW_tot; ++nw) {
            std::vector<float> row_f(K_total);
            int8_t m32[32];
            for (int nt_i = 0; nt_i < nt; ++nt_i) {
                for (int q = 0; q < 2; ++q) {
                    for (int j = 0; j < 2; ++j) {
                        for (int nl = 0; nl < 8; ++nl) {
                            const int row = N_off + ((nt_i * NW_tot + nw) * 32 + (q * 2 + j) * 8 + nl);
                            tr->to_float(raw_src + (size_t) row * row_stride, row_f.data(), K_total);
                            for (int ch_c = 0; ch_c < CH; ++ch_c) {
                                const int col = nt_i * CH + ch_c;
                                uint8_t * obj = dst_col_major + ((size_t) col * nc_stride_objs + (size_t) nc_idx * NW_tot + nw) * W_OBJ;
                                uint8_t * mp  = obj;
                                uint8_t * ep  = obj + mant_bytes;
                                for (int g = 0; g < G; ++g) {
                                    uint8_t eb = int8_g32_encode_32(row_f.data() + K_off + ch_c * KB * 8 + g * 32, m32);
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

    DenseWeights * get_dense_weights(const ggml_tensor * src0,
                                     const ggml_tensor * src0_gate, // non-null for fused shexp_gu
                                     int KB, int CH, int NC, int NW, int split_k) {
        const void * key = src0->data;
        auto it = dense_w_cache.find(key);
        if (it != dense_w_cache.end()) {
            return it->second.get();
        }
        const int G = KB / 4;
        const size_t W_OBJ = (size_t) 2 * KB * 2 * 64 + (size_t) 2 * G * 2 * 8;
        const int n_bos = (split_k == 1 && src0->ne[1] == 2048) ? 2 : 1;
        const size_t bo_bytes = (size_t) NCOL * NC * NW * W_OBJ;
        if ((total_w_bytes + bo_bytes * n_bos) > (size_t) (get_cfg().max_w_gib * 1024.0 * 1024.0 * 1024.0)) {
            return nullptr;
        }

        const double t0 = now_ms();
        const auto & cfg = get_cfg();
        std::string nm = sanitize_filename(std::string(src0->name)) +
            (src0_gate ? ("_" + sanitize_filename(std::string(src0_gate->name))) : "") +
            "_t" + std::to_string((int) src0->type);

        auto dw = std::make_unique<DenseWeights>();
        dw->n_bos = n_bos;
        bool loaded = !cfg.no_disk_cache;
        for (int b = 0; b < n_bos; ++b) {
            dw->w_bo[b] = xrt::bo(dev, bo_bytes, xrt::bo::flags::host_only, 0);
            std::string fp = (split_k == 2)
                ? (cfg.cache_dir + "/w8_" + nm + "_w2k.bin")
                : (cfg.cache_dir + "/w8_" + nm + "_b" + std::to_string(b) + ".bin");
            if (loaded && !read_file_into_bo(fp, dw->w_bo[b], bo_bytes)) {
                loaded = false;
            }
        }

        // Fast-path: for split_k == 2, if legacy _b0/_b1 exist on disk, interleave columns directly (zero GGUF dequant!)
        if (!loaded && split_k == 2 && !cfg.no_disk_cache) {
            const size_t half_bytes = bo_bytes / 2;
            std::string fp0 = cfg.cache_dir + "/w8_" + nm + "_b0.bin";
            std::string fp1 = cfg.cache_dir + "/w8_" + nm + "_b1.bin";
            std::ifstream f0(fp0, std::ios::binary), f1(fp1, std::ios::binary);
            if (f0 && f1) {
                f0.seekg(0, std::ios::end); f1.seekg(0, std::ios::end);
                if ((size_t) f0.tellg() == half_bytes && (size_t) f1.tellg() == half_bytes) {
                    f0.seekg(0, std::ios::beg); f1.seekg(0, std::ios::beg);
                    std::vector<uint8_t> buf0(half_bytes), buf1(half_bytes);
                    f0.read(reinterpret_cast<char *>(buf0.data()), (std::streamsize) half_bytes);
                    f1.read(reinterpret_cast<char *>(buf1.data()), (std::streamsize) half_bytes);
                    if (f0 && f1) {
                        uint8_t * dst = dw->w_bo[0].map<uint8_t *>();
                        const size_t half_col = half_bytes / NCOL;
                        for (int c = 0; c < NCOL; ++c) {
                            std::memcpy(dst + (size_t) c * 2 * half_col,            buf0.data() + (size_t) c * half_col, half_col);
                            std::memcpy(dst + (size_t) c * 2 * half_col + half_col, buf1.data() + (size_t) c * half_col, half_col);
                        }
                        dw->w_bo[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
                        write_bo_to_file(cfg.cache_dir + "/w8_" + nm + "_w2k.bin", dst, bo_bytes);
                        loaded = true;
                    }
                }
            }
        }

        if (loaded) {
            stats.w_cache_hits++;
        } else {
            stats.w_cache_misses++;
            const size_t nb0 = ggml_nbytes(src0);
            std::vector<uint8_t> raw0(nb0);
            if (hipMemcpy(raw0.data(), src0->data, nb0, hipMemcpyDeviceToHost) != hipSuccess) {
                return nullptr;
            }
            if (src0_gate != nullptr) {
                // Fused shexp Gate+Up: [Gate(512); Up(512)] -> N=1024 (NC=1, NW=32, CH=8, KB=32)
                const size_t nbg = ggml_nbytes(src0_gate);
                std::vector<uint8_t> rawg(nbg);
                if (hipMemcpy(rawg.data(), src0_gate->data, nbg, hipMemcpyDeviceToHost) != hipSuccess) {
                    return nullptr;
                }
                uint8_t * dst = dw->w_bo[0].map<uint8_t *>();
                // First 16 NWs = Gate (rows 0..511), Next 16 NWs = Up (rows 0..511)
                pack_dense_w8_slice(rawg.data(), src0_gate->nb[1], src0_gate->type,
                                    0, 512, 0, (int) src0->ne[0], KB, CH, dst, 32, 0);
                pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type,
                                    0, 512, 0, (int) src0->ne[0], KB, CH, dst, 32, 1);
                dw->w_bo[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
                write_bo_to_file(cfg.cache_dir + "/w8_" + nm + "_b0.bin", dst, bo_bytes);
            } else if (split_k == 2) {
                // Single-BO K=4096, N=2048 -> NC=4: (N0,K0), (N0,K1), (N1,K0), (N1,K1)
                uint8_t * dst = dw->w_bo[0].map<uint8_t *>();
                pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type,    0, 1024,    0, 4096, KB, CH, dst, 4 * NW, 0);
                pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type,    0, 1024, 2048, 4096, KB, CH, dst, 4 * NW, 1);
                pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type, 1024, 1024,    0, 4096, KB, CH, dst, 4 * NW, 2);
                pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type, 1024, 1024, 2048, 4096, KB, CH, dst, 4 * NW, 3);
                dw->w_bo[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
                write_bo_to_file(cfg.cache_dir + "/w8_" + nm + "_w2k.bin", dst, bo_bytes);
            } else if (split_k) {
                // K=4096, N=2048 -> 2 BOs of N=1024 each, each has NC=2 K-halves (0..2047, 2048..4095)
                for (int b = 0; b < n_bos; ++b) {
                    uint8_t * dst = dw->w_bo[b].map<uint8_t *>();
                    pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type,
                                        b * 1024, 1024, 0, 4096, KB, CH, dst, 2 * NW, 0);
                    pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type,
                                        b * 1024, 1024, 2048, 4096, KB, CH, dst, 2 * NW, 1);
                    dw->w_bo[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
                    write_bo_to_file(cfg.cache_dir + "/w8_" + nm + "_b" + std::to_string(b) + ".bin", dst, bo_bytes);
                }
            } else {
                uint8_t * dst = dw->w_bo[0].map<uint8_t *>();
                pack_dense_w8_slice(raw0.data(), src0->nb[1], src0->type,
                                    0, (int) src0->ne[1], 0, (int) src0->ne[0], KB, CH, dst, NC * NW, 0);
                dw->w_bo[0].sync(XCL_BO_SYNC_BO_TO_DEVICE);
                write_bo_to_file(cfg.cache_dir + "/w8_" + nm + "_b0.bin", dst, bo_bytes);
            }
        }

        stats.w_load_ms += (now_ms() - t0);
        total_w_bytes += bo_bytes * n_bos;
        auto * ret = dw.get();
        dense_w_cache.emplace(key, std::move(dw));
        return ret;
    }
};

static XdnaEngine & get_engine() {
    static XdnaEngine eng;
    return eng;
}

// -----------------------------------------------------------------------------
// Exact AVX-512 Host Glue Kernels for MoE W4 (NT-Store Zero-Sync!)
// -----------------------------------------------------------------------------

// Quantize X [M, 2048] (F32 or BF16) -> x_bfp_scratch [col(8)][M][KB(32)][9 B]
static void quant_x_to_moe_scratch(const void * x_in,
                                   size_t row_stride_bytes,
                                   bool is_bf16,
                                   uint8_t * x_bfp_scratch,
                                   int M,
                                   int n_threads) {
    static constexpr int KB = 32;
    static constexpr size_t tok_col_bytes = KB * 9; // 288 B
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const uint8_t * row_b = reinterpret_cast<const uint8_t *>(x_in) + (size_t) t * row_stride_bytes;
        for (int c = 0; c < 8; ++c) {
            uint8_t * dst = x_bfp_scratch + ((size_t) c * M + t) * tok_col_bytes;
            if (is_bf16) {
                const uint16_t * rp = reinterpret_cast<const uint16_t *>(row_b) + c * 256;
                for (int kb = 0; kb < KB; ++kb) {
                    quant_bf16_block8(rp + kb * 8, dst + kb * 9);
                }
            } else {
                const float * rp = reinterpret_cast<const float *>(row_b) + c * 256;
                for (int kb = 0; kb < KB; ++kb) {
                    quant_f32_block8(_mm256_loadu_ps(rp + kb * 8), dst + kb * 9);
                }
            }
        }
    }
}

// Gather-pack 128 experts of half `h` into moe_gu_a BO using 64-byte NT-stores (ZERO bo.sync(TO_DEVICE)!)
// Gather-pack NC experts into moe_gu_a BO using 64-byte NT-stores (ZERO bo.sync(TO_DEVICE)!)
// Layout: [col(8)][e_loc(NC)][p(P)][rcore(4)][rp_pair(RP/2)][KB(32)][16][9 B]
static void gather_moe_gu_nc(const int32_t * tok_idx, // [NC, cap]
                             const uint8_t * x_bfp_scratch,
                             uint8_t * a_out,
                             int M, int NC, int RP, int P, int n_threads) {
    static const uint8_t ZERO_ROW[32 * 9] = { 0 };
    static constexpr int KB = 32;
    const int rows_per_p = 32 * RP;
    const int cap = P * rows_per_p;
    const int n_pairs = RP / 2;
    const size_t pair_bytes = (size_t) 2 * KB * 72; // 4,608 B (exact 72 x 64 B!)
    const size_t a_obj = (size_t) n_pairs * pair_bytes;
    const size_t exp_bytes = (size_t) P * 4 * a_obj;
    const size_t col_stride = (size_t) NC * exp_bytes;
    const size_t tok_col_bytes = (size_t) KB * 9;

    for (int c = 0; c < 8; ++c) {
        const uint8_t * c_base = x_bfp_scratch + (size_t) c * M * tok_col_bytes;
        uint8_t * dst_c = a_out + (size_t) c * col_stride;
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int e = 0; e < NC; ++e) {
            const int32_t * etoks = tok_idx + (size_t) e * cap;
            uint8_t * dst_e = dst_c + (size_t) e * exp_bytes;
            for (int p = 0; p < P; ++p) {
                for (int rcore = 0; rcore < 4; ++rcore) {
                    uint8_t * dst_r = dst_e + ((size_t) p * 4 + rcore) * a_obj;
                    for (int pp = 0; pp < n_pairs; ++pp) {
                        uint8_t * dst = dst_r + (size_t) pp * pair_bytes;
                        const uint8_t * ptrs[16];
                        const int base_r = p * rows_per_p + rcore * (8 * RP) + pp * 16;
                        for (int r = 0; r < 16; ++r) {
                            int ti = etoks[base_r + r];
                            ptrs[r] = (ti >= 0) ? (c_base + (size_t) ti * tok_col_bytes) : ZERO_ROW;
                            _mm_prefetch((const char *) ptrs[r], _MM_HINT_T0);
                            _mm_prefetch((const char *) (ptrs[r] + 128), _MM_HINT_T0);
                        }
                        alignas(64) uint8_t tile[4608];
                        for (int kb = 0; kb < KB; ++kb) {
                            uint8_t * d = tile + (size_t) kb * 144;
                            const size_t ko = (size_t) kb * 9;
                            for (int r = 0; r < 16; ++r) {
                                copy9(d + r * 9, ptrs[r] + ko);
                            }
                        }
                        if (((uintptr_t) dst & 63u) == 0) {
                            for (int off = 0; off < 4608; off += 64) {
                                _mm512_stream_si512((__m512i *) (dst + off),
                                                    _mm512_load_si512((const __m512i *) (tile + off)));
                            }
                        } else {
                            std::memcpy(dst, tile, 4608);
                        }
                    }
                }
            }
        }
    }
    _mm_sfence();
}

// Direct zero-transpose BF16 (moe_gu FUSE_SWIGLU=1 output) -> BFP16EBS8 (moe_dn input) with 64B NT-stores!
// mg_y layout: [rcore(4)][e(NC)][p(P)][nw(32)][rp_pair(RP/2)][r2(2)][c2(2)][r8(8)][c8(8)] uint16
// md_a layout: [col(8)][e(NC)][p(P)][rcore(4)][rp_pair(RP/2)][kb(16)][r16(16)][9 B] (cols 4..7 mirror 0..3!)
static void repack_gu_bf16_to_dn_bfp_nc(const uint16_t * mg_y,
                                        uint8_t * md_a,
                                        int NC, int RP, int P, int n_threads) {
    const int n_pairs = RP / 2;
    const size_t pair_bfp_bytes = (size_t) 16 * 16 * 9; // 2,304 B = 36 x 64 B!
    const size_t a_obj = (size_t) n_pairs * pair_bfp_bytes;
    const size_t exp_a_bytes = (size_t) P * 4 * a_obj;
    const size_t col_a_stride = (size_t) NC * exp_a_bytes;

    // mg_y strides in uint16 elements
    const size_t y_pair_elems = (size_t) 2 * 2 * 8 * 8; // 256 bf16
    const size_t y_nw_elems   = (size_t) n_pairs * y_pair_elems;
    const size_t y_p_elems    = (size_t) 32 * y_nw_elems;
    const size_t y_e_elems    = (size_t) P * y_p_elems;
    const size_t y_rc_elems   = (size_t) NC * y_e_elems;

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int e = 0; e < NC; ++e) {
        alignas(64) uint8_t tile[2304];
        for (int p = 0; p < P; ++p) {
            for (int rcore = 0; rcore < 4; ++rcore) {
                const uint16_t * y_base = mg_y + (size_t) rcore * y_rc_elems + (size_t) e * y_e_elems + (size_t) p * y_p_elems;
                for (int pp = 0; pp < n_pairs; ++pp) {
                    const size_t a_off_in_col = (size_t) e * exp_a_bytes + ((size_t) p * 4 + rcore) * a_obj + (size_t) pp * pair_bfp_bytes;
                    for (int c_dn = 0; c_dn < 4; ++c_dn) {
                        const int nw0 = c_dn * 8;
                        for (int nw_sub = 0; nw_sub < 8; ++nw_sub) {
                            const uint16_t * yp = y_base + (size_t) (nw0 + nw_sub) * y_nw_elems + (size_t) pp * y_pair_elems;
                            for (int c2 = 0; c2 < 2; ++c2) {
                                const int kb = nw_sub * 2 + c2;
                                uint8_t * dst_kb = tile + (size_t) kb * 144;
                                // r2=0 (rows 0..7)
                                const uint16_t * s0 = yp + (size_t) c2 * 64;
                                for (int r8 = 0; r8 < 8; ++r8) {
                                    quant_bf16_block8(s0 + r8 * 8, dst_kb + r8 * 9);
                                }
                                // r2=1 (rows 8..15)
                                const uint16_t * s1 = yp + (size_t) (2 + c2) * 64;
                                for (int r8 = 0; r8 < 8; ++r8) {
                                    quant_bf16_block8(s1 + r8 * 8, dst_kb + (8 + r8) * 9);
                                }
                            }
                        }
                        uint8_t * d0 = md_a + (size_t) c_dn * col_a_stride + a_off_in_col;
                        uint8_t * d1 = md_a + (size_t) (c_dn + 4) * col_a_stride + a_off_in_col;
                        if (((uintptr_t) d0 & 63u) == 0 && ((uintptr_t) d1 & 63u) == 0) {
                            for (int off = 0; off < 2304; off += 64) {
                                __m512i v = _mm512_load_si512((const __m512i *) (tile + off));
                                _mm512_stream_si512((__m512i *) (d0 + off), v);
                                _mm512_stream_si512((__m512i *) (d1 + off), v);
                            }
                        } else {
                            std::memcpy(d0, tile, 2304);
                            std::memcpy(d1, tile, 2304);
                        }
                    }
                }
            }
        }
    }
    _mm_sfence();
}

// Exact weighted scatter-reduce directly from native moe_dn OUT_BFP=1 output into F32 y_out [M, 2048]!
// md_y layout: [nt(2)][ys(2)][e_loc(NC)][p(P)][nw(32)][rpj(2)][rp_pair(RP/2)][q(2)][cb_hi(2)][r2(2)][r8(8)][9 B]
struct TokSlotRef {
    int32_t e_loc; // 0..NC-1 if active, else -1
    int32_t slot;  // 0..cap-1
    float   w;
};

static void scatter_reduce_moe_dn_nc_f32(const uint8_t * md_y,
                                         const TokSlotRef * refs, // [M * 8]
                                         float * y_out,           // [M * 2048]
                                         int M, int NC, int RP, int P,
                                         bool accumulate,
                                         int n_threads) {
    const int n_pairs = RP / 2;
    const int rows_per_p = 32 * RP;
    const size_t pair_bytes = (size_t) 8 * 72;          // 576 B (2*2*2 blocks of 72B)
    const size_t rpj_bytes  = (size_t) n_pairs * pair_bytes;
    const size_t nw_bytes   = (size_t) 2 * rpj_bytes;   // RPJ = 2
    const size_t p_bytes    = (size_t) 32 * nw_bytes;
    const size_t e_bytes    = (size_t) P * p_bytes;
    const size_t ys_bytes   = (size_t) NC * e_bytes;
    const size_t nt_bytes   = (size_t) 2 * ys_bytes;

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < M; ++t) {
        const TokSlotRef * tr = refs + (size_t) t * 8;
        const uint8_t * base0[8];
        const uint8_t * base1[8];
        float ws[8];
        int cnt = 0;
        for (int k = 0; k < 8; ++k) {
            if (tr[k].e_loc < 0) continue;
            const int s = tr[k].slot;
            const int p = s / rows_per_p;
            const int rem = s % rows_per_p;
            const int rcore = rem / (8 * RP);
            const int ys = rcore >> 1;
            const int rpj = rcore & 1;
            const int in_c = rem % (8 * RP);
            const int pp = in_c >> 4;
            const int r2 = (in_c >> 3) & 1;
            const int r8 = in_c & 7;
            const size_t off = (size_t) ys * ys_bytes
                             + (size_t) tr[k].e_loc * e_bytes
                             + (size_t) p * p_bytes
                             + (size_t) rpj * rpj_bytes
                             + (size_t) pp * pair_bytes
                             + (size_t) r2 * 72
                             + (size_t) r8 * 9;
            base0[cnt] = md_y + off;
            base1[cnt] = md_y + nt_bytes + off;
            ws[cnt]    = tr[k].w;
            cnt++;
        }
        float * out = y_out + (size_t) t * 2048;
        if (!accumulate && cnt == 0) {
            std::memset(out, 0, 2048 * sizeof(float));
            continue;
        }
        if (cnt == 0) continue;

        for (int nt_i = 0; nt_i < 2; ++nt_i) {
            const uint8_t ** bs = (nt_i == 0) ? base0 : base1;
            float * out_nt = out + nt_i * 1024;
            for (int nw = 0; nw < 32; ++nw) {
                const size_t nw_off = (size_t) nw * nw_bytes;
                __m256 a0, a1, a2, a3;
                if (accumulate) {
                    a0 = _mm256_loadu_ps(out_nt + nw * 32 + 0);
                    a1 = _mm256_loadu_ps(out_nt + nw * 32 + 8);
                    a2 = _mm256_loadu_ps(out_nt + nw * 32 + 16);
                    a3 = _mm256_loadu_ps(out_nt + nw * 32 + 24);
                } else {
                    a0 = _mm256_setzero_ps();
                    a1 = _mm256_setzero_ps();
                    a2 = _mm256_setzero_ps();
                    a3 = _mm256_setzero_ps();
                }
                for (int i = 0; i < cnt; ++i) {
                    const uint8_t * p0 = bs[i] + nw_off;
                    const float w = ws[i];
                    a0 = fmadd_bfp8(a0, p0 + 0,   w);
                    a1 = fmadd_bfp8(a1, p0 + 288, w);
                    a2 = fmadd_bfp8(a2, p0 + 144, w);
                    a3 = fmadd_bfp8(a3, p0 + 432, w);
                }
                _mm256_storeu_ps(out_nt + nw * 32 + 0,  a0);
                _mm256_storeu_ps(out_nt + nw * 32 + 8,  a1);
                _mm256_storeu_ps(out_nt + nw * 32 + 16, a2);
                _mm256_storeu_ps(out_nt + nw * 32 + 24, a3);
            }
        }
    }
}

// Fast 64-byte NT-store copy of packed mx4-g32 expert weights for virtual-expert ov{16|32} batches (ZERO bo.sync!)
static void copy_ov_weights_nt(const int * job_exp_ids, int n_jobs, int NC_ov,
                               const MoeLayerWeights * mw,
                               uint8_t * ov_w_gu, uint8_t * ov_w_dn,
                               int n_threads) {
    static constexpr size_t GU_EXP_COL = (size_t) 32 * 4352; // 139,264 B (exact 2176 x 64 B)
    static constexpr size_t DN_EXP_COL = (size_t) 32 * 2176; //  69,632 B (exact 1088 x 64 B)
    #pragma omp parallel for collapse(2) num_threads(n_threads) schedule(static)
    for (int col = 0; col < 8; ++col) {
        for (int j = 0; j < n_jobs; ++j) {
            const int e  = job_exp_ids[j];
            const int h  = (e >= 128) ? 1 : 0;
            const int el = e - h * 128;
            const uint8_t * sg = mw->w_gu_p[h] + ((size_t) col * 128 + el) * GU_EXP_COL;
            uint8_t       * dg = ov_w_gu       + ((size_t) col * NC_ov + j) * GU_EXP_COL;
            if (((uintptr_t) dg & 63u) == 0 && ((uintptr_t) sg & 63u) == 0) {
                for (size_t off = 0; off < GU_EXP_COL; off += 64) {
                    _mm512_stream_si512((__m512i *) (dg + off), _mm512_load_si512((const __m512i *) (sg + off)));
                }
            } else {
                std::memcpy(dg, sg, GU_EXP_COL);
            }
            const uint8_t * sd = mw->w_dn_p[h] + ((size_t) col * 128 + el) * DN_EXP_COL;
            uint8_t       * dd = ov_w_dn       + ((size_t) col * NC_ov + j) * DN_EXP_COL;
            if (((uintptr_t) dd & 63u) == 0 && ((uintptr_t) sd & 63u) == 0) {
                for (size_t off = 0; off < DN_EXP_COL; off += 64) {
                    _mm512_stream_si512((__m512i *) (dd + off), _mm512_load_si512((const __m512i *) (sd + off)));
                }
            } else {
                std::memcpy(dd, sd, DN_EXP_COL);
            }
        }
    }
    _mm_sfence();
}

// -----------------------------------------------------------------------------
// Exact Zen 5 AVX-512 NT-Store Host Glue Kernels for Dense W8 (ZERO GPU shaders!)
// -----------------------------------------------------------------------------

static inline float cpu_fast_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float cpu_fast_silu(float x) {
    float cx = (x < -40.0f) ? -40.0f : ((x > 40.0f) ? 40.0f : x);
    return x / (1.0f + std::exp(-cx));
}

static inline __m256 decode_bfp8_scaled(const uint8_t * __restrict blk9, float out_scale) {
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *) (blk9 + 1))));
    return _mm256_mul_ps(vf, _mm256_set1_ps(BFP_EXP_LUT[blk9[0]] * out_scale));
}

// Pack [valid_m, CH*KB*8] (F32 or BF16, optional fused head_dim=128 RMSNorm + sigmoid gate)
// directly into XRT host_only BO with 64-byte NT-stores (ZERO bo.sync(TO_DEVICE), ZERO GPU shaders!).
// Layout: [col(8)][p(P)][rcore(4)][rp(4)][kb(KB)][r16(16)][9 B] (cols 4..7 mirror 0..3 when CH==4).
static void pack_dense_a_v11_cpu(const uint8_t * h_x,
                                 size_t row_stride_x,
                                 bool is_bf16,
                                 const uint8_t * h_g,
                                 size_t row_stride_g,
                                 const float * h_rms_w,
                                 float rms_eps,
                                 int row_offset,
                                 int valid_m,
                                 int k_offset,
                                 int P, int KB, int CH,
                                 uint8_t * dst_a,
                                 int n_threads) {
    const size_t tile_bytes = (size_t) KB * 16 * 9; // 1152 / 2304 / 4608 B (always exact 64B multiple!)
    const size_t a_obj      = (size_t) 4 * tile_bytes;
    const size_t col_stride = (size_t) P * 4 * a_obj;
    const int n_tiles = P * 16; // (p, rcore, rp)

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int p     = ti >> 4;
        const int rcore = (ti >> 2) & 3;
        const int rp    = ti & 3;
        const int m_base = p * 256 + rcore * 64 + rp * 16;
        const size_t off_in_col = ((size_t) p * 4 + rcore) * a_obj + (size_t) rp * tile_bytes;

        alignas(64) uint8_t tile[4608]; // max KB=32 -> 4608 B
        if (m_base >= valid_m) {
            std::memset(tile, 0, tile_bytes);
            for (int c = 0; c < CH; ++c) {
                uint8_t * d0 = dst_a + (size_t) c * col_stride + off_in_col;
                if (((uintptr_t) d0 & 63u) == 0) {
                    const __m512i z = _mm512_setzero_si512();
                    for (size_t off = 0; off < tile_bytes; off += 64) {
                        _mm512_stream_si512((__m512i *) (d0 + off), z);
                    }
                    if (CH == 4) {
                        uint8_t * d1 = dst_a + (size_t) (c + 4) * col_stride + off_in_col;
                        for (size_t off = 0; off < tile_bytes; off += 64) {
                            _mm512_stream_si512((__m512i *) (d1 + off), z);
                        }
                    }
                } else {
                    std::memset(d0, 0, tile_bytes);
                    if (CH == 4) std::memset(dst_a + (size_t) (c + 4) * col_stride + off_in_col, 0, tile_bytes);
                }
            }
            continue;
        }

        const int r_lim = std::min(16, valid_m - m_base);
        for (int c = 0; c < CH; ++c) {
            const int k_col0 = k_offset + c * KB * 8;
            if (r_lim < 16) {
                std::memset(tile, 0, tile_bytes);
            }
            for (int r = 0; r < r_lim; ++r) {
                const int row_i = row_offset + m_base + r;
                const uint8_t * row_x = h_x + (size_t) row_i * row_stride_x;
                if (h_g == nullptr) {
                    if (is_bf16) {
                        const uint16_t * sp = reinterpret_cast<const uint16_t *>(row_x) + k_col0;
                        for (int kb = 0; kb < KB; ++kb) {
                            quant_bf16_block8(sp + kb * 8, tile + (size_t) kb * 144 + r * 9);
                        }
                    } else {
                        const float * sp = reinterpret_cast<const float *>(row_x) + k_col0;
                        for (int kb = 0; kb < KB; ++kb) {
                            quant_f32_block8(_mm256_loadu_ps(sp + kb * 8), tile + (size_t) kb * 144 + r * 9);
                        }
                    }
                } else {
                    const float * sp = reinterpret_cast<const float *>(row_x) + k_col0;
                    const float * gp = reinterpret_cast<const float *>(h_g + (size_t) row_i * row_stride_g) + k_col0;
                    if (h_rms_w != nullptr) {
                        // head_dim = 128 = 16 consecutive kb blocks of 8
                        for (int hb = 0; hb < KB; hb += 16) {
                            __m256 vss = _mm256_setzero_ps();
                            for (int dk = 0; dk < 16; ++dk) {
                                __m256 xv = _mm256_loadu_ps(sp + (hb + dk) * 8);
                                vss = _mm256_fmadd_ps(xv, xv, vss);
                            }
                            __m128 hi = _mm256_extractf128_ps(vss, 1);
                            __m128 lo = _mm256_castps256_ps128(vss);
                            __m128 s4 = _mm_add_ps(lo, hi);
                            __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                            __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
                            const float inv_rms = 1.0f / std::sqrt(_mm_cvtss_f32(s1) * (1.0f / 128.0f) + rms_eps);
                            for (int dk = 0; dk < 16; ++dk) {
                                const int kb = hb + dk;
                                float tmp[8];
                                for (int i = 0; i < 8; ++i) {
                                    tmp[i] = sp[kb * 8 + i] * inv_rms * h_rms_w[dk * 8 + i] * cpu_fast_sigmoid(gp[kb * 8 + i]);
                                }
                                quant_f32_block8(_mm256_loadu_ps(tmp), tile + (size_t) kb * 144 + r * 9);
                            }
                        }
                    } else {
                        for (int kb = 0; kb < KB; ++kb) {
                            float tmp[8];
                            for (int i = 0; i < 8; ++i) {
                                tmp[i] = sp[kb * 8 + i] * cpu_fast_sigmoid(gp[kb * 8 + i]);
                            }
                            quant_f32_block8(_mm256_loadu_ps(tmp), tile + (size_t) kb * 144 + r * 9);
                        }
                    }
                }
            }
            uint8_t * d0 = dst_a + (size_t) c * col_stride + off_in_col;
            if (((uintptr_t) d0 & 63u) == 0) {
                if (CH == 4) {
                    uint8_t * d1 = dst_a + (size_t) (c + 4) * col_stride + off_in_col;
                    for (size_t off = 0; off < tile_bytes; off += 64) {
                        __m512i v = _mm512_load_si512((const __m512i *) (tile + off));
                        _mm512_stream_si512((__m512i *) (d0 + off), v);
                        _mm512_stream_si512((__m512i *) (d1 + off), v);
                    }
                } else {
                    for (size_t off = 0; off < tile_bytes; off += 64) {
                        _mm512_stream_si512((__m512i *) (d0 + off),
                                            _mm512_load_si512((const __m512i *) (tile + off)));
                    }
                }
            } else {
                std::memcpy(d0, tile, tile_bytes);
                if (CH == 4) {
                    std::memcpy(dst_a + (size_t) (c + 4) * col_stride + off_in_col, tile, tile_bytes);
                }
            }
        }
    }
    _mm_sfence();
}

// Unpack native Dense W8 OUT_BFP=1 output BO directly into contiguous host F32 buffer [valid_m, dst_stride]
// Supports fuse_swiglu, split_k={0,1,2}, out_scale, col_offset — 100% pure Zen 5 AVX-512 CPU (0% GPU shaders!).
static void unpack_dense_bfp_to_f32_cpu(const uint8_t * src,
                                        float * dst,
                                        size_t dst_stride,
                                        int valid_m,
                                        int P, int NC, int NW, int CH, int YS,
                                        int split_k, bool fuse_swiglu,
                                        float out_scale, int col_offset,
                                        int n_threads) {
    const int nt  = 8 / CH;
    const int RPJ = 4 / YS;
    const int n_out_c8 = fuse_swiglu ? 64
                       : (split_k == 2 ? (nt * (NC >> 1) * NW * 4)
                                       : (split_k ? (nt * NW * 4) : (nt * NC * NW * 4)));

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int m = 0; m < valid_m; ++m) {
        const int p     = m >> 8;
        const int rem   = m & 255;
        const int rcore = rem >> 6;
        const int ys    = rcore / RPJ;
        const int rpj   = rcore % RPJ;
        const int in_c  = rem & 63;
        const int rp    = in_c >> 4;
        const int r2    = (in_c >> 3) & 1;
        const int r8    = in_c & 7;

        float * dst_row = dst + (size_t) m * dst_stride + col_offset;

        if (fuse_swiglu) {
            for (int c8 = 0; c8 < n_out_c8; ++c8) {
                const int nw_g = c8 >> 2;
                const int nw_u = 16 + nw_g;
                const int q    = (c8 >> 1) & 1;
                const int cb   = c8 & 1;
                const size_t idx_g = (((((((((size_t) ys * NC + 0) * P + p) * NW + nw_g) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                const size_t idx_u = (((((((((size_t) ys * NC + 0) * P + p) * NW + nw_u) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                const uint8_t * pg = src + idx_g * 72 + r8 * 9;
                const uint8_t * pu = src + idx_u * 72 + r8 * 9;
                const float sg = BFP_EXP_LUT[pg[0]];
                const float su = BFP_EXP_LUT[pu[0]];
                float * op = dst_row + c8 * 8;
                for (int i = 0; i < 8; ++i) {
                    op[i] = cpu_fast_silu((float) (int8_t) pg[1 + i] * sg) * ((float) (int8_t) pu[1 + i] * su);
                }
            }
        } else if (split_k == 2) {
            const int half_c8 = nt * NW * 4;
            for (int c8 = 0; c8 < n_out_c8; ++c8) {
                const int n_half = c8 / half_c8;
                const int remh   = c8 % half_c8;
                const int nt_i   = remh / (NW * 4);
                const int remc   = remh % (NW * 4);
                const int nw     = remc >> 2;
                const int q      = (remc >> 1) & 1;
                const int cb     = remc & 1;
                const int nc0    = n_half * 2;
                const size_t idx0 = ((((((((((size_t) nt_i * YS + ys) * NC + nc0) * P + p) * NW + nw) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                const size_t idx1 = ((((((((((size_t) nt_i * YS + ys) * NC + (nc0 + 1)) * P + p) * NW + nw) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                __m256 v0 = decode_bfp8_scaled(src + idx0 * 72 + r8 * 9, out_scale);
                __m256 v1 = decode_bfp8_scaled(src + idx1 * 72 + r8 * 9, out_scale);
                _mm256_storeu_ps(dst_row + c8 * 8, _mm256_add_ps(v0, v1));
            }
        } else if (split_k) {
            for (int c8 = 0; c8 < n_out_c8; ++c8) {
                const int nt_i = c8 / (NW * 4);
                const int remc = c8 % (NW * 4);
                const int nw   = remc >> 2;
                const int q    = (remc >> 1) & 1;
                const int cb   = remc & 1;
                __m256 acc = _mm256_setzero_ps();
                for (int nc = 0; nc < NC; ++nc) {
                    const size_t idx = ((((((((((size_t) nt_i * YS + ys) * NC + nc) * P + p) * NW + nw) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                    acc = fmadd_bfp8(acc, src + idx * 72 + r8 * 9, out_scale);
                }
                _mm256_storeu_ps(dst_row + c8 * 8, acc);
            }
        } else {
            const int n_per_nt = NC * NW * 4;
            for (int c8 = 0; c8 < n_out_c8; ++c8) {
                const int nt_i = c8 / n_per_nt;
                const int rem0 = c8 % n_per_nt;
                const int nc   = rem0 / (NW * 4);
                const int rem1 = rem0 % (NW * 4);
                const int nw   = rem1 >> 2;
                const int q    = (rem1 >> 1) & 1;
                const int cb   = rem1 & 1;
                const size_t idx = ((((((((((size_t) nt_i * YS + ys) * NC + nc) * P + p) * NW + nw) * RPJ + rpj) * 4 + rp) * 2 + q) * 2 + cb) * 2 + r2);
                _mm256_storeu_ps(dst_row + c8 * 8, decode_bfp8_scaled(src + idx * 72 + r8 * 9, out_scale));
            }
        }
    }
}

} // anonymous namespace

// =============================================================================
// Public Hook Implementations
// =============================================================================

bool ggml_cuda_xdna_prefill_enabled() {
    return get_cfg().enabled;
}

int ggml_cuda_xdna_prefill_min_m() {
    return get_cfg().min_m;
}

bool ggml_cuda_xdna_prefill_moe_glu_down(
        void * hip_stream,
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
    GGML_UNUSED(glu);
    GGML_UNUSED(dst_down);

    const auto & cfg = get_cfg();
    if (!cfg.enabled || !cfg.op_moe) return false;
    if (!dst_reduced || !moe_weights || !src0_up || !src0_gate || !src0_down || !src1 || !ids) return false;

    const int64_t K_gu          = src0_up->ne[0];
    const int64_t N_ff          = src0_up->ne[1];
    const int64_t n_experts     = src0_up->ne[2];
    const int64_t N_out         = src0_down->ne[1];
    const int64_t ne11          = src1->ne[1];
    const int64_t M             = src1->ne[2];
    const int64_t n_expert_used = ids->ne[0];

    if (M < cfg.min_m || ne11 != 1 || K_gu != 2048 || N_ff != 512 ||
        n_experts != 256 || N_out != 2048 || n_expert_used != 8) {
        return false;
    }
    // Keep MTP drafter (blk.40) on GPU
    if (std::strstr(src0_up->name, "blk.40.") != nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(src0_up) || !ggml_is_contiguous(src0_gate) || !ggml_is_contiguous(src0_down)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        ids->type != GGML_TYPE_I32 || moe_weights->type != GGML_TYPE_F32 ||
        dst_reduced->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_reduced)) {
        return false;
    }

    auto & eng = get_engine();
    std::lock_guard<std::mutex> lock(eng.mu);
    if (!eng.ensure_init()) return false;

    const double w0_ms = eng.stats.w_load_ms;
    MoeLayerWeights * mw = eng.get_moe_weights(src0_up, src0_gate, src0_down);
    if (!mw) return false;
    const double w_delta_ms = eng.stats.w_load_ms - w0_ms;

    // Select optimal (RP, P) kernel pair for batch size M
    // Respect explicit LLAMA_XDNA_PREFILL_RP={4,6,8,10}; auto uses RP=4 (M<=2048), RP=8 (M>2048).
    // Note: RP=8 (cap=256) + ov32_rp8 is faster and strictly verified across all M (including M=8192!).
    int RP = 8, P = 1;
    const char * k_gu_nm = "moe_gu_h_rp8";
    const char * k_dn_nm = "moe_dn_h_rp8";
    if (cfg.moe_rp == 10) {
        RP = 10; P = 2;
        k_gu_nm = "moe_gu_h_rp10_p2";
        k_dn_nm = "moe_dn_h_rp10_p2";
    } else if (cfg.moe_rp == 4 || (cfg.moe_rp == 0 && M <= 2048)) {
        RP = 4; P = 1;
        k_gu_nm = "moe_gu_h_rp4";
        k_dn_nm = "moe_dn_h_rp4";
    } else if (cfg.moe_rp == 6) {
        RP = 6; P = 1;
        k_gu_nm = "moe_gu_h_rp6";
        k_dn_nm = "moe_dn_h_rp6";
    }
    auto it_gu = eng.kernels.find(k_gu_nm);
    auto it_dn = eng.kernels.find(k_dn_nm);
    if (it_gu == eng.kernels.end() || it_dn == eng.kernels.end()) {
        return false;
    }

    const double t_all0 = now_ms();
    if (cfg.profile) eng.stats.record_gap("moe", t_all0, w_delta_ms);
    hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
    const bool x_bf16 = (src1->type == GGML_TYPE_BF16);
    const size_t x_row_b   = src1->nb[2];
    const size_t x_comp_b  = (size_t) 2048 * (x_bf16 ? 2 : 4);
    const size_t x_bytes   = (size_t) M * x_comp_b;
    const size_t id_row_b  = ids->nb[1];
    const size_t id_bytes  = (size_t) M * id_row_b;
    const size_t w_bytes   = (size_t) M * 8 * sizeof(float);
    const size_t out_bytes = (size_t) M * 2048 * sizeof(float);

    void * hx = eng.h_x.ensure(x_bytes);
    void * hi = eng.h_ids.ensure(id_bytes);
    void * hw = eng.h_w.ensure(w_bytes);
    void * ho = eng.h_out.ensure(out_bytes);
    float * hes = nullptr;
    if (moe_expert_scale) {
        hes = reinterpret_cast<float *>(eng.h_es.ensure(w_bytes));
    }
    if (!hx || !hi || !hw || !ho || (moe_expert_scale && !hes)) return false;

    double moe_prev_ms = 0.0;
    if (cfg.profile) {
        const double tp0 = now_ms();
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
        moe_prev_ms = now_ms() - tp0;
    }

    // Stage 0a: SDMA D2H copy of X + routing metadata (0% GPU shaders!)
    const double t_d2h0 = now_ms();
    hipError_t cp_x = (x_row_b == x_comp_b)
        ? hipMemcpyAsync(hx, src1->data, x_bytes, hipMemcpyDeviceToHost, stream)
        : hipMemcpy2DAsync(hx, x_comp_b, src1->data, x_row_b, x_comp_b, (size_t) M, hipMemcpyDeviceToHost, stream);
    if (cp_x != hipSuccess ||
        hipMemcpyAsync(hi, ids->data, id_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(hw, moe_weights->data, w_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess ||
        (moe_expert_scale && hipMemcpyAsync(hes, moe_expert_scale->data, w_bytes, hipMemcpyDeviceToHost, stream) != hipSuccess) ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    const double t_d2h1 = now_ms();

    // Partition all M*8 token-expert assignments on CPU (0% dropped tokens, 0% GPU shaders!)
    const double t_part0 = now_ms();
    const int cap = P * 32 * RP;
    eng.tok_idx_h0.assign((size_t) 128 * cap, -1);
    eng.tok_idx_h1.assign((size_t) 128 * cap, -1);
    std::vector<TokSlotRef> refs_h0((size_t) M * 8, { -1, 0, 0.0f });
    std::vector<TokSlotRef> refs_h1((size_t) M * 8, { -1, 0, 0.0f });
    std::vector<std::vector<std::pair<int32_t, float>>> ov_by_exp(256);
    size_t ov_total_pairs = 0;
    int exp_cnt[256] = { 0 };

    const int si1 = (int) (id_row_b / sizeof(int32_t));
    const int32_t * ids_p = reinterpret_cast<const int32_t *>(hi);
    const float * w_p     = reinterpret_cast<const float *>(hw);
    int max_load = 0;

    for (int t = 0; t < (int) M; ++t) {
        const int32_t * row_id = ids_p + (size_t) t * si1;
        const float * row_w    = w_p + (size_t) t * 8;
        const float * row_es   = hes ? (hes + (size_t) t * 8) : nullptr;
        for (int k = 0; k < 8; ++k) {
            const int e = row_id[k];
            const float w = row_w[k] * (row_es ? row_es[k] : 1.0f);
            const int slot = exp_cnt[e]++;
            if (exp_cnt[e] > max_load) max_load = exp_cnt[e];
            if (slot < cap) {
                if (e < 128) {
                    eng.tok_idx_h0[(size_t) e * cap + slot] = t;
                    refs_h0[(size_t) t * 8 + k] = { e, slot, w };
                } else {
                    const int el = e - 128;
                    eng.tok_idx_h1[(size_t) el * cap + slot] = t;
                    refs_h1[(size_t) t * 8 + k] = { el, slot, w };
                }
            } else {
                ov_by_exp[e].push_back({ t, w });
                ov_total_pairs++;
            }
        }
    }

    if (cfg.profile) {
        for (int e = 0; e < 256; ++e) {
            const int c = exp_cnt[e];
            int b = 0;
            if      (c == 0)     b = 0;
            else if (c <= 32)    b = 1;
            else if (c <= 64)    b = 2;
            else if (c <= 128)   b = 3;
            else if (c <= 256)   b = 4;
            else if (c <= 512)   b = 5;
            else if (c <= 1024)  b = 6;
            else if (c <= 2048)  b = 7;
            else                 b = 8;
            eng.stats.moe_load_hist[b]++;
            eng.stats.moe_load_pairs[b] += (uint64_t) c;
        }
    }
    const double t_part1 = now_ms();

    // Ensure scratch XRT BOs for pure-NPU Two-Half double-buffered pipeline!
    const size_t mg_a_sz = (size_t) 8 * 128 * P * 4 * (RP * 32 * 72);
    const size_t mg_y_sz = (size_t) 4 * 128 * P * 32 * 1 * (RP * 2 * 64 * 2);
    const size_t md_a_sz = (size_t) 8 * 128 * P * 4 * (RP * 16 * 72);
    const size_t md_y_sz = (size_t) 4 * 128 * P * 32 * 2 * (RP * 4 * 72);

    auto & mg_a0 = eng.get_scratch_bo("mg_a0", mg_a_sz);
    auto & mg_a1 = eng.get_scratch_bo("mg_a1", mg_a_sz);
    auto & mg_y0 = eng.get_scratch_bo("mg_y0", mg_y_sz);
    auto & mg_y1 = eng.get_scratch_bo("mg_y1", mg_y_sz);
    auto & md_a0 = eng.get_scratch_bo("md_a0", md_a_sz);
    auto & md_a1 = eng.get_scratch_bo("md_a1", md_a_sz);
    auto & md_y0 = eng.get_scratch_bo("md_y0", md_y_sz);
    auto & md_y1 = eng.get_scratch_bo("md_y1", md_y_sz);

    const size_t scr_sz = (size_t) 8 * M * 32 * 9;
    if (eng.x_bfp_scratch.size() < scr_sz) eng.x_bfp_scratch.resize(scr_sz);

    // Stage 0b: Zen 5 16T AVX-512 quantize X -> x_bfp_scratch + NT-store gather Half 0 -> mg_a0
    const double t_q0 = now_ms();
    quant_x_to_moe_scratch(hx, x_comp_b, x_bf16, eng.x_bfp_scratch.data(), (int) M, cfg.n_threads);
    const double t_g0 = now_ms();
    gather_moe_gu_nc(eng.tok_idx_h0.data(), eng.x_bfp_scratch.data(), mg_a0.ptr, (int) M, 128, RP, P, cfg.n_threads);
    mg_a0.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, mg_a_sz, 0);
    const double t_g1 = now_ms();

    auto & r_gu = it_gu->second.run;
    auto & r_dn = it_dn->second.run;
    float * h_out_f32 = reinterpret_cast<float *>(ho);

    // Stage 1: NPU moe_gu(Half 0) || CPU 16T AVX-512 NT-store gather(Half 1 -> mg_a1.ptr)
    const double t_s1 = now_ms();
    r_gu.set_arg(0, mg_a0.bo);
    r_gu.set_arg(1, mw->w_gu[0]);
    r_gu.set_arg(2, mg_y0.bo);
    r_gu.start();
    gather_moe_gu_nc(eng.tok_idx_h1.data(), eng.x_bfp_scratch.data(), mg_a1.ptr, (int) M, 128, RP, P, cfg.n_threads);
    mg_a1.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, mg_a_sz, 0);
    if (r_gu.wait() != ERT_CMD_STATE_COMPLETED) return false;
    mg_y0.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, mg_y_sz, 0);

    // Stage 2: NPU moe_gu(Half 1) || CPU 16T AVX-512 NT-store repack(mg_y0 -> md_a0)
    const double t_s2 = now_ms();
    r_gu.set_arg(0, mg_a1.bo);
    r_gu.set_arg(1, mw->w_gu[1]);
    r_gu.set_arg(2, mg_y1.bo);
    r_gu.start();
    repack_gu_bf16_to_dn_bfp_nc(reinterpret_cast<const uint16_t *>(mg_y0.ptr), md_a0.ptr, 128, RP, P, cfg.n_threads);
    md_a0.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, md_a_sz, 0);
    if (r_gu.wait() != ERT_CMD_STATE_COMPLETED) return false;
    mg_y1.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, mg_y_sz, 0);

    // Stage 3: NPU moe_dn(Half 0) || CPU 16T AVX-512 NT-store repack(mg_y1 -> md_a1)
    const double t_s3 = now_ms();
    r_dn.set_arg(0, md_a0.bo);
    r_dn.set_arg(1, mw->w_dn[0]);
    r_dn.set_arg(2, md_y0.bo);
    r_dn.start();
    repack_gu_bf16_to_dn_bfp_nc(reinterpret_cast<const uint16_t *>(mg_y1.ptr), md_a1.ptr, 128, RP, P, cfg.n_threads);
    md_a1.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, md_a_sz, 0);
    if (r_dn.wait() != ERT_CMD_STATE_COMPLETED) return false;
    md_y0.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, md_y_sz, 0);

    // Stage 4: NPU moe_dn(Half 1) || CPU 16T AVX-512 scatter-reduce(md_y0 -> h_out_f32)
    const double t_s4 = now_ms();
    r_dn.set_arg(0, md_a1.bo);
    r_dn.set_arg(1, mw->w_dn[1]);
    r_dn.set_arg(2, md_y1.bo);
    r_dn.start();
    scatter_reduce_moe_dn_nc_f32(md_y0.ptr, refs_h0.data(), h_out_f32, (int) M, 128, RP, P, /*accumulate=*/ false, cfg.n_threads);
    if (r_dn.wait() != ERT_CMD_STATE_COMPLETED) return false;
    md_y1.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, md_y_sz, 0);

    // Stage 5a: CPU 16T AVX-512 scatter-reduce(md_y1 -> h_out_f32)
    const double t_sc0 = now_ms();
    scatter_reduce_moe_dn_nc_f32(md_y1.ptr, refs_h1.data(), h_out_f32, (int) M, 128, RP, P, /*accumulate=*/ true, cfg.n_threads);
    const double t_sc1_h1 = now_ms();

    // Stage 5b: Multi-Tier Adaptive P-Replay Pure-NPU Overflow (100% NPU + CPU AVX-512 NT-store; 0% GPU shaders!)
    //   - Tier 0: `hot16_p4` (NC=16, P=4, RP=8, cap=1024 — 1x weight load per 1,024 tokens!)
    //   - Tier 1: `hot32_p2` (NC=32, P=2, RP=8, cap=512  — 1x weight load per 512 tokens!)
    //   - Tier 2: `ov32_rp8` (NC=32, P=1, RP=8, cap=256)
    //   - Tier 3: `ov16_rp8` (NC=16, P=1, RP=8, cap=256)
    //   - Tier 4: `ov16_rp4` (NC=16, P=1, RP=4, cap=128)
    double ov_plan_ms = 0.0, ov_gu_ms = 0.0, ov_dn_ms = 0.0;
    int ov_n_batches = 0;
    size_t ov_n_jobs = 0;
    if (ov_total_pairs > 0) {
        const double t_ovp0 = now_ms();

        const bool has_hot16_p4 = (eng.kernels.count("moe_gu_hot16_p4") && eng.kernels.count("moe_dn_hot16_p4"));
        const bool has_hot32_p2 = (eng.kernels.count("moe_gu_hot32_p2") && eng.kernels.count("moe_dn_hot32_p2"));
        const bool has_ov16_rp8 = (eng.kernels.count("moe_gu_ov16_rp8") && eng.kernels.count("moe_dn_ov16_rp8"));
        const bool has_ov16_rp4 = (eng.kernels.count("moe_gu_ov16_rp4") && eng.kernels.count("moe_dn_ov16_rp4"));

        struct OvChunk {
            int exp_id;
            size_t off;
            size_t len;
        };
        std::vector<OvChunk> pool;
        pool.reserve(512);
        const size_t max_chunk_len = has_hot16_p4 ? 1024 : (has_hot32_p2 ? 512 : 256);
        for (int e = 0; e < 256; ++e) {
            const size_t n = ov_by_exp[e].size();
            for (size_t off = 0; off < n; off += max_chunk_len) {
                pool.push_back({ e, off, std::min(max_chunk_len, n - off) });
            }
        }
        std::sort(pool.begin(), pool.end(), [](const OvChunk & a, const OvChunk & b) {
            return a.len > b.len;
        });

        struct OvBatch {
            int tier;
            int NC, P, RP, cap;
            KernelSlot * k_gu;
            KernelSlot * k_dn;
            int nj;
            int exps[32];
            size_t og_a_sz, og_w_sz, og_y_sz;
            size_t od_a_sz, od_w_sz, od_y_sz;
            std::vector<int32_t> tidx;
            std::vector<TokSlotRef> refs;
        };
        std::vector<OvBatch> batches;
        batches.reserve(16);

        if (eng.rcnt_scratch.size() < (size_t) M) eng.rcnt_scratch.resize((size_t) M);

        auto emit_batch = [&](int tier, int NC_b, int P_b, int RP_b, const char * kgu_nm, const char * kdn_nm) {
            const int cap_b = P_b * 32 * RP_b;
            const int nj = (int) std::min<size_t>((size_t) NC_b, pool.size());

            OvBatch ob{};
            ob.tier = tier;
            ob.NC = NC_b; ob.P = P_b; ob.RP = RP_b; ob.cap = cap_b;
            ob.k_gu = &eng.kernels.at(kgu_nm);
            ob.k_dn = &eng.kernels.at(kdn_nm);
            ob.nj = nj;
            ob.og_a_sz = (size_t) 8 * NC_b * P_b * 4 * (RP_b * 32 * 72);
            ob.og_w_sz = (size_t) 8 * NC_b * 32 * 4352;
            ob.og_y_sz = (size_t) 4 * NC_b * P_b * 32 * (RP_b * 2 * 64 * 2);
            ob.od_a_sz = (size_t) 8 * NC_b * P_b * 4 * (RP_b * 16 * 72);
            ob.od_w_sz = (size_t) 8 * NC_b * 32 * 2176;
            ob.od_y_sz = (size_t) 4 * NC_b * P_b * 32 * 2 * (RP_b * 4 * 72);
            ob.tidx.assign((size_t) NC_b * cap_b, -1);
            ob.refs.assign((size_t) M * 8, { -1, 0, 0.0f });
            std::memset(eng.rcnt_scratch.data(), 0, (size_t) M);

            for (int j = 0; j < nj; ++j) {
                const auto & ck = pool[j];
                ob.exps[j] = ck.exp_id;
                const auto & vec = ov_by_exp[ck.exp_id];
                for (size_t s = 0; s < ck.len; ++s) {
                    const int tok = vec[ck.off + s].first;
                    const float w = vec[ck.off + s].second;
                    ob.tidx[(size_t) j * cap_b + s] = tok;
                    const int sk = eng.rcnt_scratch[tok]++;
                    ob.refs[(size_t) tok * 8 + sk] = { j, (int32_t) s, w };
                }
            }
            ov_n_jobs += (size_t) nj;
            batches.push_back(std::move(ob));
            pool.erase(pool.begin(), pool.begin() + nj);
        };

        auto split_pool_at = [&](size_t limit) {
            bool did = false;
            std::vector<OvChunk> nxt;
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
                std::sort(pool.begin(), pool.end(), [](const OvChunk & a, const OvChunk & b) {
                    return a.len > b.len;
                });
            }
        };

        // Tier 0: hot16_p4 (cap=1024, 1x weight load!)
        while (has_hot16_p4) {
            size_t n_gt512 = 0;
            while (n_gt512 < pool.size() && pool[n_gt512].len > 512) n_gt512++;
            if (n_gt512 >= 6) {
                emit_batch(0, 16, 4, 8, "moe_gu_hot16_p4", "moe_dn_hot16_p4");
            } else {
                break;
            }
        }
        split_pool_at(512);

        // Tier 1: hot32_p2 (cap=512, 1x weight load!)
        while (has_hot32_p2) {
            size_t n_gt256 = 0;
            while (n_gt256 < pool.size() && pool[n_gt256].len > 256) n_gt256++;
            if (n_gt256 >= 8 || (n_gt256 >= 4 && pool.size() >= 20)) {
                emit_batch(1, 32, 2, 8, "moe_gu_hot32_p2", "moe_dn_hot32_p2");
            } else {
                break;
            }
        }
        split_pool_at(256);

        // Tier 2/3/4: ov32_rp8 / ov16_rp8 / ov16_rp4 (cap <= 256)
        while (!pool.empty()) {
            if (pool.size() >= 17 || (!has_ov16_rp8 && !has_ov16_rp4)) {
                emit_batch(2, 32, 1, 8, "moe_gu_ov32_rp8", "moe_dn_ov32_rp8");
            } else if (pool[0].len <= 128 && has_ov16_rp4) {
                emit_batch(4, 16, 1, 4, "moe_gu_ov16_rp4", "moe_dn_ov16_rp4");
            } else if (has_ov16_rp8) {
                emit_batch(3, 16, 1, 8, "moe_gu_ov16_rp8", "moe_dn_ov16_rp8");
            } else {
                emit_batch(2, 32, 1, 8, "moe_gu_ov32_rp8", "moe_dn_ov32_rp8");
            }
        }

        const int n_batches = (int) batches.size();
        size_t max_og_a = 0, max_og_w = 0, max_od_a = 0, max_od_y = 0;
        for (int bi = 0; bi < n_batches; ++bi) {
            if (batches[bi].og_a_sz > max_og_a) max_og_a = batches[bi].og_a_sz;
            if (batches[bi].og_w_sz > max_og_w) max_og_w = batches[bi].og_w_sz;
            if (batches[bi].od_a_sz > max_od_a) max_od_a = batches[bi].od_a_sz;
            if (batches[bi].od_y_sz > max_od_y) max_od_y = batches[bi].od_y_sz;
            eng.stats.moe_ov_tier_batches[batches[bi].tier]++;
        }

        auto & ov_ga0 = eng.get_scratch_bo("ov_ga0", max_og_a);
        auto & ov_ga1 = eng.get_scratch_bo("ov_ga1", max_og_a);
        auto & ov_gw0 = eng.get_scratch_bo("ov_gw0", max_og_w);
        auto & ov_gw1 = eng.get_scratch_bo("ov_gw1", max_og_w);
        auto & ov_da0 = eng.get_scratch_bo("ov_da0", max_od_a);
        auto & ov_da1 = eng.get_scratch_bo("ov_da1", max_od_a);
        auto & ov_dy0 = eng.get_scratch_bo("ov_dy0", max_od_y);
        auto & ov_dy1 = eng.get_scratch_bo("ov_dy1", max_od_y);

        std::vector<XdnaEngine::BoBuf *> ov_gys(n_batches), ov_dws(n_batches);
        for (int bi = 0; bi < n_batches; ++bi) {
            ov_gys[bi] = &eng.get_scratch_bo("ov_gy_" + std::to_string(bi), batches[bi].og_y_sz);
            ov_dws[bi] = &eng.get_scratch_bo("ov_dw_" + std::to_string(bi), batches[bi].od_w_sz);
        }

        // Pure-CPU 16T AVX-512 NT-store gather(bi) + weight copy(bi) + exact-size cache sync (0% GPU!)
        auto prep_gu_batch = [&](int bi) {
            const auto & ob = batches[bi];
            auto & ga = (bi & 1) ? ov_ga1 : ov_ga0;
            auto & gw = (bi & 1) ? ov_gw1 : ov_gw0;
            gather_moe_gu_nc(ob.tidx.data(), eng.x_bfp_scratch.data(), ga.ptr, (int) M, ob.NC, ob.RP, ob.P, cfg.n_threads);
            copy_ov_weights_nt(ob.exps, ob.nj, ob.NC, mw, gw.ptr, ov_dws[bi]->ptr, cfg.n_threads);
            ga.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, ob.og_a_sz, 0);
            gw.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, ob.og_w_sz, 0);
            ov_dws[bi]->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, ob.od_w_sz, 0);
        };

        // Phase A: ALL overflow GU batches with NPU(bi) || CPU NT-store prep(bi+1) overlap!
        ov_n_batches = n_batches;
        const double t_ovgu0 = now_ms();
        ov_plan_ms = t_ovgu0 - t_ovp0;
        prep_gu_batch(0);
        for (int bi = 0; bi < n_batches; ++bi) {
            const auto & ob = batches[bi];
            auto & ga = (bi & 1) ? ov_ga1 : ov_ga0;
            auto & gw = (bi & 1) ? ov_gw1 : ov_gw0;
            auto & rog = ob.k_gu->run;
            rog.set_arg(0, ga.bo); rog.set_arg(1, gw.bo); rog.set_arg(2, ov_gys[bi]->bo);
            rog.start();
            if (bi + 1 < n_batches) {
                prep_gu_batch(bi + 1);
            }
            if (rog.wait() != ERT_CMD_STATE_COMPLETED) return false;
            ov_gys[bi]->bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, ob.og_y_sz, 0);
        }

        // Phase B: ALL overflow DN batches with CPU NT-store repack(bi+1) + scatter(bi-1) overlapped behind NPU!
        const double t_ovdn0 = now_ms();
        ov_gu_ms = t_ovdn0 - t_ovgu0;
        repack_gu_bf16_to_dn_bfp_nc(
            reinterpret_cast<const uint16_t *>(ov_gys[0]->ptr), ov_da0.ptr,
            batches[0].NC, batches[0].RP, batches[0].P, cfg.n_threads);
        ov_da0.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, batches[0].od_a_sz, 0);
        for (int bi = 0; bi < n_batches; ++bi) {
            const auto & ob = batches[bi];
            auto & da = (bi & 1) ? ov_da1 : ov_da0;
            auto & dy = (bi & 1) ? ov_dy1 : ov_dy0;
            auto & rod = ob.k_dn->run;
            rod.set_arg(0, da.bo); rod.set_arg(1, ov_dws[bi]->bo); rod.set_arg(2, dy.bo);
            rod.start();
            if (bi > 0) {
                const auto & ob_p = batches[bi - 1];
                auto & dy_p = ((bi - 1) & 1) ? ov_dy1 : ov_dy0;
                scatter_reduce_moe_dn_nc_f32(
                    dy_p.ptr, ob_p.refs.data(), h_out_f32, (int) M, ob_p.NC, ob_p.RP, ob_p.P, /*accumulate=*/ true, cfg.n_threads);
            }
            if (bi + 1 < n_batches) {
                const auto & ob_n = batches[bi + 1];
                auto & da_next = ((bi + 1) & 1) ? ov_da1 : ov_da0;
                repack_gu_bf16_to_dn_bfp_nc(
                    reinterpret_cast<const uint16_t *>(ov_gys[bi + 1]->ptr), da_next.ptr,
                    ob_n.NC, ob_n.RP, ob_n.P, cfg.n_threads);
                da_next.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, ob_n.od_a_sz, 0);
            }
            if (rod.wait() != ERT_CMD_STATE_COMPLETED) return false;
            dy.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, ob.od_y_sz, 0);
        }
        {
            const auto & ob_last = batches[n_batches - 1];
            auto & dy_last = ((n_batches - 1) & 1) ? ov_dy1 : ov_dy0;
            scatter_reduce_moe_dn_nc_f32(
                dy_last.ptr, ob_last.refs.data(), h_out_f32, (int) M, ob_last.NC, ob_last.RP, ob_last.P, /*accumulate=*/ true, cfg.n_threads);
        }
        ov_dn_ms = now_ms() - t_ovdn0;
    }

    // Final SDMA H2D copy of reduced F32 output back into dst_reduced (0% GPU shaders!)
    const double t_h2d0 = now_ms();
    if (hipMemcpyAsync(dst_reduced->data, ho, out_bytes, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    const double t_end = now_ms();

    eng.stats.moe_calls++;
    eng.stats.moe_total_ms      += (t_end - t_all0);
    eng.stats.moe_gpu_prev_ms   += moe_prev_ms;
    eng.stats.moe_d2h_h2d_ms    += (t_d2h1 - t_d2h0) + (t_end - t_h2d0);
    eng.stats.moe_part_ms       += (t_part1 - t_part0);
    eng.stats.moe_quant_ms      += (t_g0 - t_q0);
    eng.stats.moe_gather_h0_ms  += (t_g1 - t_g0);
    eng.stats.moe_npu_gu0_ms    += (t_s2 - t_s1);
    eng.stats.moe_npu_gu1_ms    += (t_s3 - t_s2);
    eng.stats.moe_npu_dn0_ms    += (t_s4 - t_s3);
    eng.stats.moe_npu_dn1_ms    += (t_sc0 - t_s4);
    eng.stats.moe_scatter_h1_ms += (t_sc1_h1 - t_sc0);
    eng.stats.moe_ov_plan_ms    += ov_plan_ms;
    eng.stats.moe_ov_gu_ms      += ov_gu_ms;
    eng.stats.moe_ov_dn_ms      += ov_dn_ms;
    eng.stats.moe_ov_jobs       += ov_n_jobs;
    eng.stats.moe_ov_batches    += (uint64_t) ov_n_batches;
    eng.stats.moe_total_pairs   += (uint64_t) M * 8;
    eng.stats.moe_overflow_pairs += (uint64_t) ov_total_pairs;
    if (max_load > eng.stats.moe_max_exp_load) eng.stats.moe_max_exp_load = max_load;
    if (cfg.profile) eng.stats.mark_exit("moe", t_end);
    return true;
}

// Helper shared by mul_mat and mul_mat_swiglu
static bool run_dense_w8_npu(
        void * hip_stream,
        const ggml_tensor * src0,
        const ggml_tensor * src0_gate, // non-null for fused shexp_gu
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        const ggml_tensor * sigmoid_gate,
        const ggml_tensor * rms_norm_w,
        float rms_norm_eps,
        int rms_head_dim) {
    const auto & cfg = get_cfg();
    const int K = (int) src0->ne[0];
    const int N = (int) src0->ne[1];
    const int M = (int) src1->ne[1];

    if (M < cfg.min_m) return false;
    if (!ggml_is_contiguous(src0) || (src0_gate && !ggml_is_contiguous(src0_gate))) return false;
    if (std::strstr(src0->name, "blk.40.") != nullptr) return false; // keep MTP drafter on GPU
    if (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q5_K) return false;
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;

    // Match exact Qwen4-35B-A3B Dense W8 kernel family
    const char * k_p32 = nullptr;
    const char * k_p16 = nullptr;
    const char * k_p2  = nullptr;
    const char * op_tag = nullptr;
    int KB = 0, CH = 0, NC = 0, NW = 32, YS = 2, split_k = 0;
    int p32_min_rem = 4097;
    const bool fuse_swiglu = (src0_gate != nullptr);

    // Analytical Chunk-Pipelining Law: k* = sqrt((T_pack + T_unpack) / T_PDI)
    //   - Large-I/O Dense (gdn_qkv, qsa_q, out2k): k*=2.5..2.7 -> P=16 chunk-pipelined BEATS P=32!
    //     (hides 50% of pack & unpack behind opposite NPU chunk while w8_out2k_p16 still halves out PDI!)
    //   - Small-I/O Shared Expert (shexp_gu, shexp_dn): k*=1.2..1.5 -> P=32 BEATS P=16!
    if (fuse_swiglu) {
        if (!cfg.op_shexp || K != 2048 || N != 512) return false;
        k_p32 = "w8_shexp_gu_p32"; k_p16 = "w8_shexp_gu_p16"; k_p2 = "w8_shexp_gu_p2"; op_tag = "shexp_gu";
        KB = 32; CH = 8; NC = 1; NW = 32; YS = 2; split_k = 0; p32_min_rem = 4097;
    } else if (K == 2048 && N == 12288) {
        if (!cfg.op_qkv) return false;
        k_p32 = nullptr; k_p16 = "w8_gdn_qkv_p16"; k_p2 = "w8_gdn_qkv_p2"; op_tag = "gdn_qkv";
        KB = 32; CH = 8; NC = 12; NW = 32; YS = 2; split_k = 0;
    } else if (K == 2048 && N == 8192) {
        if (!cfg.op_qkv) return false;
        k_p32 = nullptr; k_p16 = "w8_qsa_q_p16"; k_p2 = "w8_qsa_q_p2"; op_tag = "qsa_q";
        KB = 32; CH = 8; NC = 8; NW = 32; YS = 2; split_k = 0;
    } else if (K == 4096 && N == 2048) {
        if (!cfg.op_out) return false;
        k_p32 = nullptr; k_p16 = "w8_out2k_p16"; k_p2 = "w8_out2k_p2"; op_tag = "out";
        KB = 32; CH = 8; NC = 4; NW = 32; YS = 2; split_k = 2;
    } else if (K == 512 && N == 2048) {
        if (!cfg.op_shexp) return false;
        k_p32 = "w8_shexp_dn_p32"; k_p16 = "w8_shexp_dn_p16"; k_p2 = "w8_shexp_dn_p2"; op_tag = "shexp_dn";
        KB = 16; CH = 4; NC = 1; NW = 32; YS = 2; split_k = 0; p32_min_rem = 4097;
    } else if (K == 256 && N == 8192) {
        if (!cfg.op_hc_up) return false;
        k_p16 = "w8_hc_up_p16"; k_p2 = "w8_hc_up_p2"; op_tag = "hc_up";
        KB = 8; CH = 4; NC = 4; NW = 32; YS = 2; split_k = 0;
    } else {
        return false;
    }

    if (rms_norm_w != nullptr) {
        if (!sigmoid_gate || rms_head_dim != 128 || (K % 128) != 0 || rms_norm_w->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (sigmoid_gate != nullptr) {
        if (src1->type != GGML_TYPE_F32 || sigmoid_gate->type != GGML_TYPE_F32) {
            return false;
        }
    }

    auto & eng = get_engine();
    std::lock_guard<std::mutex> lock(eng.mu);
    if (!eng.ensure_init()) return false;

    // Graceful fallback to legacy 2-launch w8_out if running against an older ELF without w8_out2k
    if (split_k == 2 && eng.kernels.find(k_p16) == eng.kernels.end()) {
        k_p32 = nullptr; k_p16 = "w8_out_p16"; k_p2 = "w8_out_p2"; NC = 2; split_k = 1;
    }

    auto it32 = (k_p32 != nullptr) ? eng.kernels.find(k_p32) : eng.kernels.end();
    auto it16 = eng.kernels.find(k_p16);
    auto it2  = eng.kernels.find(k_p2);
    if (it16 == eng.kernels.end() || it2 == eng.kernels.end()) return false;
    const bool has_p32 = (k_p32 != nullptr && it32 != eng.kernels.end());

    const double w0_ms = eng.stats.w_load_ms;
    DenseWeights * dw = eng.get_dense_weights(src0, src0_gate, KB, CH, NC, NW, split_k);
    if (!dw) return false;
    const double w_delta_ms = eng.stats.w_load_ms - w0_ms;

    const double t_all0 = now_ms();
    if (cfg.profile) eng.stats.record_gap(op_tag, t_all0, w_delta_ms);
    hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
    double gpu_prev_ms = 0.0;
    if (cfg.profile) {
        if (hipStreamSynchronize(stream) != hipSuccess) return false;
        gpu_prev_ms = now_ms() - t_all0;
    }

    const bool x_bf16        = (src1->type == GGML_TYPE_BF16);
    const size_t x_row_b     = src1->nb[1];
    const size_t x_comp_b    = (size_t) K * (x_bf16 ? 2 : 4);
    const size_t x_bytes     = (size_t) M * x_comp_b;
    const size_t g_row_b     = sigmoid_gate ? sigmoid_gate->nb[1] : 0;
    const size_t g_comp_b    = (size_t) K * sizeof(float);
    const size_t g_bytes     = sigmoid_gate ? ((size_t) M * g_comp_b) : 0;
    const size_t out_row_b   = (size_t) N * sizeof(float);
    const size_t out_bytes   = (size_t) M * out_row_b;

    uint8_t * h_x   = reinterpret_cast<uint8_t *>(eng.h_x.ensure(x_bytes));
    uint8_t * h_g   = sigmoid_gate ? reinterpret_cast<uint8_t *>(eng.h_g.ensure(g_bytes)) : nullptr;
    float   * h_rms = rms_norm_w   ? reinterpret_cast<float *>(eng.h_rms.ensure(128 * sizeof(float))) : nullptr;
    float   * h_out = reinterpret_cast<float *>(eng.h_out.ensure(out_bytes));
    if (!h_x || !h_out || (sigmoid_gate && !h_g) || (rms_norm_w && !h_rms)) return false;

    // SDMA D2H copy of inputs (0% GPU shaders!)
    const double t_d2h0 = now_ms();
    hipError_t cpx = (x_row_b == x_comp_b)
        ? hipMemcpyAsync(h_x, src1->data, x_bytes, hipMemcpyDeviceToHost, stream)
        : hipMemcpy2DAsync(h_x, x_comp_b, src1->data, x_row_b, x_comp_b, (size_t) M, hipMemcpyDeviceToHost, stream);
    hipError_t cpg = hipSuccess;
    if (sigmoid_gate) {
        cpg = (g_row_b == g_comp_b)
            ? hipMemcpyAsync(h_g, sigmoid_gate->data, g_bytes, hipMemcpyDeviceToHost, stream)
            : hipMemcpy2DAsync(h_g, g_comp_b, sigmoid_gate->data, g_row_b, g_comp_b, (size_t) M, hipMemcpyDeviceToHost, stream);
    }
    hipError_t cpr = rms_norm_w
        ? hipMemcpyAsync(h_rms, rms_norm_w->data, 128 * sizeof(float), hipMemcpyDeviceToHost, stream)
        : hipSuccess;
    if (cpx != hipSuccess || cpg != hipSuccess || cpr != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }

    const int nt = NCOL / CH;
    const int RPJ = NROW / YS;
    const size_t A_OBJ = (size_t) 4 * KB * 2 * 72;
    const size_t Y_OBJ = (size_t) 4 * 2 * 4 * 72; // 2,304 B

    // Pre-plan chunks and allocate double-buffered XRT BOs for 100% Pure-NPU + Zen 5 CPU AVX-512 NT-store overlap!
    struct DenseChunk {
        int m0, valid_m, P_cur;
        size_t a_bytes, y_bytes;
    };
    std::vector<DenseChunk> chunks;
    size_t max_a_bytes = 0, max_y_bytes = 0;
    const int a_k_chunks = (split_k == 2) ? 2 : (split_k ? NC : 1);
    for (int m0 = 0; m0 < M; ) {
        const int rem = M - m0;
        const int P_cur = (has_p32 && rem >= p32_min_rem) ? 32 : ((rem > 1536) ? 16 : 2);
        const int valid_m = std::min(P_cur * 256, rem);
        const size_t a_b = (size_t) NCOL * P_cur * NROW * A_OBJ * a_k_chunks;
        const size_t y_b = (size_t) (nt * YS) * NC * P_cur * NW * RPJ * Y_OBJ;
        chunks.push_back({ m0, valid_m, P_cur, a_b, y_b });
        if (a_b > max_a_bytes) max_a_bytes = a_b;
        if (y_b > max_y_bytes) max_y_bytes = y_b;
        m0 += valid_m;
    }

    auto & a_bo0 = eng.get_scratch_bo("w8_a0", max_a_bytes);
    auto & a_bo1 = eng.get_scratch_bo("w8_a1", max_a_bytes);
    auto & y_bo0 = eng.get_scratch_bo("w8_y0", max_y_bytes);
    auto & y_bo1 = eng.get_scratch_bo("w8_y1", max_y_bytes);
    XdnaEngine::BoBuf * a_bos[2] = { &a_bo0, &a_bo1 };
    XdnaEngine::BoBuf * y_bos[2] = { &y_bo0, &y_bo1 };

    auto do_pack = [&](int ci) {
        const auto & ck = chunks[ci];
        auto * ab = a_bos[ci & 1];
        uint8_t * dst_a = ab->ptr;
        if (split_k) {
            const size_t a_half = (size_t) NCOL * ck.P_cur * NROW * A_OBJ;
            pack_dense_a_v11_cpu(h_x, x_comp_b, x_bf16, h_g, g_comp_b, h_rms, rms_norm_eps,
                                 ck.m0, ck.valid_m, 0, ck.P_cur, KB, CH, dst_a, cfg.n_threads);
            pack_dense_a_v11_cpu(h_x, x_comp_b, x_bf16, h_g, g_comp_b, h_rms, rms_norm_eps,
                                 ck.m0, ck.valid_m, 2048, ck.P_cur, KB, CH, dst_a + a_half, cfg.n_threads);
        } else {
            pack_dense_a_v11_cpu(h_x, x_comp_b, x_bf16, h_g, g_comp_b, h_rms, rms_norm_eps,
                                 ck.m0, ck.valid_m, 0, ck.P_cur, KB, CH, dst_a, cfg.n_threads);
        }
        ab->bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, ck.a_bytes, 0);
    };

    auto do_unpack = [&](int ci, int b, int y_slot) {
        const auto & ck = chunks[ci];
        y_bos[y_slot]->bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, ck.y_bytes, 0);
        unpack_dense_bfp_to_f32_cpu(
            y_bos[y_slot]->ptr,
            h_out + (size_t) ck.m0 * N,
            (size_t) N, ck.valid_m, ck.P_cur, NC, NW, CH, YS, split_k,
            fuse_swiglu, out_scale, b * 1024, cfg.n_threads);
    };

    double pack_d2h_ms = 0.0, npu_run_ms = 0.0, h2d_unpack_ms = 0.0;
    const int n_chunks = (int) chunks.size();
    int n_launches = 0;

    // Pack chunk 0 directly into a_bo0.ptr with 64B NT-stores (ZERO bo.sync(TO_DEVICE)!)
    do_pack(0);
    pack_d2h_ms += (now_ms() - t_d2h0);

    int y_idx = 0;
    bool has_prev = false;
    int prev_ci = 0, prev_b = 0, prev_y = 0;

    for (int ci = 0; ci < n_chunks; ++ci) {
        auto & slot = (chunks[ci].P_cur == 32) ? it32->second
                    : ((chunks[ci].P_cur == 16) ? it16->second : it2->second);
        auto * cur_a = a_bos[ci & 1];

        for (int b = 0; b < dw->n_bos; ++b) {
            n_launches++;
            const int cur_y = (y_idx++) & 1;
            const double tn0 = now_ms();
            slot.run.set_arg(0, cur_a->bo);
            slot.run.set_arg(1, dw->w_bo[b]);
            slot.run.set_arg(2, y_bos[cur_y]->bo);
            slot.run.start();

            // Overlap CPU unpack(prev) + CPU NT-store pack(ci+1) BEHIND NPU execution!
            if (has_prev) {
                do_unpack(prev_ci, prev_b, prev_y);
                has_prev = false;
            }
            if (b == dw->n_bos - 1 && ci + 1 < n_chunks) {
                do_pack(ci + 1);
            }

            if (slot.run.wait() != ERT_CMD_STATE_COMPLETED) return false;
            npu_run_ms += (now_ms() - tn0);

            has_prev = true;
            prev_ci = ci; prev_b = b; prev_y = cur_y;
        }
    }

    // Unpack final output BO + SDMA H2D copy to dst->data (0% GPU shaders!)
    const double tu0 = now_ms();
    if (has_prev) {
        do_unpack(prev_ci, prev_b, prev_y);
    }
    hipError_t cpo = (dst->nb[1] == out_row_b)
        ? hipMemcpyAsync(dst->data, h_out, out_bytes, hipMemcpyHostToDevice, stream)
        : hipMemcpy2DAsync(dst->data, dst->nb[1], h_out, out_row_b, out_row_b, (size_t) M, hipMemcpyHostToDevice, stream);
    if (cpo != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) {
        return false;
    }
    h2d_unpack_ms += (now_ms() - tu0);

    const double t_end = now_ms();
    const double tot_ms = t_end - t_all0;
    eng.stats.dense_calls++;
    eng.stats.dense_total_ms    += tot_ms;
    eng.stats.dense_gpu_prev_ms += gpu_prev_ms;
    eng.stats.dense_pack_ms     += pack_d2h_ms;
    eng.stats.dense_npu_run_ms  += npu_run_ms;
    eng.stats.dense_unpack_ms   += h2d_unpack_ms;
    if (cfg.profile) {
        auto & ds = eng.stats.dense_by_op[op_tag];
        ds.calls++;
        ds.chunks       += n_chunks;
        ds.launches     += n_launches;
        ds.gpu_prev_ms  += gpu_prev_ms;
        ds.pack_d2h_ms  += pack_d2h_ms;
        ds.npu_run_ms   += npu_run_ms;
        ds.h2d_unpack_ms += h2d_unpack_ms;
        ds.total_ms     += tot_ms;
        eng.stats.mark_exit(op_tag, t_end);
    }
    return true;
}

bool ggml_cuda_xdna_prefill_mul_mat(
        void * hip_stream,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        const ggml_tensor * sigmoid_gate,
        const ggml_tensor * rms_norm_w,
        float rms_norm_eps,
        int rms_head_dim) {
    if (!get_cfg().enabled) return false;
    return run_dense_w8_npu(hip_stream, src0, nullptr, src1, dst, out_scale,
                            sigmoid_gate, rms_norm_w, rms_norm_eps, rms_head_dim);
}

bool ggml_cuda_xdna_prefill_mul_mat_swiglu(
        void * hip_stream,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!get_cfg().enabled) return false;
    return run_dense_w8_npu(hip_stream, src0_up, src0_gate, src1, dst, 1.0f,
                            nullptr, nullptr, 0.0f, 0);
}
