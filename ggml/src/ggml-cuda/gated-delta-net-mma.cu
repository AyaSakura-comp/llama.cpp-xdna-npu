#include "gated-delta-net-mma.cuh"
#include "mma.cuh"

#include <climits>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 8; // 16-byte aligned rows -> zero bank conflicts for ds_load_b128 on RDNA 3.5!
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
#if defined(GGML_USE_HIP) && defined(RDNA3)
    // Store delta, state, solved, and kt in consumer-row-major layout so EVERY RDNA 3.5 WMMA load
    // is a conflict-free 128-bit ds_load_b128 (eliminates all 482 scalar ds_load_u16 + 379 waitcnts!).
    matrix<V, C> delta;
    union {
        matrix<V, D> state;
        struct {
            matrix<V, C> solved;
            matrix<D, C> kt;
        } post;
    } scratch;
#else
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;
#endif

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            ggml_cuda_memcpy_1<4>(t.x + i, data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            uint16_t x_u16, y_u16;
            ggml_cuda_memcpy_1<2>(&x_u16, data + m.index(c, r));
            ggml_cuda_memcpy_1<2>(&y_u16, data + m.index(c + 1, r));
            const uint32_t packed = (uint32_t) x_u16 | ((uint32_t) y_u16 << 16);
            ggml_cuda_memcpy_1<4>(t.x + i, &packed);
        }
    }
#else
    if constexpr (!TRANS) {
#if defined(RDNA3)
        // RDNA 3.5 wave32 WMMA A/B fragment (DATA_LAYOUT_I_MAJOR_MIRRORED):
        // lane%16 selects row, 16 contiguous bf16 cols = 2x ds_load_b128!
        static_assert(tile_t::ne == 8, "RDNA3 WMMA256 A/B tile must have 8 bf16x2 (16 bf16) elements");
        const int r = row + (threadIdx.x & 15);
        const bf16 * p = data + m.index(r, col);
        uint4 * dst_u4 = reinterpret_cast<uint4 *>(t.x);
        dst_u4[0] = *reinterpret_cast<const uint4 *>(p);
        dst_u4[1] = *reinterpret_cast<const uint4 *>(p + 8);
#else
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            ggml_cuda_memcpy_1<4>(t.x + i, data + m.index(r, c));
        }
#endif
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            uint16_t x_u16, y_u16;
            ggml_cuda_memcpy_1<2>(&x_u16, data + m.index(c, r));
            ggml_cuda_memcpy_1<2>(&y_u16, data + m.index(c + 1, r));
            const uint32_t packed = (uint32_t) x_u16 | ((uint32_t) y_u16 << 16);
            ggml_cuda_memcpy_1<4>(t.x + i, &packed);
        }
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}

#if defined(GGML_USE_HIP) && defined(RDNA3)
template <int R, int C> __device__ __forceinline__ void store_transposed(matrix<R, C> & m, const acc & x, int r_orig, int c_orig) {
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        m.store(c_orig + acc::get_j(i), r_orig + acc::get_i(i), x.x[i]);
    }
}
#endif
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

#if defined(GGML_USE_HIP)
// RDNA 3.5 fast FP16-operand / FP32-state matrix (half LDS -> 31.1 KiB -> 4 blocks/WGP = all 64 blocks in 1 wave!,
// 1x v_wmma_f32_16x16x16_f16 instead of 3x BF16x2 WMMAs, 100% ds_load_b128 with zero ds_load_u16!)
template <int R, int C> struct matrix_f16 {
    static constexpr int alloc = C + 8; // 16-byte aligned rows -> zero bank conflicts for ds_load_b128
    _Float16 v[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) { return r * alloc + c; }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int i = index(r, c);
        _Float16 h[2] = { (_Float16) x.x, (_Float16) x.y };
        *reinterpret_cast<uint32_t *>(v + i) = *reinterpret_cast<const uint32_t *>(h);
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        v[index(r, c)] = (_Float16) x;
    }
};

template <int C, int V> struct alignas(128) shared_f16 {
    matrix_f16<C, D> q, k;
    matrix_f16<C, C> p, inverse;
    matrix_f16<V, C> delta;
    union {
        matrix_f16<V, D> state;
        struct {
            matrix_f16<V, C> solved;
            matrix_f16<D, C> kt;
        } post;
    } scratch;
    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(RDNA3)
typedef _Float16 gdn_h16 __attribute__((ext_vector_type(16)));
typedef float    gdn_f8  __attribute__((ext_vector_type(8)));

template <int R, int C>
static __device__ __forceinline__ gdn_h16 load_f16_tile(const matrix_f16<R, C> & m, int row, int col) {
    const _Float16 * p = m.v + m.index(row + (threadIdx.x & 15), col);
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint32_t w[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    return __builtin_bit_cast(gdn_h16, w);
}

template <int K, int AR, int AC, int BR, int BC>
static __device__ __forceinline__ void product_f16(acc & c, const matrix_f16<AR, AC> & a, const matrix_f16<BR, BC> & b, int row, int col) {
    gdn_f8 & acc_v = *reinterpret_cast<gdn_f8 *>(c.x);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const gdn_h16 af = load_f16_tile(a, row, k);
        const gdn_h16 bf = load_f16_tile(b, col, k);
        acc_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc_v);
    }
}

// Fused dual-A GEMM: computes c0 = a0 * b^T and c1 = a1 * b^T loading b ONCE per K-step and breaking RAW hazard!
template <int K, int AR, int AC, int BR, int BC>
static __device__ __forceinline__ void product_f16_dual_a(
        acc & c0, acc & c1,
        const matrix_f16<AR, AC> & a0, const matrix_f16<AR, AC> & a1,
        const matrix_f16<BR, BC> & b, int row, int col) {
    gdn_f8 & acc0 = *reinterpret_cast<gdn_f8 *>(c0.x);
    gdn_f8 & acc1 = *reinterpret_cast<gdn_f8 *>(c1.x);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const gdn_h16 bf  = load_f16_tile(b,  col, k);
        const gdn_h16 a0f = load_f16_tile(a0, row, k);
        const gdn_h16 a1f = load_f16_tile(a1, row, k);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0f, bf, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1f, bf, acc1);
    }
}

// 2x2 tile GEMM (32x32 output per warp): 1.0 ds_load_b128/WMMA (2x lower LDS traffic & zero D->A RAW hazard!)
template <int K, int AR, int AC, int BR, int BC>
static __device__ __forceinline__ void product_f16_2x2(
        acc (&c)[4],
        const matrix_f16<AR, AC> & a, const matrix_f16<BR, BC> & b,
        int r0, int c0) {
    gdn_f8 & c00 = *reinterpret_cast<gdn_f8 *>(c[0].x);
    gdn_f8 & c01 = *reinterpret_cast<gdn_f8 *>(c[1].x);
    gdn_f8 & c10 = *reinterpret_cast<gdn_f8 *>(c[2].x);
    gdn_f8 & c11 = *reinterpret_cast<gdn_f8 *>(c[3].x);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const gdn_h16 a0 = load_f16_tile(a, r0 +  0, k);
        const gdn_h16 a1 = load_f16_tile(a, r0 + 16, k);
        const gdn_h16 b0 = load_f16_tile(b, c0 +  0, k);
        const gdn_h16 b1 = load_f16_tile(b, c0 + 16, k);
        c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c00);
        c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c10);
        c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c01);
        c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c11);
    }
}

template <int R, int C>
static __device__ __forceinline__ void store_f16_transposed(matrix_f16<R, C> & m, const acc & x, int r_orig, int c_orig) {
#pragma unroll
    for (int i = 0; i < acc::ne; ++i) {
        m.store(c_orig + acc::get_j(i), r_orig + acc::get_i(i), x.x[i]);
    }
}
#endif // defined(RDNA3)

template <int C, int V, int BLOCKS = 2>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single_f16(ggml_cuda_gdn_mma_args a) {
#if defined(RDNA3)
    constexpr int warp_size = 32;
    constexpr int warps     = 8;
    constexpr int N         = 16;
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_f16<C, V> *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP    = state_tiles / warps;
    static_assert(V == 64 && PER_WARP == 4, "2x2 state layout requires V=64, PER_WARP=4");

    // 2x2 contiguous state block per warp: (r0, c0) = ((warp >> 1) * 32, (warp & 1) * 32)
    const int sr0 = (warp >> 1) * 32;
    const int sc0 = (warp & 1) * 32;
    acc state[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = sr0 + (j >> 1) * 16;
        const int c = sc0 + (j & 1) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };

    float4 next_q, next_k;
    read_qk(warp, next_q, next_k);

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / warps; ++j) {
            const int t = warp + warps * j;
            const int d = 4 * lane;
            float4 q, k;
            if (j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d,     make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d,     make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        if (warp == 0) {
            const int   t    = lane;
            float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
            const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < 16; offset *= 2) {
                const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                if (lane >= offset) {
                    g += previous;
                }
            }
            if (t < C) {
                s.prefix[t] = g;
                s.beta[t]   = beta;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            store_f16_transposed(s.scratch.state, state[j], sr0 + (j >> 1) * 16, sc0 + (j & 1) * 16);
        }
        __syncthreads();
        if (t0 + C < a.n_tokens) {
            read_qk(t0 + C + warp, next_q, next_k);
        }
        acc base_output;
        if (warp < 2) {
            const bool gram = (warp == 0);
            acc x;
            if (gram) {
                product_f16<D>(x, s.k, s.k, 0, 0);
            } else {
                product_f16<D>(x, s.q, s.k, 0, 0);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int rr = acc::get_i(i), cc = acc::get_j(i);
                const float val = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = val * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, val);
                }
            }
        } else if (warp < 2 + (V / N)) {
            const int c = (warp - 2) * N;
            // Prefetch V before fused QS+KS WMMA loop so DRAM latency hides behind 16 WMMAs!
            float v_reg[acc::ne];
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                const int v = c + acc::get_j(i);
                v_reg[i] = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
            }
            acc qs, ks;
            product_f16_dual_a<D>(qs, ks, s.q, s.k, s.scratch.state, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                const int v = c + acc::get_j(i);
                const float decay = expf(s.prefix[t]);
                s.delta.store(v, t, s.beta[t] * (v_reg[i] - decay * ks.x[i]));
                base_output.x[i] = decay * qs.x[i];
            }
        }
        __syncthreads();
        for (int row = warp; row < C; row += warps) {
            float xv = (lane == row) ? 1.f : ((lane < row) ? -s.lower[s.lower_index(row, lane)] : 0.f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(xv, pivot, warp_size);
                if (lane < pivot) {
                    xv -= xp * s.lower[s.lower_index(pivot, lane)];
                }
            }
            if (lane < C) {
                s.inverse.store(row, lane, xv);
            }
        }
        for (int i = tid; i < C * D; i += warps * warp_size) {
            const int t = i / D;
            const int d = i % D;
            s.scratch.post.kt.v[s.scratch.post.kt.index(d, t)] = s.k.v[s.k.index(t, d)];
        }
        __syncthreads();
        if (warp < (V / N)) {
            const int c = warp * N;
            acc x;
            product_f16<C>(x, s.inverse, s.delta, 0, c);
            store_f16_transposed(s.scratch.post.solved, x, 0, c);
        }
        __syncthreads();
        // Reuse dead s.q (4,352 B) as float out_stage[16][64] (4,096 B) for coalesced float4 global stores!
        float * out_stage = reinterpret_cast<float *>(s.q.v);
        if (warp >= 2 && warp < 2 + (V / N)) {
            const int c = (warp - 2) * N;
            acc x;
            product_f16<C>(x, s.p, s.scratch.post.solved, 0, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = acc::get_i(i);
                const int v = c + acc::get_j(i);
                out_stage[t * V + v] = base_output.x[i] + x.x[i];
            }
        }
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const float x = t < valid ? (float) s.scratch.post.solved.v[s.scratch.post.solved.index(v, t)] : 0.f;
            s.delta.store(v, t, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        // Coalesced float4 write of out[valid][64] (all 256 threads = 1 float4/thread!)
        {
            const int t = tid >> 4;        // 0..15
            const int v = (tid & 15) << 2; // 0, 4, .., 60
            if (t < valid) {
                const float4 ov = *reinterpret_cast<const float4 *>(out_stage + t * V + v);
                float * dst_p = out + (t0 + t) * a.H * D + v;
                if (((uintptr_t) dst_p & 15) == 0) {
                    *reinterpret_cast<float4 *>(dst_p) = ov;
                } else {
                    dst_p[0] = ov.x; dst_p[1] = ov.y; dst_p[2] = ov.z; dst_p[3] = ov.w;
                }
            }
        }
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
        }
        product_f16_2x2<C>(state, s.scratch.post.kt, s.delta, sr0, sc0);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = sr0 + (j >> 1) * 16;
        const int c = sc0 + (j & 1) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(RDNA3)
}

// Chunk-32 FP16-operand / FP32-state GDN kernel for RDNA 3.5:
// Halves chunks/barriers/state-dumps, engages ALL 8 warps across every phase,
// coalesces both V global loads and out global stores via s.io[32][64] (57.6 KiB <= 64 KiB).
template <int V> struct alignas(128) shared_f16_c32 {
    static constexpr int C = 32;
    matrix_f16<C, D> q, k;
    matrix_f16<C, C> p, inverse;
    matrix_f16<V, C> delta;
    union {
        matrix_f16<V, D> state;
        struct {
            matrix_f16<V, C> solved;
            matrix_f16<D, C> kt;
        } post;
    } scratch;
    float lower[C * C];
    float io[C * V];
    float prefix[C], beta[C];
    float exp_p[C], exp_end_sub[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

template <int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single_f16_c32(ggml_cuda_gdn_mma_args a) {
#if defined(RDNA3)
    constexpr int C         = 32;
    constexpr int warp_size = 32;
    constexpr int warps     = 8;
    constexpr int N         = 16;
    static_assert(V == 64, "gdn_single_f16_c32 targets V=64");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s = *reinterpret_cast<shared_f16_c32<V> *>(bytes);
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp * warp_size + lane;
    const int slice = blockIdx.x % (D / V);
    const int h     = (blockIdx.x / (D / V)) % a.H;
    const int seq   = blockIdx.x / ((D / V) * a.H);
    const int v0    = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;

    const int sr0 = (warp >> 1) * 32;
    const int sc0 = (warp & 1) * 32;
    const int tr  = (warp >> 2) * 16; // 0 or 16
    const int vc  = (warp & 3) * 16;  // 0, 16, 32, 48

    acc state[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = sr0 + (j >> 1) * 16;
        const int c = sc0 + (j & 1) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }

    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * lane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };

    auto read_v4 = [&](int64_t t, int vcol) -> float4 {
        if (t < a.n_tokens) {
            const float * vp = a.v + voff + t * a.sv2 + vcol;
            if (((uintptr_t) vp & 15) == 0) {
                return *reinterpret_cast<const float4 *>(vp);
            }
            return make_float4(vp[0], vp[1], vp[2], vp[3]);
        }
        return make_float4(0, 0, 0, 0);
    };

    const int vt0  = tid >> 4;        // 0..15
    const int vcol = (tid & 15) << 2; // 0, 4, .., 60
    const bool nt_out = (a.n_tokens >= 512);

    float4 next_q[C / warps], next_k[C / warps], next_v0, next_v1;
#pragma unroll
    for (int j = 0; j < C / warps; ++j) {
        read_qk(warp + warps * j, next_q[j], next_k[j]);
    }
    next_v0 = read_v4(vt0, vcol);
    next_v1 = read_v4(vt0 + 16, vcol);

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / warps; ++j) {
            const int t = warp + warps * j;
            const int d = 4 * lane;
            const float4 q = next_q[j];
            const float4 k = next_k[j];
            s.q.store2(t, d,     make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d,     make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        *reinterpret_cast<float4 *>(s.io + (vt0 +  0) * V + vcol) = next_v0;
        *reinterpret_cast<float4 *>(s.io + (vt0 + 16) * V + vcol) = next_v1;

        if (warp == 0) {
            const int   t    = lane;
            float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
            const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
            for (int offset = 1; offset < 32; offset *= 2) {
                const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                if (lane >= offset) {
                    g += previous;
                }
            }
            const float g_last = ggml_cuda_shfl(g, valid - 1, warp_size);
            s.prefix[t]      = g;
            s.beta[t]        = beta;
            s.exp_p[t]       = __expf(g);
            s.exp_end_sub[t] = __expf(g_last - g);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            store_f16_transposed(s.scratch.state, state[j], sr0 + (j >> 1) * 16, sc0 + (j & 1) * 16);
        }
        __syncthreads();
        if (t0 + C < a.n_tokens) {
#pragma unroll
            for (int j = 0; j < C / warps; ++j) {
                read_qk(t0 + C + warp + warps * j, next_q[j], next_k[j]);
            }
            next_v0 = read_v4(t0 + C + vt0, vcol);
            next_v1 = read_v4(t0 + C + vt0 + 16, vcol);
        }

        // Phase 1A: Gram (KK^T warps 0..2, QK^T warps 3..5, zero upper-right tile of P in warp 6)
        if (warp < 6) {
            const bool gram = (warp < 3);
            const int  ti   = gram ? warp : (warp - 3);
            const int  rb   = (ti == 0) ? 0 : 16;
            const int  cb   = (ti == 2) ? 16 : 0;
            acc x;
            if (gram) {
                product_f16<D>(x, s.k, s.k, rb, cb);
            } else {
                product_f16<D>(x, s.q, s.k, rb, cb);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int rr = rb + acc::get_i(i);
                const int cc = cb + acc::get_j(i);
                const float val = rr < valid && cc <= rr ? x.x[i] * __expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = val * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, val);
                }
            }
        } else if (warp == 6) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                s.p.store(acc::get_i(i), 16 + acc::get_j(i), 0.f);
            }
        }

        // Phase 1B: ALL 8 warps compute QS & KS (fused dual-A) and write delta[V][32], keeping base_output!
        acc base_output;
        {
            acc qs, ks;
            product_f16_dual_a<D>(qs, ks, s.q, s.k, s.scratch.state, tr, vc);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = tr + acc::get_i(i);
                const int v = vc + acc::get_j(i);
                const float decay = s.exp_p[t];
                const float vv    = s.io[t * V + v];
                s.delta.store(v, t, s.beta[t] * (vv - decay * ks.x[i]));
                base_output.x[i] = decay * qs.x[i];
            }
        }
        __syncthreads();

        // Phase 2: Forward substitution for (I + A)^-1 (all 8 warps x 4 rows) + transpose K -> kt
        for (int row = warp; row < C; row += warps) {
            float xv = (lane == row) ? 1.f : ((lane < row) ? -s.lower[s.lower_index(row, lane)] : 0.f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(xv, pivot, warp_size);
                if (lane < pivot) {
                    xv -= xp * s.lower[s.lower_index(pivot, lane)];
                }
            }
            s.inverse.store(row, lane, xv);
        }
        for (int i = tid; i < C * D; i += warps * warp_size) {
            const int t = i / D;
            const int d = i % D;
            s.scratch.post.kt.v[s.scratch.post.kt.index(d, t)] = s.k.v[s.k.index(t, d)];
        }
        __syncthreads();

        // Phase 3: solved = inverse * delta (ALL 8 warps active!)
        {
            acc x;
            product_f16<C>(x, s.inverse, s.delta, tr, vc);
            store_f16_transposed(s.scratch.post.solved, x, tr, vc);
        }
        __syncthreads();

        // Phase 4: out = base_output + P * solved -> s.io (ALL 8 warps!) + scale solved -> s.delta
        {
            acc x;
            product_f16<C>(x, s.p, s.scratch.post.solved, tr, vc);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = tr + acc::get_i(i);
                const int v = vc + acc::get_j(i);
                s.io[t * V + v] = base_output.x[i] + x.x[i];
            }
        }
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const float x = t < valid ? (float) s.scratch.post.solved.v[s.scratch.post.solved.index(v, t)] : 0.f;
            s.delta.store(v, t, x * s.exp_end_sub[t]);
        }
        __syncthreads();

        // Phase 5: Coalesced float4 global store of out (NT on prefill to protect MALL Q/K/V) + 2x2 tiled state update
        using f32x4_nt = float __attribute__((ext_vector_type(4)));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = vt0 + p * 16;
            if (t < valid) {
                const float4 ov = *reinterpret_cast<const float4 *>(s.io + t * V + vcol);
                float * dst_p = out + (t0 + t) * a.H * D + vcol;
                if (((uintptr_t) dst_p & 15) == 0) {
                    if (nt_out) {
                        __builtin_nontemporal_store(f32x4_nt{ov.x, ov.y, ov.z, ov.w}, reinterpret_cast<f32x4_nt *>(dst_p));
                    } else {
                        *reinterpret_cast<float4 *>(dst_p) = ov;
                    }
                } else {
                    dst_p[0] = ov.x; dst_p[1] = ov.y; dst_p[2] = ov.z; dst_p[3] = ov.w;
                }
            }
        }
        const float decay = s.exp_p[valid - 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
        }
        product_f16_2x2<C>(state, s.scratch.post.kt, s.delta, sr0, sc0);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = sr0 + (j >> 1) * 16;
        const int c = sc0 + (j & 1) * 16;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(RDNA3)
}
#endif // defined(GGML_USE_HIP)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && (V == 32 || V == 64);
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
#if defined(GGML_USE_HIP) && defined(RDNA3)
            store_transposed(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
#else
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
#endif
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
#if defined(GGML_USE_HIP) && defined(RDNA3)
                product<D, false, false>(qs, s.q, s.scratch.state, r, c);
                product<D, false, false>(ks, s.k, s.scratch.state, r, c);
#else
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#endif
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
#if defined(GGML_USE_HIP) && defined(RDNA3)
                    s.delta.store(v, t, s.beta[t] * (vv - decay * ks.x[i]));
#else
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
#endif
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
#if defined(GGML_USE_HIP) && defined(RDNA3)
            product<C, false, false>(x, s.inverse, s.delta, r, c);
            store_transposed(s.scratch.post.solved, x, r, c);
#else
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
#endif
        }
#if defined(GGML_USE_HIP) && defined(RDNA3)
        // Cooperatively transpose s.k[C][D] -> s.scratch.post.kt[D][C] while other warps solve (zero extra barrier!)
        for (int i = tid; i < C * D; i += warps * warp_size) {
            const int t = i / D;
            const int d = i % D;
            const int src_idx = s.k.index(t, d);
            const int dst_idx = s.scratch.post.kt.index(d, t);
            s.scratch.post.kt.hi[dst_idx] = s.k.hi[src_idx];
            s.scratch.post.kt.lo[dst_idx] = s.k.lo[src_idx];
        }
#endif
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
#if defined(GGML_USE_HIP) && defined(RDNA3)
            product<C, false, false>(x, s.p, s.scratch.post.solved, r, c);
#else
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#endif
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
#if defined(GGML_USE_HIP) && defined(RDNA3)
            const int j = s.scratch.post.solved.index(v, t);
            const float x = __bfloat162float(s.scratch.post.solved.hi[j]) + __bfloat162float(s.scratch.post.solved.lo[j]);
            s.delta.store(v, t, x * expf(s.prefix[valid - 1] - s.prefix[t]));
#else
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
#endif
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
#if defined(GGML_USE_HIP) && defined(RDNA3)
            product<C, false, false>(state[j], s.scratch.post.kt, s.delta, r, c);
#else
            product<C, true, true>(state[j], s.k, s.delta, r, c);
#endif
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head
};

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (!amd_wmma_available(info.cc) || a.n_tokens < 256) {
            return gdn_path::ar;
        }
        // Keep V=64 (64 blocks = 32 heads * 2 slices) so Q/K/Gram/inverse are not doubled!
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        static const bool use_f16 = []() {
            const char * env = std::getenv("LLAMA_DISABLE_GFX1151_GDN_F16");
            return !(env && env[0] != '\0' && env[0] != '0');
        }();
        static const int f16_chunk = []() {
            const char * env = std::getenv("LLAMA_GDN_F16_C");
            return (env && std::atoi(env) == 16) ? 16 : 32;
        }();
        if (use_f16 && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[device].cc) && warp_size == 32) {
            if (f16_chunk == 32 && a.n_tokens >= 32) {
                static bool c32_init[GGML_CUDA_MAX_DEVICES] = {};
                if (!c32_init[device]) {
                    CUDA_CHECK(cudaFuncSetAttribute((const void *) gdn_single_f16_c32<64, 1>,
                                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    sizeof(shared_f16_c32<64>)));
                    c32_init[device] = true;
                }
                gdn_single_f16_c32<64, 1><<<a.H * a.n_seqs * 2, dim3(32, 8), sizeof(shared_f16_c32<64>), stream>>>(a);
            } else {
                gdn_single_f16<16, 64, 2><<<a.H * a.n_seqs * 2, dim3(32, 8), sizeof(shared_f16<16, 64>), stream>>>(a);
            }
        } else {
            gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
        }
    }
#else
    if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}
