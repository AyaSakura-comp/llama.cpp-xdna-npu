// gfx1151 (RDNA 3.5, wave32) hardware-intrinsic QSA Sparse Flash Attention (D = DV = 256, GQA = 8, F16 KV):
//   1. Vectorized uint4 + v_mbcnt sparse mask compaction (supports ncols1 = 1 and ncols1 = 8).
//   2. Prefill (nq > 4): Transposed double-buffered WMMA (v_wmma_f32_16x16x16_f16_w32) + v_permlanex16_b32
//      with 1-warp-per-cell 512B coalesced global_load_b128 sparse KV gathers (handles both sparse & dense).
//   3. Decode (nq <= 4): Split-K sparse-gather kernel with 512B coalesced uint4 K loads, DPP + v_permlanex16_b32
//      warp reductions, coalesced V accumulation, and fast Split-K online-softmax combine.

#include "fattn-gfx1151-sparse.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace fa1151_qsa {

constexpr int D    = 256;
constexpr int G    = 8;
constexpr int NTOK = 8;      // 8 tokens * 8 GQA = 64 query rows = 4 WMMA row groups
constexpr int NW   = 8;      // 8 waves = 256 threads (4 row groups * 2 DV halves)
constexpr int NT   = NW * 32;
constexpr int BN   = 16;     // KV cells per WMMA tile
constexpr int DVH  = D / 2;  // 128 output dims per wave
constexpr int QS   = D + 8;  // padded K LDS row stride (halves)
// Pad Vt by 2 halves (1 dword) per 8 rows so lstore bank stride is 65 dwords (gcd(65,32) == 1 -> zero bank conflicts!)
constexpr int VT_SIZE = D * BN + (D / 8) * 2;
static __device__ __forceinline__ int vt_off(int r) {
    return r * BN + (r >> 3) * 2;
}
constexpr float LOG2E = 1.44269504088896341f;

#if defined(GGML_USE_HIP)

#if defined(RDNA3)
typedef _Float16 h16   __attribute__((ext_vector_type(16)));
typedef float    f8    __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ f8 wmma_f16_f32(h16 a, h16 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ h16 load_vt_frag(const _Float16 * p) {
    const uint32_t * u = reinterpret_cast<const uint32_t *>(p);
    const uint32_t w[8] = { u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7] };
    return __builtin_bit_cast(h16, w);
}

static __device__ __forceinline__ float swap16f(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(x), 0x76543210, 0xfedcba98, false, true));
}

static __device__ __forceinline__ float swap16f_keep(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
}

static __device__ __forceinline__ uint32_t swap16u(uint32_t x) {
    return (uint32_t) __builtin_amdgcn_permlanex16(0, (int) x, 0x76543210, 0xfedcba98, false, true);
}

static __device__ __forceinline__ float wave_sum32(float x) {
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x0b1, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x04e, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x141, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x128, 0xf, 0xf, true));
    x += swap16f(x);
    return x;
}

static __device__ __forceinline__ float wave_max32(float x) {
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x0b1, 0xf, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x04e, 0xf, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x141, 0xf, 0xf, false)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x128, 0xf, 0xf, false)));
    x = fmaxf(x, swap16f_keep(x));
    return x;
}
#endif // defined(RDNA3)

// =================================================================================================
// 1. Vectorized mask compaction: uint4 loads (8 halfs/load) + v_mbcnt_lo_u32_b32
// =================================================================================================
template <int NCOLS1, bool OOB, bool VEC8>
__launch_bounds__(256, 2)
static __global__ void compact_mask_gfx1151(
        const half * __restrict__ mask_ptr,
        int32_t * __restrict__ indices_ptr,
        int32_t * __restrict__ counts_ptr,
        const int ne30,
        const int n_queries,
        const int cap,
        const int64_t s31,
        const int64_t s33) {
#if defined(RDNA3)
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int group    = blockIdx.x;
    const int sequence = blockIdx.y;

    const int q0 = group * NCOLS1;
    const int q_valid = min(NCOLS1, n_queries - q0);

    const uint16_t * mask = (const uint16_t *) (mask_ptr + sequence * s33 + q0 * s31);
    int32_t * indices = indices_ptr + ((int64_t) sequence * gridDim.x + group) * cap;

    __shared__ int warp_offsets[8];
    int row_count = 0;

    if constexpr (VEC8) {
        // Each lane loads 8 consecutive halfs (uint4 = 16 bytes) -> 32 lanes = 256 halfs/warp, 2048 halfs/block
        const int ne30_v8 = ne30 >> 3;
        const int64_t s31_v8 = s31 >> 3;
        const uint4 * mask_v8 = (const uint4 *) mask;
        constexpr bool PACK_QMASK8  = (NCOLS1 <= 8);
        constexpr bool PACK_QMASK16 = (NCOLS1 == 16);
        constexpr bool PACK_QMASK   = PACK_QMASK8 || PACK_QMASK16;
        const bool can_pack_qmask = (PACK_QMASK8 && (ne30 < (1 << 24))) || (PACK_QMASK16 && (ne30 < (1 << 16)));
        int any_nonzero_finite = 0;

        for (int blk0 = 0; blk0 < ne30_v8; blk0 += 256) {
            const int iv8 = blk0 + tid;
            uint32_t sel_bits = 0; // bit e in [0..7] set if cell (iv8*8 + e) is finite in any query of group
            uint16_t qmask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (iv8 < ne30_v8) {
#pragma unroll
                for (int q = 0; q < NCOLS1; ++q) {
                    if (!OOB || q < q_valid) {
                        const uint4 v = mask_v8[(int64_t) q * s31_v8 + iv8];
                        const uint32_t words[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t lo16 = words[w] & 0xFFFFu;
                            const uint32_t hi16 = words[w] >> 16;
                            const bool f_lo = ((lo16 & 0x7C00u) != 0x7C00u);
                            const bool f_hi = ((hi16 & 0x7C00u) != 0x7C00u);
                            sel_bits |= (uint32_t) f_lo << (2 * w);
                            sel_bits |= (uint32_t) f_hi << (2 * w + 1);
                            if constexpr (PACK_QMASK) {
                                if (f_lo) {
                                    qmask[2 * w]     |= (uint16_t) (1u << q);
                                    any_nonzero_finite |= (int) ((lo16 & 0x7FFFu) != 0u);
                                }
                                if (f_hi) {
                                    qmask[2 * w + 1] |= (uint16_t) (1u << q);
                                    any_nonzero_finite |= (int) ((hi16 & 0x7FFFu) != 0u);
                                }
                            }
                        }
                    }
                }
            }

            const int lane_cnt = __popc(sel_bits);
            // Warp prefix sum over lane_cnt (zero LDS via DPP + permlanex16)
            int lane_incl = lane_cnt;
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x111, 0xf, 0xf, true);
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x112, 0xf, 0xf, true);
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x114, 0xf, 0xf, true);
            lane_incl += __builtin_amdgcn_update_dpp(0, lane_incl, 0x118, 0xf, 0xf, true);
            const int lo15 = __builtin_amdgcn_permlanex16(lane_incl, lane_incl, 0xffffffff, 0xffffffff, false, false);
            if (lane >= 16) {
                lane_incl += lo15;
            }
            const int lane_excl = lane_incl - lane_cnt;

            if (lane == 31) {
                warp_offsets[warp] = lane_incl;
            }
            __syncthreads();

            int warp_base = 0;
            int chunk_total = 0;
#pragma unroll
            for (int iw = 0; iw < 8; ++iw) {
                const int wc = warp_offsets[iw];
                if (iw < warp) warp_base += wc;
                chunk_total += wc;
            }

            if (sel_bits != 0) {
                int dst = row_count + warp_base + lane_excl;
                const int base_cell = iv8 << 3;
                while (sel_bits != 0 && dst < cap) {
                    const int bit = __ffs(sel_bits) - 1;
                    int32_t packed = base_cell + bit;
                    if constexpr (PACK_QMASK8) {
                        if (can_pack_qmask) {
                            packed |= ((int32_t) qmask[bit] << 24);
                        }
                    } else if constexpr (PACK_QMASK16) {
                        if (can_pack_qmask) {
                            packed |= ((int32_t) qmask[bit] << 16);
                        }
                    }
                    indices[dst++] = packed;
                    sel_bits &= sel_bits - 1u;
                }
            }
            row_count += chunk_total;
            __syncthreads();
        }
        if constexpr (PACK_QMASK) {
            const int block_any_nz = __syncthreads_or(any_nonzero_finite);
            const int count = min(row_count, cap);
            if (tid == 0) {
                counts_ptr[(int64_t) sequence * gridDim.x + group] =
                    count | ((can_pack_qmask && block_any_nz == 0) ? 0x40000000 : 0);
            }
            return;
        }
    } else {
        // General path: 8 cells per lane per iteration using v_mbcnt_lo_u32_b32
        for (int i0 = 0; i0 < ne30; i0 += 2048) {
            uint32_t m_ballot[8];
            int warp_cnt = 0;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                const int i = i0 + (warp * 8 + item) * 32 + lane;
                bool sel = false;
                if (i < ne30) {
#pragma unroll
                    for (int q = 0; q < NCOLS1; ++q) {
                        if (!OOB || q < q_valid) {
                            const uint16_t bits = mask[(int64_t) q * s31 + i];
                            sel |= ((bits & 0x7C00u) != 0x7C00u);
                        }
                    }
                }
                const uint32_t b = (uint32_t) __ballot(sel);
                m_ballot[item] = b;
                warp_cnt += __popc(b);
            }
            if (lane == 0) {
                warp_offsets[warp] = warp_cnt;
            }
            __syncthreads();

            int warp_base = 0;
            int chunk_total = 0;
#pragma unroll
            for (int iw = 0; iw < 8; ++iw) {
                const int wc = warp_offsets[iw];
                if (iw < warp) warp_base += wc;
                chunk_total += wc;
            }

            int item_off = 0;
#pragma unroll
            for (int item = 0; item < 8; ++item) {
                const uint32_t b = m_ballot[item];
                const int i = i0 + (warp * 8 + item) * 32 + lane;
                if (b & (1u << lane)) {
                    const int rank = (int) __builtin_amdgcn_mbcnt_lo(b, 0u);
                    const int dst = row_count + warp_base + item_off + rank;
                    if (dst < cap) {
                        indices[dst] = i;
                    }
                }
                item_off += __popc(b);
            }
            row_count += chunk_total;
            __syncthreads();
        }
    }

    const int count = min(row_count, cap);
    if (tid == 0) {
        counts_ptr[(int64_t) sequence * gridDim.x + group] = count;
    }
#else
    GGML_UNUSED_VARS(mask_ptr, indices_ptr, counts_ptr, ne30, n_queries, cap, s31, s33);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// 2. Prefill WMMA Kernel (D=256, GQA=8, NTOK=8, NW=8, BN=16) - Sparse AND Dense
// =================================================================================================
struct prefill_params {
    const float    * q;
    const _Float16 * q_hi16; // optional pre-scaled FP16 upper-D slice [n_stream, n_head, nq, 96] for NTOK=16
    const half     * k;
    const half     * v;
    const half     * mask;
    const int32_t  * indices;
    const int32_t  * counts;
    float * o;
    int64_t q_nb1, q_nb2, q_nb3;
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb3;
    int nq, nkv, n_head, n_head_kv, n_stream, ne13, ne23, ne33;
    int cap;
    float scale;
};

__launch_bounds__(256)
static __global__ void pack_q_hi16_gfx1151(
        const float * __restrict__ q,
        int64_t q_nb1, int64_t q_nb2, int64_t q_nb3,
        _Float16 * __restrict__ q_hi16,
        int nq, int n_head, int n_stream, float qscale) {
#if defined(RDNA3)
    constexpr int Q_LDS_D = 160;
    constexpr int HI_D    = D - Q_LDS_D; // 96 -> 12 chunks of 8 floats per row
    const int64_t total_rows = (int64_t) n_stream * nq * n_head;
    const int64_t total_c8   = total_rows * 12;
    for (int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x; idx < total_c8; idx += (int64_t) gridDim.x * 256) {
        const int64_t row = idx / 12;
        const int     c8  = (int) (idx - row * 12);
        const int     h   = (int) (row % n_head);
        const int64_t t_s = row / n_head;
        const int     tok = (int) (t_s % nq);
        const int     st  = (int) (t_s / nq);
        const float * src = (const float *) ((const char *) q
            + (int64_t) st * q_nb3
            + (int64_t) h * q_nb2
            + (int64_t) tok * q_nb1) + Q_LDS_D + c8 * 8;
        const float4 a = *(const float4 *) (src + 0);
        const float4 b = *(const float4 *) (src + 4);
        uint4 out;
        out.x = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a.x * qscale, a.y * qscale));
        out.y = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a.z * qscale, a.w * qscale));
        out.z = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(b.x * qscale, b.y * qscale));
        out.w = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(b.z * qscale, b.w * qscale));
        *(uint4 *) (q_hi16 + row * HI_D + c8 * 8) = out;
    }
#else
    GGML_UNUSED_VARS(q, q_nb1, q_nb2, q_nb3, q_hi16, nq, n_head, n_stream, qscale);
    NO_DEVICE_CODE;
#endif
}

template <bool SPARSE>
__launch_bounds__(NT, 1)
static __global__ void flash_attn_prefill_gfx1151(const prefill_params p) {
#if defined(RDNA3)
    // Stage Q in LDS (32 KiB) so qb[16] does not consume 128 VGPRs and cause register spills!
    // Single-buffered Ks (8.4 KiB) + Vt (8.2 KiB) + Ms (0.25 KiB) + Qs (33.8 KiB) = 50.6 KiB (< 64 KiB LDS),
    // with global prefetch into pk0/pk1/pv0/pv1 overlapped with WMMA compute -> 0 VGPR spills!
    __shared__ __align__(16) _Float16 Qs[64 * QS];
    __shared__ __align__(16) _Float16 Ks[BN * QS];
    __shared__ __align__(16) _Float16 Vt[VT_SIZE];
    __shared__ __align__(16) _Float16 Ms[NTOK * BN];
    __shared__ uint8_t Ms_bits[BN];
    __shared__ int kv_limit_s;
    __shared__ int packed_mask_s;

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int w    = t >> 5;
    const int col  = lane & 15;
    const int hf   = lane >> 4;
    const int rg   = w >> 1;      // 0..3 (4 row-groups * 16 rows = 64 rows = 8 tokens * 8 GQA)
    const int dh   = w & 1;       // 0..1 (lower / upper 128 dims of DV)

    const int group  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int stream = blockIdx.z;
    const int tok0   = group * NTOK;

    const int R  = rg * 16 + col; // 0..63
    const int tl = R / G;         // 0..7 (local token within group)
    const int gh = R % G;         // 0..7 (GQA head)

    const float qscale = p.scale * LOG2E;

    // Collaboratively load Q[64][256] (scaled by scale*LOG2E) into Qs: 8 warps load 64 rows (8 rows/warp),
    // 32 lanes * 8 floats = 256 dims per row (2x float4 per lane)!
    {
        const int d8 = lane * 8;
#pragma unroll
        for (int ri = 0; ri < 8; ++ri) {
            const int qr  = w * 8 + ri; // 0..63
            const int qtl = qr / G;
            const int qgh = qr % G;
            const int tok = min(tok0 + qtl, p.nq - 1);
            const int h   = kvh * G + qgh;
            const float * qsrc = (const float *) ((const char *) p.q
                + (int64_t) stream * p.q_nb3
                + (int64_t) h * p.q_nb2
                + (int64_t) tok * p.q_nb1);
            const float4 xa = *(const float4 *) (qsrc + d8);
            const float4 xb = *(const float4 *) (qsrc + d8 + 4);
            _Float16 qh[8];
            qh[0] = (_Float16) (xa.x * qscale);
            qh[1] = (_Float16) (xa.y * qscale);
            qh[2] = (_Float16) (xa.z * qscale);
            qh[3] = (_Float16) (xa.w * qscale);
            qh[4] = (_Float16) (xb.x * qscale);
            qh[5] = (_Float16) (xb.y * qscale);
            qh[6] = (_Float16) (xb.z * qscale);
            qh[7] = (_Float16) (xb.w * qscale);
            *(uint4 *) (Qs + qr * QS + d8) = *(const uint4 *) qh;
        }
    }

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int32_t * idx_list = nullptr;
    if constexpr (SPARSE) {
        const int64_t list_id = (int64_t) m_stream * gridDim.x + group;
        idx_list = p.indices + list_id * p.cap;
        if (t == 0) {
            const int raw_cnt = p.counts[list_id];
            kv_limit_s    = raw_cnt & 0x3FFFFFFF;
            packed_mask_s = (raw_cnt & 0x40000000) != 0 ? 1 : 0;
        }
    } else {
        if (t == 0) {
            kv_limit_s    = p.nkv;
            packed_mask_s = 0;
        }
    }

    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2;
    const char * mbase = (const char *) p.mask + (int64_t) m_stream * p.m_nb3;

    // Coalesced loader: 1 warp loads 1 full KV row (32 lanes * 8 halfs = 256 halfs = 512B contiguous burst!)
    // 8 warps load 16 cells in 2 passes: pass 0 = cell w, pass 1 = cell w + 8.
    uint4 pk0, pk1, pv0, pv1;
    _Float16 pm_val;
    uint8_t  pm_bits = 0;
    int cell0, cell1;

    auto gload = [&](int c0, int kv_end, bool use_packed_mask) {
        const int i0 = c0 + w;
        const int i1 = c0 + w + 8;
        if constexpr (SPARSE) {
            cell0 = (i0 < kv_end) ? (idx_list[i0] & 0x00FFFFFF) : -1;
            cell1 = (i1 < kv_end) ? (idx_list[i1] & 0x00FFFFFF) : -1;
        } else {
            cell0 = (i0 < kv_end) ? i0 : -1;
            cell1 = (i1 < kv_end) ? i1 : -1;
        }
        const int d8 = lane * 8;
        pk0 = make_uint4(0, 0, 0, 0);
        pv0 = pk0;
        if (cell0 >= 0) {
            pk0 = *(const uint4 *) (kbase + (int64_t) cell0 * p.k_nb1 + d8 * 2);
            pv0 = *(const uint4 *) (vbase + (int64_t) cell0 * p.v_nb1 + d8 * 2);
        }
        pk1 = make_uint4(0, 0, 0, 0);
        pv1 = pk1;
        if (cell1 >= 0) {
            pk1 = *(const uint4 *) (kbase + (int64_t) cell1 * p.k_nb1 + d8 * 2);
            pv1 = *(const uint4 *) (vbase + (int64_t) cell1 * p.v_nb1 + d8 * 2);
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (t < BN) {
                    pm_bits = (c0 + t < kv_end) ? (uint8_t) ((uint32_t) idx_list[c0 + t] >> 24) : 0u;
                }
                return;
            }
        }
        // Fallback: First 128 threads load Ms[8][16]
        pm_val = (_Float16) (-INFINITY);
        if (t < NTOK * BN) {
            const int mt = t >> 4;
            const int mc = t & 15;
            const int tok = tok0 + mt;
            const int ci  = c0 + mc;
            if (tok < p.nq && ci < kv_end) {
                const int mcell = SPARSE ? (idx_list[ci] & 0x00FFFFFF) : ci;
                if (mcell >= 0) {
                    pm_val = *(const _Float16 *) (mbase + (int64_t) tok * p.m_nb1 + (int64_t) mcell * 2);
                }
            }
        }
    };

    auto lstore = [&](bool use_packed_mask) {
        const int d8 = lane * 8;
        *(uint4 *) (Ks + w * QS + d8)       = pk0;
        *(uint4 *) (Ks + (w + 8) * QS + d8) = pk1;
        const _Float16 * vh0 = (const _Float16 *) &pv0;
        const _Float16 * vh1 = (const _Float16 *) &pv1;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int vo = vt_off(d8 + e);
            Vt[vo + w]     = vh0[e];
            Vt[vo + w + 8] = vh1[e];
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (t < BN) {
                    Ms_bits[t] = pm_bits;
                }
                return;
            }
        }
        if (t < NTOK * BN) {
            Ms[t] = pm_val;
        }
    };

    float m_r = -INFINITY;
    float l_r = 0.0f;
    f8 acc[DVH / 16];
#pragma unroll
    for (int j = 0; j < DVH / 16; ++j) {
        acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    __syncthreads();
    const int  kv_end          = kv_limit_s;
    const bool use_packed_mask = SPARSE && (packed_mask_s != 0);

    if (kv_end > 0) {
        gload(0, kv_end, use_packed_mask);
        lstore(use_packed_mask);
        __syncthreads();

        for (int c0 = 0; c0 < kv_end; c0 += BN) {
            // Overlap next KV tile's global fetches with current tile's WMMA compute
            if (c0 + BN < kv_end) {
                gload(c0 + BN, kv_end, use_packed_mask);
            }

            // S^T = K @ Q^T: s[i] = S[R][cell c0 + 2*i + hf]
            f8 s = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
            for (int kk = 0; kk < D / 16; ++kk) {
                const h16 a = *(const h16 *) (Ks + col * QS + kk * 16);
                const h16 b = *(const h16 *) (Qs + R   * QS + kk * 16);
                s = wmma_f16_f32(a, b, s);
            }

            float mx = -INFINITY;
            if (use_packed_mask) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = ((Ms_bits[2 * i + hf] >> tl) & 1u) != 0u;
                    s[i] = ok ? s[i] : -INFINITY;
                    mx = fmaxf(mx, s[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mv = (float) Ms[tl * BN + 2 * i + hf];
                    s[i] = (mv == -INFINITY) ? -INFINITY : (s[i] + mv * LOG2E);
                    mx = fmaxf(mx, s[i]);
                }
            }
            mx = fmaxf(mx, swap16f_keep(mx));
            const float mn = fmaxf(m_r, mx);
            const float alpha = (mn == -INFINITY) ? 1.0f : (m_r == -INFINITY ? 0.0f : exp2f(m_r - mn));
            m_r = mn;

            float ps = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = (mn == -INFINITY || s[i] == -INFINITY) ? 0.0f : exp2f(s[i] - mn);
                ps += e;
                ph[i] = (_Float16) e;
            }
            ps += swap16f(ps);
            l_r = l_r * alpha + ps;

            // Pack P^T into B fragment via zero-LDS v_permlanex16_b32
            h16 pb;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const uint32_t own = (uint32_t) __builtin_bit_cast(uint16_t, ph[i])
                                   | ((uint32_t) __builtin_bit_cast(uint16_t, ph[i + 1]) << 16);
                const uint32_t oth = swap16u(own);
                const _Float16 o0 = __builtin_bit_cast(_Float16, (uint16_t) (oth & 0xFFFF));
                const _Float16 o1 = __builtin_bit_cast(_Float16, (uint16_t) (oth >> 16));
                pb[2 * i + 0] = hf ? o0 : ph[i];
                pb[2 * i + 1] = hf ? ph[i] : o0;
                pb[2 * i + 2] = hf ? o1 : ph[i + 1];
                pb[2 * i + 3] = hf ? ph[i + 1] : o1;
            }

            // O^T = V^T @ P^T
#pragma unroll
            for (int j = 0; j < DVH / 16; ++j) {
                acc[j] *= alpha;
                const h16 a = load_vt_frag(Vt + vt_off(dh * DVH + j * 16 + col));
                acc[j] = wmma_f16_f32(a, pb, acc[j]);
            }

            if (c0 + BN < kv_end) {
                __syncthreads();
                lstore(use_packed_mask);
                __syncthreads();
            }
        }
    }

    const int tok = tok0 + tl;
    if (tok < p.nq) {
        const float inv = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
        float * dst = p.o + (((int64_t) stream * p.nq + tok) * p.n_head + kvh * G + gh) * D + dh * DVH;
#pragma unroll
        for (int j = 0; j < DVH / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[j * 16 + 2 * i + hf] = acc[j][i] * inv;
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// 2B. 4-Wave (128-thread) Zero-Duplicate-QK^T Prefill WMMA Kernel (D=256, GQA=8, NTOK=8, BN=16)
//     Each of the 4 waves owns 1 row-group (16 query rows) and ALL D=256 output dims (acc[16]):
//     - Eliminates 2x duplicate QK^T WMMAs and 2x duplicate exp2f softmax across dh=0/1!
//     - Full SW-pipelined 512B coalesced uint4 KV prefetch (4 rows/wave) overlapped with WMMA!
// =================================================================================================
template <bool SPARSE>
__launch_bounds__(128, 2)
static __global__ void flash_attn_prefill_4w_gfx1151(const prefill_params p) {
#if defined(RDNA3)
    __shared__ __align__(16) _Float16 Qs[64 * QS];
    __shared__ __align__(16) _Float16 Ks[BN * QS];
    __shared__ __align__(16) _Float16 Vt[VT_SIZE];
    __shared__ __align__(16) _Float16 Ms[NTOK * BN];
    __shared__ uint8_t Ms_bits[BN];
    __shared__ int kv_limit_s;
    __shared__ int packed_mask_s;

    const int t    = threadIdx.x; // 0..127
    const int lane = t & 31;
    const int w    = t >> 5;      // 0..3 (row-group = wave!)
    const int col  = lane & 15;
    const int hf   = lane >> 4;

    const int group  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int stream = blockIdx.z;
    const int tok0   = group * NTOK;

    const int R  = w * 16 + col; // 0..63
    const int tl = R / G;        // 0..7
    const int gh = R % G;        // 0..7

    const float qscale = p.scale * LOG2E;

    // 4 waves cooperatively load Q[64][256] (16 rows/wave, 8 floats/lane)
    {
        const int d8 = lane * 8;
#pragma unroll
        for (int ri = 0; ri < 16; ++ri) {
            const int qr  = w * 16 + ri;
            const int qtl = qr / G;
            const int qgh = qr % G;
            const int tok = min(tok0 + qtl, p.nq - 1);
            const int h   = kvh * G + qgh;
            const float * qsrc = (const float *) ((const char *) p.q
                + (int64_t) stream * p.q_nb3
                + (int64_t) h * p.q_nb2
                + (int64_t) tok * p.q_nb1);
            const float4 xa = *(const float4 *) (qsrc + d8);
            const float4 xb = *(const float4 *) (qsrc + d8 + 4);
            _Float16 qh[8] = {
                (_Float16) (xa.x * qscale), (_Float16) (xa.y * qscale),
                (_Float16) (xa.z * qscale), (_Float16) (xa.w * qscale),
                (_Float16) (xb.x * qscale), (_Float16) (xb.y * qscale),
                (_Float16) (xb.z * qscale), (_Float16) (xb.w * qscale),
            };
            *(uint4 *) (Qs + qr * QS + d8) = *(const uint4 *) qh;
        }
    }

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int32_t * idx_list = nullptr;
    if constexpr (SPARSE) {
        const int64_t list_id = (int64_t) m_stream * gridDim.x + group;
        idx_list = p.indices + list_id * p.cap;
        if (t == 0) {
            const int raw_cnt = p.counts[list_id];
            kv_limit_s    = raw_cnt & 0x3FFFFFFF;
            packed_mask_s = (raw_cnt & 0x40000000) != 0 ? 1 : 0;
        }
    } else {
        if (t == 0) {
            kv_limit_s    = p.nkv;
            packed_mask_s = 0;
        }
    }

    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2;
    const char * mbase = (const char *) p.mask + (int64_t) m_stream * p.m_nb3;

    // 4 waves load 16 KV cells in 4 passes (cell w + 4*pass) -> 512B coalesced uint4 per pass!
    uint4 pk[4], pv[4];
    _Float16 pm_val;
    uint8_t  pm_bits = 0;

    auto gload = [&](int c0, int kv_end, bool use_packed_mask) {
        const int d8 = lane * 8;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int ci = c0 + w + pass * 4;
            int cell = -1;
            if constexpr (SPARSE) {
                cell = (ci < kv_end) ? (idx_list[ci] & 0x00FFFFFF) : -1;
            } else {
                cell = (ci < kv_end) ? ci : -1;
            }
            pk[pass] = make_uint4(0, 0, 0, 0);
            pv[pass] = make_uint4(0, 0, 0, 0);
            if (cell >= 0) {
                pk[pass] = *(const uint4 *) (kbase + (int64_t) cell * p.k_nb1 + d8 * 2);
                pv[pass] = *(const uint4 *) (vbase + (int64_t) cell * p.v_nb1 + d8 * 2);
            }
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (t < BN) {
                    pm_bits = (c0 + t < kv_end) ? (uint8_t) ((uint32_t) idx_list[c0 + t] >> 24) : 0u;
                }
                return;
            }
        }
        pm_val = (_Float16) (-INFINITY);
        const int mt  = t >> 4;
        const int mc  = t & 15;
        const int tok = tok0 + mt;
        const int ci  = c0 + mc;
        if (tok < p.nq && ci < kv_end) {
            const int mcell = SPARSE ? (idx_list[ci] & 0x00FFFFFF) : ci;
            if (mcell >= 0) {
                pm_val = *(const _Float16 *) (mbase + (int64_t) tok * p.m_nb1 + (int64_t) mcell * 2);
            }
        }
    };

    auto lstore = [&](bool use_packed_mask) {
        const int d8 = lane * 8;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int row = w + pass * 4;
            *(uint4 *) (Ks + row * QS + d8) = pk[pass];
            const _Float16 * vh = (const _Float16 *) &pv[pass];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                Vt[vt_off(d8 + e) + row] = vh[e];
            }
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (t < BN) {
                    Ms_bits[t] = pm_bits;
                }
                return;
            }
        }
        Ms[t] = pm_val;
    };

    float m_r = -INFINITY;
    float l_r = 0.0f;
    f8 acc[D / 16]; // 16 WMMA output tiles = full D=256 (128 VGPRs)
#pragma unroll
    for (int j = 0; j < D / 16; ++j) {
        acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    __syncthreads();
    const int  kv_end          = kv_limit_s;
    const bool use_packed_mask = SPARSE && (packed_mask_s != 0);

    if (kv_end > 0) {
        gload(0, kv_end, use_packed_mask);
        lstore(use_packed_mask);
        __syncthreads();

        for (int c0 = 0; c0 < kv_end; c0 += BN) {
            if (c0 + BN < kv_end) {
                gload(c0 + BN, kv_end, use_packed_mask);
            }

            // S^T = K @ Q^T computed ONCE per row-group (zero duplicate QK^T!)
            f8 s = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
            for (int kk = 0; kk < D / 16; ++kk) {
                const h16 a = *(const h16 *) (Ks + col * QS + kk * 16);
                const h16 b = *(const h16 *) (Qs + R   * QS + kk * 16);
                s = wmma_f16_f32(a, b, s);
            }

            float mx = -INFINITY;
            if (use_packed_mask) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = ((Ms_bits[2 * i + hf] >> tl) & 1u) != 0u;
                    s[i] = ok ? s[i] : -INFINITY;
                    mx = fmaxf(mx, s[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mv = (float) Ms[tl * BN + 2 * i + hf];
                    s[i] = (mv == -INFINITY) ? -INFINITY : (s[i] + mv * LOG2E);
                    mx = fmaxf(mx, s[i]);
                }
            }
            mx = fmaxf(mx, swap16f_keep(mx));
            const float mn    = fmaxf(m_r, mx);
            const float alpha = (mn == -INFINITY) ? 1.0f : (m_r == -INFINITY ? 0.0f : exp2f(m_r - mn));
            m_r = mn;

            float ps = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = (mn == -INFINITY || s[i] == -INFINITY) ? 0.0f : exp2f(s[i] - mn);
                ps += e;
                ph[i] = (_Float16) e;
            }
            ps += swap16f(ps);
            l_r = l_r * alpha + ps;

            h16 pb;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const uint32_t own = (uint32_t) __builtin_bit_cast(uint16_t, ph[i])
                                   | ((uint32_t) __builtin_bit_cast(uint16_t, ph[i + 1]) << 16);
                const uint32_t oth = swap16u(own);
                const _Float16 o0 = __builtin_bit_cast(_Float16, (uint16_t) (oth & 0xFFFF));
                const _Float16 o1 = __builtin_bit_cast(_Float16, (uint16_t) (oth >> 16));
                pb[2 * i + 0] = hf ? o0 : ph[i];
                pb[2 * i + 1] = hf ? ph[i] : o0;
                pb[2 * i + 2] = hf ? o1 : ph[i + 1];
                pb[2 * i + 3] = hf ? ph[i + 1] : o1;
            }

            // O^T = V^T @ P^T across full D=256 (16 back-to-back independent WMMA tiles!)
#pragma unroll
            for (int j = 0; j < D / 16; ++j) {
                acc[j] *= alpha;
                const h16 a = load_vt_frag(Vt + vt_off(j * 16 + col));
                acc[j] = wmma_f16_f32(a, pb, acc[j]);
            }

            if (c0 + BN < kv_end) {
                __syncthreads();
                lstore(use_packed_mask);
                __syncthreads();
            }
        }
    }

    const int tok = tok0 + tl;
    if (tok < p.nq) {
        const float inv = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
        float * dst = p.o + (((int64_t) stream * p.nq + tok) * p.n_head + kvh * G + gh) * D;
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[j * 16 + 2 * i + hf] = acc[j][i] * inv;
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// 2C. High-Reuse 8-Wave NTOK=16 Prefill WMMA Kernel (D=256, GQA=8, 128 Q rows = 8 waves, 2w/SIMD32!)
//     - 16 adjacent query tokens share ONE union KV list -> cuts KV DRAM reads ~35-40%!
//     - Zero duplicate QK^T (each of 8 waves owns 16 unique Q rows across full D=256)!
//     - Half of Q (d=0..127) in Qs_lo[128][136] (34.8 KiB LDS), half (d=128..255) in qr_hi[8] regs!
//     - Total LDS = 52.1 KiB <= 64 KiB, 8 waves = 2 waves/SIMD32 (hides WMMA RAW & LDS latency!).
// =================================================================================================
template <bool SPARSE>
__launch_bounds__(256)
static __global__ void flash_attn_prefill_ntok16_gfx1151(const prefill_params p) {
#if defined(RDNA3)
    constexpr int NTOK16   = 16;
    constexpr int Q_LDS_D  = 160;          // 10 of 16 K-tiles in LDS (43,008 B); remaining 6 tiles read hot from L1/L2 -> 0 VGPR spill!
    constexpr int QS_LO    = Q_LDS_D + 8;  // 168 halfs (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) _Float16 Qs_lo[128 * QS_LO];   // 43,008 B
    __shared__ __align__(16) _Float16 Ks[BN * QS];          //  8,448 B
    __shared__ __align__(16) _Float16 Vt[VT_SIZE];          //  8,320 B
    __shared__ __align__(16) _Float16 Ms[NTOK16 * BN];      //    512 B
    __shared__ uint16_t Ms_bits[BN];                        //     32 B
    __shared__ int kv_limit_s;
    __shared__ int packed_mask_s;

    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int w    = t >> 5;   // 0..7 -> 8 row groups (128 Q rows = 16 tokens * 8 GQA)
    const int col  = lane & 15;
    const int hf   = lane >> 4;

    const int group  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int stream = blockIdx.z;
    const int tok0   = group * NTOK16;

    const int R  = w * 16 + col; // 0..127
    const int tl = R / G;        // 0..15
    const int gh = R % G;        // 0..7

    const float qscale = p.scale * LOG2E;

    // 1. All 8 waves load Q[0..127, d=0..159] into Qs_lo (16 rows/wave; lanes 0..19 load 8 floats each = 160 floats)
    {
        const int d8 = lane * 8;
        if (d8 < Q_LDS_D) {
#pragma unroll
            for (int ri = 0; ri < 16; ++ri) {
                const int qr  = w * 16 + ri;
                const int qtl = qr / G;
                const int qgh = qr % G;
                const int tok = min(tok0 + qtl, p.nq - 1);
                const int h   = kvh * G + qgh;
                const float * qsrc = (const float *) ((const char *) p.q
                    + (int64_t) stream * p.q_nb3
                    + (int64_t) h * p.q_nb2
                    + (int64_t) tok * p.q_nb1);
                const float4 xa = *(const float4 *) (qsrc + d8);
                const float4 xb = *(const float4 *) (qsrc + d8 + 4);
                _Float16 qh[8] = {
                    (_Float16) (xa.x * qscale), (_Float16) (xa.y * qscale),
                    (_Float16) (xa.z * qscale), (_Float16) (xa.w * qscale),
                    (_Float16) (xb.x * qscale), (_Float16) (xb.y * qscale),
                    (_Float16) (xb.z * qscale), (_Float16) (xb.w * qscale),
                };
                *(uint4 *) (Qs_lo + qr * QS_LO + d8) = *(const uint4 *) qh;
            }
        }
    }

    // 2. Pointer to pre-scaled FP16 Q_hi[stream, tok, h, 0..95] (contiguous across 8 GQA heads -> 3 KiB/wave L1 hit!)
    constexpr int HI_D = D - Q_LDS_D; // 96
    const int64_t q_hi_row = ((int64_t) stream * p.nq + min(tok0 + tl, p.nq - 1)) * p.n_head + (kvh * G + gh);
    const _Float16 * q_hi_ptr = p.q_hi16 + q_hi_row * HI_D;

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int32_t * idx_list = nullptr;
    if constexpr (SPARSE) {
        const int64_t list_id = (int64_t) m_stream * gridDim.x + group;
        idx_list = p.indices + list_id * p.cap;
        if (t == 0) {
            const int raw_cnt = p.counts[list_id];
            kv_limit_s    = raw_cnt & 0x3FFFFFFF;
            packed_mask_s = (raw_cnt & 0x40000000) != 0 ? 1 : 0;
        }
    } else {
        // Exact mask-derived kv_end across all 16 tokens in this group (skips causal upper triangle cleanly!)
        const char * mbase_scan = (const char *) p.mask + (int64_t) m_stream * p.m_nb3;
        const int mt_s = t >> 4; // 0..15
        const int mc_s = t & 15; // 0..15
        const int tok_s = tok0 + mt_s;
        int my_last = -1;
        if (tok_s < p.nq) {
            const uint16_t * mrow_u16 = (const uint16_t *) (mbase_scan + (int64_t) tok_s * p.m_nb1);
            const int nkv8 = p.nkv >> 3;
            for (int c = p.nkv - 1 - mc_s; c >= (nkv8 << 3); c -= 16) {
                if (mrow_u16[c] != 0xFC00u) {
                    my_last = c;
                    break;
                }
            }
            if (my_last < 0 && (((uintptr_t) mrow_u16 & 15u) == 0u)) {
                const uint4 * mrow_v4 = (const uint4 *) mrow_u16;
                for (int blk = nkv8 - 1 - mc_s; blk >= 0; blk -= 16) {
                    const uint4 v = mrow_v4[blk];
                    if ((v.x | v.y | v.z | v.w) != 0xFC00FC00u ||
                        (v.x != 0xFC00FC00u) || (v.y != 0xFC00FC00u) || (v.z != 0xFC00FC00u) || (v.w != 0xFC00FC00u)) {
                        my_last = blk * 8 + 7;
                        break;
                    }
                }
            } else if (my_last < 0) {
                for (int c = (nkv8 << 3) - 1 - mc_s; c >= 0; c -= 16) {
                    if (mrow_u16[c] != 0xFC00u) {
                        my_last = c;
                        break;
                    }
                }
            }
        }
        // Warp-reduce max across 32 lanes, then 8 warps via Ks scratch (Ks is unused until after __syncthreads!)
        int wm_last = my_last;
        wm_last = max(wm_last, __shfl_xor(wm_last, 16));
        wm_last = max(wm_last, __shfl_xor(wm_last,  8));
        wm_last = max(wm_last, __shfl_xor(wm_last,  4));
        wm_last = max(wm_last, __shfl_xor(wm_last,  2));
        wm_last = max(wm_last, __shfl_xor(wm_last,  1));
        int * s_wmax = (int *) Ks;
        if (lane == 0) {
            s_wmax[w] = wm_last;
        }
        __syncthreads();
        if (t == 0) {
            int gmax = -1;
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                gmax = max(gmax, s_wmax[wi]);
            }
            kv_limit_s    = (gmax >= 0) ? min(gmax + 1, p.nkv) : 0;
            packed_mask_s = 0;
        }
    }

    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2;
    const char * mbase = (const char *) p.mask + (int64_t) m_stream * p.m_nb3;

    // 8 waves load 16 KV cells in ONLY 2 passes (cell w and w+8) -> only 16 VGPRs for pk/pv!
    // Use native u32x4 (not uint4 HIP_vector_base) & extract packed mask bits directly from raw0/raw1
    // BEFORE issuing KV global_load_b128s so LLVM never emits s_waitcnt vmcnt(0) on pk/pv before softmax + 16 PV WMMAs!
    u32x4 pk0, pk1, pv0, pv1;
    _Float16 pm_val;
    uint32_t pm_bits01 = 0u;

    auto gload = [&](int c0, int kv_end, bool use_packed_mask) {
        const int d8 = lane * 8;
        const int ci0 = c0 + w;
        const int ci1 = c0 + w + 8;
        int cell0 = -1, cell1 = -1;
        if constexpr (SPARSE) {
            uint32_t mb0 = 0u, mb1 = 0u;
            if (ci0 < kv_end) {
                const uint32_t raw0 = (uint32_t) idx_list[ci0];
                cell0 = use_packed_mask ? (int) (raw0 & 0xFFFFu) : (int) raw0;
                mb0   = raw0 >> 16;
            }
            if (ci1 < kv_end) {
                const uint32_t raw1 = (uint32_t) idx_list[ci1];
                cell1 = use_packed_mask ? (int) (raw1 & 0xFFFFu) : (int) raw1;
                mb1   = raw1 >> 16;
            }
            if (use_packed_mask) {
                pm_bits01 = mb0 | (mb1 << 16);
            } else {
                pm_val = (_Float16) (-INFINITY);
                const int mt  = t >> 4;
                const int mc  = t & 15;
                const int tok = tok0 + mt;
                const int ci  = c0 + mc;
                if (tok < p.nq && ci < kv_end) {
                    const int mcell = idx_list[ci];
                    if (mcell >= 0) {
                        pm_val = *(const _Float16 *) (mbase + (int64_t) tok * p.m_nb1 + (int64_t) mcell * 2);
                    }
                }
            }
        } else {
            if (ci0 < kv_end) cell0 = ci0;
            if (ci1 < kv_end) cell1 = ci1;
            pm_val = (_Float16) (-INFINITY);
            const int mt  = t >> 4;
            const int mc  = t & 15;
            const int tok = tok0 + mt;
            const int ci  = c0 + mc;
            if (tok < p.nq && ci < kv_end) {
                pm_val = *(const _Float16 *) (mbase + (int64_t) tok * p.m_nb1 + (int64_t) ci * 2);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        const u32x4 z4 = u32x4{0, 0, 0, 0};
        pk0 = (cell0 >= 0) ? *(const u32x4 *) (kbase + (int64_t) cell0 * p.k_nb1 + d8 * 2) : z4;
        pv0 = (cell0 >= 0) ? *(const u32x4 *) (vbase + (int64_t) cell0 * p.v_nb1 + d8 * 2) : z4;
        pk1 = (cell1 >= 0) ? *(const u32x4 *) (kbase + (int64_t) cell1 * p.k_nb1 + d8 * 2) : z4;
        pv1 = (cell1 >= 0) ? *(const u32x4 *) (vbase + (int64_t) cell1 * p.v_nb1 + d8 * 2) : z4;
        __builtin_amdgcn_sched_barrier(0);
    };

    auto lstore = [&](bool use_packed_mask) {
        const int d8 = lane * 8;
        *(u32x4 *) (Ks + w * QS + d8)       = pk0;
        *(u32x4 *) (Ks + (w + 8) * QS + d8) = pk1;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t w0 = pv0[e];
            const uint32_t w1 = pv1[e];
            Vt[vt_off(d8 + 2 * e + 0) + w]     = __builtin_bit_cast(_Float16, (uint16_t) (w0 & 0xFFFFu));
            Vt[vt_off(d8 + 2 * e + 1) + w]     = __builtin_bit_cast(_Float16, (uint16_t) (w0 >> 16));
            Vt[vt_off(d8 + 2 * e + 0) + w + 8] = __builtin_bit_cast(_Float16, (uint16_t) (w1 & 0xFFFFu));
            Vt[vt_off(d8 + 2 * e + 1) + w + 8] = __builtin_bit_cast(_Float16, (uint16_t) (w1 >> 16));
        }
        if constexpr (SPARSE) {
            if (use_packed_mask) {
                if (lane == 0) {
                    Ms_bits[w]     = (uint16_t) (pm_bits01 & 0xFFFFu);
                    Ms_bits[w + 8] = (uint16_t) (pm_bits01 >> 16);
                }
                return;
            }
        }
        Ms[t] = pm_val;
    };

    float m_r = -INFINITY;
    float l_r = 0.0f;
    f8 acc[D / 16]; // 16 WMMA output tiles = full D=256 (128 VGPRs)
#pragma unroll
    for (int j = 0; j < D / 16; ++j) {
        acc[j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    __syncthreads();
    const int  kv_end          = kv_limit_s;
    const bool use_packed_mask = SPARSE && (packed_mask_s != 0);

    if (kv_end > 0) {
        gload(0, kv_end, use_packed_mask);
        lstore(use_packed_mask);
        __syncthreads();

        for (int c0 = 0; c0 < kv_end; c0 += BN) {
            // S^T = K @ Q^T: lower D=0..159 from Qs_lo LDS, upper D=160..255 pre-scaled FP16 hot from L1!
            f8 s = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 5
            for (int kk = 0; kk < Q_LDS_D / 16; ++kk) {
                const h16 a = *(const h16 *) (Ks + col * QS + kk * 16);
                const h16 b = *(const h16 *) (Qs_lo + R * QS_LO + kk * 16);
                s = wmma_f16_f32(a, b, s);
            }
#pragma unroll 3
            for (int kk = 0; kk < HI_D / 16; ++kk) {
                const h16 a = *(const h16 *) (Ks + col * QS + (Q_LDS_D + kk * 16));
                const uint4 q0 = *(const uint4 *) (q_hi_ptr + kk * 16 + 0);
                const uint4 q1 = *(const uint4 *) (q_hi_ptr + kk * 16 + 8);
                const uint32_t qw[8] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w };
                const h16 b = __builtin_bit_cast(h16, qw);
                s = wmma_f16_f32(a, b, s);
            }

            // Launch next KV tile global loads AFTER Q_hi L1 loads so in-order vmcnt never drains pk/pv early;
            // all of softmax + 16 PV WMMAs (100% LDS, zero global loads) now overlap 100% with KV DRAM/MALL fetches!
            if (c0 + BN < kv_end) {
                gload(c0 + BN, kv_end, use_packed_mask);
            }

            float mx = -INFINITY;
            if (use_packed_mask) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool ok = ((Ms_bits[2 * i + hf] >> tl) & 1u) != 0u;
                    s[i] = ok ? s[i] : -INFINITY;
                    mx = fmaxf(mx, s[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float mv = (float) Ms[tl * BN + 2 * i + hf];
                    s[i] = (mv == -INFINITY) ? -INFINITY : (s[i] + mv * LOG2E);
                    mx = fmaxf(mx, s[i]);
                }
            }
            mx = fmaxf(mx, swap16f_keep(mx));
            const float mn    = fmaxf(m_r, mx);
            const float alpha = (mn == -INFINITY) ? 1.0f : (m_r == -INFINITY ? 0.0f : exp2f(m_r - mn));
            m_r = mn;

            float ps = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = (mn == -INFINITY || s[i] == -INFINITY) ? 0.0f : exp2f(s[i] - mn);
                ps += e;
                ph[i] = (_Float16) e;
            }
            ps += swap16f(ps);
            l_r = l_r * alpha + ps;

            h16 pb;
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const uint32_t own = (uint32_t) __builtin_bit_cast(uint16_t, ph[i])
                                   | ((uint32_t) __builtin_bit_cast(uint16_t, ph[i + 1]) << 16);
                const uint32_t oth = swap16u(own);
                const _Float16 o0 = __builtin_bit_cast(_Float16, (uint16_t) (oth & 0xFFFF));
                const _Float16 o1 = __builtin_bit_cast(_Float16, (uint16_t) (oth >> 16));
                pb[2 * i + 0] = hf ? o0 : ph[i];
                pb[2 * i + 1] = hf ? ph[i] : o0;
                pb[2 * i + 2] = hf ? o1 : ph[i + 1];
                pb[2 * i + 3] = hf ? ph[i + 1] : o1;
            }

            // O^T = V^T @ P^T across full D=256
#pragma unroll
            for (int j = 0; j < D / 16; ++j) {
                acc[j] *= alpha;
                const h16 a = load_vt_frag(Vt + vt_off(j * 16 + col));
                acc[j] = wmma_f16_f32(a, pb, acc[j]);
            }

            if (c0 + BN < kv_end) {
                __syncthreads();
                lstore(use_packed_mask);
                __syncthreads();
            }
        }
    }

    const int tok = tok0 + tl;
    if (tok < p.nq) {
        const float inv = (l_r > 0.0f) ? __builtin_amdgcn_rcpf(l_r) : 0.0f;
        float * dst = p.o + (((int64_t) stream * p.nq + tok) * p.n_head + kvh * G + gh) * D;
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst[j * 16 + 2 * i + hf] = acc[j][i] * inv;
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// =================================================================================================
// 3. Decode Split-K Sparse-Gather Attention (D=256, GQA=8, nq <= 4)
// =================================================================================================
constexpr int DEC_NT    = 256;
constexpr int DEC_WARPS = 8;
constexpr int DEC_CHUNK = 64;   // tile size inside each split's loop

struct decode_params {
    const float * q;
    const half  * k;
    const half  * v;
    const half  * mask;
    const int32_t * indices;
    const int32_t * counts;
    float * part_acc;   // [nq * n_stream, n_head_kv, n_splits, G, D]
    float * part_ml;    // [nq * n_stream, n_head_kv, n_splits, G, 2]  (m, l)
    float * o;
    int64_t q_nb1, q_nb2, q_nb3;
    int64_t k_nb1, k_nb2, k_nb3;
    int64_t v_nb1, v_nb2, v_nb3;
    int64_t m_nb1, m_nb3;
    int nq, nkv, n_head, n_head_kv, n_stream, ne13, ne23, ne33;
    int cap, n_splits;
    int o_nq_stride, q_offset;
    float scale;
};

using u32x4_dec = uint32_t __attribute__((ext_vector_type(4)));
using u32x2_dec = uint32_t __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ u32x4_dec dec_ld_b128(const void * ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32x4_dec *>(__builtin_assume_aligned(ptr, 16)));
}

static __device__ __forceinline__ u32x2_dec dec_ld_b64(const void * ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32x2_dec *>(__builtin_assume_aligned(ptr, 8)));
}

// Single-query decode (nq == 1): 2-stage SW-pipelined b128 K & V (8 halfs/lane = 512B/warp)
// Eliminates scalar u16 V loads (8x wider) and scalar mrow[cell] loads when mask is binary 0/-inf.
__launch_bounds__(DEC_NT, 2)
static __global__ void qsa_decode_splitk_gfx1151(const decode_params p) {
#if defined(RDNA3)
    __shared__ __align__(16) float sQ[G][D];
    __shared__ float sP[G][DEC_CHUNK];
    __shared__ int   sCell[DEC_CHUNK];
    __shared__ float sM[G];
    __shared__ float sL[G];
    __shared__ float sAlpha[G];

    const int split  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int qs     = blockIdx.z; // stream * nq + tok
    const int stream = qs / p.nq;
    const int tok    = qs % p.nq;

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int64_t list_id = (int64_t) m_stream * p.nq + tok;
    const int raw_cnt = p.counts[list_id];
    const bool zero_mask = (raw_cnt & 0x40000000) != 0;
    const int n_ids = raw_cnt & 0x3FFFFFFF;

    const int per_split = (n_ids + p.n_splits - 1) / p.n_splits;
    const int c_begin   = split * per_split;
    const int c_end     = min(c_begin + per_split, n_ids);

    const int64_t slot = ((int64_t) qs * p.n_head_kv + kvh) * p.n_splits + split;

    if (c_begin >= c_end) {
        if (t < G) {
            p.part_ml[(slot * G + t) * 2 + 0] = -INFINITY;
            p.part_ml[(slot * G + t) * 2 + 1] = 0.0f;
        }
        return;
    }

    const float qscale = p.scale * LOG2E;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx4 = pass * 256 + t;
        const int h  = idx4 >> 6;
        const int d4 = (idx4 & 63) << 2;
        const float * qsrc = (const float *) ((const char *) p.q
            + (int64_t) stream * p.q_nb3
            + (int64_t) (kvh * G + h) * p.q_nb2
            + (int64_t) tok * p.q_nb1);
        float4 qv = *(const float4 *) (qsrc + d4);
        qv.x *= qscale; qv.y *= qscale; qv.z *= qscale; qv.w *= qscale;
        *(float4 *) (&sQ[h][d4]) = qv;
    }
    if (t < G) {
        sM[t] = -INFINITY;
        sL[t] = 0.0f;
    }
    __syncthreads();

    const int32_t * idx_list = p.indices + list_id * p.cap;
    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2 + lane * 16;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2 + lane * 16;
    const half * mrow  = (const half *) ((const char *) p.mask + (int64_t) m_stream * p.m_nb3 + (int64_t) tok * p.m_nb1);

    // Each warp owns all 256 dims (8 dims/lane) and accumulates its subset of cells (c = warp, warp+8, ...)
    float acc[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[h][j] = 0.0f;
        }
    }

    for (int c0 = c_begin; c0 < c_end; c0 += DEC_CHUNK) {
        const int n_here = min(DEC_CHUNK, c_end - c0);
        if (t < DEC_CHUNK) {
            const int32_t raw_idx = (t < n_here) ? idx_list[c0 + t] : -1;
            sCell[t] = (raw_idx >= 0) ? (raw_idx & 0x00FFFFFF) : -1;
        }
        __syncthreads();

        // Phase A: 2-stage SW-pipelined b128 K scoring (8 warps in parallel)
        if (warp < n_here) {
            int cell_cur = sCell[warp];
            u32x4_dec raw_cur = (cell_cur >= 0) ? dec_ld_b128(kbase + (int64_t) cell_cur * p.k_nb1) : u32x4_dec{0, 0, 0, 0};
            for (int c = warp; c < n_here; c += DEC_WARPS) {
                const int c_nxt = c + DEC_WARPS;
                int cell_nxt = -1;
                u32x4_dec raw_nxt = {0, 0, 0, 0};
                if (c_nxt < n_here) {
                    cell_nxt = sCell[c_nxt];
                    if (cell_nxt >= 0) {
                        raw_nxt = dec_ld_b128(kbase + (int64_t) cell_nxt * p.k_nb1);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                if (cell_cur < 0) {
                    if (lane < G) sP[lane][c] = -INFINITY;
                } else {
                    const half2 * h2 = (const half2 *) &raw_cur;
                    const float2 k0 = __half22float2(h2[0]);
                    const float2 k1 = __half22float2(h2[1]);
                    const float2 k2 = __half22float2(h2[2]);
                    const float2 k3 = __half22float2(h2[3]);

                    float mb = 0.0f;
                    if (!zero_mask) {
                        const float mv = __half2float(mrow[cell_cur]);
                        mb = (mv == -INFINITY) ? -INFINITY : (mv * LOG2E);
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *(const float4 *) (&sQ[h][lane * 8]);
                        const float4 qb = *(const float4 *) (&sQ[h][lane * 8 + 4]);
                        float d0 = fmaf(k0.x, qa.x, k0.y * qa.y);
                        float d1 = fmaf(k1.x, qa.z, k1.y * qa.w);
                        d0 = fmaf(k2.x, qb.x, fmaf(k2.y, qb.y, d0));
                        d1 = fmaf(k3.x, qb.z, fmaf(k3.y, qb.w, d1));
                        const float s = wave_sum32(d0 + d1);
                        if (lane == 0) {
                            sP[h][c] = (mb == -INFINITY) ? -INFINITY : (s + mb);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                cell_cur = cell_nxt;
                raw_cur  = raw_nxt;
            }
        }
        __syncthreads();

        // Phase B: online softmax update per GQA head
        {
            const int h = warp;
            const float a = (lane < n_here) ? sP[h][lane] : -INFINITY;
            const float b = (lane + 32 < n_here) ? sP[h][lane + 32] : -INFINITY;
            const float mx = wave_max32(fmaxf(a, b));
            const float m_old = sM[h];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_new == -INFINITY) ? 1.0f : (m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new));
            const float ea = (lane < n_here && a > -INFINITY) ? exp2f(a - m_new) : 0.0f;
            const float eb = (lane + 32 < n_here && b > -INFINITY) ? exp2f(b - m_new) : 0.0f;
            if (lane < n_here)      sP[h][lane]      = ea;
            if (lane + 32 < n_here) sP[h][lane + 32] = eb;
            const float l_add = wave_sum32(ea + eb);
            if (lane == 0) {
                sM[h]     = m_new;
                sL[h]     = sL[h] * alpha + l_add;
                sAlpha[h] = alpha;
            }
        }
        __syncthreads();

        // Rescale V accumulators uniformly across all 8 warps
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float al = sAlpha[h];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[h][j] *= al;
            }
        }

        // Phase C: 2-stage SW-pipelined b128 V accumulation (8 warps x 8 dims/lane = 512B/warp!)
        if (warp < n_here) {
            int cell_cur = sCell[warp];
            u32x4_dec raw_cur = (cell_cur >= 0) ? dec_ld_b128(vbase + (int64_t) cell_cur * p.v_nb1) : u32x4_dec{0, 0, 0, 0};
            for (int c = warp; c < n_here; c += DEC_WARPS) {
                const int c_nxt = c + DEC_WARPS;
                int cell_nxt = -1;
                u32x4_dec raw_nxt = {0, 0, 0, 0};
                if (c_nxt < n_here) {
                    cell_nxt = sCell[c_nxt];
                    if (cell_nxt >= 0) {
                        raw_nxt = dec_ld_b128(vbase + (int64_t) cell_nxt * p.v_nb1);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                if (cell_cur >= 0) {
                    const half2 * h2 = (const half2 *) &raw_cur;
                    const float2 v0 = __half22float2(h2[0]);
                    const float2 v1 = __half22float2(h2[1]);
                    const float2 v2 = __half22float2(h2[2]);
                    const float2 v3 = __half22float2(h2[3]);
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float w = sP[h][c];
                        acc[h][0] = fmaf(w, v0.x, acc[h][0]);
                        acc[h][1] = fmaf(w, v0.y, acc[h][1]);
                        acc[h][2] = fmaf(w, v1.x, acc[h][2]);
                        acc[h][3] = fmaf(w, v1.y, acc[h][3]);
                        acc[h][4] = fmaf(w, v2.x, acc[h][4]);
                        acc[h][5] = fmaf(w, v2.y, acc[h][5]);
                        acc[h][6] = fmaf(w, v3.x, acc[h][6]);
                        acc[h][7] = fmaf(w, v3.y, acc[h][7]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                cell_cur = cell_nxt;
                raw_cur  = raw_nxt;
            }
        }
        __syncthreads();
    }

    // Cross-warp reduction of acc[G][8] reusing sQ[8][256] (zero extra LDS!)
#pragma unroll
    for (int h = 0; h < G; ++h) {
        *(float4 *) (&sQ[warp][lane * 8 + 0]) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        *(float4 *) (&sQ[warp][lane * 8 + 4]) = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        __syncthreads();
        float sum = sQ[0][t] + sQ[1][t] + sQ[2][t] + sQ[3][t]
                  + sQ[4][t] + sQ[5][t] + sQ[6][t] + sQ[7][t];
        p.part_acc[(slot * G + h) * D + t] = sum;
        __syncthreads();
    }
    if (t < G) {
        p.part_ml[(slot * G + t) * 2 + 0] = sM[t];
        p.part_ml[(slot * G + t) * 2 + 1] = sL[t];
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

// Multi-query union decode (NQ = 2..4, e.g. MTP verify M=3):
// Reads every shared K (b128) and V (b64) vector ONCE across all NQ queries!
template <int NQ>
__launch_bounds__(DEC_NT, 2)
static __global__ void qsa_decode_splitk_multiq_gfx1151(const decode_params p) {
#if defined(RDNA3)
    __shared__ __align__(16) float sQ[NQ][G][D];
    __shared__ float sP[NQ][G][DEC_CHUNK];
    __shared__ int   sCell[DEC_CHUNK];
    __shared__ uint8_t sMask[DEC_CHUNK];
    __shared__ float sM[NQ][G];
    __shared__ float sL[NQ][G];
    __shared__ float sAlpha[NQ][G];

    const int split  = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int stream = blockIdx.z;

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int m_stream = (p.ne33 > 1) ? (stream % p.ne33) : 0;
    const int k_stream = (p.ne13 > 1) ? (stream % p.ne13) : 0;
    const int v_stream = (p.ne23 > 1) ? (stream % p.ne23) : 0;

    const int raw_cnt = p.counts[m_stream];
    const bool zero_mask = (raw_cnt & 0x40000000) != 0;
    const int n_ids = raw_cnt & 0x3FFFFFFF;

    const int per_split = (n_ids + p.n_splits - 1) / p.n_splits;
    const int c_begin   = split * per_split;
    const int c_end     = min(c_begin + per_split, n_ids);

    if (c_begin >= c_end) {
        if (t < NQ * G) {
            const int q = t / G;
            const int h = t % G;
            const int64_t qs = (int64_t) stream * NQ + q;
            const int64_t slot = (qs * p.n_head_kv + kvh) * p.n_splits + split;
            p.part_ml[(slot * G + h) * 2 + 0] = -INFINITY;
            p.part_ml[(slot * G + h) * 2 + 1] = 0.0f;
        }
        return;
    }

    // Stage all NQ x G query vectors into LDS (exact FP32, pre-scaled by scale * LOG2E)
    const float qscale = p.scale * LOG2E;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx4 = pass * 256 + t;
            const int h  = idx4 >> 6;
            const int d4 = (idx4 & 63) << 2;
            const float * qsrc = (const float *) ((const char *) p.q
                + (int64_t) stream * p.q_nb3
                + (int64_t) (kvh * G + h) * p.q_nb2
                + (int64_t) q * p.q_nb1);
            float4 qv = *(const float4 *) (qsrc + d4);
            qv.x *= qscale; qv.y *= qscale; qv.z *= qscale; qv.w *= qscale;
            *(float4 *) (&sQ[q][h][d4]) = qv;
        }
    }
    if (t < NQ * G) {
        const int q = t / G;
        const int h = t % G;
        sM[q][h] = -INFINITY;
        sL[q][h] = 0.0f;
    }
    __syncthreads();

    const int32_t * idx_list = p.indices + (int64_t) m_stream * p.cap;
    const char * kbase = (const char *) p.k + (int64_t) k_stream * p.k_nb3 + (int64_t) kvh * p.k_nb2 + lane * 16;
    const int pair   = warp >> 1; // 0..3 (4 parallel cell pipelines for V)
    const int half_d = warp & 1;  // 0..1 (128 dims/warp -> 4 dims/lane = b64 coalesced!)
    const int v_dim0 = half_d * 128 + lane * 4;
    const char * vbase = (const char *) p.v + (int64_t) v_stream * p.v_nb3 + (int64_t) kvh * p.v_nb2 + v_dim0 * 2;
    const char * mbase = (const char *) p.mask + (int64_t) m_stream * p.m_nb3;

    float acc[NQ][G][4];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int h = 0; h < G; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[q][h][j] = 0.0f;
            }
        }
    }

    for (int c0 = c_begin; c0 < c_end; c0 += DEC_CHUNK) {
        const int n_here = min(DEC_CHUNK, c_end - c0);
        if (t < DEC_CHUNK) {
            if (t < n_here) {
                const uint32_t raw_idx = (uint32_t) idx_list[c0 + t];
                sCell[t] = (int) (raw_idx & 0x00FFFFFFu);
                sMask[t] = zero_mask ? (uint8_t) (raw_idx >> 24) : (uint8_t) ((1u << NQ) - 1u);
            } else {
                sCell[t] = -1;
                sMask[t] = 0;
            }
        }
        __syncthreads();

        // Phase A: 2-stage SW-pipelined b128 K scoring shared across all NQ queries!
        if (warp < n_here) {
            int cell_cur = sCell[warp];
            uint8_t qm_cur = sMask[warp];
            u32x4_dec raw_cur = (cell_cur >= 0) ? dec_ld_b128(kbase + (int64_t) cell_cur * p.k_nb1) : u32x4_dec{0, 0, 0, 0};
            for (int c = warp; c < n_here; c += DEC_WARPS) {
                const int c_nxt = c + DEC_WARPS;
                int cell_nxt = -1;
                uint8_t qm_nxt = 0;
                u32x4_dec raw_nxt = {0, 0, 0, 0};
                if (c_nxt < n_here) {
                    cell_nxt = sCell[c_nxt];
                    qm_nxt   = sMask[c_nxt];
                    if (cell_nxt >= 0) {
                        raw_nxt = dec_ld_b128(kbase + (int64_t) cell_nxt * p.k_nb1);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                if (cell_cur < 0) {
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        if (lane < G) sP[q][lane][c] = -INFINITY;
                    }
                } else {
                    const half2 * h2 = (const half2 *) &raw_cur;
                    const float2 k0 = __half22float2(h2[0]);
                    const float2 k1 = __half22float2(h2[1]);
                    const float2 k2 = __half22float2(h2[2]);
                    const float2 k3 = __half22float2(h2[3]);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        if ((qm_cur & (1u << q)) == 0) {
                            if (lane < G) sP[q][lane][c] = -INFINITY;
                            continue;
                        }
                        float mb = 0.0f;
                        if (!zero_mask) {
                            const half * mr = (const half *) (mbase + (int64_t) q * p.m_nb1);
                            const float mv = __half2float(mr[cell_cur]);
                            mb = (mv == -INFINITY) ? -INFINITY : (mv * LOG2E);
                        }
                        if (mb == -INFINITY) {
                            if (lane < G) sP[q][lane][c] = -INFINITY;
                            continue;
                        }
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *(const float4 *) (&sQ[q][h][lane * 8]);
                            const float4 qb = *(const float4 *) (&sQ[q][h][lane * 8 + 4]);
                            float d0 = fmaf(k0.x, qa.x, k0.y * qa.y);
                            float d1 = fmaf(k1.x, qa.z, k1.y * qa.w);
                            d0 = fmaf(k2.x, qb.x, fmaf(k2.y, qb.y, d0));
                            d1 = fmaf(k3.x, qb.z, fmaf(k3.y, qb.w, d1));
                            const float s = wave_sum32(d0 + d1);
                            if (lane == 0) {
                                sP[q][h][c] = s + mb;
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                cell_cur = cell_nxt;
                qm_cur   = qm_nxt;
                raw_cur  = raw_nxt;
            }
        }
        __syncthreads();

        // Phase B: online softmax for each (q, h)
        {
            const int h = warp;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float a = (lane < n_here) ? sP[q][h][lane] : -INFINITY;
                const float b = (lane + 32 < n_here) ? sP[q][h][lane + 32] : -INFINITY;
                const float mx = wave_max32(fmaxf(a, b));
                const float m_old = sM[q][h];
                const float m_new = fmaxf(m_old, mx);
                const float alpha = (m_new == -INFINITY) ? 1.0f : (m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new));
                const float ea = (lane < n_here && a > -INFINITY) ? exp2f(a - m_new) : 0.0f;
                const float eb = (lane + 32 < n_here && b > -INFINITY) ? exp2f(b - m_new) : 0.0f;
                if (lane < n_here)      sP[q][h][lane]      = ea;
                if (lane + 32 < n_here) sP[q][h][lane + 32] = eb;
                const float l_add = wave_sum32(ea + eb);
                if (lane == 0) {
                    sM[q][h]     = m_new;
                    sL[q][h]     = sL[q][h] * alpha + l_add;
                    sAlpha[q][h] = alpha;
                }
            }
        }
        __syncthreads();

        // Rescale V accumulators
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float al = sAlpha[q][h];
                acc[q][h][0] *= al; acc[q][h][1] *= al; acc[q][h][2] *= al; acc[q][h][3] *= al;
            }
        }

        // Phase C: 2-stage SW-pipelined b64 V load (4 warp-pairs x 4 dims/lane = 256B/warp) shared across all NQ queries!
        if (pair < n_here) {
            int cell_cur = sCell[pair];
            u32x2_dec raw_cur = (cell_cur >= 0) ? dec_ld_b64(vbase + (int64_t) cell_cur * p.v_nb1) : u32x2_dec{0, 0};
            for (int c = pair; c < n_here; c += 4) {
                const int c_nxt = c + 4;
                int cell_nxt = -1;
                u32x2_dec raw_nxt = {0, 0};
                if (c_nxt < n_here) {
                    cell_nxt = sCell[c_nxt];
                    if (cell_nxt >= 0) {
                        raw_nxt = dec_ld_b64(vbase + (int64_t) cell_nxt * p.v_nb1);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                if (cell_cur >= 0) {
                    const half2 * h2 = (const half2 *) &raw_cur;
                    const float2 v0 = __half22float2(h2[0]);
                    const float2 v1 = __half22float2(h2[1]);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float w = sP[q][h][c];
                            acc[q][h][0] = fmaf(w, v0.x, acc[q][h][0]);
                            acc[q][h][1] = fmaf(w, v0.y, acc[q][h][1]);
                            acc[q][h][2] = fmaf(w, v1.x, acc[q][h][2]);
                            acc[q][h][3] = fmaf(w, v1.y, acc[q][h][3]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                cell_cur = cell_nxt;
                raw_cur  = raw_nxt;
            }
        }
        __syncthreads();
    }

    // Reduce 4 warp-pairs reusing sQ[0][0..3][0..255] (zero extra LDS!)
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int64_t qs   = (int64_t) stream * NQ + q;
        const int64_t slot = (qs * p.n_head_kv + kvh) * p.n_splits + split;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            *(float4 *) (&sQ[0][pair][v_dim0]) = make_float4(acc[q][h][0], acc[q][h][1], acc[q][h][2], acc[q][h][3]);
            __syncthreads();
            const float sum = sQ[0][0][t] + sQ[0][1][t] + sQ[0][2][t] + sQ[0][3][t];
            p.part_acc[(slot * G + h) * D + t] = sum;
            __syncthreads();
        }
    }
    if (t < NQ * G) {
        const int q = t / G;
        const int h = t % G;
        const int64_t qs   = (int64_t) stream * NQ + q;
        const int64_t slot = (qs * p.n_head_kv + kvh) * p.n_splits + split;
        p.part_ml[(slot * G + h) * 2 + 0] = sM[q][h];
        p.part_ml[(slot * G + h) * 2 + 1] = sL[q][h];
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

__launch_bounds__(256, 2)
static __global__ void qsa_decode_combine_gfx1151(const decode_params p) {
#if defined(RDNA3)
    const int head   = blockIdx.x; // 0..n_head-1
    const int qs     = blockIdx.y; // stream * nq + tok
    const int stream = qs / p.nq;
    const int tok    = qs % p.nq;
    const int kvh    = head / G;
    const int gh     = head % G;
    const int d      = threadIdx.x; // 0..255

    const int64_t base_slot = ((int64_t) qs * p.n_head_kv + kvh) * p.n_splits;

    float m_max = -INFINITY;
    for (int s = 0; s < p.n_splits; ++s) {
        const float ms = p.part_ml[((base_slot + s) * G + gh) * 2 + 0];
        m_max = fmaxf(m_max, ms);
    }

    float acc = 0.0f;
    float l_sum = 0.0f;
    if (m_max > -INFINITY) {
        for (int s = 0; s < p.n_splits; ++s) {
            const int64_t sl = base_slot + s;
            const float ms = p.part_ml[(sl * G + gh) * 2 + 0];
            const float ls = p.part_ml[(sl * G + gh) * 2 + 1];
            if (ls > 0.0f && ms > -INFINITY) {
                const float w = exp2f(ms - m_max);
                l_sum += ls * w;
                acc = fmaf(p.part_acc[(sl * G + gh) * D + d], w, acc);
            }
        }
    }

    const float inv = (l_sum > 0.0f) ? __builtin_amdgcn_rcpf(l_sum) : 0.0f;
    p.o[(((int64_t) stream * p.o_nq_stride + (p.q_offset + tok)) * p.n_head + head) * D + d] = acc * inv;
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif
}

#endif // defined(GGML_USE_HIP)

} // namespace fa1151_qsa

bool ggml_cuda_flash_attn_ext_gfx1151_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask || dst->src[4] != nullptr || dst->src[5] != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != 256 || V->ne[0] != 256 || K->ne[0] != 256) {
        return false;
    }
    if (K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] != 8) {
        return false;
    }
    if (mask->ne[0] != K->ne[1] || mask->ne[1] < Q->ne[1] || mask->ne[2] != 1) {
        return false;
    }
    if (Q->nb[0] != 4 || K->nb[0] != 2 || V->nb[0] != 2 || mask->nb[0] != 2) {
        return false;
    }
    if (Q->nb[1] % 16 != 0 || K->nb[1] % 16 != 0 || V->nb[1] % 16 != 0 || !ggml_is_contiguous(dst)) {
        return false;
    }

    float scale = 1.0f;
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const int32_t n_kv_max_query = ggml_get_op_params_i32(dst, 4);

    if (max_bias != 0.0f || logit_softcap != 0.0f || n_kv_max_query <= 0) {
        return false;
    }

    const int nq       = (int) Q->ne[1];
    const int nkv      = (int) K->ne[1];
    const int n_head   = (int) Q->ne[2];
    const int n_hkv    = (int) K->ne[2];
    const int n_stream = (int) Q->ne[3];
    const int ne33     = (int) mask->ne[3];

    if (nkv <= 0 || nq <= 0 || n_stream <= 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const bool vec8 = (nkv % 8 == 0) && (s31 % 8 == 0) && (s33 % 8 == 0) && (((uintptr_t) mask->data) % 16 == 0);

    // Decode / speculative-verify path (nq <= 32): sparse gather + Split-K across full 40 CUs.
    // For nq = 5..32 (DFlash2 d=7 or Hybrid Copy T<=32), tile into <=4-query union chunks
    // so we never fall back to the 2-WG prefill kernel (which leaves 38/40 CUs idle!).
    if (nq <= 32) {
        if (nkv < 2048 || n_kv_max_query >= nkv) {
            return false; // small KV: existing tile/mma dense kernel is already tiny
        }
        const int max_chunk = std::min(nq, 4);
        const bool can_multiq = (vec8 && nkv < (1 << 24));
        const int max_cap = can_multiq
            ? (int) std::min<int64_t>(nkv, (int64_t) n_kv_max_query * max_chunk)
            : (int) std::min<int64_t>(nkv, n_kv_max_query);
        const size_t max_lists = can_multiq ? (size_t) ne33 : ((size_t) max_chunk * ne33);
        ggml_cuda_pool_alloc<int32_t> sparse_buf(ctx.pool(), max_lists * (size_t) max_cap + max_lists);
        int32_t * indices = sparse_buf.get();
        int32_t * counts  = indices + max_lists * (size_t) max_cap;

        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        const int max_splits_alloc = std::min(32, std::max(1, (max_cap + 63) / 64));
        const size_t max_slots = (size_t) max_chunk * n_stream * n_hkv * max_splits_alloc;
        const size_t max_acc_f = max_slots * fa1151_qsa::G * fa1151_qsa::D;
        const size_t max_ml_f  = max_slots * fa1151_qsa::G * 2;
        ggml_cuda_pool_alloc<float> scratch(ctx.pool(), max_acc_f + max_ml_f);

        for (int q_off = 0; q_off < nq; q_off += 4) {
            const int q_len = std::min(4, nq - q_off);
            const bool use_multiq = (q_len >= 2 && can_multiq);
            const int cap = use_multiq
                ? (int) std::min<int64_t>(nkv, (int64_t) n_kv_max_query * q_len)
                : (int) std::min<int64_t>(nkv, n_kv_max_query);
            const half * mask_ptr = (const half *) ((const char *) mask->data + (int64_t) q_off * mask->nb[1]);

            const dim3 cblk(256, 1, 1);
            if (use_multiq) {
                const dim3 cgrid(1, ne33, 1);
                if (q_len == 2) {
                    fa1151_qsa::compact_mask_gfx1151<2, false, true><<<cgrid, cblk, 0, stream>>>(
                        mask_ptr, indices, counts, nkv, q_len, cap, s31, s33);
                } else if (q_len == 3) {
                    fa1151_qsa::compact_mask_gfx1151<3, false, true><<<cgrid, cblk, 0, stream>>>(
                        mask_ptr, indices, counts, nkv, q_len, cap, s31, s33);
                } else {
                    fa1151_qsa::compact_mask_gfx1151<4, false, true><<<cgrid, cblk, 0, stream>>>(
                        mask_ptr, indices, counts, nkv, q_len, cap, s31, s33);
                }
            } else {
                const dim3 cgrid(q_len, ne33, 1);
                if (vec8) {
                    fa1151_qsa::compact_mask_gfx1151<1, false, true><<<cgrid, cblk, 0, stream>>>(
                        mask_ptr, indices, counts, nkv, q_len, cap, s31, s33);
                } else {
                    fa1151_qsa::compact_mask_gfx1151<1, false, false><<<cgrid, cblk, 0, stream>>>(
                        mask_ptr, indices, counts, nkv, q_len, cap, s31, s33);
                }
            }

            // Choose n_splits to fill all 40 CUs (2*WGP count on RDNA3 where nsm reports WGPs) with >= 1.6 WGs/CU
            const int base_blocks = use_multiq ? (n_stream * n_hkv) : (q_len * n_stream * n_hkv);
            int n_splits = std::max(1, (4 * nsm + base_blocks - 1) / base_blocks);
            const int max_splits = std::max(1, (cap + 63) / 64);
            n_splits = std::min(n_splits, std::min(max_splits, 32));

            const size_t total_slots = (size_t) q_len * n_stream * n_hkv * n_splits;
            const size_t acc_floats  = total_slots * fa1151_qsa::G * fa1151_qsa::D;

            fa1151_qsa::decode_params dp{};
            dp.q           = (const float *) ((const char *) Q->data + (int64_t) q_off * Q->nb[1]);
            dp.k           = (const half  *) K->data;
            dp.v           = (const half  *) V->data;
            dp.mask        = mask_ptr;
            dp.indices     = indices;
            dp.counts      = counts;
            dp.part_acc    = scratch.get();
            dp.part_ml     = scratch.get() + acc_floats;
            dp.o           = (float *) dst->data;
            dp.q_nb1       = Q->nb[1]; dp.q_nb2 = Q->nb[2]; dp.q_nb3 = Q->nb[3];
            dp.k_nb1       = K->nb[1]; dp.k_nb2 = K->nb[2]; dp.k_nb3 = K->nb[3];
            dp.v_nb1       = V->nb[1]; dp.v_nb2 = V->nb[2]; dp.v_nb3 = V->nb[3];
            dp.m_nb1       = mask->nb[1]; dp.m_nb3 = mask->nb[3];
            dp.nq          = q_len;
            dp.nkv         = nkv;
            dp.n_head      = n_head;
            dp.n_head_kv   = n_hkv;
            dp.n_stream    = n_stream;
            dp.ne13        = (int) K->ne[3];
            dp.ne23        = (int) V->ne[3];
            dp.ne33        = ne33;
            dp.cap         = cap;
            dp.n_splits    = n_splits;
            dp.o_nq_stride = nq;
            dp.q_offset    = q_off;
            dp.scale       = scale;

            if (use_multiq) {
                const dim3 dgrid(n_splits, n_hkv, n_stream);
                if (q_len == 2) {
                    fa1151_qsa::qsa_decode_splitk_multiq_gfx1151<2><<<dgrid, dim3(fa1151_qsa::DEC_NT), 0, stream>>>(dp);
                } else if (q_len == 3) {
                    fa1151_qsa::qsa_decode_splitk_multiq_gfx1151<3><<<dgrid, dim3(fa1151_qsa::DEC_NT), 0, stream>>>(dp);
                } else {
                    fa1151_qsa::qsa_decode_splitk_multiq_gfx1151<4><<<dgrid, dim3(fa1151_qsa::DEC_NT), 0, stream>>>(dp);
                }
            } else {
                fa1151_qsa::qsa_decode_splitk_gfx1151<<<dim3(n_splits, n_hkv, q_len * n_stream), dim3(fa1151_qsa::DEC_NT), 0, stream>>>(dp);
            }
            fa1151_qsa::qsa_decode_combine_gfx1151<<<dim3(n_head, q_len * n_stream), dim3(256), 0, stream>>>(dp);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // Prefill path (nq > 4): sparse WMMA when nkv >= 4096 and sparse budget < nkv/2, OR large dense prefill (nq >= 1024, nkv >= 2048).
    const bool use_sparse = (nkv >= 4096) && ((int64_t) n_kv_max_query * 2 <= nkv);
    static const bool enable_dense_prefill = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_FA_DENSE");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    const bool use_dense_large = enable_dense_prefill && !use_sparse && (nq >= 1024) && (nkv >= 2048);
    if (!use_sparse && !use_dense_large) {
        return false;
    }
    static const int prefill_ntok_cfg = []() {
        const char * env = std::getenv("LLAMA_FA_PREFILL_NTOK");
        return (env && std::atoi(env) == 8) ? 8 : 16;
    }();
    const bool use_ntok16 = (prefill_ntok_cfg == 16) && (nq >= 16);
    const int  ntok       = use_ntok16 ? 16 : fa1151_qsa::NTOK;
    const int  n_groups   = (nq + ntok - 1) / ntok;

    ggml_cuda_pool_alloc<int32_t> sparse_buf(ctx.pool());
    int32_t * indices = nullptr;
    int32_t * counts  = nullptr;
    int cap = nkv;

    if (use_sparse) {
        cap = (int) std::min<int64_t>(nkv, (int64_t) ntok * n_kv_max_query);
        const size_t n_lists = (size_t) n_groups * ne33;
        sparse_buf.alloc(n_lists * (size_t) cap + n_lists);
        indices = sparse_buf.get();
        counts  = indices + n_lists * (size_t) cap;

        const dim3 cgrid(n_groups, ne33, 1);
        const dim3 cblk(256, 1, 1);
        const bool oob = (nq % ntok) != 0;
        if (use_ntok16) {
            if (vec8) {
                if (oob) {
                    fa1151_qsa::compact_mask_gfx1151<16, true, true><<<cgrid, cblk, 0, stream>>>(
                        (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
                } else {
                    fa1151_qsa::compact_mask_gfx1151<16, false, true><<<cgrid, cblk, 0, stream>>>(
                        (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
                }
            } else {
                if (oob) {
                    fa1151_qsa::compact_mask_gfx1151<16, true, false><<<cgrid, cblk, 0, stream>>>(
                        (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
                } else {
                    fa1151_qsa::compact_mask_gfx1151<16, false, false><<<cgrid, cblk, 0, stream>>>(
                        (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
                }
            }
        } else if (vec8) {
            if (oob) {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, true, true><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            } else {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, false, true><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            }
        } else {
            if (oob) {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, true, false><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            } else {
                fa1151_qsa::compact_mask_gfx1151<fa1151_qsa::NTOK, false, false><<<cgrid, cblk, 0, stream>>>(
                    (const half *) mask->data, indices, counts, nkv, nq, cap, s31, s33);
            }
        }
    }

    fa1151_qsa::prefill_params pp{};
    pp.q         = (const float *) Q->data;
    pp.k         = (const half  *) K->data;
    pp.v         = (const half  *) V->data;
    pp.mask      = (const half  *) mask->data;
    pp.indices   = indices;
    pp.counts    = counts;
    pp.o         = (float *) dst->data;
    pp.q_nb1     = Q->nb[1]; pp.q_nb2 = Q->nb[2]; pp.q_nb3 = Q->nb[3];
    pp.k_nb1     = K->nb[1]; pp.k_nb2 = K->nb[2]; pp.k_nb3 = K->nb[3];
    pp.v_nb1     = V->nb[1]; pp.v_nb2 = V->nb[2]; pp.v_nb3 = V->nb[3];
    pp.m_nb1     = mask->nb[1]; pp.m_nb3 = mask->nb[3];
    pp.nq        = nq;
    pp.nkv       = nkv;
    pp.n_head    = n_head;
    pp.n_head_kv = n_hkv;
    pp.n_stream  = n_stream;
    pp.ne13      = (int) K->ne[3];
    pp.ne23      = (int) V->ne[3];
    pp.ne33      = ne33;
    pp.cap       = cap;
    pp.scale     = scale;

    const dim3 pgrid(n_groups, n_hkv, n_stream);
    static const bool use_4w = []() {
        const char * env = std::getenv("LLAMA_DISABLE_GFX1151_FA_4W");
        return !(env && env[0] != '\0' && env[0] != '0');
    }();
    ggml_cuda_pool_alloc<_Float16> q_hi16_buf(ctx.pool());
    if (use_ntok16) {
        const size_t total_rows = (size_t) n_stream * (size_t) n_head * (size_t) nq;
        q_hi16_buf.alloc(total_rows * 96);
        pp.q_hi16 = q_hi16_buf.get();
        const int64_t total_c8 = (int64_t) total_rows * 12;
        const unsigned p_grid = (unsigned) std::min<int64_t>((total_c8 + 255) / 256, 4096);
        fa1151_qsa::pack_q_hi16_gfx1151<<<p_grid, 256, 0, stream>>>(
            pp.q, pp.q_nb1, pp.q_nb2, pp.q_nb3, q_hi16_buf.get(),
            nq, n_head, n_stream, scale * fa1151_qsa::LOG2E);
        const dim3 pblk16(256, 1, 1);
        if (use_sparse) {
            fa1151_qsa::flash_attn_prefill_ntok16_gfx1151<true><<<pgrid, pblk16, 0, stream>>>(pp);
        } else {
            fa1151_qsa::flash_attn_prefill_ntok16_gfx1151<false><<<pgrid, pblk16, 0, stream>>>(pp);
        }
    } else if (use_4w) {
        const dim3 pblk4(128, 1, 1);
        if (use_sparse) {
            fa1151_qsa::flash_attn_prefill_4w_gfx1151<true><<<pgrid, pblk4, 0, stream>>>(pp);
        } else {
            fa1151_qsa::flash_attn_prefill_4w_gfx1151<false><<<pgrid, pblk4, 0, stream>>>(pp);
        }
    } else {
        const dim3 pblk(fa1151_qsa::NT, 1, 1);
        if (use_sparse) {
            fa1151_qsa::flash_attn_prefill_gfx1151<true><<<pgrid, pblk, 0, stream>>>(pp);
        } else {
            fa1151_qsa::flash_attn_prefill_gfx1151<false><<<pgrid, pblk, 0, stream>>>(pp);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#endif
}
