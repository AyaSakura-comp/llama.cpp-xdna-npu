#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const void * k_base = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = dst_shared[tid] + __half2float(m_base[i_kv]);
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const char * k_row = K + (start_kv + r)*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            dst_base[i_kv] = score[j] + __half2float(m_base[i_kv]);
        }
    }
}

// =================================================================================================
// gfx1151 (RDNA 3.5) Hardware-Intrinsic Lightning Indexer (n_head = 4, n_embd = 128)
// Supports BOTH direct F16/F32 keys AND fused GET_ROWS(F16) gather via idx[].
// =================================================================================================
#if defined(GGML_USE_HIP)
namespace li1151 {

#if defined(RDNA3)
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float    f8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float dpp_sum16(float x) {
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x0b1, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x04e, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x141, 0xf, 0xf, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), 0x128, 0xf, 0xf, true));
    return x;
}
#endif // defined(RDNA3)

// Prefill WMMA kernel: 16 tokens x 64 keys per block (4 warps x 16 keys), K_STEP = 32 (4 iterations for D=128)
// Uses v_wmma_f32_16x16x16_f16_w32 with A = Q (16 queries), B = K (16 keys) -> C[query][key] coalesced store!
template <bool GATHERED, ggml_type TYPE_K>
__launch_bounds__(128, 4)
static __global__ void lightning_indexer_wmma_gfx1151(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const int32_t * __restrict__ K_idx,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float * __restrict__ dst,
        int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk_row, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
#if defined(RDNA3)
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int KS = 32;
    constexpr int STRIDE = KS + 8; // 40 halfs = 80B (16B aligned)

    __shared__ __align__(16) _Float16 sQ[4][BM][STRIDE];
    __shared__ __align__(16) _Float16 sK[BN][STRIDE];
    __shared__ float sW[4][BM];
    __shared__ int32_t sRow[BN];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int col      = lane & 15;
    const int hf       = lane >> 4;
    const int start_kv = blockIdx.x * BN;
    const int start_b  = blockIdx.y * BM;
    const int i_stream = blockIdx.z;

    if (tid < 4 * BM) {
        const int h = tid >> 4;
        const int m = tid & 15;
        sW[h][m] = (start_b + m < n_batch)
            ? ((const float *) ((const char *) W + (start_b + m) * nbw1 + i_stream * nbw3))[h]
            : 0.0f;
    }
    if constexpr (GATHERED) {
        if (tid < BN) {
            const int ikv = start_kv + tid;
            sRow[tid] = (ikv < n_kv) ? K_idx[ikv] : -1;
        }
    }
    __syncthreads();

    f8 acc[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        acc[h] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const char * k_stream_base = K + (GATHERED ? 0 : (size_t) i_stream * nbk3);

    for (int k0 = 0; k0 < 128; k0 += KS) {
        // Load sK[64][32]: 128 threads, 2 passes x 32 keys, 4 lanes per key (8 elements/lane)
        const int kr0 = tid >> 2;        // 0..31
        const int kc8 = (tid & 3) << 3;  // 0, 8, 16, 24
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = kr0 + pass * 32;
            const int ikv = start_kv + r;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (ikv < n_kv) {
                const int64_t row = GATHERED ? (int64_t) sRow[r] : (int64_t) ikv;
                if (!GATHERED || row >= 0) {
                    const char * kptr = k_stream_base + row * nbk_row;
                    if constexpr (TYPE_K == GGML_TYPE_F16) {
                        kv = *(const uint4 *) (kptr + (k0 + kc8) * 2);
                    } else {
                        const float4 a = *(const float4 *) (kptr + (k0 + kc8 + 0) * 4);
                        const float4 b = *(const float4 *) (kptr + (k0 + kc8 + 4) * 4);
                        half2 h2[4] = {
                            make_half2(a.x, a.y), make_half2(a.z, a.w),
                            make_half2(b.x, b.y), make_half2(b.z, b.w)
                        };
                        kv = *(const uint4 *) h2;
                    }
                }
            }
            *(uint4 *) (&sK[r][kc8]) = kv;
        }

        // Load sQ[4][16][32]: 64 rows x 32 floats = 512 float4s -> 4 float4s/thread (tid = 0..127)
        // 8 lanes per row -> 128/8 = 16 rows per pass x 4 passes (h = 0..3)
        const int qm  = tid >> 3;        // 0..15
        const int qc4 = (tid & 7) << 2;  // 0, 4, ..., 28
        const bool q_ok = (start_b + qm) < n_batch;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            uint2 qh = make_uint2(0, 0);
            if (q_ok) {
                const float4 v = *(const float4 *) ((const char *) Q + h * nbq1 + (start_b + qm) * nbq2 + i_stream * nbq3 + (k0 + qc4) * 4);
                half2 h2[2] = { make_half2(v.x, v.y), make_half2(v.z, v.w) };
                qh = *(const uint2 *) h2;
            }
            *(uint2 *) (&sQ[h][qm][qc4]) = qh;
        }
        __syncthreads();

        // 2 WMMA K-steps of 16
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const h16 b = *(const h16 *) (&sK[warp * 16 + col][kk * 16]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const h16 a = *(const h16 *) (&sQ[h][col][kk * 16]);
                acc[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[h]);
            }
        }
        __syncthreads();
    }

    // ReLU, weight, add mask, coalesced store
    const int i_kv = start_kv + warp * 16 + col;
    if (i_kv < n_kv) {
        const char * m_stream_base = (const char *) M + (i_stream % nem3) * nbm3;
        char * dst_stream_base = (char *) dst + i_stream * nb3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = 2 * i + hf;
            const int i_batch = start_b + m;
            if (i_batch < n_batch) {
                float sc = fmaxf(acc[0][i], 0.0f) * sW[0][m];
                sc = fmaf(fmaxf(acc[1][i], 0.0f), sW[1][m], sc);
                sc = fmaf(fmaxf(acc[2][i], 0.0f), sW[2][m], sc);
                sc = fmaf(fmaxf(acc[3][i], 0.0f), sW[3][m], sc);
                const float mv = __half2float(((const half *) (m_stream_base + i_batch * nbm1))[i_kv]);
                ((float *) (dst_stream_base + i_batch * nb1))[i_kv] = sc + mv;
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, K_idx, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk_row, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
    NO_DEVICE_CODE;
#endif
}

// Decode multi-token coalesced vector kernel (n_batch <= 8, n_head = 4, n_embd = 128)
using u32x4_li = uint32_t __attribute__((ext_vector_type(4)));

// Persistent grid-stride vectorized Lightning Indexer for decode (n_batch <= 8):
// - Stages Q/W ONCE per WG (up to 80 WGs = 4 WGs/WGP) instead of once per 16 keys!
// - For MAX_B == 1, holds Q[4][8] and W[4] directly in registers (0 LDS reads in inner loop!).
// - 2-stage software-pipelined u32x4 K fetch overlapping indirect K_idx + DRAM/MALL load with 4-head ReLU dots.
template <int MAX_B, bool GATHERED, ggml_type TYPE_K>
__launch_bounds__(256, 2)
static __global__ void lightning_indexer_vec_gfx1151(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const int32_t * __restrict__ K_idx,
        const float * __restrict__ W,
        const half  * __restrict__ M,
        float * __restrict__ dst,
        int n_batch, int64_t n_kv,
        size_t nb1, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk_row, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        int64_t nem3) {
#if defined(RDNA3)
    __shared__ __align__(16) float sQ[MAX_B][4][128];
    __shared__ float sW[MAX_B][4];

    const int tid      = threadIdx.x;
    const int key_in_b = tid >> 4;  // 0..15 (16 keys per chunk)
    const int hl       = tid & 15;  // 0..15 (8 dims per lane -> 128 dims total)
    const int i_stream = blockIdx.z;

    // Stage Q [n_batch][4][128] and W [n_batch][4] ONCE per workgroup
    const int total_q4 = n_batch * 4 * 32;
    for (int idx4 = tid; idx4 < total_q4; idx4 += 256) {
        const int b  = idx4 >> 7;
        const int h  = (idx4 >> 5) & 3;
        const int c4 = idx4 & 31;
        *(float4 *) (&sQ[b][h][c4 * 4]) = *(const float4 *) ((const char *) Q + h * nbq1 + b * nbq2 + i_stream * nbq3 + c4 * 16);
    }
    if (tid < n_batch * 4) {
        const int b = tid >> 2;
        const int h = tid & 3;
        sW[b][h] = ((const float *) ((const char *) W + b * nbw1 + i_stream * nbw3))[h];
    }
    __syncthreads();

    // For single-token decode (MAX_B == 1), keep Q and W directly in registers!
    float4 rQa[4], rQb[4];
    float  rW[4];
    if constexpr (MAX_B == 1) {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            rQa[h] = *(const float4 *) (&sQ[0][h][hl * 8]);
            rQb[h] = *(const float4 *) (&sQ[0][h][hl * 8 + 4]);
            rW[h]  = sW[0][h];
        }
    }

    const char * k_stream_base   = K + (GATHERED ? 0 : (size_t) i_stream * nbk3);
    const char * m_stream_base   = (const char *) M + (i_stream % nem3) * nbm3;
    char       * dst_stream_base = (char *) dst + i_stream * nb3;

    // Contiguous chunk partitioning per WG so every WG streams a contiguous 20-64 KiB strip
    // of the residue-packed pooled K plane across all 16 LPDDR5X sub-channels with full 4 KiB bursts.
    const int64_t n_chunks = (n_kv + 15) >> 4;
    const int64_t n_wgs    = (int64_t) gridDim.x;
    const int64_t per_wg   = (n_chunks + n_wgs - 1) / n_wgs;
    const int64_t c_begin  = (int64_t) blockIdx.x * per_wg;
    const int64_t c_end    = min(c_begin + per_wg, n_chunks);
    if (c_begin >= c_end) {
        return;
    }

    auto load_key_raw = [&](int64_t i_kv, u32x4_li & r0, u32x4_li & r1) __attribute__((always_inline)) {
        if (i_kv < n_kv) {
            const int64_t row = GATHERED ? (int64_t) K_idx[i_kv] : i_kv;
            const char * kptr = k_stream_base + row * nbk_row;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                r0 = *(const u32x4_li *) __builtin_assume_aligned(kptr + hl * 16, 16);
            } else {
                r0 = *(const u32x4_li *) __builtin_assume_aligned(kptr + hl * 32, 16);
                r1 = *(const u32x4_li *) __builtin_assume_aligned(kptr + hl * 32 + 16, 16);
            }
        }
    };

    auto compute_and_store = [&](int64_t i_kv, const u32x4_li & r0, const u32x4_li & r1) __attribute__((always_inline)) {
        if (i_kv >= n_kv) {
            return;
        }
        float kv[8];
        if constexpr (TYPE_K == GGML_TYPE_F16) {
            const half2 * h2 = (const half2 *) &r0;
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            const float2 f2 = __half22float2(h2[2]);
            const float2 f3 = __half22float2(h2[3]);
            kv[0] = f0.x; kv[1] = f0.y; kv[2] = f1.x; kv[3] = f1.y;
            kv[4] = f2.x; kv[5] = f2.y; kv[6] = f3.x; kv[7] = f3.y;
        } else {
            const float4 * a = (const float4 *) &r0;
            const float4 * b = (const float4 *) &r1;
            kv[0] = a->x; kv[1] = a->y; kv[2] = a->z; kv[3] = a->w;
            kv[4] = b->x; kv[5] = b->y; kv[6] = b->z; kv[7] = b->w;
        }

        if constexpr (MAX_B == 1) {
            float sc = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d0 = fmaf(kv[0], rQa[h].x, kv[1] * rQa[h].y);
                float d1 = fmaf(kv[2], rQa[h].z, kv[3] * rQa[h].w);
                d0 = fmaf(kv[4], rQb[h].x, fmaf(kv[5], rQb[h].y, d0));
                d1 = fmaf(kv[6], rQb[h].z, fmaf(kv[7], rQb[h].w, d1));
                const float dot = dpp_sum16(d0 + d1);
                sc = fmaf(fmaxf(dot, 0.0f), rW[h], sc);
            }
            if (hl == 0) {
                const float mv = __half2float(((const half *) m_stream_base)[i_kv]);
                ((float *) dst_stream_base)[i_kv] = sc + mv;
            }
        } else {
            for (int b = 0; b < n_batch; ++b) {
                float sc = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 qa = *(const float4 *) (&sQ[b][h][hl * 8]);
                    const float4 qb = *(const float4 *) (&sQ[b][h][hl * 8 + 4]);
                    float d0 = fmaf(kv[0], qa.x, kv[1] * qa.y);
                    float d1 = fmaf(kv[2], qa.z, kv[3] * qa.w);
                    d0 = fmaf(kv[4], qb.x, fmaf(kv[5], qb.y, d0));
                    d1 = fmaf(kv[6], qb.z, fmaf(kv[7], qb.w, d1));
                    const float dot = dpp_sum16(d0 + d1);
                    sc = fmaf(fmaxf(dot, 0.0f), sW[b][h], sc);
                }
                if (hl == 0) {
                    const float mv = __half2float(((const half *) (m_stream_base + b * nbm1))[i_kv]);
                    ((float *) (dst_stream_base + b * nb1))[i_kv] = sc + mv;
                }
            }
        }
    };

    // 2-stage SW-pipelined contiguous chunk loop
    int64_t i_cur = (c_begin << 4) + key_in_b;
    u32x4_li r0_cur = {0, 0, 0, 0}, r1_cur = {0, 0, 0, 0};
    load_key_raw(i_cur, r0_cur, r1_cur);

    for (int64_t ch = c_begin + 1; ch < c_end; ++ch) {
        const int64_t i_nxt = (ch << 4) + key_in_b;
        u32x4_li r0_nxt = {0, 0, 0, 0}, r1_nxt = {0, 0, 0, 0};
        load_key_raw(i_nxt, r0_nxt, r1_nxt);
        __builtin_amdgcn_sched_barrier(0);
        compute_and_store(i_cur, r0_cur, r1_cur);
        __builtin_amdgcn_sched_barrier(0);
        i_cur  = i_nxt;
        r0_cur = r0_nxt;
        r1_cur = r1_nxt;
    }
    compute_and_store(i_cur, r0_cur, r1_cur);
#else
    GGML_UNUSED_VARS(Q, K, K_idx, W, M, dst, n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk_row, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
    NO_DEVICE_CODE;
#endif
}

} // namespace li1151
#endif // defined(GGML_USE_HIP)

void ggml_cuda_lightning_indexer_gathered(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * k_src, const ggml_tensor * idx) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    GGML_ASSERT(k_src->type == GGML_TYPE_F16);
    GGML_ASSERT(idx->type == GGML_TYPE_I32);
    GGML_ASSERT(q->ne[0] == 128 && q->ne[1] == 4);

    const int64_t n_batch  = q->ne[2];
    const int64_t n_stream = q->ne[3];
    const int64_t n_kv     = idx->ne[0];

    const float   * q_d   = (const float   *) q->data;
    const char    * k_d   = (const char    *) k_src->data;
    const int32_t * idx_d = (const int32_t *) idx->data;
    const float   * w_d   = (const float   *) w->data;
    const half    * m_d   = (const half    *) m->data;
    float         * dst_d = (float         *) dst->data;

    if (n_batch >= 8) {
        const dim3 grid((n_kv + 63) / 64, (n_batch + 15) / 16, n_stream);
        const dim3 block(128, 1, 1);
        li1151::lightning_indexer_wmma_gfx1151<true, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
            q_d, k_d, idx_d, w_d, m_d, dst_d,
            n_batch, n_kv,
            dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3],
            k_src->nb[1], k_src->nb[3],
            w->nb[1], w->nb[3],
            m->nb[1], m->nb[3],
            m->ne[3]);
    } else if (n_batch == 1) {
        const int64_t n_chunks = (n_kv + 15) / 16;
        const dim3 grid((unsigned int) std::min<int64_t>(n_chunks, 80), 1, n_stream);
        const dim3 block(256, 1, 1);
        li1151::lightning_indexer_vec_gfx1151<1, true, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
            q_d, k_d, idx_d, w_d, m_d, dst_d,
            1, n_kv,
            dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3],
            k_src->nb[1], k_src->nb[3],
            w->nb[1], w->nb[3],
            m->nb[1], m->nb[3],
            m->ne[3]);
    } else if (n_batch <= 4) {
        const int64_t n_chunks = (n_kv + 15) / 16;
        const dim3 grid((unsigned int) std::min<int64_t>(n_chunks, 80), 1, n_stream);
        const dim3 block(256, 1, 1);
        li1151::lightning_indexer_vec_gfx1151<4, true, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
            q_d, k_d, idx_d, w_d, m_d, dst_d,
            (int) n_batch, n_kv,
            dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3],
            k_src->nb[1], k_src->nb[3],
            w->nb[1], w->nb[3],
            m->nb[1], m->nb[3],
            m->ne[3]);
    } else {
        const int64_t n_chunks = (n_kv + 15) / 16;
        const dim3 grid((unsigned int) std::min<int64_t>(n_chunks, 80), 1, n_stream);
        const dim3 block(256, 1, 1);
        li1151::lightning_indexer_vec_gfx1151<8, true, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
            q_d, k_d, idx_d, w_d, m_d, dst_d,
            (int) n_batch, n_kv,
            dst->nb[1], dst->nb[3],
            q->nb[1], q->nb[2], q->nb[3],
            k_src->nb[1], k_src->nb[3],
            w->nb[1], w->nb[3],
            m->nb[1], m->nb[3],
            m->ne[3]);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, dst, k_src, idx);
    GGML_ABORT("lightning_indexer_gathered only supported on RDNA3");
#endif
}

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
#if defined(GGML_USE_HIP)
        if (GGML_CUDA_CC_IS_RDNA3(cc) && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32)) {
            const dim3 grid((n_kv + 63) / 64, (n_batch + 15) / 16, n_stream);
            const dim3 block(128, 1, 1);
            if (k->type == GGML_TYPE_F16) {
                li1151::lightning_indexer_wmma_gfx1151<false, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, nullptr, w_d, m_d, dst_d,
                    n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
            } else {
                li1151::lightning_indexer_wmma_gfx1151<false, GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
                    q_d, k_d, nullptr, w_d, m_d, dst_d,
                    n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
            }
            return;
        }
#endif
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
#if defined(GGML_USE_HIP)
        if (GGML_CUDA_CC_IS_RDNA3(cc) && n_batch <= 8 && (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32)) {
            const int64_t n_chunks = (n_kv + 15) / 16;
            const dim3 grid((unsigned int) std::min<int64_t>(n_chunks, 80), 1, n_stream);
            const dim3 block(256, 1, 1);
            if (k->type == GGML_TYPE_F16) {
                if (n_batch == 1) {
                    li1151::lightning_indexer_vec_gfx1151<1, false, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, nullptr, w_d, m_d, dst_d,
                        1, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                } else if (n_batch <= 4) {
                    li1151::lightning_indexer_vec_gfx1151<4, false, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, nullptr, w_d, m_d, dst_d,
                        (int) n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                } else {
                    li1151::lightning_indexer_vec_gfx1151<8, false, GGML_TYPE_F16><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, nullptr, w_d, m_d, dst_d,
                        (int) n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                }
            } else {
                if (n_batch == 1) {
                    li1151::lightning_indexer_vec_gfx1151<1, false, GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, nullptr, w_d, m_d, dst_d,
                        1, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                } else if (n_batch <= 4) {
                    li1151::lightning_indexer_vec_gfx1151<4, false, GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, nullptr, w_d, m_d, dst_d,
                        (int) n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                } else {
                    li1151::lightning_indexer_vec_gfx1151<8, false, GGML_TYPE_F32><<<grid, block, 0, ctx.stream()>>>(
                        q_d, k_d, nullptr, w_d, m_d, dst_d,
                        (int) n_batch, n_kv, nb1, nb3, nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nem3);
                }
            }
            return;
        }
#endif
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
