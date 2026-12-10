#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) + config.J * sizeof(float) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (GGML_CUDA_CC_IS_RDNA3_5(cc) && fusion && fusion->gate && ne02 >= 64 && ncols_opt <= 192) {
                ncols_opt = std::min<int64_t>(ncols_opt, 64);
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

template <int K_TEMPLATE>
__global__ static void __launch_bounds__(256)
moe_reduce_compact_bf16_vec8_kernel(
        const uint16_t * __restrict__ down_bf16,
        const int32_t  * __restrict__ inv_map,
        const float    * __restrict__ weights,
        const float    * __restrict__ expert_scale,
        float          * __restrict__ dst,
        const int n_out, const int n_expert_used_var) {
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
    for (int v = tid; v < n_vec8; v += 256) {
        const int i0 = v << 3;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if constexpr (K_TEMPLATE > 0) {
#pragma unroll
            for (int e = 0; e < K_TEMPLATE; ++e) {
                const float w   = s_w[e];
                const uint4 raw = *reinterpret_cast<const uint4 *>(down_bf16 + (size_t) s_col[e] * n_out + i0);
                a0 += __uint_as_float(raw.x << 16)         * w;
                a1 += __uint_as_float(raw.x & 0xFFFF0000U) * w;
                a2 += __uint_as_float(raw.y << 16)         * w;
                a3 += __uint_as_float(raw.y & 0xFFFF0000U) * w;
                a4 += __uint_as_float(raw.z << 16)         * w;
                a5 += __uint_as_float(raw.z & 0xFFFF0000U) * w;
                a6 += __uint_as_float(raw.w << 16)         * w;
                a7 += __uint_as_float(raw.w & 0xFFFF0000U) * w;
            }
        } else {
            for (int e = 0; e < K; ++e) {
                const float w   = s_w[e];
                const uint4 raw = *reinterpret_cast<const uint4 *>(down_bf16 + (size_t) s_col[e] * n_out + i0);
                a0 += __uint_as_float(raw.x << 16)         * w;
                a1 += __uint_as_float(raw.x & 0xFFFF0000U) * w;
                a2 += __uint_as_float(raw.y << 16)         * w;
                a3 += __uint_as_float(raw.y & 0xFFFF0000U) * w;
                a4 += __uint_as_float(raw.z << 16)         * w;
                a5 += __uint_as_float(raw.z & 0xFFFF0000U) * w;
                a6 += __uint_as_float(raw.w << 16)         * w;
                a7 += __uint_as_float(raw.w & 0xFFFF0000U) * w;
            }
        }
        *reinterpret_cast<float4 *>(dst_tok + i0)     = make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4 *>(dst_tok + i0 + 4) = make_float4(a4, a5, a6, a7);
    }
}

bool ggml_cuda_mul_mat_q_moe_glu_down(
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
    if (!src0_up || !src0_gate || !src1 || !ids || !glu || !src0_down || !dst_down) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
        ids->type != GGML_TYPE_I32 || dst_down->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[3] != 1 || dst_down->ne[3] != 1 || src0_up->ne[3] != 1 || src0_down->ne[3] != 1 ||
        src0_down->ne[0] != src0_up->ne[1] || src0_down->ne[2] != src0_up->ne[2] ||
        (src1->nb[2] % src1->nb[1]) != 0 || (dst_down->nb[2] % dst_down->nb[1]) != 0 ||
        ggml_cuda_mmq_needs_fallback(src0_up->ne[1]) || !ggml_cuda_mmq_fusion_supported(src0_up->type)) {
        return false;
    }

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return false;
    }

    const ggml_prec prec_gu   = ggml_cuda_mmq_get_prec_src1(src0_up->type,   ggml_prec_get_src(dst_down, 1), cc);
    const ggml_prec prec_down = ggml_cuda_mmq_get_prec_src1(src0_down->type, ggml_prec_get_src(dst_down, 1), cc);
    if (prec_gu != GGML_PREC_Q8 || prec_down != GGML_PREC_Q8) {
        return false;
    }

    const int64_t ne10          = src1->ne[0];
    const int64_t ne11          = src1->ne[1];
    const int64_t ne12          = src1->ne[2];
    const int64_t n_experts     = src0_up->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows   = ne12 * n_expert_used;
    const int64_t ncols_opt     = (ne_get_rows + n_experts - 1) / n_experts;

    if (!ggml_cuda_mmq_fusion_is_efficient(src0_up->type, prec_gu, src0_up->ne[1], ncols_opt, n_experts, id)) {
        return false;
    }

    int nthreads_gu   = 0;
    int nthreads_down = 0;
    const bool fb_down = ggml_cuda_mmq_needs_fallback(src0_down->ne[1]);
    // Avoid J=128 tail padding waste on Gate+Up (K=2048), while keeping J_down=128 on Down (K=512, I=128)
    const int64_t ncols_gu = (n_experts >= 64 && ncols_opt <= 192) ? std::min<int64_t>(ncols_opt, 64) : ncols_opt;
    const int J_gu     = ggml_cuda_mmq_get_J_best(src0_up->type,   ncols_gu,  false,   cc, smpbo, prec_gu,   &nthreads_gu);
    const int J_down   = ggml_cuda_mmq_get_J_best(src0_down->type, ncols_opt, fb_down, cc, smpbo, prec_down, &nthreads_down);
    if (J_gu <= 0 || J_down <= 0) {
        return false;
    }

    const bool dedup_bcast = (ne11 == 1 && n_expert_used > 1);
    const bool fuse_red    = (dst_reduced != nullptr);
    if (fuse_red) {
        const ggml_cuda_mmq_config cfg_dn = ggml_cuda_mmq_get_config(src0_down->type, J_down, fb_down, cc, prec_down);
        if (!dedup_bcast || (src0_down->ne[1] % 8) != 0 || n_expert_used > 16 ||
            (((uintptr_t) dst_reduced->data & 15U) != 0U) ||
            !moe_weights || moe_weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_weights) ||
            (moe_expert_scale && (moe_expert_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(moe_expert_scale))) ||
            dst_reduced->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_reduced) ||
            dst_reduced->ne[0] != src0_down->ne[1] ||
            dst_reduced->ne[1] * dst_reduced->ne[2] * dst_reduced->ne[3] != ne12 ||
            src0_down->type == GGML_TYPE_NVFP4 || cfg_dn.stream_k || !cfg_dn.use_mma_data_layout(cc)) {
            return false;
        }
    }

    cudaStream_t stream = ctx.stream();
    for (const ggml_tensor * t : { src0_up, src0_gate, src0_down }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                if (!ggml_is_contiguously_allocated(t) || t->view_src) {
                    return false;
                }
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int J_max    = std::max(J_gu, J_down);
    const int ntj_gu   = (int) ((ne_get_rows + J_gu   - 1) / J_gu   + n_experts);
    const int ntj_down = (int) ((ne_get_rows + J_down - 1) / J_down + n_experts);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_max - 1);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx.pool(), (J_gu != J_down) ? (n_experts + 1) : 0);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_gu(ctx.pool(), ntj_gu);

    const int  si1         = (int) (ids->nb[1] / ggml_element_size(ids));
    const int  sis1        = (int) (src1->nb[2] / src1->nb[1]);

    // 1. Run mm_ids_helper ONCE for both Gate+Up and Down!
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec_gu.get(),
        (int) n_experts, (int) ne12, (int) n_expert_used, (int) ne11, J_gu, si1, sis1, dedup_bcast, stream,
        (J_gu != J_down) ? expert_bounds.get() : nullptr);
    CUDA_CHECK(cudaGetLastError());

    // 2. Quantize input activations x -> src1_q8_1
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  chunk_gu    = (size_t) nthreads_gu * sizeof(int);
    const size_t  pad_gu      = ((J_gu * sizeof(block_q8_1_mmq) + chunk_gu - 1) / chunk_gu) * chunk_gu;
    const size_t  nbytes_x_q8 = (size_t) ne_get_rows * (size_t) ne10_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ + pad_gu;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_x_q8);

    const size_t ts_src1 = ggml_type_size(src1->type);
    const int64_t s11 = src1->nb[1] / ts_src1;
    const int64_t s12 = src1->nb[2] / ts_src1;
    const int64_t s13 = src1->nb[3] / ts_src1;
    if (dedup_bcast) {
        quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0_up->type, ne10,
            s12, ne10_padded, ne12, ne_get_rows, n_expert_used, stream);
    } else {
        quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0_up->type, ne10,
            s11, s12, s13, ne10_padded, ne_get_rows, 1, 1, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    // 3. Fused Gate+Up+GLU writing into COMPACT SORTED glu_compact (ids_dst = nullptr, tile_spec != nullptr -> zero random scatter!)
    const int64_t n_ff = src0_up->ne[1];
    ggml_cuda_pool_alloc<float> glu_compact(ctx.pool(), (size_t) ne_get_rows * (size_t) n_ff);

    ggml_cuda_mm_fusion_args_device fusion_dev = {};
    fusion_dev.gate      = src0_gate->data;
    fusion_dev.glu_op    = ggml_get_glu_op(glu);
    fusion_dev.glu_limit = ggml_get_op_params_f32(glu, 3);

    const size_t  ts_up  = ggml_type_size(src0_up->type);
    const int64_t s12_gu = ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const mmq_args gu_args = {
        (const char *) src0_up->data, src0_up->type, (const int *) src1_q8_1.get(),
        /*ids_dst=*/ nullptr, tile_spec_gu.get(), glu_compact.get(),
        /*y_scale=*/ nullptr,
        src0_up->ne[0], n_ff, ne_get_rows, (int64_t) (src0_up->nb[1] / ts_up), ne_get_rows, n_ff,
        n_experts, 1, (int64_t) (src0_up->nb[2] / ts_up), s12_gu, ne_get_rows * n_ff,
        1, 1, (int64_t) (src0_up->nb[3] / ts_up), ne12 * s12_gu, ne_get_rows * n_ff,
        ntj_gu, J_gu, fusion_dev
    };
    ggml_cuda_mul_mat_q_switch_type(ctx, gu_args, stream, prec_gu);

    // 4. Contiguous coalesced quantization of glu_compact -> glu_q8_1 (ids_src1 = nullptr -> zero random gather!)
    const int64_t n_ff_padded = GGML_PAD(n_ff, MATRIX_ROW_PADDING);
    const size_t  chunk_dn    = (size_t) nthreads_down * sizeof(int);
    const size_t  pad_dn      = ((J_down * sizeof(block_q8_1_mmq) + chunk_dn - 1) / chunk_dn) * chunk_dn;
    const size_t  nbytes_g_q8 = (size_t) ne_get_rows * (size_t) n_ff_padded * sizeof(block_q8_1_mmq) / QK8_1_MMQ + pad_dn;
    ggml_cuda_pool_alloc<char> glu_q8_1(ctx.pool(), nbytes_g_q8);

    quantize_mmq_q8_1_cuda(glu_compact.get(), GGML_TYPE_F32, /*ids=*/ nullptr, glu_q8_1.get(), src0_down->type,
        n_ff, n_ff, ne_get_rows * n_ff, ne_get_rows * n_ff, n_ff_padded, ne_get_rows, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());

    // 5. Down MMQ (reusing tile_spec_gu when J_down == J_gu, else 2us rebuild from expert_bounds)
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec_dn(ctx.pool(), (J_gu != J_down) ? ntj_down : 0);
    ggml_cuda_mm_id_tile_spec * ts_down_ptr = tile_spec_gu.get();
    if (J_gu != J_down) {
        ggml_cuda_rebuild_mm_id_tile_spec(expert_bounds.get(), tile_spec_dn.get(),
            (int) n_experts, (int) ne12, (int) n_expert_used, J_down, stream);
        ts_down_ptr = tile_spec_dn.get();
    }

    const size_t  ts_dn  = ggml_type_size(src0_down->type);
    const int64_t s12_dn = ne_get_rows * n_ff_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    ggml_cuda_mm_fusion_args_device empty_fusion = {};
    if (fuse_red) {
        const int64_t n_out = src0_down->ne[1];
        ggml_cuda_pool_alloc<uint16_t> down_bf16(ctx.pool(), (size_t) ne_get_rows * (size_t) n_out);
        mmq_args dn_args = {
            (const char *) src0_down->data, src0_down->type, (const int *) glu_q8_1.get(),
            /*ids_dst=*/ nullptr, ts_down_ptr, /*dst=*/ nullptr,
            /*y_scale=*/ nullptr,
            src0_down->ne[0], n_out, ne_get_rows, (int64_t) (src0_down->nb[1] / ts_dn), ne_get_rows, n_out,
            n_experts, 1, (int64_t) (src0_down->nb[2] / ts_dn), s12_dn, ne_get_rows * n_out,
            1, 1, (int64_t) (src0_down->nb[3] / ts_dn), s12_dn, ne_get_rows * n_out,
            ntj_down, J_down, empty_fusion, down_bf16.get()
        };
        ggml_cuda_mul_mat_q_switch_type(ctx, dn_args, stream, prec_down);

        const float * exp_sc = moe_expert_scale ? (const float *) moe_expert_scale->data : nullptr;
        if (n_expert_used == 8) {
            moe_reduce_compact_bf16_vec8_kernel<8><<<(unsigned) ne12, 256, 0, stream>>>(
                down_bf16.get(), ids_src1.get(), (const float *) moe_weights->data, exp_sc,
                (float *) dst_reduced->data, (int) n_out, 8);
        } else {
            moe_reduce_compact_bf16_vec8_kernel<0><<<(unsigned) ne12, 256, 0, stream>>>(
                down_bf16.get(), ids_src1.get(), (const float *) moe_weights->data, exp_sc,
                (float *) dst_reduced->data, (int) n_out, (int) n_expert_used);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    const mmq_args dn_args = {
        (const char *) src0_down->data, src0_down->type, (const int *) glu_q8_1.get(),
        ids_dst.get(), ts_down_ptr, (float *) dst_down->data,
        /*y_scale=*/ nullptr,
        src0_down->ne[0], src0_down->ne[1], ne_get_rows, (int64_t) (src0_down->nb[1] / ts_dn), ne_get_rows, (int64_t) (dst_down->nb[1] / sizeof(float)),
        n_experts, 1, (int64_t) (src0_down->nb[2] / ts_dn), s12_dn, (int64_t) (dst_down->nb[2] / sizeof(float)),
        1, 1, (int64_t) (src0_down->nb[3] / ts_dn), s12_dn, (int64_t) (dst_down->nb[3] / sizeof(float)),
        ntj_down, J_down, empty_fusion
    };
    ggml_cuda_mul_mat_q_switch_type(ctx, dn_args, stream, prec_down);
    return true;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
