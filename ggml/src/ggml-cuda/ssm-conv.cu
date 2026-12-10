#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

template <bool apply_silu>
static __global__ void __launch_bounds__(128) ssm_conv4_direct_vec4_f32(
        const float * __restrict__ state_ptr, size_t state_nb2,
        const uint8_t * __restrict__ qkv_ptr, size_t qkv_nb1, size_t qkv_nb2,
        const float * __restrict__ w_ptr,
        uint8_t * __restrict__ out_ptr, size_t out_nb1, size_t out_nb2,
        int C4, int64_t N) {
    const int c4  = (int) blockIdx.x * 128 + (int) threadIdx.x;
    const int seq = (int) blockIdx.z;
    if (c4 >= C4) {
        return;
    }
    const int c = c4 * 4;
    const int64_t t0 = (int64_t) blockIdx.y * 64;
    if (t0 >= N) {
        return;
    }
    const int64_t t1 = min(N, t0 + 64);

    const float4 wc0 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 0) * 4);
    const float4 wc1 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 1) * 4);
    const float4 wc2 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 2) * 4);
    const float4 wc3 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 3) * 4);
    const float4 w0  = make_float4(wc0.x, wc1.x, wc2.x, wc3.x);
    const float4 w1  = make_float4(wc0.y, wc1.y, wc2.y, wc3.y);
    const float4 w2  = make_float4(wc0.z, wc1.z, wc2.z, wc3.z);
    const float4 w3  = make_float4(wc0.w, wc1.w, wc2.w, wc3.w);

    const float * st_seq  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(state_ptr) + (size_t) seq * state_nb2);
    const uint8_t * qkv_s = qkv_ptr + (size_t) seq * qkv_nb2 + (size_t) c * sizeof(float);
    uint8_t * out_s       = out_ptr + (size_t) seq * out_nb2 + (size_t) c * sizeof(float);

    auto read_in = [&](int64_t t) -> float4 {
        if (t >= 0) {
            return *reinterpret_cast<const float4 *>(qkv_s + (size_t) t * qkv_nb1);
        }
        const int k = (int) (t + 3);
        return make_float4(
            st_seq[(c + 0) * 3 + k],
            st_seq[(c + 1) * 3 + k],
            st_seq[(c + 2) * 3 + k],
            st_seq[(c + 3) * 3 + k]);
    };

    float4 v0 = read_in(t0 - 3);
    float4 v1 = read_in(t0 - 2);
    float4 v2 = read_in(t0 - 1);

    for (int64_t t = t0; t < t1; ++t) {
        const float4 x = *reinterpret_cast<const float4 *>(qkv_s + (size_t) t * qkv_nb1);
        float4 s;
        s.x = fmaf(v0.x, w0.x, fmaf(v1.x, w1.x, fmaf(v2.x, w2.x, x.x * w3.x)));
        s.y = fmaf(v0.y, w0.y, fmaf(v1.y, w1.y, fmaf(v2.y, w2.y, x.y * w3.y)));
        s.z = fmaf(v0.z, w0.z, fmaf(v1.z, w1.z, fmaf(v2.z, w2.z, x.z * w3.z)));
        s.w = fmaf(v0.w, w0.w, fmaf(v1.w, w1.w, fmaf(v2.w, w2.w, x.w * w3.w)));
        if constexpr (apply_silu) {
            s.x = ggml_cuda_op_silu_single(s.x);
            s.y = ggml_cuda_op_silu_single(s.y);
            s.z = ggml_cuda_op_silu_single(s.z);
            s.w = ggml_cuda_op_silu_single(s.w);
        }
        *reinterpret_cast<float4 *>(out_s + (size_t) t * out_nb1) = s;
        v0 = v1;
        v1 = v2;
        v2 = x;
    }
}

static __global__ void __launch_bounds__(256) ssm_conv4_update_state_f32(
        const float * __restrict__ state_ptr, size_t state_nb2,
        const uint8_t * __restrict__ qkv_ptr, size_t qkv_nb1, size_t qkv_nb2,
        uint8_t * __restrict__ cell_ptr, size_t cell_nb1,
        int C, int64_t N) {
    const int c   = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int seq = (int) blockIdx.y;
    if (c >= C) {
        return;
    }
    const float * st_seq  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(state_ptr) + (size_t) seq * state_nb2);
    const uint8_t * qkv_s = qkv_ptr + (size_t) seq * qkv_nb2 + (size_t) c * sizeof(float);
    float * dst_seq       = reinterpret_cast<float *>(cell_ptr + (size_t) seq * cell_nb1);

    float tail[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int64_t t = N - 3 + k;
        tail[k] = (t >= 0) ? *reinterpret_cast<const float *>(qkv_s + (size_t) t * qkv_nb1) : st_seq[c * 3 + (int) (t + 3)];
    }
    dst_seq[c * 3 + 0] = tail[0];
    dst_seq[c * 3 + 1] = tail[1];
    dst_seq[c * 3 + 2] = tail[2];
}

bool ggml_cuda_op_ssm_conv_direct_supported(
        const ggml_tensor * transpose_node,
        const ggml_tensor * concat_node,
        const ggml_tensor * last_view_node,
        const ggml_tensor * cell_view_node,
        const ggml_tensor * cpy_node,
        const ggml_tensor * conv_node,
        const ggml_tensor * silu_node) {
    if (!transpose_node || !concat_node || !last_view_node || !cell_view_node || !cpy_node || !conv_node) {
        return false;
    }
    if (concat_node->src[1] != transpose_node || last_view_node->src[0] != concat_node ||
        cpy_node->src[0] != last_view_node || cpy_node->src[1] != cell_view_node ||
        conv_node->src[0] != concat_node || (silu_node && silu_node->src[0] != conv_node)) {
        return false;
    }
    if (ggml_get_op_params_i32(concat_node, 0) != 0) {
        return false;
    }
    const ggml_tensor * qkv   = transpose_node->src[0];
    const ggml_tensor * state = concat_node->src[0];
    const ggml_tensor * w     = conv_node->src[1];
    const ggml_tensor * out   = silu_node ? silu_node : conv_node;
    if (!qkv || !state || !w) {
        return false;
    }
    if (qkv->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        cpy_node->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t C = qkv->ne[0];
    const int64_t N = qkv->ne[1];
    const int64_t S = qkv->ne[2];
    if (N < 1 || C <= 0 || (C % 4) != 0 || qkv->ne[3] != 1 ||
        w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        state->ne[0] != 3 || state->ne[1] != C || state->ne[2] != S || state->ne[3] != 1 ||
        state->nb[0] != sizeof(float) || state->nb[1] != 3 * sizeof(float) ||
        last_view_node->ne[0] != 3 || last_view_node->ne[1] != C || last_view_node->ne[2] != S ||
        last_view_node->view_offs != (size_t) N * sizeof(float) ||
        cpy_node->ne[0] != 3 * C || cpy_node->ne[1] != S || cpy_node->ne[2] != 1 || cpy_node->nb[0] != sizeof(float) ||
        out->ne[0] != C || out->ne[1] != N || out->ne[2] != S || out->ne[3] != 1 ||
        out->nb[0] != sizeof(float) || qkv->nb[0] != sizeof(float)) {
        return false;
    }
    const bool aligned16 = (((uintptr_t) qkv->data & 15U) == 0U) && ((qkv->nb[1] & 15U) == 0U) && ((qkv->nb[2] & 15U) == 0U) &&
                           (((uintptr_t) w->data   & 15U) == 0U) &&
                           (((uintptr_t) out->data & 15U) == 0U) && ((out->nb[1] & 15U) == 0U) && ((out->nb[2] & 15U) == 0U);
    return aligned16;
}

void ggml_cuda_op_ssm_conv_direct(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * transpose_node,
        const ggml_tensor * concat_node,
        ggml_tensor * cpy_node,
        const ggml_tensor * conv_node,
        ggml_tensor * silu_node) {
    const ggml_tensor * qkv   = transpose_node->src[0];
    const ggml_tensor * state = concat_node->src[0];
    const ggml_tensor * w     = conv_node->src[1];
    ggml_tensor *       out   = silu_node ? silu_node : const_cast<ggml_tensor *>(conv_node);

    const int     C  = (int) qkv->ne[0];
    const int     C4 = C >> 2;
    const int64_t N  = qkv->ne[1];
    const int     S  = (int) qkv->ne[2];
    cudaStream_t  stream = ctx.stream();

    const dim3 conv_grid((unsigned) ((C4 + 127) / 128), (unsigned) ((N + 63) / 64), (unsigned) S);
    if (silu_node != nullptr) {
        ssm_conv4_direct_vec4_f32<true><<<conv_grid, 128, 0, stream>>>(
            (const float *) state->data, state->nb[2],
            (const uint8_t *) qkv->data, qkv->nb[1], qkv->nb[2],
            (const float *) w->data,
            (uint8_t *) out->data, out->nb[1], out->nb[2], C4, N);
    } else {
        ssm_conv4_direct_vec4_f32<false><<<conv_grid, 128, 0, stream>>>(
            (const float *) state->data, state->nb[2],
            (const uint8_t *) qkv->data, qkv->nb[1], qkv->nb[2],
            (const float *) w->data,
            (uint8_t *) out->data, out->nb[1], out->nb[2], C4, N);
    }

    const dim3 state_grid((unsigned) ((C + 255) / 256), (unsigned) S, 1);
    ssm_conv4_update_state_f32<<<state_grid, 256, 0, stream>>>(
        (const float *) state->data, state->nb[2],
        (const uint8_t *) qkv->data, qkv->nb[1], qkv->nb[2],
        (uint8_t *) cpy_node->data, cpy_node->nb[1], C, N);
}

// =================================================================================================
// Replay-mode Direct Coalesced float4 GDN Conv1D (k=4) + PLE Dilated Depthwise Conv1D
// Eliminates CONCAT + TRANSPOSE + CONT [+ IM2COL + MUL_MAT + PERMUTE + CONT] memory roundtrips!
// =================================================================================================
template <bool apply_silu, bool fuse_qk_l2 = false>
static __global__ void __launch_bounds__(128) ssm_conv4_replay_vec4_f32(
        const uint8_t * __restrict__ win_ptr, size_t win_nb1, size_t win_nb2,
        const uint8_t * __restrict__ x_ptr,   size_t x_nb1,   size_t x_nb2,
        const float   * __restrict__ w_ptr,
        uint8_t       * __restrict__ out_ptr, size_t out_nb1, size_t out_nb2,
        uint8_t       * __restrict__ hist_dst_ptr, size_t hist_dst_nb1, size_t hist_dst_nb2,
        int C4, int64_t N, int64_t hist_col_start,
        uint8_t       * __restrict__ q_out_ptr = nullptr, size_t q_nb2 = 0, size_t q_nb3 = 0,
        uint8_t       * __restrict__ k_out_ptr = nullptr, size_t k_nb2 = 0, size_t k_nb3 = 0,
        int q_ch = 0, int k_ch = 0, float q_eps = 0.0f, float q_scale = 1.0f, float k_eps = 0.0f, float k_scale = 1.0f) {
    const int c4  = (int) blockIdx.x * 128 + (int) threadIdx.x;
    const int seq = (int) blockIdx.z;
    if (c4 >= C4) {
        return;
    }
    const int c = c4 * 4;
    const int64_t t0 = (int64_t) blockIdx.y * 64;
    if (t0 >= N) {
        return;
    }
    const int64_t t1 = min(N, t0 + 64);

    const float4 wc0 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 0) * 4);
    const float4 wc1 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 1) * 4);
    const float4 wc2 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 2) * 4);
    const float4 wc3 = *reinterpret_cast<const float4 *>(w_ptr + (size_t) (c + 3) * 4);
    const float4 w0  = make_float4(wc0.x, wc1.x, wc2.x, wc3.x);
    const float4 w1  = make_float4(wc0.y, wc1.y, wc2.y, wc3.y);
    const float4 w2  = make_float4(wc0.z, wc1.z, wc2.z, wc3.z);
    const float4 w3  = make_float4(wc0.w, wc1.w, wc2.w, wc3.w);

    const uint8_t * win_s = win_ptr + (size_t) seq * win_nb2 + (size_t) c * sizeof(float);
    const uint8_t * x_s   = x_ptr   + (size_t) seq * x_nb2   + (size_t) c * sizeof(float);
    uint8_t       * out_s = out_ptr + (size_t) seq * out_nb2 + (size_t) c * sizeof(float);
    uint8_t       * qk_s  = nullptr;
    size_t          qk_nb = 0;
    float           qk_eps = 0.0f;
    float           qk_sc  = 1.0f;
    bool            is_qk  = false;
    if constexpr (fuse_qk_l2) {
        if (c < q_ch) {
            is_qk  = true;
            qk_s   = q_out_ptr + (size_t) seq * q_nb3 + (size_t) c * sizeof(float);
            qk_nb  = q_nb2;
            qk_eps = q_eps;
            qk_sc  = q_scale;
        } else if (c < q_ch + k_ch) {
            is_qk  = true;
            qk_s   = k_out_ptr + (size_t) seq * k_nb3 + (size_t) (c - q_ch) * sizeof(float);
            qk_nb  = k_nb2;
            qk_eps = k_eps;
            qk_sc  = k_scale;
        }
    }

    auto read_in = [&](int64_t t) -> float4 {
        if (t >= 0) {
            return *reinterpret_cast<const float4 *>(x_s + (size_t) t * x_nb1);
        }
        return *reinterpret_cast<const float4 *>(win_s + (size_t) (t + 3) * win_nb1);
    };

    float4 v0 = read_in(t0 - 3);
    float4 v1 = read_in(t0 - 2);
    float4 v2 = read_in(t0 - 1);

    uint8_t * hist_s = hist_dst_ptr ? (hist_dst_ptr + (size_t) seq * hist_dst_nb2 + (size_t) c * sizeof(float)) : nullptr;
    if (hist_s != nullptr) {
        if (0 >= hist_col_start) {
            *reinterpret_cast<float4 *>(hist_s + (size_t) (0 - hist_col_start) * hist_dst_nb1) = v0;
        }
        if (1 >= hist_col_start) {
            *reinterpret_cast<float4 *>(hist_s + (size_t) (1 - hist_col_start) * hist_dst_nb1) = v1;
        }
        if (2 >= hist_col_start) {
            *reinterpret_cast<float4 *>(hist_s + (size_t) (2 - hist_col_start) * hist_dst_nb1) = v2;
        }
    }

    for (int64_t t = t0; t < t1; ++t) {
        const float4 x = *reinterpret_cast<const float4 *>(x_s + (size_t) t * x_nb1);
        if (hist_s != nullptr) {
            const int64_t col = 3 + t;
            if (col >= hist_col_start) {
                *reinterpret_cast<float4 *>(hist_s + (size_t) (col - hist_col_start) * hist_dst_nb1) = x;
            }
        }
        float4 s;
        s.x = fmaf(v0.x, w0.x, fmaf(v1.x, w1.x, fmaf(v2.x, w2.x, x.x * w3.x)));
        s.y = fmaf(v0.y, w0.y, fmaf(v1.y, w1.y, fmaf(v2.y, w2.y, x.y * w3.y)));
        s.z = fmaf(v0.z, w0.z, fmaf(v1.z, w1.z, fmaf(v2.z, w2.z, x.z * w3.z)));
        s.w = fmaf(v0.w, w0.w, fmaf(v1.w, w1.w, fmaf(v2.w, w2.w, x.w * w3.w)));
        if constexpr (apply_silu) {
            s.x = ggml_cuda_op_silu_single(s.x);
            s.y = ggml_cuda_op_silu_single(s.y);
            s.z = ggml_cuda_op_silu_single(s.z);
            s.w = ggml_cuda_op_silu_single(s.w);
        }
        if constexpr (fuse_qk_l2) {
            if (is_qk) {
                // Uniform across entire wave32 (32 lanes x 4 floats = exact 128-dim Q/K head)
                float ss = s.x * s.x + s.y * s.y + s.z * s.z + s.w * s.w;
                ss = warp_reduce_sum<32>(ss);
                const float inv = rsqrtf(ss * (1.0f / 128.0f) + qk_eps) * qk_sc;
                s.x *= inv;
                s.y *= inv;
                s.z *= inv;
                s.w *= inv;
                *reinterpret_cast<float4 *>(qk_s + (size_t) t * qk_nb) = s;
            } else {
                *reinterpret_cast<float4 *>(out_s + (size_t) t * out_nb1) = s;
            }
        } else {
            *reinterpret_cast<float4 *>(out_s + (size_t) t * out_nb1) = s;
        }
        v0 = v1;
        v1 = v2;
        v2 = x;
    }
}

static __global__ void __launch_bounds__(128) replay_conv_update_hist_vec4_f32(
        const uint8_t * __restrict__ win_ptr, size_t win_nb1, size_t win_nb2,
        const uint8_t * __restrict__ x_ptr,   size_t x_nb1,   size_t x_nb2,
        uint8_t       * __restrict__ dst_ptr, size_t dst_nb1, size_t dst_nb2,
        int C4, int64_t n_conv, int64_t col_start) {
    const int c4  = (int) blockIdx.x * 128 + (int) threadIdx.x;
    const int d   = (int) blockIdx.y;
    const int seq = (int) blockIdx.z;
    if (c4 >= C4) {
        return;
    }
    const size_t  c_bytes = (size_t) c4 * 16;
    const int64_t col     = col_start + d;
    const float4 v = (col < n_conv)
        ? *reinterpret_cast<const float4 *>(win_ptr + (size_t) seq * win_nb2 + (size_t) col * win_nb1 + c_bytes)
        : *reinterpret_cast<const float4 *>(x_ptr   + (size_t) seq * x_nb2   + (size_t) (col - n_conv) * x_nb1 + c_bytes);
    *reinterpret_cast<float4 *>(dst_ptr + (size_t) seq * dst_nb2 + (size_t) d * dst_nb1 + c_bytes) = v;
}

static bool replay_hist_store_supported(
        const ggml_tensor * concat_node,
        const ggml_tensor * tail_node,
        const ggml_tensor * rsh_hist_node,
        const ggml_tensor * hist_dst_node,
        const ggml_tensor * cpy_node) {
    if (!concat_node || !tail_node || !rsh_hist_node || !hist_dst_node || !cpy_node) {
        return false;
    }
    if (tail_node->src[0] != concat_node || tail_node->view_src != concat_node ||
        hist_dst_node->src[0] != rsh_hist_node ||
        cpy_node->src[0] != tail_node || cpy_node->src[1] != hist_dst_node ||
        cpy_node->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * win = concat_node->src[0];
    const ggml_tensor * x   = concat_node->src[1];
    if (!win || !x) {
        return false;
    }
    const int64_t C      = x->ne[0];
    const int64_t N      = x->ne[1];
    const int64_t S      = x->ne[2];
    const int64_t n_conv = win->ne[1];
    const int64_t n_dst  = tail_node->ne[1];
    if (n_dst < 1 || n_dst > n_conv + N ||
        tail_node->ne[0] != C || tail_node->ne[2] != S || tail_node->ne[3] != 1 ||
        tail_node->nb[0] != sizeof(float) || tail_node->nb[1] != concat_node->nb[1] || tail_node->nb[2] != concat_node->nb[2] ||
        tail_node->view_offs != (size_t) (n_conv + N - n_dst) * concat_node->nb[1] ||
        cpy_node->ne[0] != C || cpy_node->ne[1] != n_dst || cpy_node->ne[2] != S || cpy_node->ne[3] != 1 ||
        cpy_node->nb[0] != sizeof(float)) {
        return false;
    }
    // Reject if state destination overlaps win or x
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }
        const uintptr_t as = (uintptr_t) a->data;
        const uintptr_t ae = as + ggml_nbytes(a);
        const uintptr_t bs = (uintptr_t) b->data;
        const uintptr_t be = bs + ggml_nbytes(b);
        return (bs <= as && as < be) || (as <= bs && bs < ae);
    };
    if (overlaps(win, cpy_node) || overlaps(x, cpy_node)) {
        return false;
    }
    return (((uintptr_t) cpy_node->data & 15U) == 0U) && ((cpy_node->nb[1] & 15U) == 0U) && ((cpy_node->nb[2] & 15U) == 0U);
}

bool ggml_cuda_op_ssm_conv_replay_supported(
        const ggml_tensor * concat_node,
        const ggml_tensor * tail_node,
        const ggml_tensor * rsh_hist_node,
        const ggml_tensor * hist_dst_node,
        const ggml_tensor * cpy_node,
        const ggml_tensor * transpose_node,
        const ggml_tensor * cont_node,
        const ggml_tensor * conv_node,
        const ggml_tensor * silu_node) {
    if (!replay_hist_store_supported(concat_node, tail_node, rsh_hist_node, hist_dst_node, cpy_node) ||
        !transpose_node || !cont_node || !conv_node) {
        return false;
    }
    if (transpose_node->src[0] != concat_node || cont_node->src[0] != transpose_node ||
        conv_node->src[0] != cont_node || (silu_node && silu_node->src[0] != conv_node)) {
        return false;
    }
    if (ggml_get_op_params_i32(concat_node, 0) != 1) {
        return false;
    }
    const ggml_tensor * win = concat_node->src[0];
    const ggml_tensor * x   = concat_node->src[1];
    const ggml_tensor * w   = conv_node->src[1];
    const ggml_tensor * out = silu_node ? silu_node : conv_node;
    if (!win || !x || !w) {
        return false;
    }
    if (win->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t C = x->ne[0];
    const int64_t N = x->ne[1];
    const int64_t S = x->ne[2];
    if (N < 1 || C <= 0 || (C % 4) != 0 || x->ne[3] != 1 ||
        win->ne[0] != C || win->ne[1] != 3 || win->ne[2] != S || win->ne[3] != 1 ||
        w->ne[0] != 4 || w->ne[1] != C || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        out->ne[0] != C || out->ne[1] != N || out->ne[2] != S || out->ne[3] != 1 ||
        win->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || out->nb[0] != sizeof(float)) {
        return false;
    }
    return (((uintptr_t) win->data & 15U) == 0U) && ((win->nb[1] & 15U) == 0U) && ((win->nb[2] & 15U) == 0U) &&
           (((uintptr_t) x->data   & 15U) == 0U) && ((x->nb[1]   & 15U) == 0U) && ((x->nb[2]   & 15U) == 0U) &&
           (((uintptr_t) w->data   & 15U) == 0U) &&
           (((uintptr_t) out->data & 15U) == 0U) && ((out->nb[1] & 15U) == 0U) && ((out->nb[2] & 15U) == 0U);
}

void ggml_cuda_op_ssm_conv_replay(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * concat_node,
        ggml_tensor * cpy_node,
        const ggml_tensor * conv_node,
        ggml_tensor * silu_node,
        ggml_tensor * q_out_node,
        ggml_tensor * k_out_node,
        float q_eps,
        float q_scale,
        float k_eps,
        float k_scale,
        int q_ch,
        int k_ch) {
    const ggml_tensor * win = concat_node->src[0];
    const ggml_tensor * x   = concat_node->src[1];
    const ggml_tensor * w   = conv_node->src[1];
    ggml_tensor *       out = silu_node ? silu_node : const_cast<ggml_tensor *>(conv_node);

    const int     C      = (int) x->ne[0];
    const int     C4     = C >> 2;
    const int64_t N      = x->ne[1];
    const int     S      = (int) x->ne[2];
    const int64_t n_conv = win->ne[1];
    const int64_t n_dst  = cpy_node->ne[1];
    cudaStream_t  stream = ctx.stream();

    const bool    fuse_hist      = (N <= 64 && n_conv == 3 && n_dst >= 1 && n_dst <= n_conv + N);
    const int64_t hist_col_start = n_conv + N - n_dst;
    uint8_t *     hist_ptr       = fuse_hist ? (uint8_t *) cpy_node->data : nullptr;

    const dim3 grid((unsigned) ((C4 + 127) / 128), (unsigned) ((N + 63) / 64), (unsigned) S);
    if (silu_node != nullptr && q_out_node != nullptr && k_out_node != nullptr) {
        ssm_conv4_replay_vec4_f32<true, true><<<grid, 128, 0, stream>>>(
            (const uint8_t *) win->data, win->nb[1], win->nb[2],
            (const uint8_t *) x->data,   x->nb[1],   x->nb[2],
            (const float   *) w->data,
            (uint8_t       *) out->data, out->nb[1], out->nb[2],
            hist_ptr, cpy_node->nb[1], cpy_node->nb[2], C4, N, hist_col_start,
            (uint8_t *) q_out_node->data, q_out_node->nb[2], q_out_node->nb[3],
            (uint8_t *) k_out_node->data, k_out_node->nb[2], k_out_node->nb[3],
            q_ch, k_ch, q_eps, q_scale, k_eps, k_scale);
    } else if (silu_node != nullptr) {
        ssm_conv4_replay_vec4_f32<true, false><<<grid, 128, 0, stream>>>(
            (const uint8_t *) win->data, win->nb[1], win->nb[2],
            (const uint8_t *) x->data,   x->nb[1],   x->nb[2],
            (const float   *) w->data,
            (uint8_t       *) out->data, out->nb[1], out->nb[2],
            hist_ptr, cpy_node->nb[1], cpy_node->nb[2], C4, N, hist_col_start);
    } else {
        ssm_conv4_replay_vec4_f32<false, false><<<grid, 128, 0, stream>>>(
            (const uint8_t *) win->data, win->nb[1], win->nb[2],
            (const uint8_t *) x->data,   x->nb[1],   x->nb[2],
            (const float   *) w->data,
            (uint8_t       *) out->data, out->nb[1], out->nb[2],
            hist_ptr, cpy_node->nb[1], cpy_node->nb[2], C4, N, hist_col_start);
    }

    if (!fuse_hist) {
        const dim3 hist_grid((unsigned) ((C4 + 127) / 128), (unsigned) n_dst, (unsigned) S);
        replay_conv_update_hist_vec4_f32<<<hist_grid, 128, 0, stream>>>(
            (const uint8_t *) win->data,      win->nb[1],      win->nb[2],
            (const uint8_t *) x->data,        x->nb[1],        x->nb[2],
            (uint8_t       *) cpy_node->data, cpy_node->nb[1], cpy_node->nb[2],
            C4, n_conv, n_conv + N - n_dst);
    }
}

template <typename W_T>
static __device__ __forceinline__ float ple_load_w(const W_T * w_ptr, size_t idx) {
    if constexpr (std::is_same_v<W_T, float>) {
        return w_ptr[idx];
    } else if constexpr (std::is_same_v<W_T, half>) {
        return __half2float(w_ptr[idx]);
    } else {
        return __bfloat162float(w_ptr[idx]);
    }
}

template <typename W_T>
static __global__ void __launch_bounds__(128) ple_dilated_conv_silu_vec4_f32(
        const uint8_t * __restrict__ win_ptr, size_t win_nb1, size_t win_nb2,
        const uint8_t * __restrict__ x_ptr,   size_t x_nb1,   size_t x_nb2,
        const W_T     * __restrict__ w_ptr,
        uint8_t       * __restrict__ out_ptr, size_t out_nb1, size_t out_nb2,
        int C4, int64_t N, int kern, int dil, int hist) {
    const int c4  = (int) blockIdx.x * 128 + (int) threadIdx.x;
    const int seq = (int) blockIdx.z;
    if (c4 >= C4) {
        return;
    }
    const int c = c4 * 4;
    const int64_t t0 = (int64_t) blockIdx.y * 32;
    if (t0 >= N) {
        return;
    }
    const int64_t t1 = min(N, t0 + 32);

    float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < kern) {
            w0[k] = ple_load_w(w_ptr, (size_t) (c + 0) * kern + k);
            w1[k] = ple_load_w(w_ptr, (size_t) (c + 1) * kern + k);
            w2[k] = ple_load_w(w_ptr, (size_t) (c + 2) * kern + k);
            w3[k] = ple_load_w(w_ptr, (size_t) (c + 3) * kern + k);
        }
    }

    const uint8_t * win_s = win_ptr + (size_t) seq * win_nb2 + (size_t) c * sizeof(float);
    const uint8_t * x_s   = x_ptr   + (size_t) seq * x_nb2   + (size_t) c * sizeof(float);
    uint8_t       * out_s = out_ptr + (size_t) seq * out_nb2 + (size_t) c * sizeof(float);

    for (int64_t t = t0; t < t1; ++t) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k >= kern) {
                break;
            }
            const int64_t pos = t - (int64_t) (kern - 1 - k) * dil;
            const float4 v = (pos >= 0)
                ? *reinterpret_cast<const float4 *>(x_s   + (size_t) pos * x_nb1)
                : *reinterpret_cast<const float4 *>(win_s + (size_t) (hist + pos) * win_nb1);
            acc.x = fmaf(v.x, w0[k], acc.x);
            acc.y = fmaf(v.y, w1[k], acc.y);
            acc.z = fmaf(v.z, w2[k], acc.z);
            acc.w = fmaf(v.w, w3[k], acc.w);
        }
        acc.x = ggml_cuda_op_silu_single(acc.x);
        acc.y = ggml_cuda_op_silu_single(acc.y);
        acc.z = ggml_cuda_op_silu_single(acc.z);
        acc.w = ggml_cuda_op_silu_single(acc.w);
        *reinterpret_cast<float4 *>(out_s + (size_t) t * out_nb1) = acc;
    }
}

bool ggml_cuda_op_ple_conv_replay_supported(
        const ggml_tensor * concat_node,
        const ggml_tensor * tail_node,
        const ggml_tensor * rsh_hist_node,
        const ggml_tensor * hist_dst_node,
        const ggml_tensor * cpy_node,
        const ggml_tensor * transpose_node,
        const ggml_tensor * cont_node,
        const ggml_tensor * rsh1_node,
        const ggml_tensor * im2col_node,
        const ggml_tensor * rsh2_node,
        const ggml_tensor * mul_mat_node,
        const ggml_tensor * permute_node,
        const ggml_tensor * cont2_node,
        const ggml_tensor * rsh3_node,
        const ggml_tensor * silu_node) {
    if (!replay_hist_store_supported(concat_node, tail_node, rsh_hist_node, hist_dst_node, cpy_node) ||
        !transpose_node || !cont_node || !rsh1_node || !im2col_node ||
        !rsh2_node || !mul_mat_node || !permute_node || !cont2_node || !rsh3_node || !silu_node) {
        return false;
    }
    if (transpose_node->src[0] != concat_node || cont_node->src[0] != transpose_node ||
        rsh1_node->src[0] != cont_node || im2col_node->src[1] != rsh1_node ||
        rsh2_node->src[0] != im2col_node || mul_mat_node->src[1] != rsh2_node ||
        permute_node->src[0] != mul_mat_node || cont2_node->src[0] != permute_node ||
        rsh3_node->src[0] != cont2_node || silu_node->src[0] != rsh3_node) {
        return false;
    }
    if (ggml_get_op_params_i32(concat_node, 0) != 1 || ggml_get_unary_op(silu_node) != GGML_UNARY_OP_SILU) {
        return false;
    }
    // im2col op_params: s0=1, s1=0, p0=0, p1=0, d0=dil, d1=0, is_2D=0
    const int32_t s0    = ggml_get_op_params_i32(im2col_node, 0);
    const int32_t p0    = ggml_get_op_params_i32(im2col_node, 2);
    const int32_t d0    = ggml_get_op_params_i32(im2col_node, 4);
    const int32_t is_2d = ggml_get_op_params_i32(im2col_node, 6);
    if (s0 != 1 || p0 != 0 || d0 < 1 || is_2d != 0) {
        return false;
    }
    const int32_t ax0 = ggml_get_op_params_i32(permute_node, 0);
    const int32_t ax1 = ggml_get_op_params_i32(permute_node, 1);
    const int32_t ax2 = ggml_get_op_params_i32(permute_node, 2);
    const int32_t ax3 = ggml_get_op_params_i32(permute_node, 3);
    if (ax0 != 2 || ax1 != 1 || ax2 != 0 || ax3 != 3) {
        return false;
    }
    const ggml_tensor * win = concat_node->src[0];
    const ggml_tensor * x   = concat_node->src[1];
    const ggml_tensor * w   = mul_mat_node->src[0];
    if (!win || !x || !w || win->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) ||
        silu_node->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t C    = x->ne[0];
    const int64_t N    = x->ne[1];
    const int64_t S    = x->ne[2];
    const int64_t kern = w->ne[0];
    const int64_t hist = (kern - 1) * d0;
    if (N < 1 || C <= 0 || (C % 4) != 0 || kern < 2 || kern > 8 || x->ne[3] != 1 ||
        win->ne[0] != C || win->ne[1] != hist || win->ne[2] != S || win->ne[3] != 1 ||
        w->ne[1] != 1 || w->ne[2] != C || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        silu_node->ne[0] != C || silu_node->ne[1] != N || silu_node->ne[2] != S || silu_node->ne[3] != 1 ||
        win->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || silu_node->nb[0] != sizeof(float)) {
        return false;
    }
    return (((uintptr_t) win->data       & 15U) == 0U) && ((win->nb[1]       & 15U) == 0U) && ((win->nb[2]       & 15U) == 0U) &&
           (((uintptr_t) x->data         & 15U) == 0U) && ((x->nb[1]         & 15U) == 0U) && ((x->nb[2]         & 15U) == 0U) &&
           (((uintptr_t) silu_node->data & 15U) == 0U) && ((silu_node->nb[1] & 15U) == 0U) && ((silu_node->nb[2] & 15U) == 0U);
}

void ggml_cuda_op_ple_conv_replay(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * concat_node,
        ggml_tensor * cpy_node,
        const ggml_tensor * im2col_node,
        const ggml_tensor * mul_mat_node,
        ggml_tensor * silu_node) {
    const ggml_tensor * win = concat_node->src[0];
    const ggml_tensor * x   = concat_node->src[1];
    const ggml_tensor * w   = mul_mat_node->src[0];

    const int     C    = (int) x->ne[0];
    const int     C4   = C >> 2;
    const int64_t N    = x->ne[1];
    const int     S    = (int) x->ne[2];
    const int     kern = (int) w->ne[0];
    const int     dil  = ggml_get_op_params_i32(im2col_node, 4);
    const int     hist = (kern - 1) * dil;
    const int64_t n_dst = cpy_node->ne[1];
    cudaStream_t  stream = ctx.stream();

    const dim3 grid((unsigned) ((C4 + 127) / 128), (unsigned) ((N + 31) / 32), (unsigned) S);
    if (w->type == GGML_TYPE_F16) {
        ple_dilated_conv_silu_vec4_f32<half><<<grid, 128, 0, stream>>>(
            (const uint8_t *) win->data,       win->nb[1],       win->nb[2],
            (const uint8_t *) x->data,         x->nb[1],         x->nb[2],
            (const half    *) w->data,
            (uint8_t       *) silu_node->data, silu_node->nb[1], silu_node->nb[2],
            C4, N, kern, dil, hist);
    } else if (w->type == GGML_TYPE_BF16) {
        ple_dilated_conv_silu_vec4_f32<nv_bfloat16><<<grid, 128, 0, stream>>>(
            (const uint8_t     *) win->data,       win->nb[1],       win->nb[2],
            (const uint8_t     *) x->data,         x->nb[1],         x->nb[2],
            (const nv_bfloat16 *) w->data,
            (uint8_t           *) silu_node->data, silu_node->nb[1], silu_node->nb[2],
            C4, N, kern, dil, hist);
    } else {
        ple_dilated_conv_silu_vec4_f32<float><<<grid, 128, 0, stream>>>(
            (const uint8_t *) win->data,       win->nb[1],       win->nb[2],
            (const uint8_t *) x->data,         x->nb[1],         x->nb[2],
            (const float   *) w->data,
            (uint8_t       *) silu_node->data, silu_node->nb[1], silu_node->nb[2],
            C4, N, kern, dil, hist);
    }

    const dim3 hist_grid((unsigned) ((C4 + 127) / 128), (unsigned) n_dst, (unsigned) S);
    replay_conv_update_hist_vec4_f32<<<hist_grid, 128, 0, stream>>>(
        (const uint8_t *) win->data,      win->nb[1],      win->nb[2],
        (const uint8_t *) x->data,        x->nb[1],        x->nb[2],
        (uint8_t       *) cpy_node->data, cpy_node->nb[1], cpy_node->nb[2],
        C4, hist, hist + N - n_dst);
}
