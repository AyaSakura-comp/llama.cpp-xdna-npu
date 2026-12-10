#include "moe-weighted-reduction.cuh"
#include <cstdint>

template <int K_FIXED, bool HAS_SCALE>
__launch_bounds__(256, 2)
static __global__ void moe_weighted_reduction_f32_vec4(
        const float4 * __restrict__ experts,
        const float  * __restrict__ expert_scale,
        const float  * __restrict__ weights,
        float4       * __restrict__ dst,
        const int64_t n_embd4,
        const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col4  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const int64_t first_row = token * n_expert_used;

    if constexpr (K_FIXED > 0) {
        float w[K_FIXED];
#pragma unroll
        for (int e = 0; e < K_FIXED; ++e) {
            const float we = weights[first_row + e];
            w[e] = HAS_SCALE ? (expert_scale[first_row + e] * we) : we;
        }
        const float4 * base = experts + first_row * n_embd4 + col4;
        float4 e0 = base[0];
        float4 acc = make_float4(e0.x * w[0], e0.y * w[0], e0.z * w[0], e0.w * w[0]);
#pragma unroll
        for (int e = 1; e < K_FIXED; ++e) {
            const float4 v = base[(int64_t) e * n_embd4];
            acc.x = fmaf(v.x, w[e], acc.x);
            acc.y = fmaf(v.y, w[e], acc.y);
            acc.z = fmaf(v.z, w[e], acc.z);
            acc.w = fmaf(v.w, w[e], acc.w);
        }
        dst[token * n_embd4 + col4] = acc;
    } else {
        const float4 * base = experts + first_row * n_embd4 + col4;
        const float w0 = HAS_SCALE ? (expert_scale[first_row] * weights[first_row]) : weights[first_row];
        float4 e0 = base[0];
        float4 acc = make_float4(e0.x * w0, e0.y * w0, e0.z * w0, e0.w * w0);
        for (int e = 1; e < n_expert_used; ++e) {
            const float we = HAS_SCALE ? (expert_scale[first_row + e] * weights[first_row + e]) : weights[first_row + e];
            const float4 v = base[(int64_t) e * n_embd4];
            acc.x = fmaf(v.x, we, acc.x);
            acc.y = fmaf(v.y, we, acc.y);
            acc.z = fmaf(v.z, we, acc.z);
            acc.w = fmaf(v.w, we, acc.w);
        }
        dst[token * n_embd4 + col4] = acc;
    }
}

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    if ((n_embd % 4 == 0) && (((uintptr_t) experts % 16) == 0) && (((uintptr_t) dst % 16) == 0)) {
        const int64_t n_embd4 = n_embd / 4;
        const int threads = (n_tokens <= 8 && n_embd4 >= 128) ? 64 : 256;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        const bool has_scale = (expert_scale != nullptr);
        if (n_expert_used == 8) {
            if (has_scale) {
                moe_weighted_reduction_f32_vec4<8, true><<<blocks, threads, 0, stream>>>(
                    (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
            } else {
                moe_weighted_reduction_f32_vec4<8, false><<<blocks, threads, 0, stream>>>(
                    (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
            }
            return;
        }
        if (has_scale) {
            moe_weighted_reduction_f32_vec4<0, true><<<blocks, threads, 0, stream>>>(
                (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
        } else {
            moe_weighted_reduction_f32_vec4<0, false><<<blocks, threads, 0, stream>>>(
                (const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4, n_expert_used);
        }
        return;
    }

    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
