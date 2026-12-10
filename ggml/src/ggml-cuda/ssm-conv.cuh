#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

bool ggml_cuda_op_ssm_conv_direct_supported(
        const ggml_tensor * transpose_node,
        const ggml_tensor * concat_node,
        const ggml_tensor * last_view_node,
        const ggml_tensor * cell_view_node,
        const ggml_tensor * cpy_node,
        const ggml_tensor * conv_node,
        const ggml_tensor * silu_node);

void ggml_cuda_op_ssm_conv_direct(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * transpose_node,
        const ggml_tensor * concat_node,
        ggml_tensor * cpy_node,
        const ggml_tensor * conv_node,
        ggml_tensor * silu_node);

bool ggml_cuda_op_ssm_conv_replay_supported(
        const ggml_tensor * concat_node,
        const ggml_tensor * tail_node,
        const ggml_tensor * rsh_hist_node,
        const ggml_tensor * hist_dst_node,
        const ggml_tensor * cpy_node,
        const ggml_tensor * transpose_node,
        const ggml_tensor * cont_node,
        const ggml_tensor * conv_node,
        const ggml_tensor * silu_node);

void ggml_cuda_op_ssm_conv_replay(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * concat_node,
        ggml_tensor * cpy_node,
        const ggml_tensor * conv_node,
        ggml_tensor * silu_node,
        ggml_tensor * q_out_node = nullptr,
        ggml_tensor * k_out_node = nullptr,
        float q_eps = 0.0f,
        float q_scale = 1.0f,
        float k_eps = 0.0f,
        float k_scale = 1.0f,
        int q_ch = 0,
        int k_ch = 0);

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
        const ggml_tensor * silu_node);

void ggml_cuda_op_ple_conv_replay(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * concat_node,
        ggml_tensor * cpy_node,
        const ggml_tensor * im2col_node,
        const ggml_tensor * mul_mat_node,
        ggml_tensor * silu_node);
