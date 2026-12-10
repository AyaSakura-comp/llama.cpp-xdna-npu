#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// Fused DSV4_HC_POST (identity comb, hc=4) + grouped per-stream RMS_NORM * gamma:
// Eliminates writing and immediately re-reading the 134 MB [n_embd, 4, M] residual stream from DRAM!
bool ggml_cuda_op_dsv4_hc_post_rms_norm(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst_post,
        const ggml_tensor * rms_node,
        const ggml_tensor * w_norm,
        ggml_tensor * dst_norm,
        const ggml_tensor * gate_scale_in = nullptr,
        const ggml_tensor * gate_scale_out = nullptr);
