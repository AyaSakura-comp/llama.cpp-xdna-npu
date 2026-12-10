#pragma once

#include "common.cuh"

bool ggml_cuda_gfx1151_wmma_enabled();

// Safe 2-entry LRU padded-FP16 activation cache hooks (invalidated on graph start or overlapping tensor write)
void     ggml_cuda_gfx1151_wmma_x16cache_invalidate(ggml_backend_cuda_context & ctx);
uint64_t ggml_cuda_gfx1151_wmma_x16cache_gen(ggml_backend_cuda_context & ctx);
void     ggml_cuda_gfx1151_wmma_x16cache_on_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// Returns true if handled on RDNA 3.5 WMMA (Q8_0, Q5_K, BF16, F32 dense matmuls for prefill M >= 64).
// Optional rms_norm_w + rms_norm_eps + rms_head_dim fuses per-head RMSNorm * w_norm * sigmoid(gate) -> X16.
bool ggml_cuda_gfx1151_wmma_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale = 1.0f,
        const ggml_tensor * sigmoid_gate = nullptr,
        const ggml_tensor * rms_norm_w = nullptr,
        float rms_norm_eps = 0.0f,
        int rms_head_dim = 0);

// Fused dual-projection SwiGLU: dst = silu(gate @ x) * (up @ x) for dense Q8_0 / Q5_K weights (M >= 64).
bool ggml_cuda_gfx1151_wmma_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Stream-sharded Hyper-Connection pre-mix fusion (M >= 32):
//   lo = apply_silu ? silu(lo_in) : lo_in       [n_lo, M]
//   gate = w_up @ lo                            [n_embd * 4, M] (kept in WMMA registers, never written to DRAM)
//   dst[e, m] = scale * sum_{c=0..3} xn[e, c, m] * sigmoid(gate[e + c*n_embd, m])
bool ggml_cuda_gfx1151_wmma_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        bool apply_silu_in);

// MALL-tiled Hyper-Connection Mega-Block Fusion (Prefill M >= 128, hc = 4):
// Fuses the 14-node sublayer boundary:
//   SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL(w_norm) -> RESHAPE -> RESHAPE ->
//   MUL_MAT(w_down_inject) -> SCALE -> VIEW(lo) -> SILU -> MUL_MAT(w_up) -> RESHAPE -> DSV4_HC_PRE
// Keeps normalized xn in a strip-tiled FP16 buffer resident in the 32 MiB MALL,
// eliminating 134 MB F32 write + 2x 134 MB F32 DRAM reads per HC boundary.
bool ggml_cuda_gfx1151_hc_mega_block(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst_post,
        const ggml_tensor * rms_node,
        const ggml_tensor * w_norm,
        const ggml_tensor * w_down_inject,
        ggml_tensor * dst_lo_inject,
        float down_scale,
        const ggml_tensor * w_up,
        ggml_tensor * dst_mixed,
        float pre_scale,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out);

// RDNA 3.5 FP16-WMMA Grouped-MoE Fused Pipeline (Gate+Up+SwiGLU -> FP16 MALL -> Down -> BF16/F32 Reduce)
// Handles Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 for Prefill (ne12 >= 128).
bool ggml_cuda_gfx1151_wmma_moe_glu_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * glu,
        const ggml_tensor * src0_down,
        ggml_tensor * dst_down,
        const ggml_tensor * moe_weights = nullptr,
        const ggml_tensor * moe_expert_scale = nullptr,
        ggml_tensor * dst_reduced = nullptr);

// Prefill Shared-Expert Gate+Mul+Add Fusion (T > 8):
//   dst = moe_out + sigmoid(gate_w @ x) * shexp_out
// Reads x from the 2-entry LRU MALL X16 cache when present (falling back to F32 x), eliminating
// mul_mat_vec_f + sigmoid + k_bin_bcast<mul> + 67 MB intermediate DRAM write/read of k_bin_bcast<add>.
bool ggml_cuda_gfx1151_wmma_shexp_gate_mul_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * shexp_out,
        const ggml_tensor * moe_out,
        ggml_tensor * dst);
