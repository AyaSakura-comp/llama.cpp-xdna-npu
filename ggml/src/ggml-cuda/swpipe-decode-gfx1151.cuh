#pragma once

#include "common.cuh"

// Returns true when RDNA 3.5 (gfx1151) software-pipelined decode kernels are enabled.
// Set LLAMA_DISABLE_GFX1151_SWPIPE=1 for instant zero-rebuild A/B fallback.
bool ggml_cuda_gfx1151_swpipe_enabled();

// Dense quantized decode matmul (M = 1..8) with RDNA 3.5 Wave32 LDS Q8_1 caching,
// 2-stage register software pipelining (__builtin_amdgcn_sched_barrier), and
// non-temporal streaming loads (slc dlc) on large matrices (>= 4 MiB) to preserve
// 32 MiB MALL & 2 MiB GL2 cache residency.
// Supports GGML_TYPE_Q8_0, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4,
// GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL, GGML_TYPE_F32, and GGML_TYPE_BF16,
// optional epilogue scale, optional pre-matmul sigmoid(gate) multiplication,
// and optional pre-matmul SiLU (for K=256 inline HC up-projection).
bool ggml_cuda_gfx1151_swpipe_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale = 1.0f,
        const ggml_tensor * sigmoid_gate = nullptr,
        bool apply_silu = false);

// Per-graph y_q8_1 reuse cache lifecycle hooks (called by ggml-cuda.cu graph evaluator).
void ggml_cuda_gfx1151_swpipe_ycache_invalidate(ggml_backend_cuda_context & ctx);
uint64_t ggml_cuda_gfx1151_swpipe_ycache_gen(ggml_backend_cuda_context & ctx);
void ggml_cuda_gfx1151_swpipe_ycache_on_write(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

// Fused GDN decay gate: dst = ssm_a * softplus(alpha + dt_bias).
bool ggml_cuda_gfx1151_swpipe_gdn_decay_gate(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * alpha,
        const ggml_tensor * dt_bias,
        const ggml_tensor * ssm_a,
        ggml_tensor * dst);

// Fused Shared-Expert scalar gate + scale + residual add:
// dst = moe_out + shexp_out * sigmoid(dot(gate_w, x))  for gate_w [K, 1], x [K, T].
bool ggml_cuda_gfx1151_swpipe_shexp_gate_mul_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_w,
        const ggml_tensor * x,
        const ggml_tensor * shexp_out,
        const ggml_tensor * moe_out,
        ggml_tensor * dst);

// Fused RMSNorm * weight + inline Q8_1 quantization directly into the per-context y_q8_1 cache
// when followed immediately by a quantized swpipe MUL_MAT (e.g. hc_*_norm -> hc_*_down_inject).
bool ggml_cuda_gfx1151_swpipe_rms_norm_mul_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rms_node,
        ggml_tensor * mul_node,
        int32_t next_k,
        int32_t next_t);

// Fused DSV4_HC_POST (hc=4, identity comb) + RMSNorm * weight + inline Q8_1 quantization directly
// into ycache for Decode (T = 1..8, n_embd = 2048). Eliminates 80 HC_POST launches/step!
bool ggml_cuda_gfx1151_swpipe_dsv4_hc_post_rms_norm_q8_1(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst_post,
        const ggml_tensor * rms_node,
        const ggml_tensor * w_norm,
        ggml_tensor * dst_norm,
        const ggml_tensor * gate_scale_in,
        const ggml_tensor * gate_scale_out);

// Sparse-row quantized decode matmul (GGML_OP_MUL_MAT_ROWS, e.g. MTP FlashHead Stage 2):
// resolves MXFP4/Q4 decode shadow weights and uses NT SW-pipelined 4-wave GEMV over row_ids.
bool ggml_cuda_gfx1151_swpipe_mul_mat_rows(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst);

// Fused Hyper-Connection Up-Projection + Gated Stream Mix for decode (T = 1..8):
//   [UNARY(SILU) ->] MUL_MAT(w_up [256, 4*n_embd], lo [256, T]) -> RESHAPE -> DSV4_HC_PRE
// Supports Q8_0, Q4_0, MXFP4, IQ4_NL with register-resident inline q8_1 + dp4a.
bool ggml_cuda_gfx1151_swpipe_hc_up_pre_gated(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * lo_in,
        const ggml_tensor * xn_3d,
        ggml_tensor * dst,
        float scale,
        bool apply_silu_in);

// Fused dual-projection Dense Gate + Up + SwiGLU decode kernel (M = 1..8)
// for shared experts (Q8_0 / Q5_K).
bool ggml_cuda_gfx1151_swpipe_mul_mat_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Full 20-node (or 4-node) Fused SW-Pipelined MoE Decode Engine (T = 1..8):
//   1. Fused src1 -> Q8_1 quantization + GPU Active-Expert Deduplication Table (U <= 8*T)
//      with pre-multiplied router_weight * expert_scale and Hot-Expert priority ordering.
//   2. 16-step flattened 2-stage Register-Double-Buffered Gate + Up + SwiGLU + In-Register
//      Q8_1 Quantizer (eliminating separate quantize_row_q8_1 launch & F32 intermediate),
//      using a Contiguous Interleaved [Gate_row | Up_row] Hot-Expert MALL Arena (temporal)
//      for top structural experts and slc/dlc non-temporal streaming loads for cold tail experts,
//      plus tail L2 prefetch of active Down expert headers.
//   3. Cross-Expert 2-stage Register-Double-Buffered Down + Router Scale + Reduction
//      with all active glu_q8_1 vectors cached in LDS.
bool ggml_cuda_gfx1151_swpipe_moe_glu_down(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * glu,
        const ggml_tensor * w_down,
        ggml_tensor * down,
        const ggml_tensor * weights = nullptr,
        const ggml_tensor * expert_scale = nullptr,
        ggml_tensor * dst_reduced = nullptr);

// Standalone 3-node Fused MoE Gate + Up + SwiGLU (T = 1..8) when Down is not fused
// (e.g. test-backend-ops or custom MoE graphs).
bool ggml_cuda_gfx1151_swpipe_moe_gate_up_swiglu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_up,
        const ggml_tensor * w_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * glu);
