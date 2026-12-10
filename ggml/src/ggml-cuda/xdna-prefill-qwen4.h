#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#ifdef GGML_HIP_XDNA_PREFILL

// Pure-NPU Prefill interface (ZERO GPU HIP shaders! All prefill compute runs on AMD XDNA2 NPU
// with 100% Zen 5 AVX-512 NT-store CPU host glue; RDNA 3.5 GPU is strictly reserved for Decode M <= 32).

// Implemented in xdna-prefill-qwen4.cpp (compiled as host C++ with AVX-512 + OpenMP + XRT):
bool ggml_cuda_xdna_prefill_enabled();
int  ggml_cuda_xdna_prefill_min_m();

bool ggml_cuda_xdna_prefill_moe_glu_down(
        void * hip_stream,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * glu,
        const ggml_tensor * src0_down,
        ggml_tensor * dst_down,
        const ggml_tensor * moe_weights,
        const ggml_tensor * moe_expert_scale,
        ggml_tensor * dst_reduced);

bool ggml_cuda_xdna_prefill_mul_mat(
        void * hip_stream,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        float out_scale,
        const ggml_tensor * sigmoid_gate,
        const ggml_tensor * rms_norm_w,
        float rms_norm_eps,
        int rms_head_dim);

bool ggml_cuda_xdna_prefill_mul_mat_swiglu(
        void * hip_stream,
        const ggml_tensor * src0_up,
        const ggml_tensor * src0_gate,
        const ggml_tensor * src1,
        ggml_tensor * dst);

#endif // GGML_HIP_XDNA_PREFILL
