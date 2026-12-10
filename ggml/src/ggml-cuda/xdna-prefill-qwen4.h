#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#ifdef GGML_HIP_XDNA_PREFILL

// Pure C++ / host-HIP interface (safe to include from both .cu HIP files and .cpp CXX files).

// Implemented in wmma-gfx1151.cu (compiled as HIP device code):
void ggml_cuda_xdna_hip_unpack_dense_bfp_to_f32(
        const uint8_t * d_bfp,
        float * d_out,
        size_t sd1,
        int valid_m,
        int P,
        int NC,
        int NW,
        int CH,
        int YS,
        int split_k,
        int fuse_swiglu,
        float out_scale,
        int col_offset,
        void * hip_stream);

void ggml_cuda_xdna_hip_preproc_sigmul_f32(
        const uint8_t * d_x,
        size_t nb_x1,
        const uint8_t * d_g,
        size_t nb_g1,
        const float * d_rms_w,
        float rms_eps,
        float * d_out_f32,
        int M,
        int K,
        void * hip_stream);

void ggml_cuda_xdna_hip_pack_dense_a_v11(
        const uint8_t * d_x,
        size_t nb_x1,
        int is_bf16,
        int row_offset,
        int valid_m,
        int k_offset,
        int P,
        int KB,
        int CH,
        uint8_t * d_bfp_a,
        void * hip_stream);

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
