#pragma once

#include "common.cuh"

bool ggml_cuda_flash_attn_ext_gfx1151_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
