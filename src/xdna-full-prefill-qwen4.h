#pragma once

#include <cstddef>
#include <cstdint>

struct llama_context;
struct llama_ubatch;
struct llama_memory_i;
class llama_memory_context_i;
struct llama_model;
struct llama_cparams;

#ifdef GGML_HIP_XDNA_PREFILL

// Check whether full-trunk 40-layer pure-NPU prefill is enabled & eligible for this context/batch.
bool llama_xdna_full_prefill_is_enabled(const llama_model & model, const llama_cparams & cparams);

// Minimum token count to enter full-trunk pure-NPU prefill (env LLAMA_XDNA_FULL_PREFILL_MIN_M, default 512).
uint32_t llama_xdna_full_prefill_min_m();

// Max single-shot ubatch size for full-trunk pure-NPU prefill (env LLAMA_XDNA_FULL_PREFILL_MAX_UBATCH, default 21504).
uint32_t llama_xdna_full_prefill_max_ubatch();

// Execute ALL 40 trunk layers of Qwen4-35B-A3B 100% on AMD XDNA2 NPU + Zen 5 16T AVX-512 (ZERO GPU shaders!),
// writing back KV cache, QSA Indexer raw+pooled cache, GDN r_l/s_l/p_l states, h_nextn, and logits via SDMA.
// Returns true on success; returns false ONLY before mutating any persistent cache if unsupported (caller falls back).
bool llama_xdna_full_prefill_run(
        llama_context & lctx,
        const llama_ubatch & ubatch,
        llama_memory_context_i * mctx,
        int32_t n_outputs,
        int64_t n_outputs_prev,
        int64_t n_tokens_prev,
        bool write_h_nextn,
        bool & out_extract_all_idxs);

// MTP drafter catch-up over a prompt (qwen4exp blk.40, LLAMA_CONTEXT_TYPE_MTP, no outputs): only the KV and indexer
// caches of the block are produced, so it runs eh_proj, the attention HC mix and the K/V/indexer-K projection on the
// NPU and writes the caches. is_enabled checks everything run needs, so run fails only on an NPU error.
// state_rows: the tokens carry h_nextn rows of ctx_state_src (else host state rows of width n_embd_state).
bool llama_xdna_mtp_prefill_is_enabled(const llama_model & model, const llama_cparams & cparams, const llama_memory_i * mem,
                                       bool state_rows, size_t n_embd_state);

bool llama_xdna_mtp_prefill_run(
        llama_context & lctx,
        const llama_ubatch & ubatch,
        llama_memory_context_i * mctx);

// Debug (LLAMA_XDNA_MTP_DUMP=prefix): write the MTP block's K, V and indexer caches to prefix.<n>.bin after a big batch.
void llama_xdna_mtp_dump_cache(const llama_model & model, const llama_memory_i * mem, uint32_t n_tokens);

#endif // GGML_HIP_XDNA_PREFILL
