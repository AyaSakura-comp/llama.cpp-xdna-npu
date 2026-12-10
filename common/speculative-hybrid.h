#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

// Clean-room hybrid prompt-lookup copy + adaptive depth helper for speculative decoding.
// Combines neural draft proposals (MTP / DFlash2 / etc.) with context suffix copies:
//   1. Prefix copy with drafter agreement (copy_agree): propose a full-window context
//      copy only when its leading token(s) match the neural drafter's own proposal.
//   2. Copy tail (copy_tail): when no agreeing prefix copy fired, check if
//      [context, neural_draft] continues a long context match (>= enter_match) and
//      append the continuation up to the verify window limit.
//   3. Resume-after-edit (copy_cursor): when a previous copy broke off due to a local
//      edit (rename, insertion, deletion), resume copying near the break point if the
//      joined tail matches resume_match tokens within resume_reach tokens past the break.
//   4. Optional adaptive neural depth: tracks an EMA of neural-only acceptance to cap
//      neural draft length on low-acceptance regimes without limiting hybrid copies.

struct common_spec_hybrid_config {
    bool    enabled       = false;
    int32_t max_copy      = 31;   // max draft tokens in a fully verified hybrid window (stage 2)
    int32_t probe_copy    = 7;    // stage 0 copy cap before confirmation (7 -> stays in T<=8 swpipe)
    int32_t mid_copy      = 15;   // stage 1 copy cap after >=4 copied tokens land (15 -> T=16)
    int32_t enter_match   = 10;   // min suffix match length to start a new context copy
    int32_t copy_agree    = 1;    // leading tokens that must agree with neural draft (0 = always)
    bool    copy_tail     = true; // append context continuation after neural draft chain
    int32_t resume_match  = 3;    // min match length near a broken copy cursor to resume
    int32_t resume_reach  = 48;   // max token distance past a break to search for resume
    bool    copy_hold     = true; // autoregressive drafters (MTP) stop after copy_agree tokens if prefix copy agrees

    bool    adaptive_depth = false; // shrink neural draft depth when neural EMA acceptance is low
    int32_t adaptive_min   = 1;     // floor for adaptive neural draft depth
};

struct common_spec_hybrid_stats {
    size_t n_prefix_copy   = 0;
    size_t n_prefix_reject = 0; // prefix match found, rejected by copy_agree mismatch
    size_t n_tail_copy     = 0;
    size_t n_resume_copy   = 0;
    size_t n_copy_tokens   = 0; // total tokens supplied by context copy (prefix + tail + resume)
    size_t n_hold_saved    = 0; // MTP draft steps saved via copy_hold
};

class common_spec_suffix_index {
public:
    static constexpr size_t HASH_BITS = 16;
    static constexpr size_t HASH_SIZE = size_t(1) << HASH_BITS;
    static constexpr size_t HASH_MASK = HASH_SIZE - 1;
    static constexpr size_t MAX_CHAIN = 64;

    struct match_result {
        bool                 found      = false;
        size_t               source_end = 0; // index in ctx immediately after matched suffix
        int32_t              match_len  = 0;
        std::vector<int32_t> tokens;
    };

    common_spec_suffix_index() : head_(HASH_SIZE, -1) {}

    void reset() {
        std::fill(head_.begin(), head_.end(), -1);
        prev_.clear();
        mirrored_.clear();
    }

    // Incrementally index new tokens in ctx[0..n). Resets automatically if history changed.
    void sync(const int32_t * ctx, size_t n) {
        if (n < mirrored_.size() ||
            (!mirrored_.empty() && (mirrored_.front() != ctx[0] || mirrored_.back() != ctx[mirrored_.size() - 1]))) {
            reset();
        }
        const size_t old_n = mirrored_.size();
        if (n == old_n) {
            return;
        }
        mirrored_.insert(mirrored_.end(), ctx + old_n, ctx + n);
        prev_.resize(n + 1, -1);

        const size_t start_end = std::max<size_t>(3, old_n + 1);
        for (size_t end = start_end; end <= n; ++end) {
            const uint32_t h = hash3(ctx[end - 3], ctx[end - 2], ctx[end - 1]);
            prev_[end] = head_[h];
            head_[h]   = static_cast<int32_t>(end);
        }
    }

    // Find the best (longest, tie-broken by most recent) match of the suffix of
    // joined = [ctx[0..ctx_len), extra[0..extra_len)) inside ctx[0..ctx_len) with
    // match length >= min_match and continuation starting strictly inside ctx (p < ctx_len).
    match_result find_suffix(
            const int32_t * ctx,
            size_t          ctx_len,
            const int32_t * extra,
            size_t          extra_len,
            int32_t         min_match,
            int32_t         max_copy) const {
        match_result res;
        if (max_copy <= 0 || ctx_len < 3) {
            return res;
        }
        const size_t n_total = ctx_len + extra_len;
        const size_t req     = static_cast<size_t>(std::max<int32_t>(3, min_match));
        if (n_total < req) {
            return res;
        }

        auto at_joined = [&](size_t idx) -> int32_t {
            return idx < ctx_len ? ctx[idx] : extra[idx - ctx_len];
        };

        const uint32_t h = hash3(at_joined(n_total - 3), at_joined(n_total - 2), at_joined(n_total - 1));
        int32_t p = head_[h];

        int32_t best_len = 0;
        size_t  best_end = 0;
        size_t  steps    = 0;

        while (p >= 3 && steps < MAX_CHAIN) {
            const size_t pu = static_cast<size_t>(p);
            p = (pu < prev_.size()) ? prev_[pu] : -1;
            ++steps;

            // Need at least one continuation token inside ctx
            if (pu >= ctx_len || pu < req) {
                continue;
            }
            // Verify the 3-gram itself first (cheap rejection of hash collisions)
            if (ctx[pu - 1] != at_joined(n_total - 1) ||
                ctx[pu - 2] != at_joined(n_total - 2) ||
                ctx[pu - 3] != at_joined(n_total - 3)) {
                continue;
            }

            size_t mlen = 3;
            const size_t max_back = std::min<size_t>({ pu, n_total, size_t(64) });
            while (mlen < max_back && ctx[pu - 1 - mlen] == at_joined(n_total - 1 - mlen)) {
                ++mlen;
            }
            if (mlen >= req && static_cast<int32_t>(mlen) > best_len) {
                best_len = static_cast<int32_t>(mlen);
                best_end = pu;
                if (best_len >= 64) {
                    break; // saturated cap at most recent 64-token match
                }
            }
        }

        if (best_len >= static_cast<int32_t>(req)) {
            res.found      = true;
            res.source_end = best_end;
            res.match_len  = best_len;
            const size_t avail = std::min<size_t>(ctx_len - best_end, static_cast<size_t>(max_copy));
            res.tokens.assign(ctx + best_end, ctx + best_end + avail);
        }
        return res;
    }

private:
    static uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b185ebca87ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xc2b2ae3d27d4eb4fULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667b19e3779f9ULL;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return static_cast<uint32_t>(h & HASH_MASK);
    }

    std::vector<int32_t> head_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> mirrored_;
};

struct common_spec_hybrid_seq {
    common_spec_suffix_index               index;
    std::optional<std::pair<size_t, size_t>> copy_cursor; // {src, dst} in ctx

    // Per-step working state between prepare_prefix() and finalize()
    common_spec_suffix_index::match_result pending_prefix;
    std::vector<int32_t>                   ctx_buf;
    bool                                   last_was_copy    = false;
    int32_t                                last_neural_n    = 0;
    int32_t                                last_copy_start  = 0;
    int32_t                                last_copy_len    = 0;
    bool                                   cursor_confirmed = false; // true once >=2 copied tokens landed
    int32_t                                copy_stage       = 0;     // 0=probe(7), 1=mid(15), 2=max(max_copy)
    int32_t                                copy_miss_streak = 0;

    // Adaptive depth EMA state (updated only on pure neural rounds)
    float ema_acc_rate = 0.75f; // smoothed fraction of neural drafts accepted (or p1 proxy)
    float ema_acc_len  = 2.50f; // smoothed accepted token count on neural rounds

    void reset() {
        index.reset();
        copy_cursor.reset();
        pending_prefix   = {};
        ctx_buf.clear();
        last_was_copy    = false;
        last_neural_n    = 0;
        last_copy_start  = 0;
        last_copy_len    = 0;
        cursor_confirmed = false;
        copy_stage       = 0;
        copy_miss_streak = 0;
        ema_acc_rate     = 0.75f;
        ema_acc_len      = 2.50f;
    }
};

class common_spec_hybrid_state {
public:
    common_spec_hybrid_config           cfg;
    common_spec_hybrid_stats            stats;
    std::vector<common_spec_hybrid_seq> seqs;

    void init(const common_spec_hybrid_config & config, size_t n_seq) {
        cfg = config;
        stats = {};
        seqs.clear();
        seqs.resize(n_seq);
    }

    void begin(size_t seq_id) {
        if (seq_id < seqs.size()) {
            seqs[seq_id].reset();
        }
    }

    // Build ctx = [*prompt, id_last], sync suffix index, and probe for a prefix copy
    // before running the neural drafter. Returns pointer to pending prefix tokens (may be empty).
    const std::vector<int32_t> & prepare_prefix(
            size_t                       seq_id,
            const std::vector<int32_t> & prompt,
            int32_t                      id_last,
            int32_t                      slot_n_max) {
        auto & st = seqs[seq_id];
        st.pending_prefix = {};

        st.ctx_buf.clear();
        st.ctx_buf.reserve(prompt.size() + 1);
        st.ctx_buf.insert(st.ctx_buf.end(), prompt.begin(), prompt.end());
        st.ctx_buf.push_back(id_last);

        st.index.sync(st.ctx_buf.data(), st.ctx_buf.size());

        const int32_t raw_max      = current_copy_cap(st);
        const int32_t eff_max_copy = slot_n_max > 0 ? std::min(raw_max, slot_n_max) : raw_max;
        if (cfg.enabled && eff_max_copy > 0) {
            st.pending_prefix = st.index.find_suffix(
                st.ctx_buf.data(), st.ctx_buf.size(),
                nullptr, 0,
                cfg.enter_match, eff_max_copy);
        }
        return st.pending_prefix.tokens;
    }

    // Check if an autoregressive drafter (e.g. MTP) can stop early after `cur_draft`
    // because prefix copy already agrees on the required leading tokens and offers
    // at least as many tokens as the neural drafter would produce.
    bool should_hold_stop(size_t seq_id, const std::vector<int32_t> & cur_draft, int32_t neural_n_max) const {
        if (!cfg.enabled || !cfg.copy_hold || seq_id >= seqs.size()) {
            return false;
        }
        const auto & st   = seqs[seq_id];
        const auto & pref = st.pending_prefix;
        if (!pref.found || pref.tokens.empty() || cur_draft.empty()) {
            return false;
        }
        if (pref.tokens.size() < static_cast<size_t>(std::max<int32_t>(1, neural_n_max))) {
            return false;
        }
        // Require 2 agreeing tokens to enter an unconfirmed prefix copy (avoids 1-token coincidences
        // replacing a 3-token MTP draft), and 1 agreeing token once copy stream is confirmed.
        const int32_t req_agree = st.cursor_confirmed
            ? std::max<int32_t>(1, cfg.copy_agree)
            : std::max<int32_t>(cfg.copy_agree, std::min<int32_t>(2, neural_n_max));
        const size_t need = static_cast<size_t>(req_agree);
        if (cur_draft.size() < need || pref.tokens.size() < need) {
            return false;
        }
        for (size_t i = 0; i < need; ++i) {
            if (cur_draft[i] != pref.tokens[i]) {
                return false;
            }
        }
        return true;
    }

    // Effective neural draft cap for seq_id (if adaptive_depth is enabled).
    int32_t adaptive_neural_cap(size_t seq_id, int32_t base_n_max) const {
        if (!cfg.adaptive_depth || seq_id >= seqs.size() || base_n_max <= cfg.adaptive_min) {
            return base_n_max;
        }
        const auto & st = seqs[seq_id];
        // Map smoothed accepted count to a tight budget: ceil(ema_acc_len + 1), clamped to [adaptive_min, base_n_max]
        int32_t cap = static_cast<int32_t>(st.ema_acc_len + 1.25f);
        return std::clamp(cap, cfg.adaptive_min, base_n_max);
    }

    // Finalize the draft for seq_id given the neural drafter's output in `draft`.
    // Returns true if `draft` was replaced or extended by context copy (caller should clear result_q).
    bool finalize(
            size_t                 seq_id,
            std::vector<int32_t> & draft,
            int32_t                slot_n_max,
            bool                   stopped_by_hold = false) {
        auto & st = seqs[seq_id];
        st.last_was_copy   = false;
        st.last_neural_n   = static_cast<int32_t>(draft.size());
        st.last_copy_start = 0;
        st.last_copy_len   = 0;

        if (!cfg.enabled) {
            return false;
        }

        const int32_t raw_max      = current_copy_cap(st);
        const int32_t eff_max_copy = slot_n_max > 0 ? std::min(raw_max, slot_n_max) : raw_max;
        if (eff_max_copy <= 0) {
            return false;
        }

        const int32_t * ctx     = st.ctx_buf.data();
        const size_t    ctx_len = st.ctx_buf.size();

        // Rule 1: Prefix copy with drafter agreement (copy_agree).
        if (st.pending_prefix.found && !st.pending_prefix.tokens.empty()) {
            const auto & ptoks = st.pending_prefix.tokens;
            bool agrees = true;
            if (cfg.copy_agree > 0) {
                const int32_t req_agree = st.cursor_confirmed
                    ? cfg.copy_agree
                    : std::max<int32_t>(cfg.copy_agree, std::min<int32_t>(2, static_cast<int32_t>(draft.size())));
                const size_t n_chk = std::min<size_t>({ static_cast<size_t>(req_agree), draft.size(), ptoks.size() });
                if (n_chk == 0) {
                    agrees = false;
                } else {
                    for (size_t i = 0; i < n_chk; ++i) {
                        if (draft[i] != ptoks[i]) {
                            agrees = false;
                            break;
                        }
                    }
                }
            }
            if (agrees && (stopped_by_hold || ptoks.size() >= draft.size())) {
                const size_t take = std::min<size_t>(ptoks.size(), static_cast<size_t>(eff_max_copy));
                draft.assign(ptoks.begin(), ptoks.begin() + take);
                st.copy_cursor     = { st.pending_prefix.source_end, ctx_len };
                st.last_was_copy   = true;
                st.last_copy_start = 0;
                st.last_copy_len   = static_cast<int32_t>(take);
                stats.n_prefix_copy++;
                stats.n_copy_tokens += take;
                return true;
            }
            if (!agrees) {
                stats.n_prefix_reject++;
            }
        }

        // Rule 2 & Rule 3: Copy tail and resume-after-edit past neural drafts.
        if (!cfg.copy_tail || draft.empty()) {
            return false;
        }

        const int32_t first = static_cast<int32_t>(draft.size());
        if (eff_max_copy <= first) {
            return false;
        }
        const int32_t room = eff_max_copy - first;

        // Rule 2: Joined [ctx, draft] continues a context match >= enter_match.
        auto tail_match = st.index.find_suffix(
            ctx, ctx_len,
            draft.data(), draft.size(),
            cfg.enter_match, room);

        if (tail_match.found && !tail_match.tokens.empty()) {
            const size_t at = tail_match.source_end;
            if (at >= draft.size()) {
                st.copy_cursor = { at - draft.size(), ctx_len };
            } else {
                st.copy_cursor.reset();
                st.cursor_confirmed = false;
            }
            draft.insert(draft.end(), tail_match.tokens.begin(), tail_match.tokens.end());
            st.last_was_copy   = true;
            st.last_copy_start = first;
            st.last_copy_len   = static_cast<int32_t>(tail_match.tokens.size());
            stats.n_tail_copy++;
            stats.n_copy_tokens += tail_match.tokens.size();
            return true;
        }

        // Rule 3: Resume a confirmed broken copy_cursor near where its source diverged.
        if (st.cursor_confirmed) {
            auto resumed_at = find_resumed(st, draft);
            if (resumed_at.has_value()) {
                const size_t at    = *resumed_at;
                const size_t avail = std::min<size_t>(ctx_len - at, static_cast<size_t>(room));
                if (avail > 0) {
                    if (at >= draft.size()) {
                        st.copy_cursor = { at - draft.size(), ctx_len };
                    } else {
                        st.copy_cursor.reset();
                        st.cursor_confirmed = false;
                    }
                    draft.insert(draft.end(), ctx + at, ctx + at + avail);
                    st.last_was_copy   = true;
                    st.last_copy_start = first;
                    st.last_copy_len   = static_cast<int32_t>(avail);
                    stats.n_resume_copy++;
                    stats.n_copy_tokens += avail;
                    return true;
                }
            }
        }

        return false;
    }

    // Update copy confirmation / width ramp and adaptive depth statistics after verification.
    void on_accept(size_t seq_id, uint16_t n_accepted) {
        if (seq_id >= seqs.size()) {
            return;
        }
        auto & st = seqs[seq_id];
        if (st.last_was_copy) {
            const int32_t copied_acc = (static_cast<int32_t>(n_accepted) > st.last_copy_start)
                ? (static_cast<int32_t>(n_accepted) - st.last_copy_start)
                : 0;
            if (copied_acc >= 2) {
                st.cursor_confirmed = true;
                st.copy_miss_streak = 0;
                if (copied_acc >= 12 || (st.copy_stage >= 1 && st.last_copy_len >= 12 && copied_acc >= st.last_copy_len)) {
                    st.copy_stage = 2;
                } else if (copied_acc >= 4 || (st.last_copy_len > 0 && copied_acc >= st.last_copy_len)) {
                    st.copy_stage = std::max(st.copy_stage, 1);
                }
            } else {
                // Copy missed: immediately clear an unconfirmed cursor (prevents false resume loops),
                // or allow up to 2 consecutive misses on a previously confirmed copy (for rename edits).
                st.copy_stage = 0;
                if (!st.cursor_confirmed) {
                    st.copy_cursor.reset();
                    st.copy_miss_streak = 0;
                } else {
                    st.copy_miss_streak++;
                    if (st.copy_miss_streak >= 2) {
                        st.copy_cursor.reset();
                        st.cursor_confirmed = false;
                        st.copy_miss_streak = 0;
                    }
                }
            }
            return; // do not let copy bursts distort neural acceptance EMA
        }
        if (st.last_neural_n <= 0) {
            return;
        }
        constexpr float alpha = 0.25f;
        const float rate = static_cast<float>(std::min<int32_t>(n_accepted, st.last_neural_n)) /
                           static_cast<float>(st.last_neural_n);
        st.ema_acc_rate = (1.0f - alpha) * st.ema_acc_rate + alpha * rate;
        st.ema_acc_len  = (1.0f - alpha) * st.ema_acc_len  + alpha * static_cast<float>(n_accepted);
    }

private:
    int32_t current_copy_cap(const common_spec_hybrid_seq & st) const {
        if (st.copy_stage >= 2) {
            return cfg.max_copy;
        }
        if (st.copy_stage == 1) {
            return std::min(cfg.max_copy, cfg.mid_copy);
        }
        return std::min(cfg.max_copy, cfg.probe_copy);
    }

    std::optional<size_t> find_resumed(const common_spec_hybrid_seq & st, const std::vector<int32_t> & drafts) const {
        if (!st.copy_cursor.has_value()) {
            return std::nullopt;
        }
        const size_t src     = st.copy_cursor->first;
        const size_t dst     = st.copy_cursor->second;
        const auto & ctx     = st.ctx_buf;
        const size_t ctx_len = ctx.size();
        const size_t n_total = ctx_len + drafts.size();
        const size_t r_match = static_cast<size_t>(std::max<int32_t>(1, cfg.resume_match));
        const size_t r_reach = static_cast<size_t>(std::max<int32_t>(1, cfg.resume_reach));

        if (dst > ctx_len || src >= dst || n_total < r_match + 1) {
            return std::nullopt;
        }

        size_t i = 0;
        while (dst + i < ctx_len && src + i < dst && ctx[src + i] == ctx[dst + i]) {
            ++i;
        }
        const size_t broke = src + i;
        if (ctx_len - (dst + i) > r_reach) {
            return std::nullopt;
        }

        auto at_joined = [&](size_t idx) -> int32_t {
            return idx < ctx_len ? ctx[idx] : drafts[idx - ctx_len];
        };

        const size_t beg  = std::max<size_t>(broke, r_match + 1) - 1;
        const size_t last = std::min<size_t>(broke + r_reach, dst > 0 ? dst - 1 : 0);
        for (size_t end = beg; end <= last; ++end) {
            if (end < r_match || end >= ctx_len) {
                continue;
            }
            size_t k = 0;
            while (k < r_match && ctx[end - 1 - k] == at_joined(n_total - 1 - k)) {
                ++k;
            }
            if (k == r_match) {
                return end;
            }
        }
        return std::nullopt;
    }
};
