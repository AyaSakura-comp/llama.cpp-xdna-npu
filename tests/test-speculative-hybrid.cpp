#include "speculative-hybrid.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

static void expect_vec(const std::vector<int32_t> & got, const std::vector<int32_t> & want, const char * name) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got len=%zu [", name, got.size());
        for (size_t i = 0; i < got.size(); ++i) {
            std::fprintf(stderr, "%s%d", i ? "," : "", got[i]);
        }
        std::fprintf(stderr, "] want len=%zu [", want.size());
        for (size_t i = 0; i < want.size(); ++i) {
            std::fprintf(stderr, "%s%d", i ? "," : "", want[i]);
        }
        std::fprintf(stderr, "]\n");
        std::abort();
    }
}

int main() {
    // 1. Prefix copy requires drafter agreement (2 tokens on unconfirmed entry, 1 once confirmed) + probe ramp
    {
        common_spec_hybrid_config cfg;
        cfg.enabled     = true;
        cfg.max_copy    = 15;
        cfg.probe_copy  = 7;
        cfg.enter_match = 4;
        cfg.copy_agree  = 1;
        cfg.copy_tail   = false;

        common_spec_hybrid_state hs;
        hs.init(cfg, 1);

        const std::vector<int32_t> prompt = { 100, 101, 102, 103, 20, 21, 22, 23, 24, 100, 101, 102 };
        hs.prepare_prefix(0, prompt, 103, 15);

        std::vector<int32_t> d1 = { 10, 11, 12 };
        CHECK(!hs.should_hold_stop(0, { 10 }, 3));
        CHECK(!hs.finalize(0, d1, 15));
        expect_vec(d1, { 10, 11, 12 }, "prefix_disagree");

        // Unconfirmed entry requires 2 agreeing tokens and caps at probe_copy=7
        hs.prepare_prefix(0, prompt, 103, 15);
        CHECK(!hs.should_hold_stop(0, { 20 }, 3));
        CHECK(hs.should_hold_stop(0, { 20, 21 }, 3));
        std::vector<int32_t> d2 = { 20, 21 };
        CHECK(hs.finalize(0, d2, 15, /*stopped_by_hold=*/true));
        expect_vec(d2, { 20, 21, 22, 23, 24, 100, 101 }, "prefix_agree_probe");
        CHECK(hs.seqs[0].copy_cursor.has_value());
        CHECK(hs.seqs[0].copy_cursor->first == 4 && hs.seqs[0].copy_cursor->second == 13);

        // Once >=4 copied tokens are accepted, copy_stage=1 unlocks mid_copy=15 and 1-token hold
        hs.on_accept(0, 5);
        CHECK(hs.seqs[0].cursor_confirmed && hs.seqs[0].copy_stage == 1);
        hs.prepare_prefix(0, prompt, 103, 15);
        CHECK(hs.should_hold_stop(0, { 20 }, 3));
        std::vector<int32_t> d3 = { 20 };
        CHECK(hs.finalize(0, d3, 15, /*stopped_by_hold=*/true));
        expect_vec(d3, { 20, 21, 22, 23, 24, 100, 101, 102, 103 }, "prefix_agree_full");

        // Once >=12 copied tokens land, copy_stage=2 unlocks full max_copy (e.g. 23)
        hs.seqs[0].last_was_copy   = true;
        hs.seqs[0].last_copy_start = 0;
        hs.seqs[0].last_copy_len   = 15;
        hs.on_accept(0, 14);
        CHECK(hs.seqs[0].copy_stage == 2);
    }

    // 2. Copy tail appends continuation and clears unconfirmed cursor on rejection
    {
        common_spec_hybrid_config cfg;
        cfg.enabled     = true;
        cfg.max_copy    = 15;
        cfg.probe_copy  = 15;
        cfg.enter_match = 4;
        cfg.copy_agree  = 1;
        cfg.copy_tail   = true;

        common_spec_hybrid_state hs;
        hs.init(cfg, 1);

        const std::vector<int32_t> prompt = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 40, 1 };
        hs.prepare_prefix(0, prompt, 2, 15);
        std::vector<int32_t> d1 = { 3, 4, 5 };
        CHECK(hs.finalize(0, d1, 15));
        expect_vec(d1, { 3, 4, 5, 6, 7, 8, 9, 40, 1, 2 }, "copy_tail_hit");

        // Rejected unconfirmed tail clears copy_cursor so false resumes never trigger
        hs.on_accept(0, 3);
        CHECK(!hs.seqs[0].copy_cursor.has_value());
        CHECK(!hs.seqs[0].cursor_confirmed);

        hs.prepare_prefix(0, prompt, 2, 15);
        std::vector<int32_t> d2 = { 3, 4, 50 };
        CHECK(!hs.finalize(0, d2, 15));
        expect_vec(d2, { 3, 4, 50 }, "copy_tail_miss");
    }

    // 3. Confirmed copy cursor resumes past a renamed token within resume_reach
    {
        common_spec_hybrid_config cfg;
        cfg.enabled      = true;
        cfg.max_copy     = 15;
        cfg.probe_copy   = 15;
        cfg.enter_match  = 8;
        cfg.copy_agree   = 1;
        cfg.copy_tail    = true;
        cfg.resume_match = 3;
        cfg.resume_reach = 48;

        common_spec_hybrid_state hs;
        hs.init(cfg, 1);

        const std::vector<int32_t> prompt = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4 };
        hs.prepare_prefix(0, prompt, 99, 15);
        hs.seqs[0].copy_cursor      = { 0, 12 };
        hs.seqs[0].cursor_confirmed = true;
        hs.seqs[0].copy_stage       = 2;

        std::vector<int32_t> d1 = { 6, 7, 8 };
        CHECK(hs.finalize(0, d1, 15));
        expect_vec(d1, { 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 99 }, "resume_hit");
        CHECK(hs.stats.n_resume_copy == 1);

        hs.prepare_prefix(0, prompt, 99, 15);
        hs.seqs[0].copy_cursor      = { 0, 12 };
        hs.seqs[0].cursor_confirmed = true;
        std::vector<int32_t> d2 = { 6, 7, 70 };
        CHECK(!hs.finalize(0, d2, 15));
        expect_vec(d2, { 6, 7, 70 }, "resume_miss");
    }

    // 4. Adaptive depth shrinks on low acceptance and recovers on high acceptance
    {
        common_spec_hybrid_config cfg;
        cfg.enabled        = true;
        cfg.adaptive_depth = true;
        cfg.adaptive_min   = 1;

        common_spec_hybrid_state hs;
        hs.init(cfg, 1);

        for (int i = 0; i < 10; ++i) {
            hs.seqs[0].last_was_copy = false;
            hs.seqs[0].last_neural_n = 7;
            hs.on_accept(0, (i % 2 == 0) ? 0 : 1);
        }
        CHECK(hs.adaptive_neural_cap(0, 7) <= 2);

        for (int i = 0; i < 12; ++i) {
            hs.seqs[0].last_was_copy = false;
            hs.seqs[0].last_neural_n = 7;
            hs.on_accept(0, 5);
        }
        CHECK(hs.adaptive_neural_cap(0, 7) >= 6);
    }

    std::printf("test-speculative-hybrid: all checks passed\n");
    return 0;
}
