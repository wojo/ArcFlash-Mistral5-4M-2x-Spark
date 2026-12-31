#pragma once
// Depth policy of the multi lane fused graph (AF_MULTI_* knobs). Plain functions, compiled for the GPU decide kernels
// (src/af/af_multi_decide.cu) and for the host tests (tests/test_af_multi_decide.cpp).
//
// Rules that keep the output distribution equal to the target distribution:
//   1. A sampled draft token is never taken out of the verified prefix because of its value.
//   2. "Draft one more" may look at everything known so far, sampled tokens included. The depth is then a stopping time.
//   3. Dropping a depth that was not sampled yet (row cap, cliff gate) is allowed for the same reason.
//   4. Depth 0 is chosen after token 1 was sampled, so it may only use quantities that were fixed before the draw:
//      session averages, p_max and entropy of the draft distribution. DraftRowStats::top12_gap and log_q_sampled hold q of
//      the sampled token and are off limits there.
//   5. Lanes have independent random streams, so one lane may react to the statistics of another lane.

#include "nc_types.h"

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define AF_HD __host__ __device__ __forceinline__
#else
#define AF_HD inline
#endif

namespace nc {
namespace afm {

// FusedMultiSpecCfg::af_flags
enum : int32_t {
    F_ACTIVE   = 1,   // use the kernels of src/af/af_multi_decide.cu instead of the ones in engine.cu
    F_CONF_CAP = 2,   // AF_MULTI_CONF_CAP: confidence multiplier may reach 1.32 at depths 1 and 2
    F_K0       = 4,   // AF_MULTI_K0: lanes may run without a draft token, trunk rows start at B
    F_B8       = 8,   // AF_MULTI_B8_TP2: 5 to 8 lanes at TP=2
    F_CANON    = 16,  // AF_GRAPH_CANON: trunk graphs are shared between lane counts
    F_PREWARM  = 32,  // capture the graphs, launch nothing (AF_GRAPH_PREWARM)
    F_EVEN2       = 64,  // AF_MULTI_EVEN2: rank 0 broadcasts the chosen depths and paid second-wave mask
    F_GREEDY_CONF = 256, // AF_MTP_ADAPT_K6 (P809): greedy lanes populate DraftRowStats with T=1 argmax softmax confidence
};

// FusedMultiSpecCfg::af_kind
enum : int32_t {
    KIND_MTP   = 0,   // draft tokens come from the MTP head
    KIND_COPY  = 1,   // af_copy_k draft tokens were copied from the history by the host
    KIND_PLAIN = 2,   // no draft token at all (needs F_K0)
    KIND_MASK  = 3,
    KIND_GREEDY = 4,  // bit: temperature 0, argmax verification
};

constexpr int MAX_LANES  = 8;
constexpr int PROP       = 4;  // Scratchpad::PROP_STRIDE
constexpr int WIN        = 8;  // Scratchpad::WIN_STRIDE
constexpr int WIN_UNUSED = 7;  // window entry that no lane reads (at most 6 draft tokens): sink for discarded drafts

AF_HD float min2(float a, float b) { return a < b ? a : b; }
AF_HD float max2(float a, float b) { return a > b ? a : b; }

// Same formula as fused_spec_conf_mult() in engine.cu.
AF_HD float conf_mult(float q, float pm, float cap) {
    const float qc = min2(1.0f, max2(0.005f, q));
    const float pc = min2(1.0f, max2(0.01f, pm));
    return min2(cap, max2(0.20f, powf(qc, 0.35f) * powf(pc, 0.25f) / 0.78f));
}

// The multiplier of conf_mult() with log(q) replaced by its mean over the draft distribution, which is -entropy.
// Uses nothing that depends on the sampled token.
AF_HD float conf_mult_pre(float entropy, float pm, float cap) {
    const float pc = min2(1.0f, max2(0.01f, pm));
    const float h  = max2(0.0f, entropy);
    return min2(cap, max2(0.10f, expf(-0.35f * h) * powf(pc, 0.25f) / 0.78f));
}

AF_HD float cap_of(const FusedMultiSpecCfg& c) { return (c.af_flags & F_CONF_CAP) ? 1.32f : 1.15f; }

struct Ema { float e0, e1, e2, e3; };
AF_HD Ema ema_of(const FusedMultiSpecCfg& c, int b) {
    Ema e;
    e.e0 = min2(0.95f, max2(0.25f, c.sw_ema[b][0]));
    e.e1 = min2(e.e0, max2(0.10f, c.sw_ema[b][1]));
    e.e2 = min2(e.e1, max2(0.05f, c.sw_ema[b][2]));
    e.e3 = min2(e.e2, max2(0.03f, c.sw_ema[b][3]));
    return e;
}

AF_HD int  kind_of(const FusedMultiSpecCfg& c, int b)   { return c.af_kind[b] & KIND_MASK; }
AF_HD bool greedy_of(const FusedMultiSpecCfg& c, int b) { return (c.af_kind[b] & KIND_GREEDY) != 0; }

AF_HD bool use_stats_of(const FusedMultiSpecCfg& c, int b) {
    return !greedy_of(c, b) || ((c.af_flags & F_GREEDY_CONF) != 0);
}

// Depth 0 test of rule 4. Greedy lanes use P809 T=1 confidence when F_GREEDY_CONF is set.
template <class Stats>
AF_HD bool wants_k0(const FusedMultiSpecCfg& c, const Stats* st, int b) {
    if ((c.af_flags & F_K0) == 0 || c.k_min[b] > 1) return false;
    const float e0 = min2(0.95f, max2(0.02f, c.sw_ema[b][0]));
    float m = 1.0f;
    if (use_stats_of(c, b)) {
        const Stats& s0 = st[b * PROP + 0];
        m = conf_mult_pre(s0.entropy, s0.p_max, cap_of(c));
    }
    return min2(0.96f, e0 * m) < c.rho * c.af_cost_k1_ms;
}

// After the depth 0 wave. Fills chosen_k and s.active_d1, returns the number of lanes that draft a second token.
template <class Stats>
AF_HD int decide_d1(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* chosen_k) {
    const int   B   = c.B;
    const float cap = cap_of(c);
    float v_arr[MAX_LANES];
    bool  cand[MAX_LANES];
    bool  any_forced = false;
    int   cand_cnt = 0, base_rows = 0;

    for (int b = 0; b < B; ++b) {
        v_arr[b] = -1e9f;
        cand[b]  = false;
        s.w1_est[b] = 0.0f;
        const int kind = kind_of(c, b);
        if (kind != KIND_MTP) {
            chosen_k[b] = (kind == KIND_COPY) ? c.af_copy_k[b] : 0;
            base_rows += chosen_k[b] + 1;
            continue;
        }
        if (wants_k0(c, st, b)) {
            chosen_k[b] = 0;
            base_rows += 1;
            continue;
        }
        chosen_k[b] = 1;
        base_rows += 2;
        const Ema e = ema_of(c, b);
        const float m = !use_stats_of(c, b) ? 1.0f : conf_mult(st[b * PROP + 0].top12_gap, st[b * PROP + 0].p_max, cap);
        const float w1 = min2(0.96f, max2(0.05f, e.e0 * m));
        const float w2 = min2(w1, w1 * (e.e1 / e.e0));
        const float w3 = min2(w2, w2 * (e.e2 / e.e1));
        s.w1_est[b] = w1;
        if (c.k_max[b] >= 2) {
            if (c.k_min[b] >= 2) {
                cand[b]    = true;
                any_forced = true;
                v_arr[b]   = 1e6f;
            } else {
                const float v2 = w2 - c.rho * c.cost_k2_ms;
                const float v3 = (c.k_max[b] >= 3) ? ((w2 + w3) - c.rho * (c.cost_k2_ms + c.cost_k3_ms)) : -1e9f;
                v_arr[b] = max2(v2, v3);
                cand[b]  = (v_arr[b] > 0.0f);
            }
        }
        if (cand[b]) ++cand_cnt;
    }

    while (base_rows + cand_cnt > c.r_cap) {
        int   drop_b = -1;
        float min_v  = 1e5f;
        for (int b = 0; b < B; ++b) {
            if (cand[b] && c.k_min[b] < 2 && (drop_b < 0 || v_arr[b] < min_v)) {
                min_v  = v_arr[b];
                drop_b = b;
            }
        }
        if (drop_b < 0) break;
        cand[drop_b] = false;
        --cand_cnt;
    }

    // Crossing 16 rows costs extra (second lm_head pass, wider expert kernels): go only when the lanes together pay for it.
    if (c.cliff_16_ms > 0.0f && !any_forced && base_rows <= 16 && base_rows + cand_cnt > 16) {
        float surplus = 0.0f;
        for (int b = 0; b < B; ++b) if (cand[b]) surplus += v_arr[b];
        if (surplus <= c.rho * c.cliff_16_ms) {
            for (int b = 0; b < B; ++b) cand[b] = false;
        }
    }

    int m1 = 0;
    for (int b = 0; b < B; ++b) if (cand[b]) s.active_d1[m1++] = b;
    s.m1 = m1;
    if (m1 == 0) s.m2 = 0;
    return m1;
}

// After the depth 1 wave (s.m1 > 0). Returns the number of lanes that draft a third token.
template <class Stats>
AF_HD int decide_d2(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* chosen_k) {
    const int   B   = c.B;
    const float cap = cap_of(c);
    float v_arr[MAX_LANES];
    for (int b = 0; b < MAX_LANES; ++b) v_arr[b] = -1e9f;
    uint32_t want = 0u;

    for (int ai = 0; ai < s.m1; ++ai) {
        const int b = s.active_d1[ai];
        const Ema e = ema_of(c, b);
        const float m  = !use_stats_of(c, b) ? 1.0f : conf_mult(st[b * PROP + 1].top12_gap, st[b * PROP + 1].p_max, cap);
        const float w1 = s.w1_est[b];
        const float w2 = min2(w1, max2(0.02f, w1 * (e.e1 / e.e0) * m));
        const float w3 = min2(w2, w2 * (e.e2 / e.e1));
        s.w2_est[b] = w2;
        if (c.k_max[b] >= 3) {
            if (c.k_min[b] >= 3) {
                v_arr[b] = 1e6f;
                want |= (1u << b);
            } else {
                v_arr[b] = w3 - c.rho * c.cost_k3_ms;
                if (v_arr[b] > 0.0f) want |= (1u << b);
            }
        }
        chosen_k[b] = ((want >> b) & 1u) ? 3 : 2;
    }

    int tot_R = 0;
    for (int b = 0; b < B; ++b) tot_R += chosen_k[b] + 1;
    while (tot_R > c.r_cap) {
        int   drop_b = -1;
        float min_v  = 1e5f;
        for (int b = 0; b < B; ++b) {
            if (((want >> b) & 1u) != 0u && c.k_min[b] < 3 && (drop_b < 0 || v_arr[b] < min_v)) {
                min_v  = v_arr[b];
                drop_b = b;
            }
        }
        if (drop_b < 0) break;
        want &= ~(1u << drop_b);
        chosen_k[drop_b] = 2;
        --tot_R;
    }

    int m2 = 0;
    for (int b = 0; b < B; ++b) if ((want >> b) & 1u) s.active_d2[m2++] = b;
    s.m2 = m2;
    return m2;
}

// After the depth 2 wave. At most one lane gets a fourth token, inside the row cap. Returns that lane or -1.
template <class Stats>
AF_HD int decide_d3(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* chosen_k) {
    int tot_R = 0;
    for (int b = 0; b < c.B; ++b) tot_R += chosen_k[b] + 1;
    int   best_b   = -1;
    float best_val = 0.0f;
    if (tot_R < c.r_cap) {
        for (int ai = 0; ai < s.m2; ++ai) {
            const int b = s.active_d2[ai];
            if (c.k_max[b] < 4 || c.sw_ema[b][2] < 0.15f) continue;
            const Ema e = ema_of(c, b);
            float m = 1.0f, pm2 = 1.0f;
            if (use_stats_of(c, b)) {
                const Stats *s0 = st + b * PROP, *s1 = s0 + 1, *s2 = s0 + 2;
                const float q0 = s0->top12_gap, q1 = s1->top12_gap, q2 = s2->top12_gap, thr = c.q_k4_thresh;
                if ((q0 * q1 * q2 < thr * thr * thr) || q0 < 0.30f || q1 < 0.30f || q2 < 0.30f) continue;
                m   = conf_mult(q2, s2->p_max, 1.32f);
                pm2 = s2->p_max;
            }
            const float w2  = s.w2_est[b];
            const float w3  = min2(w2, max2(0.01f, w2 * (e.e2 / e.e1) * m));
            const float w4  = min2(w3, w3 * (e.e3 / e.e2) * (0.70f + 0.30f * min2(1.0f, pm2)));
            const float val = w4 - c.rho * c.cost_k4_ms;
            if (val > best_val) {
                best_val = val;
                best_b   = b;
            }
        }
    }
    s.m3 = (best_b >= 0) ? 1 : 0;
    if (best_b >= 0) {
        chosen_k[best_b]  = 4;
        s.active_d3[0]    = best_b;
    }
    return best_b;
}

// Smallest trunk row count a batch can reach. Trunk graph index 0 belongs to this R.
AF_HD int first_trunk_rows(int B, int32_t flags) { return (flags & F_K0) ? B : 2 * B; }

// Session average after a step without draft: drifts back so that the lane is tried again after a while.
AF_HD float ema_after_k0(float e0) { return e0 + 0.02f * (0.60f - e0); }

} // namespace afm
} // namespace nc
