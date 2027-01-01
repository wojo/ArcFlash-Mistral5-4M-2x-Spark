#pragma once
// Host side planning of the two-rank sequence-parallel prefill trunk (AF_TP2_SEQ_TRUNK): stripes and units of a chunk, places
// of the transient weight expansions, chunk size limits and the agreement of both ranks at startup. No CUDA in here.

#include "af_seq_part.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace nc {

constexpr int SEQ_TRUNK_WORLD   = 2;
constexpr int SEQ_PAIR_ROWS     = 2 * SEQ_TRUNK_WORLD * SEQ_QUARTER_ROWS;   // 512, two macros travel together
constexpr int SEQ_MIN_ROWS      = 2048;    // shorter chunks take the upstream path
constexpr int SEQ_MAX_BATCH     = 32768;   // largest MAX_BATCH the prefill path was checked for

// A chunk is computed in units (one shared expert pass, one reduce-scatter call) of `per_unit` stripes. The next mixer
// projection starts per stripe of `stripe` rows, as soon as the all-gather of the stripe is complete. The last stripe takes a
// rest of less than one macro pair with it, so no kernel runs on a handful of rows.
struct SeqStripes {
    int T = 0, stripe = 2048, per_unit = 2, n = 0;
    SeqStripes(int rows, int stripe_pairs, int unit_stripes) : T(rows > 0 ? rows : 0), stripe(stripe_pairs * SEQ_PAIR_ROWS), per_unit(unit_stripes) {
        n = T / stripe + (T % stripe >= SEQ_PAIR_ROWS ? 1 : 0);
        if (n == 0 && T > 0) n = 1;
    }
    int n_stripes() const { return n; }
    int stripe_base(int s) const { return s * stripe; }
    int stripe_rows(int s) const { return s == n - 1 ? T - s * stripe : stripe; }
    int n_units() const { return (n + per_unit - 1) / per_unit; }
    int unit_stripe0(int u) const { return u * per_unit; }                              // first stripe of unit u
    int unit_n_stripes(int u) const { const int r = n - u * per_unit; return r < per_unit ? r : per_unit; }
    int unit_base(int u) const { return stripe_base(unit_stripe0(u)); }
    int unit_rows(int u) const { return u == n_units() - 1 ? T - unit_base(u) : per_unit * stripe; }
};

// Maximum rows in one unit of SeqStripes(T, stripe_pairs, unit_stripes) for any T <= max_batch, rounded up to even.
inline int seq_shared_slot_rows(int max_batch, int stripe_pairs, int unit_stripes) {
    const int u = unit_stripes * stripe_pairs * SEQ_PAIR_ROWS + SEQ_PAIR_ROWS - 1;
    const int r = u < max_batch ? u : max_batch;
    return (r + 1) & ~1;
}

// Byte ranges inside the 128 MiB dequant scratch. Four users overlap in time:
//   mixer   gdp.wo, smqa.wo and idx_wq_b of the running mixer, always expanded at offset 0 by upstream code (main stream)
//   ffn     shared_w2 and the K slice of routed_up (moe stream, written only after the mixer of the block is done)
//   down    routed_down of the next block (moe stream, may overlap the next mixer)
//   next    wqkv_gate or wqkv of the next mixer (main stream, overlaps ffn and down). With AF_RDMA_PRIO=2 other streams read it, and main
//           waits for them before it expands the next one
// so ffn may share bytes with mixer, and down and next need ranges of their own.
struct SeqSlots {
    size_t w2 = 0, up = 0, down = 0, next = 0, end = 0;
    static size_t align(size_t b) { return (b + 255) & ~size_t(255); }
    SeqSlots(size_t mixer_bytes, size_t w2_bytes, size_t up_bytes, size_t down_bytes, size_t next_bytes) {
        w2 = 0; up = align(w2_bytes);
        const size_t ffn_end = up + align(up_bytes);
        down = ffn_end > align(mixer_bytes) ? ffn_end : align(mixer_bytes);
        next = down + align(down_bytes);
        end  = next + align(next_bytes);
    }
};

// Settings that decide which collectives run and in what order. Both ranks must hold the same values.
struct SeqTrunkWire {
    uint32_t magic = 0x32514553u;   // "SEQ2"
    uint32_t version = 1;
    int32_t  enabled = 0;           // bit 0 AF_TP2_SEQ_TRUNK, bit 1 AF_QP_SMQA, bit 2 AF_OWNER_FFN, bit 3 AF_QP_LOCAL_FFN, bit 4 AF_ARENA_SEQ_SLIM, bit 5 AF_GDP_OWNER_WO.
    int32_t  usable = 0;            // 0 when seq_trunk_refusal had a reason on this rank
    int32_t  stripe_pairs = 0, unit_stripes = 0;
    int32_t  max_batch = 0;
    int32_t  blocks = 0;
    bool qp_smqa() const { return (enabled & 2) != 0; }
    bool owner_ffn() const { return (enabled & 4) != 0; }
    bool qp_local_ffn() const { return (enabled & 8) != 0; }
    bool seq_slim() const { return (enabled & 16) != 0; }
    bool gdp_owner_wo() const { return (enabled & 32) != 0; }
};

// Name of the first setting that differs, or an empty string.
inline std::string seq_first_difference(const SeqTrunkWire& a, const SeqTrunkWire& b) {
    auto diff = [](const char* n, long long x, long long y) { return std::string(n) + " (" + std::to_string(x) + " and " + std::to_string(y) + ")"; };
    if (a.magic != b.magic || a.version != b.version) return "engine build (different startup message)";
    if ((a.enabled & 1) != (b.enabled & 1)) return diff("AF_TP2_SEQ_TRUNK", a.enabled & 1, b.enabled & 1);
    if (a.qp_smqa() != b.qp_smqa()) return diff("AF_QP_SMQA", a.qp_smqa(), b.qp_smqa());
    if (a.owner_ffn() != b.owner_ffn()) return diff("AF_OWNER_FFN", a.owner_ffn(), b.owner_ffn());
    if (a.qp_local_ffn() != b.qp_local_ffn()) return diff("AF_QP_LOCAL_FFN", a.qp_local_ffn(), b.qp_local_ffn());
    if (a.seq_slim() != b.seq_slim()) return diff("AF_ARENA_SEQ_SLIM", a.seq_slim(), b.seq_slim());
    if (a.gdp_owner_wo() != b.gdp_owner_wo()) return diff("AF_GDP_OWNER_WO", a.gdp_owner_wo(), b.gdp_owner_wo());
    if ((a.enabled | b.enabled) & ~63) return "engine build (unknown sequence trunk settings)";
    if (a.max_batch != b.max_batch) return diff("MAX_BATCH", a.max_batch, b.max_batch);
    if (a.enabled == 0) return "";
    if (a.stripe_pairs != b.stripe_pairs) return diff("AF_TP2_SEQ_STRIPE_PAIRS", a.stripe_pairs, b.stripe_pairs);
    if (a.unit_stripes != b.unit_stripes) return diff("AF_TP2_SEQ_UNIT_STRIPES", a.unit_stripes, b.unit_stripes);
    if (a.blocks != b.blocks) return diff("number of blocks", a.blocks, b.blocks);
    if (a.usable != b.usable) return "ability to run the trunk (one rank refused, see its log)";
    return "";
}

// Why this MAX_BATCH cannot run on two ranks, or an empty string.
inline std::string seq_batch_refusal(int max_batch, bool trunk) {
    if (max_batch > SEQ_MAX_BATCH) {
        return "MAX_BATCH=" + std::to_string(max_batch) + " is above " + std::to_string(SEQ_MAX_BATCH) +
               ", the largest chunk the two-rank prefill path was checked for";
    }
    if (trunk && (max_batch < SEQ_MIN_ROWS || max_batch % (SEQ_TRUNK_WORLD * SEQ_QUARTER_ROWS) != 0)) {
        return "AF_TP2_SEQ_TRUNK=1 needs MAX_BATCH >= " + std::to_string(SEQ_MIN_ROWS) + " and a multiple of 256, not " + std::to_string(max_batch);
    }
    return "";
}

} // namespace nc
