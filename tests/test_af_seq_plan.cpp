// Host planning of the two-rank prefill trunk (include/af_seq_plan.h): stripes and units of every chunk length up to 32768,
// weight expansion slots, MAX_BATCH limits and the comparison of the settings of both ranks.
#include "af_owner_ffn.h"
#include "af_seq_plan.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace nc;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { if (g_fail++ < 20) { std::printf("  FAIL %s:%d %s ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

static void check_stripes(int T, int pairs, int per_unit) {
    const SeqStripes s(T, pairs, per_unit), most(SEQ_MAX_BATCH, pairs, per_unit);
    CHECK(s.n_stripes() <= most.n_stripes() && s.n_units() <= most.n_units(), "T=%d", T);         // events are allocated for the largest chunk
    int row = 0, stripe = 0;
    for (int u = 0; u < s.n_units(); ++u) {
        CHECK(s.unit_base(u) == row && s.unit_rows(u) > 0 && s.unit_base(u) % SEQ_PAIR_ROWS == 0, "T=%d u=%d", T, u);
        CHECK(s.unit_stripe0(u) == stripe, "T=%d u=%d", T, u);
        for (int k = 0; k < s.unit_n_stripes(u); ++k, ++stripe) {
            CHECK(s.stripe_base(stripe) == row && s.stripe_rows(stripe) >= std::min(T, SEQ_PAIR_ROWS), "T=%d u=%d stripe=%d", T, u, stripe);
            row += s.stripe_rows(stripe);
        }
        CHECK(row == s.unit_base(u) + s.unit_rows(u), "T=%d u=%d", T, u);
    }
    CHECK(row == T && stripe == s.n_stripes(), "T=%d row=%d stripe=%d", T, row, stripe);
    // The owned rows of a unit are found by halving its first row, on both ranks.
    for (int u = 0; u < s.n_units(); ++u) {
        const SeqPart all(T, SEQ_TRUNK_WORLD), part(s.unit_rows(u), SEQ_TRUNK_WORLD);
        const int own0 = s.unit_base(u) / SEQ_TRUNK_WORLD;
        for (int r = 0; r < SEQ_TRUNK_WORLD; ++r) {
            CHECK(all.global_row(own0, r) == s.unit_base(u) + part.global_row(0, r), "T=%d u=%d r=%d", T, u, r);
            CHECK(all.global_row(own0 + part.n_owned - 1, r) == s.unit_base(u) + part.global_row(part.n_owned - 1, r), "T=%d u=%d r=%d", T, u, r);
        }
    }
    CHECK(SeqPart(T, SEQ_TRUNK_WORLD).n_owned <= SEQ_MAX_BATCH / SEQ_TRUNK_WORLD, "T=%d", T);
}

static void check_slots() {
    const size_t MiB = 1 << 20;
    auto disjoint = [](size_t a, size_t an, size_t b, size_t bn) { return a + an <= b || b + bn <= a; };
    // Sizes of the 422B model on two ranks: gdp.wo 6.875, smqa.wo 22, w2 19.25, half of routed_up 4.125, routed_down 8.25, wqkv_gate 82.5 MiB.
    const size_t sizes[][5] = {{22 * MiB, 77 * MiB / 4, 33 * MiB / 8, 33 * MiB / 4, 165 * MiB / 2}, {100, 300, 5, 7, 900}, {9000, 300, 5, 7, 900}, {0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}};
    for (const auto& z : sizes) {
        const SeqSlots s(z[0], z[1], z[2], z[3], z[4]);
        for (size_t o : {s.w2, s.up, s.down, s.next}) CHECK(o % 256 == 0, "offset %zu", o);
        CHECK(disjoint(s.w2, z[1], s.up, z[2]), "w2/up");
        for (auto a : {std::pair<size_t, size_t>{0, z[0]}, {s.w2, z[1]}, {s.up, z[2]}}) CHECK(disjoint(a.first, a.second, s.down, z[3]) && disjoint(a.first, a.second, s.next, z[4]), "slots overlap");
        CHECK(disjoint(s.down, z[3], s.next, z[4]) && s.next + z[4] <= s.end, "down/next");
    }
    CHECK(SeqSlots(sizes[0][0], sizes[0][1], sizes[0][2], sizes[0][3], sizes[0][4]).end <= 128 * MiB, "the 422B model does not fit the dequant scratch");
}

// AF_OWNER_FFN: the owned rows of a unit are packed from its first row on, inside the unit, in the order of the compact rows of
// the chunk. Both partials of any chunk stay inside their half of the output buffer.
static void check_owner(int T, int pairs, int per_unit) {
    const SeqStripes s(T, pairs, per_unit);
    const SeqPart whole(T, SEQ_TRUNK_WORLD);
    const int unit_rows = s.per_unit * s.stripe;
    int m = 0;
    for (int u = 0; u < s.n_units(); ++u) {
        const SeqPart part(s.unit_rows(u), SEQ_TRUNK_WORLD);
        const int base = s.unit_base(u);
        for (int r = 0; r < 2; ++r) {
            int cursor = 0;
            for (int j = 0; j < s.unit_n_stripes(u); ++j) {
                const int index = s.unit_stripe0(u) + j;
                const SeqPart stripe(s.stripe_rows(index), 2);
                const int dst = OwnerFfn::stripe_a8_row(s, index);
                CHECK(dst == base + cursor, "T=%d r=%d stripe=%d destination", T, r, index);
                const int n = stripe.n_valid(r);
                if (n > 0) for (int i : {0, n - 1}) {
                    CHECK(whole.global_row(base / 2 + cursor + i, r) == s.stripe_base(index) + stripe.global_row(i, r),
                          "T=%d r=%d stripe=%d row=%d", T, r, index, i);
                }
                cursor += n;
            }
            CHECK(cursor == part.n_valid(r) && cursor <= s.unit_rows(u), "T=%d r=%d unit=%d", T, r, u);
        }
        for (int k = 0; k < part.n_macros(); ++k, ++m) {
            const int at = OwnerFfn::a8_row(m, unit_rows, s.n_units());
            CHECK(at == base + part.own_base(k), "T=%d u=%d m=%d", T, u, m);
            CHECK(whole.row_base(m) == base + part.row_base(k) && whole.own_base(m) == base / 2 + part.own_base(k) && whole.q_rows(m) == part.q_rows(k), "T=%d m=%d", T, m);
            for (int rank = 0; rank < 2; ++rank)    // never past the unit, except for padding, which no kernel writes
                CHECK(at + std::min(part.q_rows(k), part.n_valid(rank) - part.own_base(k)) <= base + s.unit_rows(u), "T=%d m=%d", T, m);
        }
        CHECK(base / 2 + part.n_owned <= SEQ_MAX_BATCH / 2, "T=%d u=%d", T, u);
    }
    CHECK(m == whole.n_macros(), "T=%d", T);
}

static void check_owner_slots() {
    const size_t w = size_t(3584) * 5632, up = size_t(5632) * 768;
    const OwnerFfn::Slots s(w, w, up);
    CHECK(s.w1 == 0 && s.peer_w1 >= w && s.peer_w2 >= s.peer_w1 + w && s.peer_up >= s.peer_w2 + w && s.end >= s.peer_up + up, "slots");
    CHECK(OwnerFfn::partial(32768, 0, 5632) == 0 && OwnerFfn::partial(32768, 1, 5632) == size_t(16384) * 5632, "halves");
    // Resident cost of one block with experts in 5 bit codes, both matrices
    CHECK(2 * (w * 5 / 8) + OwnerFfn::side_bytes(3584, 5632) + OwnerFfn::side_bytes(5632, 3584) == 25270528, "bytes");
}

static void check_agreement() {
    SeqTrunkWire a; a.enabled = 1; a.usable = 1; a.stripe_pairs = 4; a.unit_stripes = 2; a.max_batch = 16384; a.blocks = 52;
    CHECK(seq_first_difference(a, a).empty(), "equal settings");
    auto differs = [&](auto change, const char* word) { SeqTrunkWire b = a; change(b); CHECK(seq_first_difference(a, b).find(word) != std::string::npos, "%s: '%s'", word, seq_first_difference(a, b).c_str()); };
    differs([](SeqTrunkWire& b) { b.enabled = 0; }, "AF_TP2_SEQ_TRUNK");
    differs([](SeqTrunkWire& b) { b.enabled |= 2; }, "AF_QP_SMQA");
    differs([](SeqTrunkWire& b) { b.enabled |= 4; }, "AF_OWNER_FFN");
    differs([](SeqTrunkWire& b) { b.enabled |= 8; }, "AF_QP_LOCAL_FFN");
    differs([](SeqTrunkWire& b) { b.enabled |= 16; }, "AF_ARENA_SEQ_SLIM");
    differs([](SeqTrunkWire& b) { b.enabled |= 32; }, "AF_GDP_OWNER_WO");
    differs([](SeqTrunkWire& b) { b.enabled |= 64; }, "unknown");
    SeqTrunkWire both = a; both.enabled = 7;
    CHECK(seq_first_difference(both, both).empty() && both.qp_smqa() && both.owner_ffn() && sizeof(both) == 32, "all three settings");
    SeqTrunkWire local = both; local.enabled |= 8;
    CHECK(seq_first_difference(local, local).empty() && local.qp_local_ffn(), "local after QP");
    CHECK(seq_first_difference(both, local).find("AF_QP_LOCAL_FFN") == 0 &&
          seq_first_difference(local, both).find("AF_QP_LOCAL_FFN") == 0, "refuse asymmetric FFN exchange");
    differs([](SeqTrunkWire& b) { b.max_batch = 32768; }, "MAX_BATCH");
    differs([](SeqTrunkWire& b) { b.stripe_pairs = 2; }, "STRIPE_PAIRS");
    differs([](SeqTrunkWire& b) { b.unit_stripes = 1; }, "UNIT_STRIPES");
    differs([](SeqTrunkWire& b) { b.blocks = 40; }, "blocks");
    differs([](SeqTrunkWire& b) { b.usable = 0; }, "refused");
    differs([](SeqTrunkWire& b) { b.version++; }, "build");
    SeqTrunkWire off = a, off2 = a; off.enabled = off2.enabled = 0; off2.stripe_pairs = 9;       // unused while the trunk is off
    CHECK(seq_first_difference(off, off2).empty(), "stripes matter only with the trunk on");
    off2.max_batch = 8192; CHECK(!seq_first_difference(off, off2).empty(), "MAX_BATCH always matters");

    for (int b : {2048, 4096, 16384, 24576, 32768}) CHECK(seq_batch_refusal(b, true).empty() && seq_batch_refusal(b, false).empty(), "MAX_BATCH=%d", b);
    for (int b : {1024, 2049, 5000}) CHECK(!seq_batch_refusal(b, true).empty() && seq_batch_refusal(b, false).empty(), "MAX_BATCH=%d", b);
    for (int b : {32769, 33024, 65536}) CHECK(!seq_batch_refusal(b, true).empty() && !seq_batch_refusal(b, false).empty(), "MAX_BATCH=%d", b);
}

int main() {
    for (int T = 1; T <= SEQ_MAX_BATCH; ++T) { check_stripes(T, 4, 2); check_stripes(T, 1 + T % 64, 1 + T % 7); check_owner(T, 4, 2); check_owner(T, 1 + T % 64, 1 + T % 7); }
    for (int T : {1, 511, 512, 513, 2048, 24576, 32767, 32768}) for (int p : {1, 2, 3, 5, 64}) for (int u : {1, 2, 3, 64}) { check_stripes(T, p, u); check_owner(T, p, u); }
    check_slots();
    check_owner_slots();
    check_agreement();
    std::printf("test_af_seq_plan: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
