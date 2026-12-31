#include "af_roce_wfe.h"

#include <cassert>
#include <cstdio>

using nc::afwfe::ParkState;

int main() {
    ParkState st;
    st.spin_limit   = 2048;
    st.max_slice_us = 30;

    // 1. Never park before spin_limit misses on unchanged expected sequence.
    int64_t t = 1000000LL;
    for (uint32_t i = 0; i < 2047; ++i) {
        st.on_miss(7, t);
        assert(!st.can_park(0, 0, false));
    }
    st.on_miss(7, t);
    assert(st.can_park(0, 0, false));

    // 2. Pending RS completions or signaled CQ work MUST refuse parking.
    assert(!st.can_park(1, 0, false));
    assert(!st.can_park(0, 2, false));
    assert(!st.can_park(0, 0, true));

    // 3. Monotonic deadline clamping: slice never exceeds max_slice_us or nearest deadline.
    assert(st.compute_slice_us(t, true) == 30u);
    assert(st.compute_slice_us(st.next_cq_ns - 12000LL, true) == 12u);
    assert(st.compute_slice_us(st.next_cq_ns, true) == 0u);
    assert(st.cq_due(st.next_cq_ns));
    st.mark_cq(st.next_cq_ns);
    assert(!st.cq_due(st.next_cq_ns - 1));

    // 4. Guard deadline clamps slice even if CQ deadline is farther away.
    st.next_cq_ns    = t + 500000LL;
    st.next_guard_ns = t + 15000LL;
    assert(st.compute_slice_us(t, true) == 15u);
    assert(st.compute_slice_us(t, false) == 30u);
    assert(st.guard_due(t + 15000LL));

    // 5. Advancing expected_seq resets hot_misses cleanly.
    st.on_message(8);
    assert(st.hot_misses == 0);
    assert(!st.can_park(0, 0, false));

    // 6. On non-WFXT / non-Linux hosts, park_once_64 is a clean safe no-op returning false.
    // Even on WFXT hosts, a mismatched observed_stale returns false immediately without parking.
    uint64_t dummy = 42;
    assert(!nc::afwfe::park_once_64(&dummy, 41, 30));
    if (!nc::afwfe::hardware_wfxt_supported()) {
        assert(!nc::afwfe::park_once_64(&dummy, 42, 30));
    }

    std::printf("test_af_roce_wfe: PASS\n");
    return 0;
}
