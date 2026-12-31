#pragma once
// Watchdog-safe 64-bit ARMv8.7 LDXR + bounded WFET idle parking for the ConnectX-7 RDMA proxy
// thread (AF_ROCE_WFE / AF_ROCE_WFE_US).
//
// Design invariants:
//   1. Gated on Linux AArch64 + runtime AT_HWCAP2 & HWCAP2_WFXT; clean fallback elsewhere.
//   2. Parks ONLY after draining completions when BOTH rs_sig_rem[0..1] == 0 AND all active
//      signaled_pending[r] == 0 (never sleeps while a completion could unblock the GPU).
//   3. Uses a 64-bit exclusive load (ldxr) on dev.post[slot].seq and compares against the
//      OBSERVED STALE value (not expected next_seq). Always issues clrex on exit.
//   4. Clamps every WFET slice to the minimum of AF_ROCE_WFE_US (20-50 us recommended) and
//      the nearest monotonic CQ / peer-guard service deadline so guard cadence never stretches.

#include <algorithm>
#include <cstdint>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_WFXT
#define HWCAP2_WFXT (1UL << 31)
#endif
#endif

namespace nc {
namespace afwfe {

inline bool hardware_wfxt_supported() {
#if defined(__linux__) && defined(__aarch64__)
    static const bool ok = (getauxval(AT_HWCAP2) & HWCAP2_WFXT) != 0UL;
    return ok;
#else
    return false;
#endif
}

// Arm the 64-bit exclusive monitor on `seq_ptr`, compare against `observed_stale`, and if
// unchanged wait until a monitor event or `max_us` monotonic timer ticks expire.
// Always clears the exclusive monitor on exit. Returns true if WFET was entered.
inline bool park_once_64(const volatile uint64_t* seq_ptr, uint64_t observed_stale, uint32_t max_us) {
    if (!hardware_wfxt_supported() || max_us == 0u || seq_ptr == nullptr) return false;
#if defined(__linux__) && defined(__aarch64__)
    uint64_t freq = 0;
    uint64_t now  = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq == 0) return false;
    asm volatile("mrs %0, cntvct_el0" : "=r"(now));
    const uint64_t delta = (freq * static_cast<uint64_t>(max_us) + 999999ULL) / 1000000ULL;
    const uint64_t deadline = now + (delta > 0 ? delta : 1ULL);

    uint64_t cur = 0;
    asm volatile("ldxr %0, [%1]" : "=&r"(cur) : "r"(seq_ptr) : "memory");
    if (cur == observed_stale) {
        // ARMv8.7 WFET Xn (encoding: 0xd5031000 | rt)
        asm volatile(".arch_extension wfxt\n"
                     "wfet %0\n"
                     :
                     : "r"(deadline)
                     : "memory");
        asm volatile("clrex" ::: "memory");
        return true;
    }
    asm volatile("clrex" ::: "memory");
    return false;
#else
    (void)seq_ptr;
    (void)observed_stale;
    (void)max_us;
    return false;
#endif
}

struct ParkState {
    uint64_t tracked_seq  = 0;
    uint32_t hot_misses   = 0;
    uint32_t spin_limit   = 2048u;
    uint32_t max_slice_us = 30u;
    int64_t  next_cq_ns   = 0;
    int64_t  next_guard_ns = 0;
    uint64_t park_calls   = 0;

    static constexpr int64_t kCqPeriodNs    = 500000LL;   // 500 us monotonic CQ check during park
    static constexpr int64_t kGuardPeriodNs = 2000000LL;  // 2 ms monotonic guard service ceiling

    void on_message(uint64_t new_expected_seq) {
        tracked_seq = new_expected_seq;
        hot_misses  = 0;
    }

    void on_miss(uint64_t expected_seq, int64_t now_ns) {
        if (tracked_seq != expected_seq) {
            tracked_seq   = expected_seq;
            hot_misses    = 1;
            next_cq_ns    = now_ns + kCqPeriodNs;
            next_guard_ns = now_ns + kGuardPeriodNs;
            return;
        }
        if (hot_misses < 0xffffffffu) ++hot_misses;
    }

    bool can_park(uint32_t rs_sig_rem0, uint32_t rs_sig_rem1, bool any_signaled_pending) const {
        if (hot_misses < spin_limit) return false;
        if ((rs_sig_rem0 | rs_sig_rem1) != 0u) return false;
        if (any_signaled_pending) return false;
        return true;
    }

    bool cq_due(int64_t now_ns) const { return now_ns >= next_cq_ns; }
    bool guard_due(int64_t now_ns) const { return now_ns >= next_guard_ns; }

    void mark_cq(int64_t now_ns) { next_cq_ns = now_ns + kCqPeriodNs; }
    void mark_guard(int64_t now_ns) { next_guard_ns = now_ns + kGuardPeriodNs; }

    uint32_t compute_slice_us(int64_t now_ns, bool guard_on) const {
        int64_t nearest_ns = next_cq_ns - now_ns;
        if (guard_on) {
            const int64_t g_rem = next_guard_ns - now_ns;
            if (g_rem < nearest_ns) nearest_ns = g_rem;
        }
        if (nearest_ns <= 0) return 0u;
        const uint64_t rem_us = static_cast<uint64_t>((nearest_ns + 999LL) / 1000LL);
        const uint32_t capped = static_cast<uint32_t>(std::min<uint64_t>(rem_us, max_slice_us));
        return std::max<uint32_t>(1u, capped);
    }
};

} // namespace afwfe
} // namespace nc
