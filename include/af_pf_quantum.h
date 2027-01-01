#pragma once
// Length of one prefill slice while other sessions decode (AF_PF_CURSOR_TP2, AF_PF_QUANTUM_FRAC, AF_PF_SHORT_SHARE), and the time of a block.

namespace nc {

// Running average of the decode step time. 0 means no step yet. A step that captured a graph takes a second or more, so one step
// counts with at most four times the average.
inline double af_pf_step_ema(double ema_ms, double step_ms) {
    if (ema_ms <= 0.0) return step_ms < 200.0 ? step_ms : 200.0;
    const double s = step_ms < 4.0 * ema_ms ? step_ms : 4.0 * ema_ms;
    return ema_ms + 0.2 * (s - ema_ms);
}

// The slice lasts frac_pct percent of a decode step, inside 16 to 80 ms. The upper bound limits the pause that a decoding session
// sees, the lower bound keeps the fixed cost of a slice small.
inline double af_pf_quantum_ms(int frac_pct, double ema_ms) {
    const double q = 0.01 * static_cast<double>(frac_pct) * ((ema_ms > 0.0) ? ema_ms : 50.0);
    return q < 16.0 ? 16.0 : (q > 80.0 ? 80.0 : q);
}

// Combined inter-token gap budget (AF_PF_GAP_CAP_MS): upper bound on one prefill slice so decode_step + slice + reserve
// stays within gap_cap_ms, clamped to [16, 80] ms to guarantee forward progress.
inline double af_pf_gap_slice_cap(int gap_cap_ms, double ema_ms, double reserve_ms = 5.0) {
    const double q = static_cast<double>(gap_cap_ms) - ((ema_ms > 0.0) ? ema_ms : 40.0) - reserve_ms;
    return q < 16.0 ? 16.0 : (q > 80.0 ? 80.0 : q);
}

// The slice that gives prefill share_pct percent (1 to 95) of the time when one slice runs per decode step, from 16 ms to max_ms.
inline double af_pf_short_ms(int share_pct, double max_ms, double ema_ms) {
    const double q = ((ema_ms > 0.0) ? ema_ms : 50.0) * static_cast<double>(share_pct) / static_cast<double>(100 - share_pct);
    return q < 16.0 ? 16.0 : (q > max_ms ? max_ms : q);
}

// Expected time of one block. Without a measurement it is upstream's estimate, 8 ms for 1024 rows, which is too low at TP=2. A measured
// time is taken for fewer rows too, because half of a short pass or more is a fixed cost, and grows by 8 ms per 1024 rows beyond that.
struct AfBlockMs {
    double ms   = 0.0;  // last measurement, 0 = none
    int    rows = 0;
    static double upstream(int n) { const double e = 8.0 * (static_cast<double>(n) / 1024.0); return e > 0.5 ? e : 0.5; }
    double at(int n) const { return ms <= 0.0 ? upstream(n) : (n <= rows ? ms : ms + 8.0 * (static_cast<double>(n - rows) / 1024.0)); }
    void set(double block_ms, int n) { ms = block_ms; rows = n; }
};

} // namespace nc
