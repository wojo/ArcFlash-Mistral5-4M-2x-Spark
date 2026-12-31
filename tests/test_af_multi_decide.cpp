// Host tests of include/af_multi_decide.h, the depth policy of the multi lane fused graph.
//   1. Parity: with sampled MTP lanes and no AF_ flag it takes the decisions of fused_multi_decide_d1/d2/d3_kernel in engine.cu,
//      transcribed below.
//   2. Invariants for every flag and lane kind: row cap, depth limits, copy lengths, draftless choice independent of the draw.
//   3. Exactness: a toy model with 3 tokens and 2 lanes is enumerated completely, including the block verifier. The distribution
//      of the output equals the target distribution to rounding error, and two deliberately wrong policies are detected.
#include "af_multi_decide.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace nc;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 20) { std::printf("FAIL line %d: %s ", __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

struct Stats { float p_max, top12_gap, entropy, log_q_sampled; int support_cnt; };

// ---- 1. Transcription of the kernels in engine.cu -----------------------------------------------------------------------------
namespace up {
static float mult(float q, float pm, bool fq2 = false) {
    const float qc = fminf(1.0f, fmaxf(0.005f, q)), pc = fminf(1.0f, fmaxf(0.01f, pm));
    return fminf(fq2 ? 1.32f : 1.15f, fmaxf(0.20f, powf(qc, 0.35f) * powf(pc, 0.25f) / 0.78f));
}
struct E { float e0, e1, e2, e3; };
static E ema(const FusedMultiSpecCfg& c, int b) {
    E e;
    e.e0 = fminf(0.95f, fmaxf(0.25f, c.sw_ema[b][0]));
    e.e1 = fminf(e.e0, fmaxf(0.10f, c.sw_ema[b][1]));
    e.e2 = fminf(e.e1, fmaxf(0.05f, c.sw_ema[b][2]));
    e.e3 = fminf(e.e2, fmaxf(0.03f, c.sw_ema[b][3]));
    return e;
}
static void d1(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    float v[8]; bool cand[8]; bool forced = false; int cnt = 0;
    for (int b = 0; b < c.B; ++b) {
        const E e = ema(c, b);
        const float w1 = fminf(0.96f, fmaxf(0.05f, e.e0 * mult(st[b * 4].top12_gap, st[b * 4].p_max)));
        const float w2 = fminf(w1, w1 * (e.e1 / e.e0)), w3 = fminf(w2, w2 * (e.e2 / e.e1));
        s.w1_est[b] = w1;
        float best = -1e9f; bool cont = false;
        if (c.k_max[b] >= 2) {
            if (c.k_min[b] >= 2) { cont = true; forced = true; best = 1e6f; }
            else {
                const float v2 = w2 - c.rho * c.cost_k2_ms;
                const float v3 = c.k_max[b] >= 3 ? ((w2 + w3) - c.rho * (c.cost_k2_ms + c.cost_k3_ms)) : -1e9f;
                best = fmaxf(v2, v3); cont = best > 0.0f;
            }
        }
        v[b] = best; cand[b] = cont; if (cont) ++cnt;
    }
    while (2 * c.B + cnt > c.r_cap) {
        int drop = -1; float mn = 1e5f;
        for (int b = 0; b < c.B; ++b) if (cand[b] && c.k_min[b] < 2 && (drop < 0 || v[b] < mn)) { mn = v[b]; drop = b; }
        if (drop < 0) break;
        cand[drop] = false; --cnt;
    }
    if (c.cliff_16_ms > 0.0f && !forced && 2 * c.B <= 16 && 2 * c.B + cnt > 16) {
        float sum = 0.0f;
        for (int b = 0; b < c.B; ++b) if (cand[b]) sum += v[b];
        if (sum <= c.rho * c.cliff_16_ms) for (int b = 0; b < c.B; ++b) cand[b] = false;
    }
    int m = 0;
    for (int b = 0; b < c.B; ++b) { if (!cand[b]) k[b] = 1; else s.active_d1[m++] = b; }
    s.m1 = m;
    if (m == 0) s.m2 = 0;
}
static void d2(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    float v[8]; for (float& x : v) x = -1e9f;
    uint32_t want = 0;
    for (int ai = 0; ai < s.m1; ++ai) {
        const int b = s.active_d1[ai];
        const E e = ema(c, b);
        const float w1 = s.w1_est[b];
        const float w2 = fminf(w1, fmaxf(0.02f, w1 * (e.e1 / e.e0) * mult(st[b * 4 + 1].top12_gap, st[b * 4 + 1].p_max)));
        const float w3 = fminf(w2, w2 * (e.e2 / e.e1));
        s.w2_est[b] = w2;
        bool w = false; float val = -1e9f;
        if (c.k_max[b] >= 3) {
            if (c.k_min[b] >= 3) { w = true; val = 1e6f; }
            else { val = w3 - c.rho * c.cost_k3_ms; w = val > 0.0f; }
        }
        v[b] = val; if (w) want |= 1u << b;
        k[b] = w ? 3 : 2;
    }
    int R = 0; for (int b = 0; b < c.B; ++b) R += k[b] + 1;
    while (R > c.r_cap) {
        int drop = -1; float mn = 1e5f;
        for (int b = 0; b < c.B; ++b) if (((want >> b) & 1u) && c.k_min[b] < 3 && (drop < 0 || v[b] < mn)) { mn = v[b]; drop = b; }
        if (drop < 0) break;
        want &= ~(1u << drop); k[drop] = 2; --R;
    }
    int m = 0; for (int b = 0; b < c.B; ++b) if ((want >> b) & 1u) s.active_d2[m++] = b;
    s.m2 = m;
}
static void d3(const FusedMultiSpecCfg& c, const Stats* st, FusedMultiSpecState& s, int32_t* k) {
    int R = 0; for (int b = 0; b < c.B; ++b) R += k[b] + 1;
    int best_b = -1; float best = 0.0f; const float thr = c.q_k4_thresh;
    if (R < c.r_cap) for (int ai = 0; ai < s.m2; ++ai) {
        const int b = s.active_d2[ai];
        if (c.k_max[b] < 4 || c.sw_ema[b][2] < 0.15f) continue;
        const float q0 = st[b * 4].top12_gap, q1 = st[b * 4 + 1].top12_gap, q2 = st[b * 4 + 2].top12_gap, pm2 = st[b * 4 + 2].p_max;
        if ((q0 * q1 * q2 < thr * thr * thr) || q0 < 0.30f || q1 < 0.30f || q2 < 0.30f) continue;
        const E e = ema(c, b);
        const float w2 = s.w2_est[b];
        const float w3 = fminf(w2, fmaxf(0.01f, w2 * (e.e2 / e.e1) * mult(q2, pm2, true)));
        const float w4 = fminf(w3, w3 * (e.e3 / e.e2) * (0.70f + 0.30f * fminf(1.0f, pm2)));
        const float val = w4 - c.rho * c.cost_k4_ms;
        if (val > best) { best = val; best_b = b; }
    }
    s.m3 = best_b >= 0; if (best_b >= 0) { k[best_b] = 4; s.active_d3[0] = best_b; }
}
} // namespace up

static std::mt19937 rng(20261227);
static float U(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static int   I(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

static FusedMultiSpecCfg random_cfg(int B) {
    FusedMultiSpecCfg c{};
    c.B = B;
    c.r_cap = I(0, 3) ? 4 * B : I(2 * B, 4 * B);
    c.rho = U(0.02f, 0.2f);
    c.cost_k2_ms = U(0.5f, 4.0f); c.cost_k3_ms = U(0.5f, 4.0f); c.cost_k4_ms = U(0.5f, 4.0f);
    c.q_k4_thresh = U(0.3f, 0.7f);
    c.cliff_16_ms = I(0, 1) ? U(0.5f, 8.0f) : 0.0f;
    c.af_cost_k1_ms = U(0.5f, 6.0f);
    for (int b = 0; b < B; ++b) {
        c.k_max[b] = I(1, 4);
        c.k_min[b] = I(0, 4) ? 1 : I(1, std::min(3, static_cast<int>(c.k_max[b])));
        float e = U(0.05f, 1.0f);
        for (int d = 0; d < 4; ++d) { c.sw_ema[b][d] = e; e *= U(0.4f, 1.05f); }
    }
    return c;
}
static void random_stats(Stats* st, int n) {
    for (int i = 0; i < n; ++i) {
        st[i].p_max = powf(U(0.0f, 1.0f), 0.5f);
        st[i].top12_gap = I(0, 1) ? st[i].p_max : st[i].p_max * U(0.0f, 1.0f);
        st[i].entropy = U(0.0f, 4.0f);
    }
}

static void test_parity() {
    long n = 0, deep = 0;
    for (int it = 0; it < 400000; ++it) {
        const FusedMultiSpecCfg c = random_cfg(I(2, 8));
        Stats st[32]; random_stats(st, 32);
        FusedMultiSpecState a{}, b{};
        int32_t ka[8] = {}, kb[8] = {};
        up::d1(c, st, a, ka); afm::decide_d1(c, st, b, kb);
        // active lanes have no depth yet in the kernel, the header stores 1
        for (int i = 0; i < a.m1; ++i) ka[a.active_d1[i]] = 1;
        CHECK(a.m1 == b.m1 && !std::memcmp(ka, kb, sizeof ka) && !std::memcmp(&a, &b, sizeof a), "d1 it=%d", it);
        if (a.m1 > 0) {
            up::d2(c, st, a, ka); afm::decide_d2(c, st, b, kb);
            CHECK(!std::memcmp(ka, kb, sizeof ka) && !std::memcmp(&a, &b, sizeof a), "d2 it=%d", it);
            if (a.m2 > 0 && a.m2 < c.B) {
                up::d3(c, st, a, ka); afm::decide_d3(c, st, b, kb);
                CHECK(!std::memcmp(ka, kb, sizeof ka) && !std::memcmp(&a, &b, sizeof a), "d3 it=%d", it);
                deep += a.m3;
            }
        }
        ++n;
    }
    std::printf("parity with the upstream kernels: %ld cases, %ld with a fourth token\n", n, deep);
}

// ---- 2. Invariants ---------------------------------------------------------------------------------------------------------------
static void run_policy(const FusedMultiSpecCfg& c, const Stats* st, int32_t* k) {
    FusedMultiSpecState s{};
    if (afm::decide_d1(c, st, s, k) > 0 && afm::decide_d2(c, st, s, k) > 0 && s.m2 < c.B) afm::decide_d3(c, st, s, k);
}

static void random_kinds(FusedMultiSpecCfg& c, int32_t flags) {
    c.af_flags = afm::F_ACTIVE | flags;
    c.r_cap = 4 * c.B;
    for (int b = 0; b < c.B; ++b) {
        int kind = I(0, 2);
        if (kind == afm::KIND_PLAIN && !(flags & afm::F_K0)) kind = afm::KIND_MTP;
        c.af_kind[b] = kind | (I(0, 3) ? 0 : afm::KIND_GREEDY);
        if (kind == afm::KIND_COPY)  c.k_max[b] = c.af_copy_k[b] = I(1, 3);
        if (kind == afm::KIND_PLAIN) c.k_max[b] = 0;
        if (kind != afm::KIND_MTP)   c.k_min[b] = 1;
    }
}

static void test_invariants() {
    long zero = 0, lanes = 0;
    for (int it = 0; it < 200000; ++it) {
        FusedMultiSpecCfg c = random_cfg(I(2, 8));
        const int32_t flags = (I(0, 1) ? afm::F_K0 : 0) | (I(0, 1) ? afm::F_CONF_CAP : 0);
        random_kinds(c, flags);
        if (it & 1) c.r_cap = I(2 * c.B, 4 * c.B);      // NC_ setting below the default of 4 rows per lane
        Stats st[32]; random_stats(st, 32);
        int32_t k[8] = {};
        run_policy(c, st, k);
        int R = 0, need = 0, least = 0;                 // least: rows that no cap can take away
        for (int b = 0; b < c.B; ++b) {
            R += k[b] + 1;
            const int kind = afm::kind_of(c, b);
            if (kind == afm::KIND_COPY)  CHECK(k[b] == c.af_copy_k[b], "copy it=%d", it);
            if (kind == afm::KIND_PLAIN) CHECK(k[b] == 0, "plain it=%d", it);
            if (kind == afm::KIND_MTP) {
                CHECK(k[b] >= ((flags & afm::F_K0) ? 0 : 1) && k[b] <= std::max(1, static_cast<int>(c.k_max[b])), "depth it=%d", it);
                CHECK(k[b] >= c.k_min[b] || c.k_min[b] <= 1, "k_min it=%d", it);
                ++lanes; zero += k[b] == 0;
            }
            need += k[b];
            least += 1 + (kind == afm::KIND_COPY ? static_cast<int>(c.af_copy_k[b]) : kind == afm::KIND_PLAIN ? 0 : std::max(1, static_cast<int>(c.k_min[b])));
        }
        // A lane forced to depth 3 takes its last row after the depth 1 test has seen the cap (upstream does the same)
        const bool forced3 = std::any_of(c.k_min, c.k_min + c.B, [](int32_t m) { return m >= 3; });
        CHECK((forced3 || R <= std::max(static_cast<int>(c.r_cap), least)) && R <= 4 * c.B && R >= afm::first_trunk_rows(c.B, flags), "rows it=%d R=%d", it, R);
        CHECK(need <= 32 - c.B, "pairs it=%d", it);
        // Greedy lanes write no draft statistics. What an earlier step left there must not matter.
        {
            Stats s2[32], other[32]; std::memcpy(s2, st, sizeof st); random_stats(other, 32);
            for (int b = 0; b < c.B; ++b) if (afm::greedy_of(c, b)) std::copy_n(other + b * 4, 4, s2 + b * 4);
            int32_t k2[8] = {};
            run_policy(c, s2, k2);
            CHECK(!std::memcmp(k, k2, sizeof k), "greedy it=%d", it);
        }
        // Depth 0 must not react to the sampled token, whatever q it had
        if (flags & afm::F_K0) {
            Stats s2[32]; std::memcpy(s2, st, sizeof st);
            for (auto& s : s2) { s.top12_gap = U(0.0f, 1.0f); s.log_q_sampled = U(-9.0f, 0.0f); }
            for (int b = 0; b < c.B; ++b) CHECK(afm::wants_k0(c, st, b) == afm::wants_k0(c, s2, b), "k0 it=%d", it);
        }
    }
    CHECK(zero > lanes / 100 && zero < lanes, "K0 share %ld of %ld", zero, lanes);
    std::printf("invariants: ok, %ld of %ld MTP lanes chose no draft\n", zero, lanes);
}

// ---- 3. Exact distribution ----------------------------------------------------------------------------------------------------------
constexpr int V = 3, L = 5;   // vocabulary, output length compared

struct Model {   // next token distributions that depend on the last two tokens
    double p[V + 1][V][V], q[V + 1][V][V];
    double temp;
};
static void random_dist(double* d, bool zeros) {
    double z = 0;
    for (int i = 0; i < V; ++i) { d[i] = (zeros && I(0, 4) == 0) ? 0.0 : std::exp(U(-2.0f, 2.0f)); z += d[i]; }
    if (z == 0) { d[I(0, V - 1)] = 1; z = 1; }
    for (int i = 0; i < V; ++i) d[i] /= z;
}
static Model random_model(double temp) {
    Model m;
    m.temp = temp;
    for (int a = 0; a <= V; ++a) for (int b = 0; b < V; ++b) {
        random_dist(m.p[a][b], true);
        // The draft follows the target loosely. `temp` is the draft temperature (AF_DRAFT_CAL_ALL changes nothing else).
        double z = 0;
        double noise[V]; random_dist(noise, false);
        for (int i = 0; i < V; ++i) { m.q[a][b][i] = std::pow(0.6 * m.p[a][b][i] + 0.4 * noise[i], 1.0 / temp); z += m.q[a][b][i]; }
        for (int i = 0; i < V; ++i) m.q[a][b][i] /= z;
        if (I(0, 3) == 0) {   // min_p removed a token from the proposal
            int drop = 0; for (int i = 1; i < V; ++i) if (m.q[a][b][i] < m.q[a][b][drop]) drop = i;
            z = 1.0 - m.q[a][b][drop]; m.q[a][b][drop] = 0;
            for (int i = 0; i < V; ++i) m.q[a][b][i] /= z;
        }
    }
    return m;
}
struct Seq { int n = 0; int t[8] = {}; };
static const double* row(const double (*tab)[V][V], const Seq& s) {   // position 0 follows context (start, 0)
    const int a = s.n >= 2 ? s.t[s.n - 2] : V, b = s.n >= 1 ? s.t[s.n - 1] : 0;
    return tab[a][b];
}
static int argmax(const double* d) { int m = 0; for (int i = 1; i < V; ++i) if (d[i] > d[m]) m = i; return m; }

using Dist = std::array<double, 243>;   // V^L
static void extend(const Model& m, bool greedy, Seq s, double w, Dist& out) {
    if (w == 0) return;
    if (s.n >= L) { int id = 0; for (int i = 0; i < L; ++i) id = id * V + s.t[i]; out[id] += w; return; }
    const double* p = row(m.p, s);
    for (int v = 0; v < V; ++v) {
        const double pv = greedy ? (v == argmax(p) ? 1.0 : 0.0) : p[v];
        if (pv > 0) { Seq n = s; n.t[n.n++] = v; extend(m, greedy, n, w * pv, out); }
    }
}
// Block verification as in dist_pv_k3_block_verify_kernel. `mode`: 0 none, 1 copied tokens, 2 sampled tokens.
static void verify(const Model& m, int mode, bool greedy, const Seq& draft, int k, double w, Dist& out) {
    Seq pre;
    double ws[8] = {1.0}, D[8] = {}, res[8][V] = {};
    for (int i = 0; i <= k; ++i) {
        const double* p = row(m.p, pre);
        if (greedy) {
            const int a = argmax(p);
            if (i == k || a != draft.t[i]) { Seq o = pre; o.t[o.n++] = a; extend(m, true, o, w, out); return; }
        } else if (i < k) {
            const double* q = row(m.q, pre);
            const int x = draft.t[i];
            const double qx = mode == 1 ? 1.0 : q[x];
            ws[i + 1] = std::min(1.0, ws[i] * p[x] / qx);
            for (int v = 0; v < V; ++v) {
                const double qv = mode == 1 ? (v == x ? 1.0 : 0.0) : q[v];
                res[i][v] = std::max(0.0, ws[i] * p[v] - qv); D[i] += res[i][v];
            }
        } else {
            for (int v = 0; v < V; ++v) res[i][v] = p[v];
        }
        if (i < k) pre.t[pre.n++] = draft.t[i];
    }
    double left = w;
    auto finish = [&](int tau, double pr) {
        if (pr <= 0) return;
        double z = 0; for (int v = 0; v < V; ++v) z += res[tau][v];
        Seq o; o.n = tau; std::copy(draft.t, draft.t + tau, o.t);
        for (int v = 0; v < V; ++v) if (res[tau][v] > 0) { Seq n = o; n.t[n.n++] = v; extend(m, false, n, pr * res[tau][v] / z, out); }
    };
    finish(k, left * ws[k]); left *= 1.0 - ws[k];
    for (int j = k - 1; j >= 1; --j) {
        const double h = D[j] + 1.0 - ws[j] > 0 ? D[j] / (D[j] + 1.0 - ws[j]) : 0.0;
        finish(j, left * h); left *= 1.0 - h;
    }
    if (k > 0) finish(0, left);
}

enum Wrong { RIGHT = 0, K0_BY_Q = 1, CUT_BY_Q = 2 };

struct Enum {
    const Model* m; FusedMultiSpecCfg c; Wrong wrong;
    Dist out[2];

    void wave(int depth, const int* act, int n, int i, Seq* dr, Stats* st, double w, FusedMultiSpecState s, std::array<int32_t, 8> k) {
        if (w == 0) return;
        if (i < n) {   // draft one token for lane act[i]
            const int b = act[i];
            const double* q = row(m[b].q, dr[b]);
            double H = 0, pm = 0;
            for (int v = 0; v < V; ++v) { pm = std::max(pm, q[v]); if (q[v] > 0) H -= q[v] * std::log(q[v]); }
            const bool det = afm::greedy_of(c, b) || afm::kind_of(c, b) != afm::KIND_MTP;
            for (int v = 0; v < V; ++v) {
                const double qv = det ? (v == argmax(q) ? 1.0 : 0.0) : q[v];
                if (qv == 0) continue;
                Seq keep = dr[b]; const Stats old = st[b * 4 + depth];
                dr[b].t[dr[b].n++] = v;
                st[b * 4 + depth] = Stats{static_cast<float>(pm), static_cast<float>(q[v]), static_cast<float>(H), 0.0f, V};
                wave(depth, act, n, i + 1, dr, st, w * qv, s, k);
                dr[b] = keep; st[b * 4 + depth] = old;
            }
            return;
        }
        int next = 0;
        if (depth == 0)      next = afm::decide_d1(c, st, s, k.data());
        else if (depth == 1) next = afm::decide_d2(c, st, s, k.data());
        else if (depth == 2) next = (s.m2 < c.B && afm::decide_d3(c, st, s, k.data()) >= 0) ? 1 : 0;
        if (next > 0) {
            const FusedMultiSpecState held = s;   // owns the list of active lanes during the recursion
            wave(depth + 1, depth == 0 ? held.active_d1 : depth == 1 ? held.active_d2 : held.active_d3, next, 0, dr, st, w, held, k);
            return;
        }
        for (int b = 0; b < c.B; ++b) {
            const int kind = afm::kind_of(c, b);
            Seq d = dr[b];
            int kk = k[b];
            if (kind == afm::KIND_COPY) { d.n = kk; for (int j = 0; j < kk; ++j) d.t[j] = c.af_copy_tok[b][j]; }
            if (kind == afm::KIND_MTP && wrong == K0_BY_Q && st[b * 4].top12_gap < 0.35f) kk = 0;
            if (kind == afm::KIND_MTP && wrong == CUT_BY_Q && kk >= 2 && st[b * 4 + kk - 1].top12_gap < 0.35f) --kk;
            verify(m[b], kind == afm::KIND_COPY ? 1 : 2, afm::greedy_of(c, b), d, kk, w, out[b]);
        }
    }
    double worst_tv() {
        for (auto& o : out) o.fill(0.0);
        Seq dr[8]; Stats st[32] = {}; const int all[2] = {0, 1};
        wave(0, all, c.B, 0, dr, st, 1.0, FusedMultiSpecState{}, {});
        double worst = 0;
        for (int b = 0; b < c.B; ++b) {
            Dist ref{}; extend(m[b], afm::greedy_of(c, b), Seq{}, 1.0, ref);
            double tv = 0; for (size_t i = 0; i < ref.size(); ++i) tv += 0.5 * std::fabs(ref[i] - out[b][i]);
            worst = std::max(worst, tv);
        }
        return worst;
    }
};

static void test_exact() {
    double worst = 0, bad_k0 = 0, bad_cut = 0;
    for (int it = 0; it < 400; ++it) {
        Model m[2] = {random_model(U(0.6f, 1.3f)), random_model(U(0.6f, 1.3f))};
        Enum e{};
        e.m = m; e.c = random_cfg(2);
        random_kinds(e.c, (it & 1 ? afm::F_K0 : 0) | (it & 2 ? afm::F_CONF_CAP : 0));
        if (it % 4 == 0) for (int b = 0; b < 2; ++b) { e.c.af_kind[b] = 0; e.c.k_max[b] = 4; }
        e.c.r_cap = I(5, 8);     // tight caps couple the lanes. Copy lanes need room first.
        int base = 0; for (int b = 0; b < 2; ++b) base += (afm::kind_of(e.c, b) == afm::KIND_COPY ? e.c.af_copy_k[b] : 1) + 1;
        e.c.r_cap = std::max(e.c.r_cap, base);
        for (int b = 0; b < 2; ++b) for (int j = 0; j < 4; ++j) e.c.af_copy_tok[b][j] = I(0, V - 1);
        e.wrong = RIGHT;    worst   = std::max(worst, e.worst_tv());
        e.wrong = K0_BY_Q;  bad_k0  = std::max(bad_k0, e.worst_tv());
        e.wrong = CUT_BY_Q; bad_cut = std::max(bad_cut, e.worst_tv());
    }
    CHECK(worst < 1e-10, "total variation %.3g", worst);
    CHECK(bad_k0 > 1e-3 && bad_cut > 1e-3, "the wrong policies were not detected: %.3g %.3g", bad_k0, bad_cut);
    std::printf("exact enumeration, 400 models x 2 lanes: total variation %.1e (dropping a draft by its value: %.3f and %.3f)\n", worst, bad_k0, bad_cut);
}

static void test_greedy_conf() {
    // With F_GREEDY_CONF, greedy lanes consume P809 T=1 confidence stats rather than blind EMA defaults.
    FusedMultiSpecCfg c{};
    c.B = 2; c.r_cap = 8; c.rho = 0.08f;
    c.cost_k2_ms = 2.0f; c.cost_k3_ms = 2.0f; c.cost_k4_ms = 2.5f;
    c.q_k4_thresh = 0.45f; c.af_cost_k1_ms = 2.0f;
    c.af_flags = afm::F_ACTIVE | afm::F_CONF_CAP | afm::F_GREEDY_CONF;
    for (int b = 0; b < 2; ++b) {
        c.k_max[b] = 4; c.k_min[b] = 1;
        c.af_kind[b] = afm::KIND_MTP | afm::KIND_GREEDY;
        c.sw_ema[b][0] = 0.75f; c.sw_ema[b][1] = 0.55f; c.sw_ema[b][2] = 0.40f; c.sw_ema[b][3] = 0.30f;
    }
    Stats hi[32] = {}, lo[32] = {};
    for (int i = 0; i < 32; ++i) {
        hi[i] = Stats{0.98f, 0.96f, 0.05f, -0.02f, 2};
        lo[i] = Stats{0.05f, 0.01f, 3.80f, -3.00f, 100};
    }
    int32_t k_hi[8] = {}, k_lo[8] = {};
    run_policy(c, hi, k_hi);
    run_policy(c, lo, k_lo);
    CHECK(k_hi[0] > k_lo[0], "F_GREEDY_CONF high-conf %d should exceed low-conf %d", k_hi[0], k_lo[0]);
    CHECK(k_hi[0] >= 3 && k_lo[0] <= 2, "F_GREEDY_CONF expected separation got hi=%d lo=%d", k_hi[0], k_lo[0]);
    std::printf("greedy P809 confidence: ok (hi K=%d, lo K=%d)\n", k_hi[0], k_lo[0]);
}

int main() {
    test_parity();
    test_invariants();
    test_exact();
    test_greedy_conf();
    std::printf(fails ? "af multi decide: %d failures\n" : "af multi decide: ok\n", fails);
    return fails ? 1 : 0;
}
