#pragma once
// Keep at most N captured CUDA graphs; the least recently used ones are destroyed first.
// Every use site re-captures a missing graph, so dropping one only costs a capture.
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace nc {

enum GraphKind : int {
    GK_TRUNK = 0, GK_EXT_TRUNK, GK_MTP_DRAFT, GK_FUSED, GK_FUSED_TRUNK, GK_MTP_CACHE, GK_COUNT
};

struct GraphVictim {
    int      kind = -1;
    uint64_t key  = 0;
    uint64_t tick = ~0ULL;
};

class GraphLru {
public:
    void touch(int kind, uint64_t key) { last_[kind][key] = ++tick_; }
    void forget(int kind, uint64_t key) { last_[kind].erase(key); }
    uint64_t last(int kind, uint64_t key) const {
        auto it = last_[kind].find(key);
        return it == last_[kind].end() ? 0 : it->second;   // never launched = oldest
    }
    // How many graphs must go so that kept + incoming fits in max_keep (max_keep <= 0: no limit).
    static size_t excess(size_t kept, size_t incoming, long max_keep) {
        if (max_keep <= 0) return 0;
        const size_t cap = static_cast<size_t>(max_keep);
        if (kept + incoming <= cap) return 0;
        const size_t over = kept + incoming - cap;
        return over < kept ? over : kept;
    }
    // Offer every graph of one table; v ends up as the least recently used one seen so far.
    template <class Map>
    void scan(int kind, const Map& m, GraphVictim& v) const {
        for (const auto& kv : m) {
            const uint64_t t = last(kind, kv.first);
            if (t < v.tick) { v.kind = kind; v.key = kv.first; v.tick = t; }
        }
    }

private:
    std::unordered_map<uint64_t, uint64_t> last_[GK_COUNT];
    uint64_t tick_ = 0;
};

} // namespace nc
