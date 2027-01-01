#include "nc_graph_lru.h"
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
static void want(const char* name, long got, long exp) {
    std::printf("%s %s (%ld)\n", got == exp ? "[PASS]" : "[FAIL]", name, got);
    if (got != exp) std::exit(1);
}
int main() {
    using nc::GraphLru;
    want("no limit", static_cast<long>(GraphLru::excess(500, 3, 0)), 0);
    want("fits", static_cast<long>(GraphLru::excess(10, 2, 12)), 0);
    want("one over", static_cast<long>(GraphLru::excess(12, 1, 12)), 1);
    want("several incoming", static_cast<long>(GraphLru::excess(12, 8, 16)), 4);
    want("never more than kept", static_cast<long>(GraphLru::excess(3, 40, 8)), 3);

    GraphLru lru;
    std::unordered_map<uint64_t, int> trunk{{1, 0}, {2, 0}, {3, 0}}, mtp{{1, 0}, {9, 0}};
    lru.touch(nc::GK_TRUNK, 1); lru.touch(nc::GK_MTP_DRAFT, 1); lru.touch(nc::GK_TRUNK, 2);
    lru.touch(nc::GK_MTP_DRAFT, 9); lru.touch(nc::GK_TRUNK, 3); lru.touch(nc::GK_TRUNK, 1);
    auto pick = [&]() { nc::GraphVictim v; lru.scan(nc::GK_TRUNK, trunk, v); lru.scan(nc::GK_MTP_DRAFT, mtp, v); return v; };
    nc::GraphVictim v = pick();
    want("oldest is the other table, same key number", v.kind == nc::GK_MTP_DRAFT && v.key == 1 ? 1 : 0, 1);
    mtp.erase(1); lru.forget(nc::GK_MTP_DRAFT, 1);
    v = pick();
    want("then trunk 2 (trunk 1 was used again)", v.kind == nc::GK_TRUNK && v.key == 2 ? 1 : 0, 1);
    trunk.erase(2); lru.forget(nc::GK_TRUNK, 2);
    trunk[7] = 0;   // captured but never launched
    v = pick();
    want("a never-launched graph goes first", v.kind == nc::GK_TRUNK && v.key == 7 ? 1 : 0, 1);
    trunk.erase(7);
    v = pick();
    want("then mtp 9", v.kind == nc::GK_MTP_DRAFT && v.key == 9 ? 1 : 0, 1);
    std::unordered_map<uint64_t, int> none;
    nc::GraphVictim e; lru.scan(nc::GK_FUSED, none, e);
    want("empty table gives no victim", e.kind, -1);
}
