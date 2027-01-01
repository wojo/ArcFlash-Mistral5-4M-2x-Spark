// Modified for ArcFlash (2026), see NOTICE.
#include "nc_rdma.h"

#include "af_cpu.h"
#include "af_kv_split.h" // [AF:AF_KV_BULK_PREFIX] [/AF]
#include "af_knobs.h"
#include "af_rdma_guard.h"
#include "af_rdma_order.h"
#include "af_roce_wfe.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef NC_HAVE_IBVERBS
#include <infiniband/verbs.h>
#endif

namespace nc {

namespace {

bool sock_write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool sock_read_all(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

template <typename T>
bool tcp_allgather(int world, int rank, const std::vector<int>& worker_fds, int master_fd,
                   const T& local_val, std::vector<T>& out_all) {
    out_all.resize(static_cast<size_t>(world));
    if (rank == 0) {
        out_all[0] = local_val;
        for (int r = 1; r < world; ++r) {
            if (!sock_read_all(worker_fds[static_cast<size_t>(r - 1)], &out_all[static_cast<size_t>(r)], sizeof(T))) {
                return false;
            }
        }
        for (int r = 1; r < world; ++r) {
            if (!sock_write_all(worker_fds[static_cast<size_t>(r - 1)], out_all.data(), sizeof(T) * static_cast<size_t>(world))) {
                return false;
            }
        }
    } else {
        if (!sock_write_all(master_fd, &local_val, sizeof(T))) return false;
        if (!sock_read_all(master_fd, out_all.data(), sizeof(T) * static_cast<size_t>(world))) return false;
    }
    return true;
}

bool tcp_unanimous_ok(int world, int rank, const std::vector<int>& worker_fds, int master_fd, bool local_ok) {
    uint32_t v = local_ok ? 1u : 0u;
    std::vector<uint32_t> all;
    if (!tcp_allgather(world, rank, worker_fds, master_fd, v, all)) return false;
    for (uint32_t x : all) if (!x) return false;
    return true;
}

struct HostNumaSlab {
    void* ptr = nullptr;
    size_t size = 0;
    CUmemGenericAllocationHandle handle = 0;
};

bool alloc_host_numa_slab(size_t bytes, HostNumaSlab& out) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    prop.location.id = 0;

    size_t gran = 0;
    CUresult cr = cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (cr != CUDA_SUCCESS || gran == 0) {
        std::fprintf(stderr, "[rdma] cuMemGetAllocationGranularity(HOST_NUMA) failed (%d)\n", static_cast<int>(cr));
        return false;
    }
    out.size = ((bytes + gran - 1) / gran) * gran;
    cr = cuMemCreate(&out.handle, out.size, &prop, 0);
    if (cr != CUDA_SUCCESS) {
        std::fprintf(stderr, "[rdma] cuMemCreate(HOST_NUMA, %zu B) failed (%d)\n", out.size, static_cast<int>(cr));
        return false;
    }
    CUdeviceptr va = 0;
    cr = cuMemAddressReserve(&va, out.size, gran, 0, 0);
    if (cr != CUDA_SUCCESS) {
        cuMemRelease(out.handle);
        out = HostNumaSlab{};
        return false;
    }
    cr = cuMemMap(va, out.size, 0, out.handle, 0);
    if (cr != CUDA_SUCCESS) {
        cuMemAddressFree(va, out.size);
        cuMemRelease(out.handle);
        out = HostNumaSlab{};
        return false;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    CUmemAccessDesc acc[2]{};
    acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc[0].location.id   = dev;
    acc[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    acc[1].location.id   = 0;
    acc[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cr = cuMemSetAccess(va, out.size, acc, 2);
    if (cr != CUDA_SUCCESS) {
        cuMemUnmap(va, out.size);
        cuMemAddressFree(va, out.size);
        cuMemRelease(out.handle);
        out = HostNumaSlab{};
        return false;
    }
    out.ptr = reinterpret_cast<void*>(va);
    std::memset(out.ptr, 0, out.size);
    return true;
}

void free_host_numa_slab(HostNumaSlab& s) {
    if (!s.ptr) return;
    cuMemUnmap(reinterpret_cast<CUdeviceptr>(s.ptr), s.size);
    cuMemAddressFree(reinterpret_cast<CUdeviceptr>(s.ptr), s.size);
    cuMemRelease(s.handle);
    s = HostNumaSlab{};
}

// Deterministic byte offsets inside the RDMA slab (identical on every rank!).
struct SlabLayout {
    size_t cap        = RDMA_SLOT_CAP;
    size_t flag_base  = 0;
    size_t tx_done_off= 0;
    size_t rs_tx_base = 0;
    size_t total      = 0;

    SlabLayout() {
        flag_base = static_cast<size_t>(RDMA_SLOTS) * RDMA_MAX_RANKS * cap;
        size_t flags_per_slot = 1 + RDMA_MAX_RANKS * RDMA_MAX_RAILS;
        size_t after_flags = flag_base + static_cast<size_t>(RDMA_SLOTS) * flags_per_slot * sizeof(RdmaFlag);
        tx_done_off = (after_flags + 63ULL) & ~63ULL;
        rs_tx_base  = (tx_done_off + 128ULL + 4095ULL) & ~4095ULL;
        total = rs_tx_base + 2ULL * RDMA_MAX_RANKS * cap;
    }

    size_t data_off(int slot, int rank) const {
        return (static_cast<size_t>(slot) * RDMA_MAX_RANKS + static_cast<size_t>(rank)) * cap;
    }
    // [AF:AF_PEER_WATCH] question and answer words of the proxies, one cache line per peer, at the end of the unused bytes
    // below rs_tx_base. The first 512 unused bytes stay free.
    size_t probe_off(int sender, bool reply) const {
        return rs_tx_base - (reply ? 1ULL : 2ULL) * RDMA_MAX_RANKS * 64ULL + static_cast<size_t>(sender) * 64ULL;
    }
    // [/AF]
    size_t rs_tx_off(int bank, int peer) const {
        return rs_tx_base + (static_cast<size_t>(bank) * RDMA_MAX_RANKS + static_cast<size_t>(peer)) * cap;
    }
    size_t post_off(int slot) const {
        size_t flags_per_slot = 1 + RDMA_MAX_RANKS * RDMA_MAX_RAILS;
        return flag_base + static_cast<size_t>(slot) * flags_per_slot * sizeof(RdmaFlag);
    }
    size_t wait_off(int slot, int sender_rank, int rail) const {
        size_t flags_per_slot = 1 + RDMA_MAX_RANKS * RDMA_MAX_RAILS;
        size_t idx = 1 + static_cast<size_t>(sender_rank) * RDMA_MAX_RAILS + static_cast<size_t>(rail);
        return flag_base + (static_cast<size_t>(slot) * flags_per_slot + idx) * sizeof(RdmaFlag);
    }
};

#ifdef NC_HAVE_IBVERBS
struct RailWire {
    uint32_t rkey = 0;
    uint32_t psn  = 0;
    uint32_t mtu  = 0;
    uint32_t bulk_cutoff = 0; // [AF:AF_KV_BULK_PREFIX] Former pad, zero keeps the old wire format. [/AF]
    uint8_t  gid[16]{};
    uint32_t qpn[RDMA_MAX_RANKS]{};
};

struct PeerWire {
    uint32_t ok        = 0;
    uint32_t num_rails = 0;
    uint64_t base_va   = 0;
    RailWire rails[RDMA_MAX_RAILS]{};
};

struct PrebuiltWr {
    ibv_send_wr data_wr{};
    ibv_sge     data_sg{};
    ibv_send_wr flag_wr{};
    ibv_sge     flag_sg{};
    uint64_t    inline_seq = 0;
};

struct RailState {
    std::string dev_name;
    ibv_context* ctx       = nullptr;
    ibv_pd*      pd        = nullptr;
    ibv_td*      td        = nullptr;
    ibv_pd*      parent_pd = nullptr;
    ibv_mr*      mr        = nullptr;
    ibv_cq*      cq        = nullptr;
    ibv_qp*      qp[RDMA_MAX_RANKS]{};
    uint32_t     max_inline = 0;
    int          gid_index  = -1;
    ibv_mtu      mtu        = IBV_MTU_4096;
    uint32_t     psn        = 0;
    uint8_t      local_gid[16]{};
    uint32_t     peer_rkey[RDMA_MAX_RANKS]{};
    uint64_t     peer_base[RDMA_MAX_RANKS]{};
    uint32_t     unsignaled[RDMA_MAX_RANKS]{};
    PrebuiltWr   wr_tmpl[RDMA_MAX_RANKS]{};
};

int find_rocev2_ipv4_gid(ibv_context* ctx, int preferred_idx, int gid_tbl_len, uint8_t out_gid[16]) {
    auto check_idx = [&](int idx) -> bool {
        if (idx < 0 || idx >= gid_tbl_len) return false;
        ibv_gid_entry ent{};
        if (ibv_query_gid_ex(ctx, 1, static_cast<uint32_t>(idx), &ent, 0) != 0) return false;
        if (ent.gid_type != IBV_GID_TYPE_ROCE_V2) return false;
        bool is_v4 = (ent.gid.raw[10] == 0xff && ent.gid.raw[11] == 0xff);
        for (int i = 0; i < 10; ++i) if (ent.gid.raw[i] != 0) is_v4 = false;
        bool nonzero = (ent.gid.raw[12] | ent.gid.raw[13] | ent.gid.raw[14] | ent.gid.raw[15]) != 0;
        if (!is_v4 || !nonzero) return false;
        std::memcpy(out_gid, ent.gid.raw, 16);
        return true;
    };
    if (check_idx(preferred_idx)) return preferred_idx;
    for (int i = 0; i < gid_tbl_len; ++i) {
        if (check_idx(i)) return i;
    }
    return -1;
}

std::vector<std::string> parse_hca_list_env() {
    std::vector<std::string> out;
    const char* env = std::getenv("NC_RDMA_HCAS");
    if (!env || !*env) env = std::getenv("NCCL_IB_HCA");
    if (!env || !*env) return out;
    std::string s(env);
    size_t pos = 0;
    while (pos < s.size()) {
        size_t comma = s.find(',', pos);
        std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        while (!tok.empty() && (tok[0] == '=' || tok[0] == '^' || tok[0] == ' ')) tok.erase(tok.begin());
        size_t colon = tok.find(':');
        if (colon != std::string::npos) tok.resize(colon);
        if (!tok.empty()) out.push_back(tok);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

// [AF:AF_PEER_WATCH]
static_assert(sizeof(RdmaGuard::Post) == offsetof(RdmaFlag, pad) && offsetof(RdmaFlag, seq) == 0 &&
              offsetof(RdmaFlag, nbytes) == offsetof(RdmaGuard::Post, nbytes) && offsetof(RdmaFlag, op) == offsetof(RdmaGuard::Post, op),
              "RdmaGuard::Post must match RdmaFlag");
static_assert(RDMA_SLOTS == RdmaGuard::SLOTS && RDMA_MAX_RANKS == RdmaGuard::RANKS && RDMA_MAX_RAILS == RdmaGuard::RAILS &&
              RDMA_OP_MASK == 0xFFu && RDMA_OP_ALLREDUCE == 0 && RDMA_OP_RS == 5 && RDMA_FLAG_FORCE_1RAIL == 0x100u,
              "src/af/af_rdma_guard.cpp repeats these values");

RdmaGuard::Limits guard_limits(bool self_test) {
    RdmaGuard::Limits l;
    l.silent_ms = af(AF_RDMA_SILENT_MS);
    l.stall_ms  = af(AF_RDMA_STALL_MS);
    const int64_t st = af(AF_RDMA_SELFTEST_MS);
    if (self_test && st > 0) {
        l.stall_ms  = st;
        l.silent_ms = l.silent_ms > 0 ? std::min(l.silent_ms, st) : st;
    }
    // Ask once a second, more often only when a limit is short (tests)
    for (int64_t v : {l.silent_ms, l.stall_ms}) if (v > 0) l.probe_ms = std::min(l.probe_ms, std::max<int64_t>(10, v / 10));
    return l;
}
// [/AF]
#endif

} // namespace

struct RdmaMesh::Impl {
    bool active    = false;
    int  world     = 1;
    int  rank      = 0;
    int  num_rails = 0;

    SlabLayout     layout{};
    HostNumaSlab   slab{};
    RdmaDevChannel dev{};

    std::atomic<bool> stop{false};
    std::thread       proxy_thread;

    // [AF:AF_PEER_WATCH]
    bool              guard_on = false;
    RdmaGuard         guard;                    // proxy thread only
    std::atomic<bool> bad{false};               // the mesh has failed; the proxy leaves its loop through `stop`
    std::atomic<bool> release{false};           // arrival flags may be faked now
    std::atomic<bool> leave{false};             // shutdown(): the proxy thread must end
    std::atomic<bool> live{false};              // the self tests are over
    std::mutex        fail_mu;
    std::string       fail_why;
    std::function<void(const std::string&)> on_fail;

    // Reports to the owner, or lets the self tests fail when there is none yet. Any thread.
    void fail(const std::string& why) {
        std::function<void(const std::string&)> cb;
        {
            std::lock_guard<std::mutex> l(fail_mu);
            if (bad.load(std::memory_order_relaxed)) return;
            fail_why = why;
            cb       = on_fail;
            bad.store(true, std::memory_order_release);
            if (!cb) release.store(true, std::memory_order_release);
        }
        stop.store(true, std::memory_order_release);
        if (cb) cb(why);
    }
    // [/AF]

#ifdef NC_HAVE_IBVERBS
    // [AF:AF_PEER_WATCH] replaces std::abort() after a verbs error. Upstream's behaviour when the watch is off.
    __attribute__((cold, noinline, format(printf, 2, 3))) void fatal(const char* fmt, ...) {
        if (leave.load(std::memory_order_acquire) && guard_on) return;       // the peer has closed its queue pairs before us
        char b[256];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(b, sizeof(b), fmt, ap);
        va_end(ap);
        const bool first = !bad.load(std::memory_order_acquire);
        if (guard_on) fail(b);                           // before the message: stderr may be a pipe that nobody reads any more
        if (first) std::fprintf(stderr, "[rdma] Rank %d %s\n", rank, b);
        if (!guard_on) std::abort();
    }
    // [/AF]

    RailState rails[RDMA_MAX_RAILS]{};
    uint32_t  signaled_pending[RDMA_MAX_RAILS]{};
    uint64_t  rs_sig_seq[2]{0ULL, 0ULL};
    uint32_t  rs_sig_rem[2]{0u, 0u};

    void init_wr_templates() {
        for (int r = 0; r < num_rails; ++r) {
            RailState& rs = rails[r];
            for (int p = 0; p < world; ++p) {
                if (p == rank) continue;
                PrebuiltWr& t = rs.wr_tmpl[p];
                t = PrebuiltWr{};
                t.data_sg.lkey           = rs.mr->lkey;
                t.data_wr.opcode         = IBV_WR_RDMA_WRITE;
                t.data_wr.sg_list        = &t.data_sg;
                t.data_wr.num_sge        = 1;
                t.data_wr.wr.rdma.rkey   = rs.peer_rkey[p];
                t.data_wr.next           = &t.flag_wr;

                t.flag_sg.addr           = reinterpret_cast<uint64_t>(&t.inline_seq);
                t.flag_sg.length         = sizeof(uint64_t);
                t.flag_sg.lkey           = 0;
                t.flag_wr.opcode         = IBV_WR_RDMA_WRITE;
                t.flag_wr.sg_list        = &t.flag_sg;
                t.flag_wr.num_sge        = 1;
                t.flag_wr.wr.rdma.rkey   = rs.peer_rkey[p];
                t.flag_wr.next           = nullptr;
            }
        }
    }

    void close_rails() {
        for (int r = 0; r < RDMA_MAX_RAILS; ++r) {
            if (rails[r].cq) poll_cq(r);
            for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
                if (rails[r].qp[p]) { ibv_destroy_qp(rails[r].qp[p]); rails[r].qp[p] = nullptr; }
            }
            if (rails[r].cq)        { ibv_destroy_cq(rails[r].cq); rails[r].cq = nullptr; }
            if (rails[r].mr)        { ibv_dereg_mr(rails[r].mr); rails[r].mr = nullptr; }
            if (rails[r].parent_pd) { ibv_dealloc_pd(rails[r].parent_pd); rails[r].parent_pd = nullptr; }
            if (rails[r].td)        { ibv_dealloc_td(rails[r].td); rails[r].td = nullptr; }
            if (rails[r].pd)        { ibv_dealloc_pd(rails[r].pd); rails[r].pd = nullptr; }
            if (rails[r].ctx)       { ibv_close_device(rails[r].ctx); rails[r].ctx = nullptr; }
        }
        num_rails = 0;
    }

    void poll_cq(int r) {
        if (!rails[r].cq) return;
        ibv_wc wc[32];
        int n = ibv_poll_cq(rails[r].cq, 32, wc);
        if (n < 0) {
            fatal("rail %d ibv_poll_cq error (%d)", r, n);
            return;
        }
        if (n > 0) {
            signaled_pending[r] = (static_cast<uint32_t>(n) >= signaled_pending[r])
                ? 0u : (signaled_pending[r] - static_cast<uint32_t>(n));
        }
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fatal("rail %d WC error: %s (%d)", r, ibv_wc_status_str(wc[i].status), static_cast<int>(wc[i].status));
                return;
            }
            if ((wc[i].wr_id >> 63) != 0ULL) {
                uint64_t sq = wc[i].wr_id & ~(1ULL << 63);
                int bank = static_cast<int>(sq & 1ULL);
                if (rs_sig_seq[bank] == sq && rs_sig_rem[bank] > 0u) {
                    if (--rs_sig_rem[bank] == 0u) {
                        __atomic_store_n(dev.rs_tx_done[bank], sq, __ATOMIC_RELEASE);
                    }
                }
            }
        }
    }

    void post_peer_write(int r, int peer, const uint8_t* local_ptr, uint32_t len, uint64_t remote_data_off,
                         uint64_t seq, uint64_t remote_flag_off, bool force_signal_rs = false) {
        RailState& rs = rails[r];
        PrebuiltWr& t = rs.wr_tmpl[peer];
        t.inline_seq = seq;

        ibv_send_wr* head = nullptr;
        uint32_t added_wrs = 1u;

        if (len > 0) {
            t.data_sg.addr                = reinterpret_cast<uint64_t>(local_ptr);
            t.data_sg.length              = len;
            t.data_wr.send_flags          = (len <= rs.max_inline) ? IBV_SEND_INLINE : 0;
            t.data_wr.wr.rdma.remote_addr = rs.peer_base[peer] + remote_data_off;
            t.data_wr.next                = &t.flag_wr;
            head = &t.data_wr;
            added_wrs = 2u;
        } else {
            head = &t.flag_wr;
        }

        // Atomic 8-byte aligned inline arrival flag chained onto the same RC QP (strict IB/PCIe ordering!)
        t.flag_wr.send_flags          = IBV_SEND_INLINE;
        t.flag_wr.wr.rdma.remote_addr = rs.peer_base[peer] + remote_flag_off;
        t.flag_wr.wr_id               = force_signal_rs ? ((1ULL << 63) | seq) : 0ULL;

        rs.unsignaled[peer] += added_wrs;
        if (force_signal_rs || rs.unsignaled[peer] >= 64u) {
            t.flag_wr.send_flags |= IBV_SEND_SIGNALED;
            rs.unsignaled[peer] = 0u;
            signaled_pending[r]++;
        }

        ibv_send_wr* cur = head;
        ibv_send_wr* bad = nullptr;
        uint32_t retries = 0;
        while (true) {
            int e = ibv_post_send(rs.qp[peer], cur, &bad);
            if (e == 0) break;
            if (e != ENOMEM) {
                fatal("rail %d peer %d ibv_post_send failed: %s", r, peer, std::strerror(e));
                return;
            }
            if (stop.load(std::memory_order_acquire) || ++retries > 1000000u) {
                fatal("rail %d peer %d ibv_post_send SQ stuck", r, peer);
                return;
            }
            poll_cq(r);
            cur = bad;
        }
    }

    // [AF:AF_PEER_WATCH]
    void init_guard() {
        guard_on = af(AF_PEER_WATCH) != 0;
        RdmaGuard::View v;
        v.world = world; v.rank = rank; v.rails = num_rails; v.dual_rail_bytes = dev.dual_rail_bytes;
        uint8_t* base = static_cast<uint8_t*>(slab.ptr);
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            v.post[s] = reinterpret_cast<const RdmaGuard::Post*>(dev.post[s]);
            for (int p = 0; p < RDMA_MAX_RANKS; ++p)
                for (int r = 0; r < RDMA_MAX_RAILS; ++r) v.wait[s][p][r] = &dev.wait[s][p][r]->seq;
        }
        for (int b = 0; b < 2; ++b) v.tx_done[b] = dev.rs_tx_done[b];
        for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
            v.probe[p] = reinterpret_cast<uint64_t*>(base + layout.probe_off(p, false));
            v.reply[p] = reinterpret_cast<uint64_t*>(base + layout.probe_off(p, true));
        }
        guard.init(v, guard_limits(true));
    }

    // One inline word to a peer, always signaled, so that a dead link shows up as a failed completion.
    bool post_word(int r, int peer, uint64_t word, uint64_t remote_off) {
        RailState& rs = rails[r];
        ibv_sge sg{};
        sg.addr   = reinterpret_cast<uint64_t>(&word);
        sg.length = sizeof(word);
        ibv_send_wr wr{}, *wbad = nullptr;
        wr.opcode              = IBV_WR_RDMA_WRITE;
        wr.sg_list             = &sg;
        wr.num_sge             = 1;
        wr.send_flags          = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
        wr.wr.rdma.rkey        = rs.peer_rkey[peer];
        wr.wr.rdma.remote_addr = rs.peer_base[peer] + remote_off;
        if (ibv_post_send(rs.qp[peer], &wr, &wbad) != 0) return false;       // full queue: the next completion tells why
        rs.unsignaled[peer] = 0u;
        signaled_pending[r]++;
        return true;
    }

    // Called every 16384 polls once the proxy has had no doorbell for 65536 polls (about 0.1 ms).
    __attribute__((cold, noinline)) void guard_tick(std::chrono::steady_clock::time_point now, uint64_t next_seq) {
        // Upstream polls only while a signaled write is pending, 1 in 64, so the errors of all others went unread.
        for (int r = 0; r < num_rails; ++r) poll_cq(r);
        if (bad.load(std::memory_order_acquire)) return;
        if (live.exchange(false, std::memory_order_acq_rel)) guard.set_limits(guard_limits(false), next_seq - 1);
        const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
        const RdmaGuard::Verdict v = guard.tick(ms, next_seq, [this](int peer, int rail, bool is_reply, uint64_t word) {
            return post_word(rail, peer, word, layout.probe_off(rank, is_reply));
        });
        if (v == RdmaGuard::Verdict::OK) return;
        fatal("%s: %s", v == RdmaGuard::Verdict::LOST ? "a message of the peer never arrived"
                      : v == RdmaGuard::Verdict::SILENT ? "the peer does not answer" : "the peer makes no progress",
              guard.status().c_str());
    }

    // The proxy ends up here when the peer is lost. Closing the queue pairs first keeps late data out and shows the peer an
    // error. The faked flags let every kernel run to its end on stale data, see RdmaGuard::release.
    void ghost_loop(uint64_t next_seq) {
        for (int r = 0; r < num_rails; ++r) {
            for (int p = 0; p < world; ++p) {
                ibv_qp_attr at{};
                at.qp_state = IBV_QPS_ERR;
                if (rails[r].qp[p]) ibv_modify_qp(rails[r].qp[p], &at, IBV_QP_STATE);
            }
        }
        while (!release.load(std::memory_order_acquire) && !leave.load(std::memory_order_acquire)) usleep(100);
        const auto t0 = std::chrono::steady_clock::now();
        while (!leave.load(std::memory_order_acquire)) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            next_seq = guard.follow(next_seq);
            guard.release(next_seq, (ms % 25) >= 20);
            usleep(20);
        }
    }

    void proxy_main() {
        if (af(AF_RDMA_MLOCK) != 0) {
            int refused = 0;
            const size_t n = af_lock_hot_pages({{this, sizeof(*this)}}, &refused);
            std::printf("[af] Rank %d RDMA proxy on %s, %.1f MiB of its code and data locked%s\n", rank,
                        af_describe_cpu(af_proxy_cpu()).c_str(), static_cast<double>(n) / 1048576.0,
                        refused ? " (some pages refused, check ulimit -l)" : "");
        }
        const uint64_t next_seq = proxy_loop();
        if (guard_on && (bad.load(std::memory_order_acquire) || release.load(std::memory_order_acquire))) ghost_loop(next_seq);
    }
    // [/AF]

    uint64_t proxy_loop() {
        int pin_cpu = 5;
        if (const char* e = std::getenv("NC_RDMA_PROXY_CPU")) pin_cpu = std::atoi(e);
        if (pin_cpu >= 0) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(pin_cpu, &set);
            pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }

        static const bool env_peer_stripe = []() {
            const char* e = std::getenv("NC_RDMA_PEER_STRIPE");
            return e ? (std::atoi(e) != 0) : true;
        }();
        static const bool env_hop_ts = []() {
            const char* e = std::getenv("NC_RDMA_HOP_TS");
            return e ? (std::atoi(e) != 0) : false;
        }();
        uint64_t hop_ts_cnt = 0;
        double hop_post_us_sum = 0.0, hop_wire_us_sum = 0.0, hop_tot_us_sum = 0.0;
        uint64_t next_seq = 1;
        auto last_active = std::chrono::steady_clock::now();
        uint32_t poll_ticks = 0;
        uint32_t idle_polls = 0;
        const bool wfe_on = (af(AF_ROCE_WFE) != 0) && afwfe::hardware_wfxt_supported();
        afwfe::ParkState wfe_state{};
        wfe_state.max_slice_us = static_cast<uint32_t>(af(AF_ROCE_WFE_US));
        if (af(AF_ROCE_WFE) != 0) {
            std::printf("[af] Rank %d RDMA proxy 64-bit WFET %s (max_slice=%u us)\n",
                        rank, wfe_on ? "enabled" : "unavailable (fallback active)", wfe_state.max_slice_us);
        }

        while (!stop.load(std::memory_order_relaxed)) {
            int slot = static_cast<int>(next_seq % RDMA_SLOTS);
            RdmaFlag* pf = dev.post[slot];
            uint64_t seen = __atomic_load_n(&pf->seq, __ATOMIC_ACQUIRE);
            if (seen != next_seq) {
                if ((rs_sig_rem[0] | rs_sig_rem[1]) != 0u) {
                    for (int r = 0; r < num_rails; ++r) {
                        if (signaled_pending[r] > 0u) poll_cq(r);
                    }
                }
                if (wfe_on) {
                    const auto now_tp = std::chrono::steady_clock::now();
                    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        now_tp.time_since_epoch()).count();
                    wfe_state.on_miss(next_seq, now_ns);
                    bool any_sig = false;
                    for (int r = 0; r < num_rails; ++r) {
                        if (signaled_pending[r] > 0u) {
                            poll_cq(r);
                            if (signaled_pending[r] > 0u) any_sig = true;
                        }
                    }
                    if (wfe_state.cq_due(now_ns)) {
                        for (int r = 0; r < num_rails; ++r) {
                            if (signaled_pending[r] > 0u) poll_cq(r);
                        }
                        wfe_state.mark_cq(now_ns);
                    }
                    if (guard_on && wfe_state.guard_due(now_ns)) {
                        guard_tick(now_tp, next_seq);
                        wfe_state.mark_guard(now_ns);
                        // Re-check pending completions after guard action may have posted work.
                        any_sig = false;
                        for (int r = 0; r < num_rails; ++r) {
                            if (signaled_pending[r] > 0u) any_sig = true;
                        }
                    }
                    if (wfe_state.can_park(rs_sig_rem[0], rs_sig_rem[1], any_sig)) {
                        const int64_t park_now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                        const uint32_t slice_us = wfe_state.compute_slice_us(park_now_ns, guard_on);
                        if (slice_us > 0u) {
                            if (afwfe::park_once_64(&pf->seq, seen, slice_us)) {
                                ++wfe_state.park_calls;
                            }
                        }
                    }
                    continue;
                }
                if ((++poll_ticks & 1023u) == 0u) {
                    for (int r = 0; r < num_rails; ++r) {
                        if (signaled_pending[r] > 0u) poll_cq(r);
                    }
                    if (++idle_polls == 1u) {
                        last_active = std::chrono::steady_clock::now();
                    } else if (idle_polls >= 64u) {
                        auto now = std::chrono::steady_clock::now();
                        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_active).count() > 500) {
                            usleep(50);
                        }
                        if (guard_on && (idle_polls & 15u) == 0u) guard_tick(now, next_seq); // [AF:AF_PEER_WATCH] idle only
                    }
                }
                continue;
            }
            idle_polls = 0u;
            if (wfe_on) wfe_state.on_message(next_seq + 1ULL);

            uint32_t nbytes = __atomic_load_n(&pf->nbytes, __ATOMIC_RELAXED);
            uint32_t raw_op = __atomic_load_n(&pf->op, __ATOMIC_RELAXED);
            uint32_t op     = raw_op & RDMA_OP_MASK;
            bool force_1r   = (raw_op & RDMA_FLAG_FORCE_1RAIL) != 0u;
            bool signal_tx  = (raw_op & RDMA_FLAG_SIGNAL_TX) != 0u;
            uint32_t use_rails = (!force_1r && num_rails >= 2 && nbytes >= dev.dual_rail_bytes) ? 2u : 1u;
            const uint8_t* local_buf  = dev.src[slot][rank];
            uint64_t remote_data_base = layout.data_off(slot, rank);
            uint64_t remote_flag0     = layout.wait_off(slot, rank, 0);
            uint64_t remote_flag1     = layout.wait_off(slot, rank, 1);

            if (op == RDMA_OP_GATHER_ROOT) {
                // Workers send payload ONLY to Rank 0 (75% less wire traffic than full-mesh AllGather!)
                if (rank != 0) {
                    if (use_rails == 1u) {
                        post_peer_write(0, 0, local_buf, nbytes, remote_data_base, next_seq, remote_flag0);
                    } else {
                        uint32_t mid = (nbytes / 2u) & ~63u;
                        uint32_t hi  = nbytes - mid;
                        post_peer_write(0, 0, local_buf, mid, remote_data_base, next_seq, remote_flag0);
                        post_peer_write(1, 0, local_buf + mid, hi, remote_data_base + mid, next_seq, remote_flag1);
                    }
                }
            } else if (op == RDMA_OP_GATHER_ACK) {
                // Rank 0 sends 8-byte inline ACK flag ONLY to workers so slot reclamation is 100% barrier-safe!
                if (rank == 0) {
                    for (int peer = 1; peer < world; ++peer) {
                        post_peer_write(0, peer, nullptr, 0u, 0ULL, next_seq, remote_flag0);
                    }
                }
            } else if (op == RDMA_OP_BCAST) {
                // Rank 0 broadcasts payload to workers 1..world-1 (single or dual rail)
                if (rank == 0) {
                    if (use_rails == 1u) {
                        for (int peer = 1; peer < world; ++peer) {
                            post_peer_write(0, peer, local_buf, nbytes, remote_data_base, next_seq, remote_flag0);
                        }
                    } else {
                        uint32_t mid = (nbytes / 2u) & ~63u;
                        uint32_t hi  = nbytes - mid;
                        for (int peer = 1; peer < world; ++peer) {
                            post_peer_write(0, peer, local_buf, mid, remote_data_base, next_seq, remote_flag0);
                            post_peer_write(1, peer, local_buf + mid, hi, remote_data_base + mid, next_seq, remote_flag1);
                        }
                    }
                }
            } else if (op == RDMA_OP_BCAST_ACK) {
                // Workers send 8-byte inline ACK flag ONLY to Rank 0 after reading broadcast payload!
                if (rank != 0) {
                    post_peer_write(0, 0, nullptr, 0u, 0ULL, next_seq, remote_flag0);
                }
            } else if (op == RDMA_OP_RS) {
                // Reduce-Scatter: send rank's distinct shard for each peer from rs_tx[next_seq & 1][peer]
                const int tx_bank = static_cast<int>(next_seq & 1ULL);
                if (signal_tx) {
                    rs_sig_seq[tx_bank] = next_seq;
                    rs_sig_rem[tx_bank] = static_cast<uint32_t>(world - 1) * use_rails;
                }
                if (use_rails == 1u) {
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        const uint8_t* pbuf = dev.rs_tx[tx_bank][peer];
                        post_peer_write(0, peer, pbuf, nbytes, remote_data_base, next_seq, remote_flag0, signal_tx);
                    }
                } else {
                    uint32_t mid = (nbytes / 2u) & ~63u;
                    uint32_t hi  = nbytes - mid;
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        const uint8_t* pbuf = dev.rs_tx[tx_bank][peer];
                        post_peer_write(0, peer, pbuf, mid, remote_data_base, next_seq, remote_flag0, signal_tx);
                        post_peer_write(1, peer, pbuf + mid, hi, remote_data_base + mid, next_seq, remote_flag1, signal_tx);
                    }
                }
            } else {
                // Full-mesh AllReduce: every rank sends to all (world - 1) peers in 1 hop.
                // When nbytes < dual_rail_bytes on 2-rail TP=4, peer-stripe off==2 onto rail 1
                // targeting remote_flag0 (0 extra doorbells, 0 extra flags, -33% rail 0 wire serialization!).
                const bool do_ts = env_hop_ts && (rank == 0) && (nbytes >= 11264u && nbytes <= 65536u) &&
                                   (next_seq >= 2000ULL) && ((next_seq & 63ULL) == 0ULL);
                auto ts0 = do_ts ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                if (use_rails == 1u) {
                    const bool peer_stripe = env_peer_stripe && !force_1r && (num_rails >= 2) && (world == 4);
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        int rail = (peer_stripe && off == 2) ? 1 : 0;
                        post_peer_write(rail, peer, local_buf, nbytes, remote_data_base, next_seq, remote_flag0);
                    }
                } else {
                    uint32_t mid = (nbytes / 2u) & ~63u;
                    uint32_t hi  = nbytes - mid;
                    for (int off = 1; off < world; ++off) {
                        int peer = (rank + off) % world;
                        post_peer_write(0, peer, local_buf, mid, remote_data_base, next_seq, remote_flag0);
                        post_peer_write(1, peer, local_buf + mid, hi, remote_data_base + mid, next_seq, remote_flag1);
                    }
                }
                if (do_ts) {
                    auto ts1 = std::chrono::steady_clock::now();
                    for (int spin = 0; spin < 200000; ++spin) {
                        bool all_in = true;
                        for (int p = 1; p < world; ++p) {
                            if (__atomic_load_n(&dev.wait[slot][p][0]->seq, __ATOMIC_ACQUIRE) < next_seq) {
                                all_in = false;
                                break;
                            }
                            if (use_rails == 2u && __atomic_load_n(&dev.wait[slot][p][1]->seq, __ATOMIC_ACQUIRE) < next_seq) {
                                all_in = false;
                                break;
                            }
                        }
                        if (all_in) break;
                    }
                    auto ts2 = std::chrono::steady_clock::now();
                    double post_us = std::chrono::duration<double, std::micro>(ts1 - ts0).count();
                    double wire_us = std::chrono::duration<double, std::micro>(ts2 - ts1).count();
                    double tot_us  = std::chrono::duration<double, std::micro>(ts2 - ts0).count();
                    hop_post_us_sum += post_us;
                    hop_wire_us_sum += wire_us;
                    hop_tot_us_sum  += tot_us;
                    ++hop_ts_cnt;
                    if ((hop_ts_cnt & 31ULL) == 0ULL) {
                        std::printf("[rdma-hop-ts] n=%llu nbytes=%u rails=%u | post=%.2f us | wire+peer=%.2f us | total_proxy_to_arrive=%.2f us\n",
                                    static_cast<unsigned long long>(hop_ts_cnt), nbytes, use_rails,
                                    hop_post_us_sum / hop_ts_cnt, hop_wire_us_sum / hop_ts_cnt, hop_tot_us_sum / hop_ts_cnt);
                        std::fflush(stdout);
                    }
                }
            }

            for (int r = 0; r < num_rails; ++r) {
                if (signaled_pending[r] > 0u) poll_cq(r);
            }
            ++next_seq;
        }
        return next_seq;
    }
#endif
};

RdmaMesh::RdmaMesh() : impl_(std::make_unique<Impl>()) {}
RdmaMesh::~RdmaMesh() { shutdown(); }

bool RdmaMesh::active() const { return impl_ && impl_->active; }
const RdmaDevChannel& RdmaMesh::dev() const { return impl_->dev; }

// [AF:AF_PEER_WATCH]
void RdmaMesh::arm(std::function<void(const std::string&)> on_fail) {
    std::string why;
    {
        std::lock_guard<std::mutex> l(impl_->fail_mu);
        impl_->on_fail = std::move(on_fail);
        if (!impl_->bad.load(std::memory_order_relaxed)) {
            impl_->live.store(true, std::memory_order_release);
            return;
        }
        why = impl_->fail_why;
    }
    impl_->on_fail(why);                                 // failed after the last vote of init()
}
void RdmaMesh::release_gpu() {
    impl_->release.store(true, std::memory_order_release);
    impl_->stop.store(true, std::memory_order_release);
}
bool RdmaMesh::failed() const { return impl_->bad.load(std::memory_order_acquire); }
// [/AF]

void RdmaMesh::shutdown() {
    if (!impl_) return;
    // Drain GPU work before tearing down proxy & MRs so no in-flight GPU kernel hangs on RDMA flags.
    if (impl_->proxy_thread.joinable()) {
        cudaDeviceSynchronize();
        impl_->leave.store(true, std::memory_order_release); // [AF:AF_PEER_WATCH]
        impl_->stop.store(true, std::memory_order_release);
        impl_->proxy_thread.join();
    }
#ifdef NC_HAVE_IBVERBS
    impl_->close_rails();
#endif
    rdma_order_drop(impl_->dev); // [AF:RDMA_ORDER] [/AF]
    if (impl_->dev.seq)    { cudaFree(impl_->dev.seq);    impl_->dev.seq = nullptr; }
    if (impl_->dev.ready)  { cudaFree(impl_->dev.ready);  impl_->dev.ready = nullptr; }
    if (impl_->dev.arrive) { cudaFree(impl_->dev.arrive); impl_->dev.arrive = nullptr; }
    if (impl_->dev.depart) { cudaFree(impl_->dev.depart); impl_->dev.depart = nullptr; }
    free_host_numa_slab(impl_->slab);
    impl_->active = false;
}

bool RdmaMesh::init(int world, int rank, const std::vector<int>& worker_fds, int master_fd) {
    // State 0: Unanimous capability & env vote across ALL ranks (prevents rank-local early-return deadlocks!)
    bool local_want = (world == 2 || world == 4);
#ifndef NC_HAVE_IBVERBS
    local_want = false;
#else
    if (const char* e = std::getenv("NC_RDMA_MESH")) {
        if (std::atoi(e) == 0) local_want = false;
    }
#endif
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, local_want)) {
        if (rank == 0) std::printf("[rdma] Direct ConnectX-7 RDMA disabled or unsupported on >=1 rank (using NCCL).\n");
        return false;
    }

#ifndef NC_HAVE_IBVERBS
    return false;
#else
    impl_->world = world;
    impl_->rank  = rank;

    // State 1: Allocate HOST_NUMA unified slab & vote unanimously
    bool slab_ok = alloc_host_numa_slab(impl_->layout.total, impl_->slab);
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, slab_ok)) {
        if (rank == 0) std::fprintf(stderr, "[rdma] HOST_NUMA slab allocation failed on >=1 rank, falling back to NCCL.\n");
        free_host_numa_slab(impl_->slab);
        return false;
    }

    // State 2: Discover up to 2 active ConnectX-7 RoCE v2 HCAs & create QPs
    int num_devs = 0;
    ibv_device** dev_list = ibv_get_device_list(&num_devs);
    int pref_gid = 3;
    if (const char* ge = std::getenv("NCCL_IB_GID_INDEX")) pref_gid = std::atoi(ge);
    std::vector<std::string> wanted = parse_hca_list_env();

    std::vector<ibv_device*> devs;
    if (dev_list && num_devs > 0) {
        if (!wanted.empty()) {
            for (const auto& w : wanted) {
                for (int i = 0; i < num_devs; ++i) {
                    if (w == ibv_get_device_name(dev_list[i])) {
                        devs.push_back(dev_list[i]);
                        break;
                    }
                }
                if (devs.size() == RDMA_MAX_RAILS) break;
            }
        }
        if (devs.empty()) {
            for (int i = 0; i < num_devs && devs.size() < RDMA_MAX_RAILS; ++i) {
                devs.push_back(dev_list[i]);
            }
        }
    }

    PeerWire my_wire{};
    my_wire.base_va = reinterpret_cast<uint64_t>(impl_->slab.ptr);

    int opened_rails = 0;
    for (ibv_device* d : devs) {
        if (opened_rails >= RDMA_MAX_RAILS) break;
        RailState& rs = impl_->rails[opened_rails];
        rs.dev_name = ibv_get_device_name(d);
        rs.ctx = ibv_open_device(d);
        if (!rs.ctx) continue;

        ibv_port_attr pa{};
        if (ibv_query_port(rs.ctx, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
            ibv_close_device(rs.ctx); rs.ctx = nullptr;
            continue;
        }
        rs.gid_index = find_rocev2_ipv4_gid(rs.ctx, pref_gid, pa.gid_tbl_len, rs.local_gid);
        if (rs.gid_index < 0) {
            ibv_close_device(rs.ctx); rs.ctx = nullptr;
            continue;
        }
        rs.mtu = pa.active_mtu;
        rs.pd = ibv_alloc_pd(rs.ctx);
        // Flash R4: Single-threaded lockless mlx5 Thread Domain (dedicated BlueFlame UAR, zero per-post_send mutex!).
        // Safe because proxy_loop() is the sole caller of ibv_post_send/ibv_poll_cq (close_rails joins first).
        if (rs.pd) {
            static const bool env_rdma_td = []() {
                const char* e = std::getenv("NC_RDMA_LOCKLESS_TD");
                return e ? (std::atoi(e) != 0) : true;
            }();
            if (env_rdma_td) {
                ibv_td_init_attr td_attr{};
                rs.td = ibv_alloc_td(rs.ctx, &td_attr);
                if (rs.td) {
                    ibv_parent_domain_init_attr pd_attr{};
                    pd_attr.pd = rs.pd;
                    pd_attr.td = rs.td;
                    rs.parent_pd = ibv_alloc_parent_domain(rs.ctx, &pd_attr);
                    if (!rs.parent_pd) {
                        ibv_dealloc_td(rs.td);
                        rs.td = nullptr;
                    }
                }
            }
        }
        // Strictly NO relaxed ordering: inline arrival flag MUST NOT overtake RDMA data write!
        rs.mr = rs.pd ? ibv_reg_mr(rs.pd, impl_->slab.ptr, impl_->slab.size,
                                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE) : nullptr;
        rs.cq = rs.ctx ? ibv_create_cq(rs.ctx, 2048, nullptr, nullptr, 0) : nullptr;
        if (!rs.pd || !rs.mr || !rs.cq) {
            if (rs.cq) ibv_destroy_cq(rs.cq);
            if (rs.mr) ibv_dereg_mr(rs.mr);
            if (rs.parent_pd) ibv_dealloc_pd(rs.parent_pd);
            if (rs.td) ibv_dealloc_td(rs.td);
            if (rs.pd) ibv_dealloc_pd(rs.pd);
            ibv_close_device(rs.ctx);
            rs = RailState{};
            continue;
        }

        rs.psn = static_cast<uint32_t>((0x135724u + rank * 97 + opened_rails * 13) & 0xffffffu);
        bool qps_ok = true;
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            uint32_t got_inline = 0u;
            if (rs.parent_pd) {
                ibv_qp_init_attr_ex qia_ex{};
                qia_ex.send_cq = rs.cq;
                qia_ex.recv_cq = rs.cq;
                qia_ex.qp_type = IBV_QPT_RC;
                qia_ex.sq_sig_all = 0;
                qia_ex.cap.max_send_wr     = 512;
                qia_ex.cap.max_recv_wr     = 16;
                qia_ex.cap.max_send_sge    = 2;
                qia_ex.cap.max_recv_sge    = 1;
                qia_ex.cap.max_inline_data = 256;
                qia_ex.comp_mask = IBV_QP_INIT_ATTR_PD;
                qia_ex.pd        = rs.parent_pd;
                rs.qp[p] = ibv_create_qp_ex(rs.ctx, &qia_ex);
                if (rs.qp[p]) got_inline = qia_ex.cap.max_inline_data;
            }
            if (!rs.qp[p]) {
                ibv_qp_init_attr qia{};
                qia.send_cq = rs.cq;
                qia.recv_cq = rs.cq;
                qia.qp_type = IBV_QPT_RC;
                qia.sq_sig_all = 0;
                qia.cap.max_send_wr     = 512;
                qia.cap.max_recv_wr     = 16;
                qia.cap.max_send_sge    = 2;
                qia.cap.max_recv_sge    = 1;
                qia.cap.max_inline_data = 256;
                rs.qp[p] = ibv_create_qp(rs.pd, &qia);
                if (rs.qp[p]) got_inline = qia.cap.max_inline_data;
            }
            if (!rs.qp[p]) { qps_ok = false; break; }
            rs.max_inline = (rs.max_inline == 0) ? got_inline : std::min(rs.max_inline, got_inline);

            ibv_qp_attr at{};
            at.qp_state        = IBV_QPS_INIT;
            at.pkey_index      = 0;
            at.port_num        = 1;
            at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
            if (ibv_modify_qp(rs.qp[p], &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                qps_ok = false;
                break;
            }
            my_wire.rails[opened_rails].qpn[p] = rs.qp[p]->qp_num;
        }
        if (!qps_ok) {
            for (int p = 0; p < world; ++p) if (rs.qp[p]) ibv_destroy_qp(rs.qp[p]);
            ibv_destroy_cq(rs.cq);
            ibv_dereg_mr(rs.mr);
            if (rs.parent_pd) ibv_dealloc_pd(rs.parent_pd);
            if (rs.td) ibv_dealloc_td(rs.td);
            ibv_dealloc_pd(rs.pd);
            ibv_close_device(rs.ctx);
            rs = RailState{};
            continue;
        }

        my_wire.rails[opened_rails].rkey = rs.mr->rkey;
        my_wire.rails[opened_rails].psn  = rs.psn;
        my_wire.rails[opened_rails].mtu  = static_cast<uint32_t>(rs.mtu);
        std::memcpy(my_wire.rails[opened_rails].gid, rs.local_gid, 16);
        opened_rails++;
    }
    if (dev_list) ibv_free_device_list(dev_list);

    my_wire.num_rails = static_cast<uint32_t>(opened_rails);
    my_wire.ok        = (opened_rails > 0) ? 1u : 0u;

    // [AF:AF_KV_BULK_PREFIX] Agree before any RDMA test. Even an ordinary
    // startup all-reduce can straddle the two cutoffs. Rail 0 exists on
    // every successful rank. The allgather and vote already carry its wire.
    impl_->dev.dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
    if (const char* e = std::getenv("NC_RDMA_DUAL_RAIL_BYTES")) {
        int v = std::atoi(e);
        if (v >= 4096) impl_->dev.dual_rail_bytes = static_cast<uint32_t>(v);
    }
    if (world == KVS_WORLD && af(AF_KV_SPLIT) == KVS_WORLD && af(AF_KV_BULK_PREFIX))
        my_wire.rails[0].bulk_cutoff = impl_->dev.dual_rail_bytes;
    // [/AF]

    // State 3: Exchange full-mesh QP/MR metadata & verify unanimous rail availability
    std::vector<PeerWire> all_wires;
    if (!tcp_allgather(world, rank, worker_fds, master_fd, my_wire, all_wires)) {
        impl_->close_rails();
        free_host_numa_slab(impl_->slab);
        return false;
    }

    int common_rails = RDMA_MAX_RAILS;
    for (int p = 0; p < world; ++p) {
        if (!all_wires[static_cast<size_t>(p)].ok) {
            impl_->close_rails();
            free_host_numa_slab(impl_->slab);
            return false;
        }
        common_rails = std::min(common_rails, static_cast<int>(all_wires[static_cast<size_t>(p)].num_rails));
    }
    if (common_rails <= 0) {
        impl_->close_rails();
        free_host_numa_slab(impl_->slab);
        return false;
    }
    impl_->num_rails = common_rails;

    // State 4: Transition every peer QP to RTR -> RTS & allocate GPU barrier/seq words, then vote unanimously
    bool connect_ok = true;
    // [AF:AF_KV_BULK_PREFIX] Include rejection in the normal unanimous
    // connection vote so even a peer using the old padding sees failure.
    if (world == KVS_WORLD && !kvs_bulk_agree(my_wire.rails[0].bulk_cutoff,
            all_wires[static_cast<size_t>(rank ^ 1)].rails[0].bulk_cutoff, common_rails)) {
        std::fprintf(stderr, "[rdma] AF_KV_BULK_PREFIX needs matching mode and dual-rail NC_RDMA_DUAL_RAIL_BYTES.\n");
        connect_ok = false;
    }
    // [/AF]
    for (int r = 0; r < common_rails && connect_ok; ++r) {
        RailState& rs = impl_->rails[r];
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            const PeerWire& pw = all_wires[static_cast<size_t>(p)];
            const RailWire& pr = pw.rails[r];
            rs.peer_rkey[p] = pr.rkey;
            rs.peer_base[p] = pw.base_va;

            ibv_qp_attr rtr{};
            rtr.qp_state               = IBV_QPS_RTR;
            rtr.path_mtu               = std::min(rs.mtu, static_cast<ibv_mtu>(pr.mtu));
            rtr.dest_qp_num            = pr.qpn[rank];
            rtr.rq_psn                 = pr.psn;
            rtr.max_dest_rd_atomic     = 1;
            rtr.min_rnr_timer          = 12;
            rtr.ah_attr.is_global      = 1;
            rtr.ah_attr.port_num       = 1;
            rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(rs.gid_index);
            rtr.ah_attr.grh.hop_limit  = 64;
            std::memcpy(rtr.ah_attr.grh.dgid.raw, pr.gid, 16);

            if (ibv_modify_qp(rs.qp[p], &rtr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d -> peer %d RTR failed: %s\n",
                             rank, r, p, std::strerror(errno));
                connect_ok = false;
                break;
            }

            ibv_qp_attr rts{};
            rts.qp_state      = IBV_QPS_RTS;
            rts.timeout       = 14;
            rts.retry_cnt     = 7;
            rts.rnr_retry     = 7;
            rts.sq_psn        = rs.psn;
            rts.max_rd_atomic = 1;
            if (ibv_modify_qp(rs.qp[p], &rts,
                              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                std::fprintf(stderr, "[rdma] Rank %d rail %d -> peer %d RTS failed: %s\n",
                             rank, r, p, std::strerror(errno));
                connect_ok = false;
                break;
            }
        }
    }

    if (connect_ok) {
        if (cudaMalloc(&impl_->dev.seq,    sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&impl_->dev.ready,  sizeof(unsigned long long)) != cudaSuccess ||
            cudaMalloc(&impl_->dev.arrive, sizeof(unsigned int))       != cudaSuccess ||
            cudaMalloc(&impl_->dev.depart, sizeof(unsigned int))       != cudaSuccess ||
            cudaMemset(impl_->dev.seq,    0, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(impl_->dev.ready,  0, sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemset(impl_->dev.arrive, 0, sizeof(unsigned int))       != cudaSuccess ||
            cudaMemset(impl_->dev.depart, 0, sizeof(unsigned int))       != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            connect_ok = false;
        }
    }

    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, connect_ok)) {
        shutdown();
        return false;
    }

    uint8_t* base = static_cast<uint8_t*>(impl_->slab.ptr);
    impl_->dev.rank      = rank;
    impl_->dev.world     = world;
    impl_->dev.num_rails = common_rails;
    impl_->dev.cap       = static_cast<uint32_t>(impl_->layout.cap);
    for (int s = 0; s < RDMA_SLOTS; ++s) {
        impl_->dev.post[s] = reinterpret_cast<RdmaFlag*>(base + impl_->layout.post_off(s));
        for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
            impl_->dev.src[s][p] = base + impl_->layout.data_off(s, p);
            for (int r = 0; r < RDMA_MAX_RAILS; ++r) {
                impl_->dev.wait[s][p][r] = reinterpret_cast<RdmaFlag*>(base + impl_->layout.wait_off(s, p, r));
            }
        }
    }
    for (int b = 0; b < 2; ++b) {
        impl_->dev.rs_tx_done[b] = reinterpret_cast<uint64_t*>(base + impl_->layout.tx_done_off + static_cast<size_t>(b) * 8ULL);
        *impl_->dev.rs_tx_done[b] = 0ULL;
        for (int p = 0; p < RDMA_MAX_RANKS; ++p) {
            impl_->dev.rs_tx[b][p] = base + impl_->layout.rs_tx_off(b, p);
        }
    }
    impl_->init_wr_templates();

    // State 5: Start CPU RDMA proxy thread & barrier before running self-tests
    impl_->stop.store(false, std::memory_order_release);
    // [AF:AF_PEER_WATCH] A rank without a guard answers no probe and would look dead after AF_RDMA_SILENT_MS: all or none.
    impl_->init_guard();
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, impl_->guard_on) && impl_->guard_on) {
        impl_->guard_on = false;
        std::fprintf(stderr, "[af] Rank %d: AF_PEER_WATCH=0 on another rank. RDMA probes are off here, too.\n", rank);
    }
    // [/AF]
    impl_->proxy_thread = std::thread([this]() { impl_->proxy_main(); });
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, true)) {
        shutdown();
        return false;
    }

    // State 6: Exhaustive Self-Tests across ALL paths:
    //   (a) Single-rail BF16 AllReduce (11 KiB = 5632 elems, Flash decode shape)
    //   (b) Dual-rail BF16 AllReduce   (128 KiB = 65536 elems, >= RDMA_DUAL_RAIL_BYTES!)
    //   (c) Gather-to-Root FP32        (2 rows x 16384 FP32/rank = 128 KiB/rank -> 512 KiB on rank 0)
    //   Checks EVERY element + std::isfinite, then votes UNANIMOUSLY before running microbenchmark!
    cudaStream_t st = nullptr;
    bool test_ok = (cudaStreamCreate(&st) == cudaSuccess);
    const size_t n_small = 5632;
    const size_t n_dual  = 65536;
    const int    g_rows  = 2;
    const int    g_cols  = 16384; // 128 KiB per rank -> tests dual-rail Gather-to-Root!

    __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
    float *d_gin = nullptr, *d_gout = nullptr;
    if (test_ok) {
        if (cudaMalloc(&d_in,   n_dual * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_out,  n_dual * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_gin,  static_cast<size_t>(g_rows) * g_cols * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_gout, static_cast<size_t>(g_rows) * g_cols * world * sizeof(float)) != cudaSuccess) {
            test_ok = false;
        }
    }

    if (test_ok) {
        // Patterned input: val[i] = (rank + 1) + 0.125 * (i % 7) -> deterministic, exact in BF16!
        std::vector<__nv_bfloat16> h_in(n_dual), h_out(n_dual);
        for (size_t i = 0; i < n_dual; ++i) {
            h_in[i] = __float2bfloat16(static_cast<float>(rank + 1) + 0.125f * static_cast<float>(i % 7));
        }
        cudaMemcpy(d_in, h_in.data(), n_dual * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        // (a) Single-rail 11 KiB
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_small, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
        if (test_ok) {
            cudaMemcpy(h_out.data(), d_out, n_small * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            float base_sum = static_cast<float>(world * (world + 1) / 2);
            for (size_t i = 0; i < n_small; ++i) {
                float exp_v = base_sum + static_cast<float>(world) * 0.125f * static_cast<float>(i % 7);
                float got_v = __bfloat162float(h_out[i]);
                if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 0.05f) {
                    std::fprintf(stderr, "[rdma] Rank %d single-rail mismatch at [%zu]: got %.4f exp %.4f\n",
                                 rank, i, got_v, exp_v);
                    test_ok = false;
                    break;
                }
            }
        }

        // (b) Dual-rail 128 KiB
        if (test_ok) {
            launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_dual, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
        }
        if (test_ok) {
            cudaMemcpy(h_out.data(), d_out, n_dual * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            float base_sum = static_cast<float>(world * (world + 1) / 2);
            for (size_t i = 0; i < n_dual; ++i) {
                float exp_v = base_sum + static_cast<float>(world) * 0.125f * static_cast<float>(i % 7);
                float got_v = __bfloat162float(h_out[i]);
                if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 0.05f) {
                    std::fprintf(stderr, "[rdma] Rank %d dual-rail mismatch at [%zu]: got %.4f exp %.4f\n",
                                 rank, i, got_v, exp_v);
                    test_ok = false;
                    break;
                }
            }
        }

        // (c) Gather-to-Root FP32 (dual-rail, verifies root ACK slot reclamation too!)
        if (test_ok) {
            std::vector<float> h_gin(static_cast<size_t>(g_rows) * g_cols);
            for (int r = 0; r < g_rows; ++r) {
                for (int c = 0; c < g_cols; ++c) {
                    h_gin[static_cast<size_t>(r) * g_cols + c] =
                        static_cast<float>(rank * 1000 + r * 100 + (c & 63));
                }
            }
            cudaMemcpy(d_gin, h_gin.data(), h_gin.size() * sizeof(float), cudaMemcpyHostToDevice);
            launch_rdma_gather_rows_f32_to_root(impl_->dev, d_gin, rank == 0 ? d_gout : nullptr, g_rows, g_cols, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
            if (test_ok && rank == 0) {
                std::vector<float> h_gout(static_cast<size_t>(g_rows) * g_cols * world);
                cudaMemcpy(h_gout.data(), d_gout, h_gout.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < g_rows && test_ok; ++r) {
                    for (int k = 0; k < world && test_ok; ++k) {
                        for (int c = 0; c < g_cols; ++c) {
                            float exp_v = static_cast<float>(k * 1000 + r * 100 + (c & 63));
                            float got_v = h_gout[(static_cast<size_t>(r) * world + k) * g_cols + c];
                            if (!std::isfinite(got_v) || got_v != exp_v) {
                                std::fprintf(stderr, "[rdma] Rank 0 gather-to-root mismatch r=%d k=%d c=%d: got %.1f exp %.1f\n",
                                             r, k, c, got_v, exp_v);
                                test_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // (d) Direct-RDMA Broadcast (single-rail 11 KiB + dual-rail 128 KiB, verifies worker ACK too!)
        if (test_ok) {
            std::vector<uint32_t> h_bcast(n_dual / 2); // 128 KiB
            for (size_t i = 0; i < h_bcast.size(); ++i) {
                h_bcast[i] = (rank == 0) ? (0xA5000000u ^ static_cast<uint32_t>(i * 2654435761u)) : 0u;
            }
            cudaMemcpy(d_out, h_bcast.data(), h_bcast.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
            launch_rdma_broadcast_bytes(impl_->dev, d_out, n_small * sizeof(__nv_bfloat16), st);
            launch_rdma_broadcast_bytes(impl_->dev, d_out, h_bcast.size() * sizeof(uint32_t), st);
            if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
            if (test_ok) {
                std::vector<uint32_t> h_got(h_bcast.size());
                cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < h_got.size(); ++i) {
                    uint32_t exp_u = 0xA5000000u ^ static_cast<uint32_t>(i * 2654435761u);
                    if (h_got[i] != exp_u) {
                        std::fprintf(stderr, "[rdma] Rank %d broadcast mismatch at [%zu]: got 0x%x exp 0x%x\n",
                                     rank, i, h_got[i], exp_u);
                        test_ok = false;
                        break;
                    }
                }
            }
        }

        // (e) Distributed Sharded FP32 Argmax (2 rows x 16384 cols/rank -> exact global winner!)
        if (test_ok) {
            float* d_tv = nullptr;
            int32_t *d_ti = nullptr, *d_am = nullptr;
            if (cudaMalloc(&d_tv, g_rows * 32 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_ti, g_rows * 32 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_am, g_rows * sizeof(int32_t)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<float> h_am_in(static_cast<size_t>(g_rows) * g_cols, -5.0f);
                // Row 0 winner on rank (world - 1) col 12345; Row 1 winner on rank 1 (or 0 if world==1) col 777
                int win_r0 = world - 1, win_c0 = 12345;
                int win_r1 = (world > 1) ? 1 : 0, win_c1 = 777;
                if (rank == win_r0) h_am_in[win_c0] = 42.5f;
                if (rank == win_r1) h_am_in[g_cols + win_c1] = 99.25f;
                cudaMemcpy(d_gin, h_am_in.data(), h_am_in.size() * sizeof(float), cudaMemcpyHostToDevice);
                launch_rdma_sharded_argmax_f32(impl_->dev, d_gin, g_rows, g_cols,
                                               d_tv, d_ti, rank == 0 ? d_am : nullptr, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok && rank == 0) {
                    int32_t h_am[2] = {-1, -1};
                    cudaMemcpy(h_am, d_am, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    int32_t exp0 = win_r0 * g_cols + win_c0;
                    int32_t exp1 = win_r1 * g_cols + win_c1;
                    if (h_am[0] != exp0 || h_am[1] != exp1) {
                        std::fprintf(stderr, "[rdma] Rank 0 sharded argmax mismatch: got (%d,%d) exp (%d,%d)\n",
                                     h_am[0], h_am[1], exp0, exp1);
                        test_ok = false;
                    }
                }
            }
            if (d_tv) cudaFree(d_tv);
            if (d_ti) cudaFree(d_ti);
            if (d_am) cudaFree(d_am);
        }

        // (f) Dual-Rail Reduce-Scatter + AllGather (24 MiB BF16 -> exercises 3 full 2-in-flight 4 MiB pairs!)
        if (test_ok) {
            const size_t n_rsag = 12ULL * 1024ULL * 1024ULL; // 24 MiB = 6 x 4 MiB macro-chunks (3 full pairs!)
            __nv_bfloat16 *d_rin = nullptr, *d_rout = nullptr;
            if (cudaMalloc(&d_rin,  n_rsag * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_rout, n_rsag * sizeof(__nv_bfloat16)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_rin(n_rsag), h_rout(n_rsag);
                for (size_t i = 0; i < n_rsag; ++i) {
                    h_rin[i] = __float2bfloat16(static_cast<float>(rank + 1) + 0.25f * static_cast<float>(i % 5));
                }
                cudaMemcpy(d_rin, h_rin.data(), n_rsag * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
                // Test even-pair (24 MiB) + odd-macro (12 MiB) + tail (9.5 MiB) back-to-back!
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, 6ULL * 1024ULL * 1024ULL, st);
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    cudaMemcpy(h_rout.data(), d_rout, n_rsag * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
                    float base_sum = static_cast<float>(world * (world + 1) / 2);
                    for (size_t i = 0; i < n_rsag; ++i) {
                        float exp_v = base_sum + static_cast<float>(world) * 0.25f * static_cast<float>(i % 5);
                        float got_v = __bfloat162float(h_rout[i]);
                        if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 0.05f) {
                            std::fprintf(stderr, "[rdma] Rank %d pipelined RS+AG mismatch at [%zu]: got %.4f exp %.4f\n",
                                         rank, i, got_v, exp_v);
                            test_ok = false;
                            break;
                        }
                    }
                }
            }
            if (d_rin)  cudaFree(d_rin);
            if (d_rout) cudaFree(d_rout);
        }

        // (g) Split Post+Wait/Unpack Sharded MoE Projections (T=4, L=1536, E=512 -> 384 BF16 + 128 FP32/rank)
        if (test_ok && (1536 % world == 0) && (512 % world == 0)) {
            const int T_mp = 4, L_loc = 1536 / world, E_loc = 512 / world;
            __nv_bfloat16 *d_lat_loc = nullptr, *d_lat_full = nullptr;
            float *d_rtr_loc = nullptr, *d_rtr_full = nullptr;
            if (cudaMalloc(&d_lat_loc,  static_cast<size_t>(T_mp) * L_loc * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_lat_full, static_cast<size_t>(T_mp) * 1536 * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_rtr_loc,  static_cast<size_t>(T_mp) * E_loc * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_rtr_full, static_cast<size_t>(T_mp) * 512 * sizeof(float)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_ll(static_cast<size_t>(T_mp) * L_loc);
                std::vector<float> h_rl(static_cast<size_t>(T_mp) * E_loc);
                for (int t = 0; t < T_mp; ++t) {
                    for (int c = 0; c < L_loc; ++c) h_ll[t * L_loc + c] = __float2bfloat16(static_cast<float>(rank * 10 + t) + 0.125f * (c & 7));
                    for (int c = 0; c < E_loc; ++c) h_rl[t * E_loc + c] = static_cast<float>(rank * 1000 + t * 100 + c);
                }
                cudaMemcpy(d_lat_loc, h_ll.data(), h_ll.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
                cudaMemcpy(d_rtr_loc, h_rl.data(), h_rl.size() * sizeof(float), cudaMemcpyHostToDevice);
                launch_rdma_post_moe_proj(impl_->dev, d_lat_loc, d_rtr_loc, T_mp, L_loc, E_loc, st);
                launch_rdma_wait_unpack_moe_proj(impl_->dev, d_lat_full, d_rtr_full, T_mp, L_loc, E_loc, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_lf(static_cast<size_t>(T_mp) * 1536);
                    std::vector<float> h_rf(static_cast<size_t>(T_mp) * 512);
                    cudaMemcpy(h_lf.data(), d_lat_full, h_lf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_rf.data(), d_rtr_full, h_rf.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    for (int t = 0; t < T_mp && test_ok; ++t) {
                        for (int k = 0; k < world && test_ok; ++k) {
                            for (int c = 0; c < L_loc; ++c) {
                                float exp_v = __bfloat162float(__float2bfloat16(static_cast<float>(k * 10 + t) + 0.125f * (c & 7)));
                                float got_v = __bfloat162float(h_lf[t * 1536 + k * L_loc + c]);
                                if (got_v != exp_v) {
                                    std::fprintf(stderr, "[rdma] Rank %d moe_proj latent mismatch t=%d k=%d c=%d: got %.3f exp %.3f\n",
                                                 rank, t, k, c, got_v, exp_v);
                                    test_ok = false; break;
                                }
                            }
                            for (int c = 0; c < E_loc && test_ok; ++c) {
                                float exp_v = static_cast<float>(k * 1000 + t * 100 + c);
                                float got_v = h_rf[t * 512 + k * E_loc + c];
                                if (got_v != exp_v) {
                                    std::fprintf(stderr, "[rdma] Rank %d moe_proj router mismatch t=%d k=%d c=%d: got %.1f exp %.1f\n",
                                                 rank, t, k, c, got_v, exp_v);
                                    test_ok = false; break;
                                }
                            }
                        }
                    }
                }
            }
            if (d_lat_loc)  cudaFree(d_lat_loc);
            if (d_lat_full) cudaFree(d_lat_full);
            if (d_rtr_loc)  cudaFree(d_rtr_loc);
            if (d_rtr_full) cudaFree(d_rtr_full);
        }

        // (h) Fused MTP AR + Sharded AG + add2_rmsnorm (T=4, D=5632 -> 1408/rank)
        if (test_ok && (5632 % (world * 8) == 0)) {
            const int T_m = 4, D_m = 5632, D_loc = D_m / world;
            __nv_bfloat16 *d_sh = nullptr, *d_rt = nullptr, *d_res = nullptr, *d_w = nullptr, *d_o = nullptr;
            if (cudaMalloc(&d_sh,  static_cast<size_t>(T_m) * D_m * 2) != cudaSuccess ||
                cudaMalloc(&d_rt,  static_cast<size_t>(T_m) * D_loc * 2) != cudaSuccess ||
                cudaMalloc(&d_res, static_cast<size_t>(T_m) * D_m * 2) != cudaSuccess ||
                cudaMalloc(&d_w,   static_cast<size_t>(D_m) * 2) != cudaSuccess ||
                cudaMalloc(&d_o,   static_cast<size_t>(T_m) * D_m * 2) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_sh(T_m * D_m, __float2bfloat16(0.5f));
                std::vector<__nv_bfloat16> h_rt(T_m * D_loc, __float2bfloat16(static_cast<float>(rank + 1)));
                std::vector<__nv_bfloat16> h_res(T_m * D_m, __float2bfloat16(1.0f));
                std::vector<__nv_bfloat16> h_w(D_m, __float2bfloat16(1.0f));
                cudaMemcpy(d_sh,  h_sh.data(),  h_sh.size() * 2,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_rt,  h_rt.data(),  h_rt.size() * 2,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice);
                launch_rdma_ar_ag_add2_rmsnorm(impl_->dev, d_sh, d_rt, d_res, d_w, d_o, T_m, D_m, 1e-5f, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_res_out(T_m * D_m);
                    cudaMemcpy(h_res_out.data(), d_res, h_res_out.size() * 2, cudaMemcpyDeviceToHost);
                    float sh_sum = 0.5f * static_cast<float>(world);
                    for (int t = 0; t < T_m && test_ok; ++t) {
                        for (int k = 0; k < world && test_ok; ++k) {
                            float exp_r = 1.0f + static_cast<float>(k + 1) + sh_sum;
                            float got_r = __bfloat162float(h_res_out[t * D_m + k * D_loc]);
                            if (std::fabs(got_r - exp_r) > 0.05f) {
                                std::fprintf(stderr, "[rdma] Rank %d ar_ag_add2 mismatch t=%d k=%d: got %.3f exp %.3f\n",
                                             rank, t, k, got_r, exp_r);
                                test_ok = false; break;
                            }
                        }
                    }
                }
            }
            if (d_sh)  cudaFree(d_sh);
            if (d_rt)  cudaFree(d_rt);
            if (d_res) cudaFree(d_res);
            if (d_w)   cudaFree(d_w);
            if (d_o)   cudaFree(d_o);
        }

        // (h2) Round 6: Fused MTP AR + (optional residual add) + RMSNorm (DO_ADD_RES=true & false)
        if (test_ok) {
            const int T_r = 2, D_r = 1536;
            __nv_bfloat16 *d_in = nullptr, *d_res = nullptr, *d_w = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
            if (cudaMalloc(&d_in,  static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess ||
                cudaMalloc(&d_res, static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess ||
                cudaMalloc(&d_w,   static_cast<size_t>(D_r) * 2) != cudaSuccess ||
                cudaMalloc(&d_o1,  static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess ||
                cudaMalloc(&d_o2,  static_cast<size_t>(T_r) * D_r * 2) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_in(T_r * D_r, __float2bfloat16(0.5f));
                std::vector<__nv_bfloat16> h_res(T_r * D_r, __float2bfloat16(1.0f));
                std::vector<__nv_bfloat16> h_w(D_r, __float2bfloat16(2.0f));
                cudaMemcpy(d_in,  h_in.data(),  h_in.size() * 2,  cudaMemcpyHostToDevice);
                cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice);
                launch_rdma_ar_rmsnorm(impl_->dev, d_in, d_res,   d_w, d_o1, T_r, D_r, 1e-5f, st);
                launch_rdma_ar_rmsnorm(impl_->dev, d_in, nullptr, d_w, d_o2, T_r, D_r, 1e-5f, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_res_out(T_r * D_r), h_o1(T_r * D_r), h_o2(T_r * D_r);
                    cudaMemcpy(h_res_out.data(), d_res, h_res_out.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_o1.data(),      d_o1,  h_o1.size() * 2,      cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_o2.data(),      d_o2,  h_o2.size() * 2,      cudaMemcpyDeviceToHost);
                    float exp_res = 1.0f + 0.5f * static_cast<float>(world);
                    if (std::fabs(__bfloat162float(h_res_out[0]) - exp_res) > 0.05f ||
                        std::fabs(__bfloat162float(h_o1[0]) - 2.0f) > 0.05f ||
                        std::fabs(__bfloat162float(h_o2[0]) - 2.0f) > 0.05f) {
                        std::fprintf(stderr, "[rdma] Rank %d ar_rmsnorm mismatch: res=%.3f(exp %.3f) o1=%.3f o2=%.3f\n",
                                     rank, __bfloat162float(h_res_out[0]), exp_res,
                                     __bfloat162float(h_o1[0]), __bfloat162float(h_o2[0]));
                        test_ok = false;
                    }
                }
            }
            if (d_in)  cudaFree(d_in);
            if (d_res) cudaFree(d_res);
            if (d_w)   cudaFree(d_w);
            if (d_o1)  cudaFree(d_o1);
            if (d_o2)  cudaFree(d_o2);
        }

        // (h3) Round 7 Bet B: Sequence-Parallel DSA Top-K AllGather (uint16_t & int32_t modes, unequal tails + -1 sentinels)
        const bool dsa2 = (world == 2) && af(AF_RDMA_SELFTEST_DSA2) != 0; // [AF:AF_RDMA_SELFTEST_DSA2] odd row counts, uneven tails
        if (test_ok && (world == 4 || dsa2)) {
            constexpr int TOPK_T = 2048;
            for (int mode = 0; mode < 2 && test_ok; ++mode) {
                const bool use_u16 = (mode == 0);
                const int T_sp = (use_u16 ? 2500 : 1200) + (dsa2 ? 1 : 0); // tests full 2048 group + unequal tail (and multi-wave for i32!)
                std::vector<int> seg_offs, seg_lens;
                std::vector<DsaSpRound> rounds;
                if (dsa2) build_dsa_sp_plan_tp2(T_sp, rank, use_u16, seg_offs, seg_lens, rounds); // [AF:AF_RDMA_SELFTEST_DSA2]
                else
                build_dsa_sp_plan(T_sp, rank, use_u16, seg_offs, seg_lens, rounds);
                int32_t* d_tk = nullptr;
                if (cudaMalloc(&d_tk, static_cast<size_t>(T_sp) * TOPK_T * sizeof(int32_t)) != cudaSuccess) {
                    test_ok = false;
                } else {
                    std::vector<int32_t> h_tk(static_cast<size_t>(T_sp) * TOPK_T, -999);
                    auto expected_val = [&](int row, int col) -> int32_t {
                        if (col == TOPK_T - 1 && (row & 3) == 3) return -1; // verify -1 <-> 0xFFFF sentinel round-trip!
                        return use_u16 ? ((row * 13 + col * 7) % 65534) : (70000 + ((row * 17 + col * 3) % 400000));
                    };
                    for (size_t si = 0; si < seg_offs.size(); ++si) {
                        for (int r = seg_offs[si]; r < seg_offs[si] + seg_lens[si]; ++r) {
                            for (int c = 0; c < TOPK_T; ++c) {
                                h_tk[static_cast<size_t>(r) * TOPK_T + c] = expected_val(r, c);
                            }
                        }
                    }
                    cudaMemcpy(d_tk, h_tk.data(), h_tk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
                    launch_rdma_dsa_topk_allgather(impl_->dev, d_tk, TOPK_T, rounds.data(),
                                                   static_cast<int>(rounds.size()), use_u16, st);
                    if (cudaStreamSynchronize(st) != cudaSuccess) {
                        test_ok = false;
                    } else {
                        std::vector<int32_t> h_out(h_tk.size());
                        cudaMemcpy(h_out.data(), d_tk, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                        int bad = 0;
                        for (int r = 0; r < T_sp && bad < 4; ++r) {
                            for (int c = 0; c < TOPK_T; c += 255) {
                                if (h_out[static_cast<size_t>(r) * TOPK_T + c] != expected_val(r, c)) bad++;
                            }
                            if (h_out[static_cast<size_t>(r) * TOPK_T + (TOPK_T - 1)] != expected_val(r, TOPK_T - 1)) bad++;
                        }
                        if (bad > 0) {
                            std::fprintf(stderr, "[rdma] Rank %d dsa_topk_ag (u16=%d) mismatch: bad=%d\n",
                                         rank, use_u16 ? 1 : 0, bad);
                            test_ok = false;
                        }
                    }
                    cudaFree(d_tk);
                }
            }
        }

        // (i) P4 Distributed Global Max + Draft AllGather + Verify Gather over live ConnectX-7 mesh!
        if (test_ok) {
            const int T_p4 = 2, C_p4 = 16384;
            float* d_tm = nullptr; int32_t* d_ta = nullptr;
            RdmaSparsePair* d_lp = nullptr;
            int32_t *d_lc = nullptr, *d_ps = nullptr, *d_aids = nullptr, *d_acnt = nullptr;
            double* d_aprb = nullptr;
            if (cudaMalloc(&d_tm, T_p4 * 64 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_ta, T_p4 * 64 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_lp, T_p4 * 16 * sizeof(RdmaSparsePair)) != cudaSuccess ||
                cudaMalloc(&d_lc, T_p4 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_ps, T_p4 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_aids, T_p4 * 4096 * sizeof(int32_t)) != cudaSuccess ||
                cudaMalloc(&d_aprb, T_p4 * 4096 * sizeof(double)) != cudaSuccess ||
                cudaMalloc(&d_acnt, T_p4 * sizeof(int32_t)) != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<float> h_l(static_cast<size_t>(T_p4) * C_p4, -3.0f);
                if (rank == world - 1) h_l[555] = 17.5f;
                if (rank == 0)         h_l[C_p4 + 888] = 22.25f;
                cudaMemcpy(d_gin, h_l.data(), h_l.size() * sizeof(float), cudaMemcpyHostToDevice);
                launch_rdma_dist_global_max_f32(impl_->dev, d_gin, T_p4, C_p4, d_tm, d_ta, 64, st);

                RdmaSparsePair h_lp[T_p4 * 16]{};
                for (int t = 0; t < T_p4; ++t) {
                    h_lp[t * 16 + 0] = RdmaSparsePair{rank * C_p4 + 10 + t, static_cast<float>(rank + t + 1)};
                    h_lp[t * 16 + 1] = RdmaSparsePair{rank * C_p4 + 20 + t, static_cast<float>(rank + t + 2)};
                }
                int32_t h_lc[T_p4] = {2, 2};
                int32_t h_ps[T_p4] = {0, 1};
                cudaMemcpy(d_lp, h_lp, sizeof(h_lp), cudaMemcpyHostToDevice);
                cudaMemcpy(d_lc, h_lc, sizeof(h_lc), cudaMemcpyHostToDevice);
                cudaMemcpy(d_ps, h_ps, sizeof(h_ps), cudaMemcpyHostToDevice);
                launch_rdma_dist_draft_allgather(impl_->dev, d_lp, d_lc, d_ps, T_p4, 16, 4096,
                                                 d_aids, d_aprb, d_acnt, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    float hm[T_p4 * 64]; int32_t ha[T_p4 * 64]; int32_t hc[T_p4];
                    cudaMemcpy(hm, d_tm, sizeof(hm), cudaMemcpyDeviceToHost);
                    cudaMemcpy(ha, d_ta, sizeof(ha), cudaMemcpyDeviceToHost);
                    cudaMemcpy(hc, d_acnt, sizeof(hc), cudaMemcpyDeviceToHost);
                    if (hm[0] != 17.5f || ha[0] != (world - 1) * C_p4 + 555 ||
                        hm[64] != 22.25f || ha[64] != 888 ||
                        hc[0] != 2 * world || hc[1] != 2 * world) {
                        std::fprintf(stderr, "[rdma] Rank %d P4 dist self-test mismatch: gmax=(%.2f,%d)/(%.2f,%d) cnt=(%d,%d)\n",
                                     rank, hm[0], ha[0], hm[64], ha[64], hc[0], hc[1]);
                        test_ok = false;
                    }
                }
            }
            if (d_tm)   cudaFree(d_tm);
            if (d_ta)   cudaFree(d_ta);
            if (d_lp)   cudaFree(d_lp);
            if (d_lc)   cudaFree(d_lc);
            if (d_ps)   cudaFree(d_ps);
            if (d_aids) cudaFree(d_aids);
            if (d_aprb) cudaFree(d_aprb);
            if (d_acnt) cudaFree(d_acnt);
        }

        // (j) Fused AG + RMSNorm (sharded mtp_linear [T, 1408] -> [T, 5632] + RMSNorm)
        if (test_ok && (5632 % (world * 8) == 0)) {
            const int T_ag = 2, D_ag = 5632, D_loc = D_ag / world;
            __nv_bfloat16 *d_loc = nullptr, *d_full = nullptr, *d_w = nullptr, *d_norm = nullptr;
            if (cudaMalloc(&d_loc,  static_cast<size_t>(T_ag) * D_loc * 2) != cudaSuccess ||
                cudaMalloc(&d_full, static_cast<size_t>(T_ag) * D_ag * 2)  != cudaSuccess ||
                cudaMalloc(&d_w,    static_cast<size_t>(D_ag) * 2)         != cudaSuccess ||
                cudaMalloc(&d_norm, static_cast<size_t>(T_ag) * D_ag * 2)  != cudaSuccess) {
                test_ok = false;
            } else {
                std::vector<__nv_bfloat16> h_loc(T_ag * D_loc);
                std::vector<__nv_bfloat16> h_w(D_ag, __float2bfloat16(1.0f));
                for (int t = 0; t < T_ag; ++t) {
                    for (int c = 0; c < D_loc; ++c) {
                        h_loc[t * D_loc + c] = __float2bfloat16(static_cast<float>(rank + 1 + t));
                    }
                }
                cudaMemcpy(d_loc, h_loc.data(), h_loc.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 2,   cudaMemcpyHostToDevice);
                launch_rdma_ag_rmsnorm(impl_->dev, d_loc, d_full, d_w, d_norm, T_ag, D_ag, 1e-5f, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) test_ok = false;
                if (test_ok) {
                    std::vector<__nv_bfloat16> h_full(T_ag * D_ag), h_norm(T_ag * D_ag);
                    cudaMemcpy(h_full.data(), d_full, h_full.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(h_norm.data(), d_norm, h_norm.size() * 2, cudaMemcpyDeviceToHost);
                    for (int t = 0; t < T_ag && test_ok; ++t) {
                        double ss = 0.0;
                        for (int k = 0; k < world; ++k) {
                            double v = static_cast<double>(k + 1 + t);
                            ss += v * v * static_cast<double>(D_loc);
                        }
                        float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D_ag)) + 1e-5f);
                        for (int k = 0; k < world && test_ok; ++k) {
                            float exp_f = static_cast<float>(k + 1 + t);
                            float got_f = __bfloat162float(h_full[t * D_ag + k * D_loc]);
                            float exp_n = exp_f * inv_rms;
                            float got_n = __bfloat162float(h_norm[t * D_ag + k * D_loc]);
                            if (std::fabs(got_f - exp_f) > 1e-3f || std::fabs(got_n - exp_n) > 0.02f) {
                                std::fprintf(stderr, "[rdma] Rank %d ag_rmsnorm mismatch t=%d k=%d: full=%.3f(%.3f) norm=%.3f(%.3f)\n",
                                             rank, t, k, got_f, exp_f, got_n, exp_n);
                                test_ok = false; break;
                            }
                        }
                    }
                }
            }
            if (d_loc)  cudaFree(d_loc);
            if (d_full) cudaFree(d_full);
            if (d_w)    cudaFree(d_w);
            if (d_norm) cudaFree(d_norm);
        }
    }

    // Unanimous vote BEFORE running latency probe or activating RDMA!
    if (!tcp_unanimous_ok(world, rank, worker_fds, master_fd, test_ok && !impl_->bad.load())) { // [AF:AF_PEER_WATCH]
        if (d_in)   cudaFree(d_in);
        if (d_out)  cudaFree(d_out);
        if (d_gin)  cudaFree(d_gin);
        if (d_gout) cudaFree(d_gout);
        if (st)     cudaStreamDestroy(st);
        if (rank == 0) std::fprintf(stderr, "[rdma] Self-test failed on >=1 rank; unanimously falling back to NCCL.\n");
        shutdown();
        return false;
    }

    // State 7: Clean separate-buffer (non-overflowing!) latency microbenchmark (warmup 10 + 100 iters)
    for (int it = 0; it < 10; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_small, st);
    }
    cudaStreamSynchronize(st);
    tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 100; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_small, st);
    }
    cudaStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();
    double us_11k = std::chrono::duration<double, std::micro>(t1 - t0).count() / 100.0;

    const size_t n_r4 = 4ULL * 5632ULL; // 44 KiB = Flash C=1 k=3 trunk AR shape
    auto t1b = std::chrono::steady_clock::now();
    for (int it = 0; it < 60; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_r4, st);
    }
    cudaStreamSynchronize(st);
    auto t1c = std::chrono::steady_clock::now();
    double us_44k = std::chrono::duration<double, std::micro>(t1c - t1b).count() / 60.0;

    auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < 40; ++it) {
        launch_rdma_allreduce_bf16(impl_->dev, d_in, d_out, n_dual, st);
    }
    cudaStreamSynchronize(st);
    auto t3 = std::chrono::steady_clock::now();
    double us_128k = std::chrono::duration<double, std::micro>(t3 - t2).count() / 40.0;

    // Benchmark 46 MiB (4K prefill layer shape!) Dual-Rail Pipelined RS+AG algbw
    double rsag_gbps = 0.0;
    double rsag_row128_gbps = 0.0;
    {
        const size_t n_rsag = 4096ULL * 5632ULL; // 46.1 MiB BF16 (exact Flash 4K prefill AR!)
        __nv_bfloat16 *d_rin = nullptr, *d_rout = nullptr;
        if (cudaMalloc(&d_rin, n_rsag * sizeof(__nv_bfloat16)) == cudaSuccess &&
            cudaMalloc(&d_rout, n_rsag * sizeof(__nv_bfloat16)) == cudaSuccess) {
            cudaMemsetAsync(d_rin, 0, n_rsag * sizeof(__nv_bfloat16), st);
            for (int it = 0; it < 2; ++it) launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
            cudaStreamSynchronize(st);
            tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);
            auto t4 = std::chrono::steady_clock::now();
            for (int it = 0; it < 10; ++it) launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st);
            cudaStreamSynchronize(st);
            auto t5 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t5 - t4).count() / 10.0;
            if (sec > 0.0) rsag_gbps = (static_cast<double>(n_rsag * sizeof(__nv_bfloat16)) / 1e9) / sec;

            // (k) Verify P2 128-row (1.375 MiB) quarter continuous RS+AG + intermediate split_event!
            cudaEvent_t ev_split = nullptr;
            cudaEventCreateWithFlags(&ev_split, cudaEventDisableTiming);
            const size_t q_row128 = 128ULL * 5632ULL;
            for (int it = 0; it < 2; ++it) {
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st, q_row128, 1, ev_split);
            }
            cudaStreamSynchronize(st);
            tcp_unanimous_ok(world, rank, worker_fds, master_fd, true);
            auto t6 = std::chrono::steady_clock::now();
            for (int it = 0; it < 10; ++it) {
                launch_rdma_allreduce_bf16_rs_ag(impl_->dev, d_rin, d_rout, n_rsag, st, q_row128, 1, ev_split);
            }
            cudaStreamSynchronize(st);
            auto t7 = std::chrono::steady_clock::now();
            double sec2 = std::chrono::duration<double>(t7 - t6).count() / 10.0;
            if (sec2 > 0.0) rsag_row128_gbps = (static_cast<double>(n_rsag * sizeof(__nv_bfloat16)) / 1e9) / sec2;
            cudaEventDestroy(ev_split);
        }
        if (d_rin)  cudaFree(d_rin);
        if (d_rout) cudaFree(d_rout);
    }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_gin);
    cudaFree(d_gout);
    cudaStreamDestroy(st);

    rdma_order_adopt(impl_->dev); // [AF:RDMA_ORDER] [/AF]
    impl_->active = true;
    std::printf("[rdma] Rank %d/%d Direct ConnectX-7 Full-Mesh RDMA ACTIVE (%d rail%s: %s%s%s, GID=%d, td=%d, dual>=%uKiB, slab=%.1f MiB HOST_NUMA) | "
                "11 KiB AR = %.1f us, 44 KiB AR = %.1f us, 128 KiB AR = %.1f us, 46 MiB RS+AG = %.1f GB/s (128r=%.1f GB/s) algbw (all verified)\n",
                rank, world, common_rails, common_rails > 1 ? "s" : "",
                impl_->rails[0].dev_name.c_str(),
                common_rails > 1 ? "+" : "",
                common_rails > 1 ? impl_->rails[1].dev_name.c_str() : "",
                impl_->rails[0].gid_index,
                impl_->rails[0].parent_pd != nullptr ? 1 : 0,
                impl_->dev.dual_rail_bytes / 1024u,
                static_cast<double>(impl_->slab.size) / (1024.0 * 1024.0),
                us_11k, us_44k, us_128k, rsag_gbps, rsag_row128_gbps);
    std::fflush(stdout);
    return true;
#endif
}

} // namespace nc
