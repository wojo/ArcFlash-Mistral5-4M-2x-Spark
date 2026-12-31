// Modified for ArcFlash (2026), see NOTICE.
#include "nc_tp.h"
#include "af_admin.h"   // [AF:ADMIN] [/AF]
#include "af_op_ring.h" // [AF:OP_RING] [/AF]
#include "af_pair.h"    // [AF:PAIR_CHECK] [/AF]

#include "af_knobs.h"
#include "af_peer.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace nc {

int g_tp_recv_spin = 0;

namespace {

// Stable NCCL 2.x ABI definitions (matching official nccl.h on CUDA 12/13)
struct NcclUniqueIdRaw {
    char internal[128];
};

enum NcclResult : int {
    NCCL_SUCCESS = 0
};

enum NcclDataType : int {
    NCCL_INT32   = 2,
    NCCL_FLOAT32 = 7,
    NCCL_BFLOAT16 = 9
};

enum NcclRedOp : int {
    NCCL_SUM = 0
};

using fn_ncclGetUniqueId     = NcclResult (*)(NcclUniqueIdRaw*);
using fn_ncclCommInitRank    = NcclResult (*)(void**, int, NcclUniqueIdRaw, int);
using fn_ncclCommDestroy     = NcclResult (*)(void*);
using fn_ncclAllReduce       = NcclResult (*)(const void*, void*, size_t, int, int, void*, cudaStream_t);
using fn_ncclBroadcast       = NcclResult (*)(const void*, void*, size_t, int, int, void*, cudaStream_t);
using fn_ncclAllGather       = NcclResult (*)(const void*, void*, size_t, int, void*, cudaStream_t);
using fn_ncclGetErrorString  = const char* (*)(NcclResult);

struct NcclApi {
    fn_ncclGetUniqueId    get_unique_id   = nullptr;
    fn_ncclCommInitRank   comm_init_rank  = nullptr;
    fn_ncclCommDestroy    comm_destroy    = nullptr;
    fn_ncclAllReduce      all_reduce      = nullptr;
    fn_ncclBroadcast      broadcast       = nullptr;
    fn_ncclAllGather      all_gather      = nullptr;
    fn_ncclGetErrorString get_error_str   = nullptr;
};

static NcclApi g_nccl;

bool load_nccl_symbols(void*& dl_handle) {
    const char* candidates[] = {
        "libnccl.so.2",
        "libnccl.so",
        "/usr/lib/aarch64-linux-gnu/libnccl.so.2",
        "/usr/local/cuda/lib64/libnccl.so.2"
    };
    for (const char* path : candidates) {
        dl_handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
        if (dl_handle) break;
    }
    if (!dl_handle) {
        std::fprintf(stderr, "[tp] Failed to dlopen libnccl.so.2: %s\n", dlerror());
        return false;
    }
    auto sym = [&](const char* name) -> void* {
        void* p = dlsym(dl_handle, name);
        if (!p) std::fprintf(stderr, "[tp] Missing NCCL symbol %s: %s\n", name, dlerror());
        return p;
    };
    g_nccl.get_unique_id  = reinterpret_cast<fn_ncclGetUniqueId>(sym("ncclGetUniqueId"));
    g_nccl.comm_init_rank = reinterpret_cast<fn_ncclCommInitRank>(sym("ncclCommInitRank"));
    g_nccl.comm_destroy   = reinterpret_cast<fn_ncclCommDestroy>(sym("ncclCommDestroy"));
    g_nccl.all_reduce     = reinterpret_cast<fn_ncclAllReduce>(sym("ncclAllReduce"));
    g_nccl.broadcast      = reinterpret_cast<fn_ncclBroadcast>(sym("ncclBroadcast"));
    g_nccl.all_gather     = reinterpret_cast<fn_ncclAllGather>(sym("ncclAllGather"));
    g_nccl.get_error_str  = reinterpret_cast<fn_ncclGetErrorString>(sym("ncclGetErrorString"));
    return g_nccl.get_unique_id && g_nccl.comm_init_rank && g_nccl.comm_destroy &&
           g_nccl.all_reduce && g_nccl.broadcast && g_nccl.all_gather && g_nccl.get_error_str;
}

void set_tcp_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    if (af(AF_PEER_WATCH) != 0) af_tcp_keepalive(fd); // [AF:AF_PEER_WATCH]
}

bool write_exact(int fd, const void* buf, size_t len) {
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

// Round 17: Spin-poll command socket while decode steps are flowing; fall back to blocking recv after 200 ms idle.
bool read_exact(int fd, void* buf, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    bool spin = (g_tp_recv_spin != 0);
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t it = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, spin ? MSG_DONTWAIT : 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (spin && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if ((++it & 255u) == 0u &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(200)) spin = false;
                continue;
            }
            return false;
        }
        if (n == 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

// [AF:AF_PEER_WATCH] A control message could not be sent or received: the peer is gone. Never returns when the watch runs.
// Upstream ignores the result at 14 of 25 call sites and then launches a collective that nobody answers.
bool control_failed(const char* what) {
    if (!PeerWatch::get().fail(std::string(what) + " failed")) return false;
    PeerWatch::park();
}

bool is_shutdown_cmd(const void* p) {
    TpCmdHeader h;
    std::memcpy(&h, p, sizeof(h));
    return h.op == static_cast<uint32_t>(TpOp::SHUTDOWN) && h.payload_bytes == 0u;
}
// [/AF]

} // namespace

// [AF:AF_PEER_WATCH] Starts as soon as the ranks are connected, so it covers NCCL, the RDMA self tests and weight loading too.
bool TpCommunicator::start_peer_watch() {
    if (af(AF_PEER_WATCH) == 0) return true;
    PeerWatch::Config c;
    c.rank    = tp_rank_;
    c.fds     = tp_rank_ == 0 ? worker_fds_ : std::vector<int>{master_fd_};
    c.exit_ms = static_cast<int>(af(AF_PEER_EXIT_MS));
    c.ack_ms  = static_cast<unsigned>(af(AF_RDMA_STALL_MS));
    c.close_ms = c.ack_ms;
    c.release_gpu = [this]() {
        std::lock_guard<std::mutex> l(mesh_mu_);
        if (rdma_mesh_) rdma_mesh_->release_gpu();
    };
    int dev = 0;
    cudaGetDevice(&dev);
    c.wait_gpu_idle = [dev]() {
        cudaSetDevice(dev);
        cudaDeviceSynchronize();
    };
    if (tp_rank_ != 0) {
        c.bye_bytes = sizeof(TpCmdHeader);
        c.is_bye    = is_shutdown_cmd;
    }
    return PeerWatch::get().start(std::move(c));
}
// [/AF]

TpCommunicator::~TpCommunicator() {
    shutdown();
}

void TpCommunicator::shutdown() {
    PeerWatch::get().expect_close(); // [AF:AF_PEER_WATCH]
    if (rdma_mesh_) {
        rdma_mesh_->shutdown();
        std::lock_guard<std::mutex> l(mesh_mu_); // [AF:AF_PEER_WATCH]
        rdma_mesh_.reset();
    }
    if (nccl_comm_ && g_nccl.comm_destroy) {
        g_nccl.comm_destroy(nccl_comm_);
        nccl_comm_ = nullptr;
    }
    PeerWatch::get().stop(); // [AF:AF_PEER_WATCH] before the sockets close
    for (int fd : worker_fds_) {
        if (fd >= 0) close(fd);
    }
    worker_fds_.clear();
    if (master_fd_ >= 0) { close(master_fd_); master_fd_ = -1; }
    if (listen_fd_ >= 0) { close(listen_fd_); listen_fd_ = -1; }
    if (nccl_dl_) { dlclose(nccl_dl_); nccl_dl_ = nullptr; }
    tp_world_ = 1;
    tp_rank_  = 0;
}

bool TpCommunicator::ensure_nccl() {
    if (tp_world_ <= 1) return true;
    if (nccl_comm_ != nullptr) return true;
    if (!load_nccl_symbols(nccl_dl_)) {
        return false;
    }
    NcclUniqueIdRaw uid{};
    if (tp_rank_ == 0) {
        NcclResult nr = g_nccl.get_unique_id(&uid);
        if (nr != NCCL_SUCCESS) {
            std::fprintf(stderr, "[tp] ncclGetUniqueId failed: %s\n", g_nccl.get_error_str(nr));
            return false;
        }
        for (int w = 0; w < tp_world_ - 1; ++w) {
            if (!write_exact(worker_fds_[w], &uid, sizeof(uid))) {
                std::fprintf(stderr, "[tp] Failed sending lazy NcclUniqueId to rank %d\n", w + 1);
                return false;
            }
        }
    } else {
        if (!read_exact(master_fd_, &uid, sizeof(uid))) {
            std::fprintf(stderr, "[tp] Rank %d failed receiving lazy NcclUniqueId\n", tp_rank_);
            return false;
        }
    }
    std::printf("[tp] Rank %d/%d initializing NCCL communicator (lazy)...\n", tp_rank_, tp_world_);
    std::fflush(stdout);
    NcclResult nr = g_nccl.comm_init_rank(&nccl_comm_, tp_world_, uid, tp_rank_);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclCommInitRank failed on rank %d: %s\n",
                     tp_rank_, g_nccl.get_error_str(nr));
        return false;
    }
    return true;
}

bool TpCommunicator::init(int tp_world, int tp_rank, const std::string& master_addr, int master_port) {
    tp_world_ = tp_world;
    tp_rank_  = tp_rank;
    if (tp_world_ <= 1) return true;
    if (tp_rank_ < 0 || tp_rank_ >= tp_world_) {
        std::fprintf(stderr, "[tp] Invalid rank %d for tp_world=%d\n", tp_rank_, tp_world_);
        return false;
    }
    const bool lazy_nccl = (af(AF_LAZY_NCCL) != 0);
    if (!lazy_nccl && !load_nccl_symbols(nccl_dl_)) {
        return false;
    }

    NcclUniqueIdRaw uid{};
    if (tp_rank_ == 0) {
        if (!lazy_nccl) {
            NcclResult nr = g_nccl.get_unique_id(&uid);
            if (nr != NCCL_SUCCESS) {
                std::fprintf(stderr, "[tp] ncclGetUniqueId failed: %s\n", g_nccl.get_error_str(nr));
                return false;
            }
        }

        listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            std::perror("[tp] socket");
            return false;
        }
        int one = 1;
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(master_port));
        if (inet_pton(AF_INET, master_addr.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
        if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::perror("[tp] bind");
            return false;
        }
        if (listen(listen_fd_, tp_world_ * 2) != 0) {
            std::perror("[tp] listen");
            return false;
        }

        std::printf("[tp] Rank 0 listening on %s:%d waiting for %d worker(s)...\n",
                    master_addr.c_str(), master_port, tp_world_ - 1);
        std::fflush(stdout);

        worker_fds_.assign(static_cast<size_t>(tp_world_ - 1), -1);
        int connected = 0;
        while (connected < tp_world_ - 1) {
            int cfd = accept(listen_fd_, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                std::perror("[tp] accept");
                return false;
            }
            set_tcp_nodelay(cfd);
            int32_t wrank = -1;
            if (!read_exact(cfd, &wrank, sizeof(wrank)) || wrank <= 0 || wrank >= tp_world_) {
                std::fprintf(stderr, "[tp] Invalid worker rank handshake: %d\n", wrank);
                close(cfd);
                return false;
            }
            if (worker_fds_[wrank - 1] >= 0) {
                std::fprintf(stderr, "[tp] Duplicate worker rank handshake for rank %d — rejecting.\n", wrank);
                close(cfd);
                return false;
            }
            worker_fds_[wrank - 1] = cfd;
            connected++;
            std::printf("[tp] Rank 0 accepted worker rank %d (%d/%d)\n", wrank, connected, tp_world_ - 1);
            std::fflush(stdout);
        }

        // Send NCCL unique ID to every worker
        for (int w = 0; w < tp_world_ - 1; ++w) {
            if (!write_exact(worker_fds_[w], &uid, sizeof(uid))) {
                std::fprintf(stderr, "[tp] Failed sending NcclUniqueId to rank %d\n", w + 1);
                return false;
            }
        }
    } else {
        std::printf("[tp] Rank %d/%d connecting to master %s:%d...\n",
                    tp_rank_, tp_world_, master_addr.c_str(), master_port);
        std::fflush(stdout);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(master_port));
        if (inet_pton(AF_INET, master_addr.c_str(), &addr.sin_addr) != 1) {
            struct hostent* he = gethostbyname(master_addr.c_str());
            if (!he || !he->h_addr_list[0]) {
                std::fprintf(stderr, "[tp] Could not resolve master %s\n", master_addr.c_str());
                return false;
            }
            std::memcpy(&addr.sin_addr, he->h_addr_list[0], sizeof(addr.sin_addr));
        }

        // Retry connect for up to 180s while rank 0 finishes loading / binding
        bool ok = false;
        for (int attempt = 0; attempt < 360; ++attempt) {
            master_fd_ = socket(AF_INET, SOCK_STREAM, 0);
            if (master_fd_ < 0) return false;
            if (connect(master_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                ok = true;
                break;
            }
            close(master_fd_);
            master_fd_ = -1;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        if (!ok) {
            std::fprintf(stderr, "[tp] Rank %d timed out connecting to %s:%d\n",
                         tp_rank_, master_addr.c_str(), master_port);
            return false;
        }
        set_tcp_nodelay(master_fd_);
        int32_t my_rank = tp_rank_;
        if (!write_exact(master_fd_, &my_rank, sizeof(my_rank)) ||
            !read_exact(master_fd_, &uid, sizeof(uid))) {
            std::fprintf(stderr, "[tp] Rank %d handshake failed with master\n", tp_rank_);
            return false;
        }
    }

    // [AF:PAIR_CHECK] before the peer watch: a failed check ends both ranks, and the watch would end this one before its report
    if (!af_pair_check(tp_rank_, tp_rank_ == 0 ? worker_fds_ : std::vector<int>{master_fd_})) return false; // [/AF]
    if (!start_peer_watch()) return false; // [AF:AF_PEER_WATCH]

    if (lazy_nccl) {
        // [AF:AF_LAZY_NCCL] Initialize direct ConnectX-7 RDMA first; defer libnccl.so.2 unless RDMA fails!
        { std::lock_guard<std::mutex> l(mesh_mu_); rdma_mesh_ = std::make_unique<RdmaMesh>(); }
        if (!rdma_mesh_->init(tp_world_, tp_rank_, worker_fds_, master_fd_)) {
            { std::lock_guard<std::mutex> l(mesh_mu_); rdma_mesh_.reset(); }
            if (!ensure_nccl()) return false;
        } else if (af(AF_PEER_WATCH) != 0) {
            rdma_mesh_->arm([this](const std::string& why) {
                if (!PeerWatch::get().fail(why)) rdma_mesh_->release_gpu();
            });
        }
    } else {
        std::printf("[tp] Rank %d/%d initializing NCCL communicator...\n", tp_rank_, tp_world_);
        std::fflush(stdout);
        NcclResult nr = g_nccl.comm_init_rank(&nccl_comm_, tp_world_, uid, tp_rank_);
        if (nr != NCCL_SUCCESS) {
            std::fprintf(stderr, "[tp] ncclCommInitRank failed on rank %d: %s\n",
                         tp_rank_, g_nccl.get_error_str(nr));
            return false;
        }
    }

    // Smoke-verify collective AllReduce across all ranks before loading weights!
    float* d_probe = nullptr;
    cudaMalloc(&d_probe, sizeof(float));
    float one_f = 1.0f;
    cudaMemcpy(d_probe, &one_f, sizeof(float), cudaMemcpyHostToDevice);
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    allreduce_f32_inplace(d_probe, 1, s);
    cudaStreamSynchronize(s);
    float sum_f = 0.0f;
    cudaMemcpy(&sum_f, d_probe, sizeof(float), cudaMemcpyDeviceToHost);
    cudaStreamDestroy(s);
    cudaFree(d_probe);
    if (sum_f < static_cast<float>(tp_world_) - 0.1f || sum_f > static_cast<float>(tp_world_) + 0.1f) {
        std::fprintf(stderr, "[tp] AllReduce probe mismatch on rank %d: got %.2f expected %d\n",
                     tp_rank_, sum_f, tp_world_);
        return false;
    }

    if (lazy_nccl && nccl_comm_ == nullptr) {
        std::printf("[tp] Rank %d/%d lazy-NCCL active: ConnectX-7 RDMA verified (AllReduce sum=%.1f, libnccl deferred).\n",
                    tp_rank_, tp_world_, sum_f);
        std::fflush(stdout);
        return true;
    }

    std::printf("[tp] Rank %d/%d NCCL communicator verified (AllReduce sum=%.1f).\n",
                tp_rank_, tp_world_, sum_f);
    std::fflush(stdout);

    if (!lazy_nccl) {
        // Initialize bare-metal direct ConnectX-7 Full-Mesh RDMA transport (auto-falls back to NCCL if unavailable)
        // [AF:AF_PEER_WATCH] mesh_mu_: the watch thread may want to release the GPU at any time
        { std::lock_guard<std::mutex> l(mesh_mu_); rdma_mesh_ = std::make_unique<RdmaMesh>(); }
        if (!rdma_mesh_->init(tp_world_, tp_rank_, worker_fds_, master_fd_)) {
            std::lock_guard<std::mutex> l(mesh_mu_);
            rdma_mesh_.reset();
        } else if (af(AF_PEER_WATCH) != 0) {
            rdma_mesh_->arm([this](const std::string& why) {
                if (!PeerWatch::get().fail(why)) rdma_mesh_->release_gpu();
            });
        }
        // [/AF]
    }
    return true;
}

void TpCommunicator::allreduce_bf16_inplace(void* d_buf, size_t count, cudaStream_t stream, bool profile_ar) {
    if (!active() || count == 0) return;
    const bool do_prof = ar_prof_on_ && profile_ar;
    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
    if (do_prof) {
        cudaEventCreate(&pe0);
        cudaEventCreate(&pe1);
        cudaEventRecord(pe0, stream);
    }
    if (rdma_mesh_ && rdma_mesh_->active()) {
        // Small/medium payloads (< 512 KiB): 1-hop Direct CX7 full-mesh AllReduce (~16-24 us decode, dual-rail >= 32 KiB)
        // Large prefill payloads (>= 512 KiB, any size): Non-Spinning Dual-Rail Direct CX7 Continuous Sliding RS+AG!
        if (count * sizeof(__nv_bfloat16) >= 524288ULL) {
            launch_rdma_allreduce_bf16_rs_ag(
                rdma_mesh_->dev(),
                static_cast<const __nv_bfloat16*>(d_buf),
                static_cast<__nv_bfloat16*>(d_buf),
                count, stream);
        } else {
            launch_rdma_allreduce_bf16(
                rdma_mesh_->dev(),
                static_cast<const __nv_bfloat16*>(d_buf),
                static_cast<__nv_bfloat16*>(d_buf),
                count, stream);
        }
        if (do_prof) {
            cudaEventRecord(pe1, stream);
            cudaEventSynchronize(pe1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, pe0, pe1);
            ar_prof_rdma_ms_ += ms;
            ar_prof_rdma_n_++;
            cudaEventDestroy(pe0);
            cudaEventDestroy(pe1);
        }
        return;
    }
    if (!nccl_comm_ && !ensure_nccl()) std::exit(EXIT_FAILURE);
    NcclResult nr = g_nccl.all_reduce(d_buf, d_buf, count, NCCL_BFLOAT16, NCCL_SUM, nccl_comm_, stream);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclAllReduce(bf16, %zu) failed on rank %d: %s\n",
                     count, tp_rank_, g_nccl.get_error_str(nr));
        std::exit(EXIT_FAILURE);
    }
    if (do_prof) {
        cudaEventRecord(pe1, stream);
        cudaEventSynchronize(pe1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, pe0, pe1);
        ar_prof_nccl_ms_ += ms;
        ar_prof_nccl_n_++;
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
}

void TpCommunicator::allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream) {
    if (!active() || count == 0) return;
    if (rdma_mesh_ && rdma_mesh_->active() && count * sizeof(float) <= rdma_mesh_->max_bytes()) {
        launch_rdma_allreduce_f32(rdma_mesh_->dev(), d_buf, d_buf, count, stream);
        return;
    }
    if (!nccl_comm_ && !ensure_nccl()) std::exit(EXIT_FAILURE);
    NcclResult nr = g_nccl.all_reduce(d_buf, d_buf, count, NCCL_FLOAT32, NCCL_SUM, nccl_comm_, stream);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclAllReduce(f32, %zu) failed on rank %d: %s\n",
                     count, tp_rank_, g_nccl.get_error_str(nr));
        std::exit(EXIT_FAILURE);
    }
}

void TpCommunicator::broadcast_i32(int32_t* d_buf, size_t count, cudaStream_t stream) {
    if (!active() || count == 0) return;
    if (rdma_mesh_ && rdma_mesh_->active() && count * sizeof(int32_t) <= rdma_mesh_->max_bytes() * 4) {
        launch_rdma_broadcast_bytes(rdma_mesh_->dev(), d_buf, count * sizeof(int32_t), stream);
        return;
    }
    if (!nccl_comm_ && !ensure_nccl()) std::exit(EXIT_FAILURE);
    NcclResult nr = g_nccl.broadcast(d_buf, d_buf, count, NCCL_INT32, 0, nccl_comm_, stream);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclBroadcast(i32, %zu) failed on rank %d: %s\n",
                     count, tp_rank_, g_nccl.get_error_str(nr));
        std::exit(EXIT_FAILURE);
    }
}

void TpCommunicator::broadcast_bf16(void* d_buf, size_t count, cudaStream_t stream) {
    if (!active() || count == 0) return;
    if (rdma_mesh_ && rdma_mesh_->active() && count * sizeof(__nv_bfloat16) <= rdma_mesh_->max_bytes() * 4) {
        launch_rdma_broadcast_bytes(rdma_mesh_->dev(), d_buf, count * sizeof(__nv_bfloat16), stream);
        return;
    }
    if (!nccl_comm_ && !ensure_nccl()) std::exit(EXIT_FAILURE);
    NcclResult nr = g_nccl.broadcast(d_buf, d_buf, count, NCCL_BFLOAT16, 0, nccl_comm_, stream);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclBroadcast(bf16, %zu) failed on rank %d: %s\n",
                     count, tp_rank_, g_nccl.get_error_str(nr));
        std::exit(EXIT_FAILURE);
    }
}

void TpCommunicator::allgather_f32(const float* d_send, float* d_recv, size_t count_per_rank, cudaStream_t stream) {
    if (!active() || count_per_rank == 0) return;
    if (!nccl_comm_ && !ensure_nccl()) std::exit(EXIT_FAILURE);
    NcclResult nr = g_nccl.all_gather(d_send, d_recv, count_per_rank, NCCL_FLOAT32, nccl_comm_, stream);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclAllGather(f32, %zu) failed on rank %d: %s\n",
                     count_per_rank, tp_rank_, g_nccl.get_error_str(nr));
        std::exit(EXIT_FAILURE);
    }
}

void TpCommunicator::allgather_i32(const int32_t* d_send, int32_t* d_recv, size_t count_per_rank, cudaStream_t stream) {
    if (!active() || count_per_rank == 0) return;
    if (!nccl_comm_ && !ensure_nccl()) std::exit(EXIT_FAILURE);
    NcclResult nr = g_nccl.all_gather(d_send, d_recv, count_per_rank, NCCL_INT32, nccl_comm_, stream);
    if (nr != NCCL_SUCCESS) {
        std::fprintf(stderr, "[tp] ncclAllGather(i32, %zu) failed on rank %d: %s\n",
                     count_per_rank, tp_rank_, g_nccl.get_error_str(nr));
        std::exit(EXIT_FAILURE);
    }
}

bool TpCommunicator::send_cmd(const TpCmdHeader& hdr, const void* payload) {
    if (tp_world_ <= 1 || tp_rank_ != 0) return true;
    af_ring_op(hdr.op, hdr.a, hdr.b, hdr.c); // [AF:OP_RING] [/AF]
    af_progress(); // [AF:HEALTH] [/AF]
    for (size_t w = 0; w < worker_fds_.size(); ++w) {
        int fd = worker_fds_[w];
        if (!write_exact(fd, &hdr, sizeof(hdr))) {
            std::fprintf(stderr, "[tp] Fatal: send_cmd(op=%u) header write failed to worker rank %zu.\n",
                         hdr.op, w + 1);
            return control_failed("send_cmd"); // [AF:AF_PEER_WATCH]
        }
        if (hdr.payload_bytes > 0 && payload != nullptr) {
            if (!write_exact(fd, payload, hdr.payload_bytes)) {
                std::fprintf(stderr, "[tp] Fatal: send_cmd(op=%u) payload write (%u B) failed to worker rank %zu.\n",
                             hdr.op, hdr.payload_bytes, w + 1);
                return control_failed("send_cmd"); // [AF:AF_PEER_WATCH]
            }
        }
    }
    return true;
}

bool TpCommunicator::recv_cmd(TpCmdHeader& hdr, std::vector<uint8_t>& payload) {
    af_ring_op_end(); // [AF:OP_RING] [/AF]
    if (tp_world_ <= 1 || tp_rank_ == 0 || master_fd_ < 0) return false;
    if (!read_exact(master_fd_, &hdr, sizeof(hdr))) return control_failed("recv_cmd"); // [AF:AF_PEER_WATCH]
    payload.resize(hdr.payload_bytes);
    if (hdr.payload_bytes > 0) {
        if (!read_exact(master_fd_, payload.data(), hdr.payload_bytes)) return control_failed("recv_cmd"); // [AF:AF_PEER_WATCH]
    }
    af_ring_op(hdr.op, hdr.a, hdr.b, hdr.c); // [AF:OP_RING] [/AF]
    return true;
}

bool TpCommunicator::send_to_master(const void* buf, size_t nbytes) {
    if (tp_world_ <= 1 || tp_rank_ == 0 || master_fd_ < 0 || nbytes == 0) return true;
    return write_exact(master_fd_, buf, nbytes) || control_failed("send_to_master"); // [AF:AF_PEER_WATCH]
}

bool TpCommunicator::recv_from_worker(int worker_rank, void* buf, size_t nbytes) {
    if (tp_world_ <= 1 || tp_rank_ != 0 || nbytes == 0) return true;
    const int idx = worker_rank - 1;
    if (idx < 0 || idx >= static_cast<int>(worker_fds_.size())) return false;
    return read_exact(worker_fds_[idx], buf, nbytes) || control_failed("recv_from_worker"); // [AF:AF_PEER_WATCH]
}

bool TpCommunicator::send_to_worker(int worker_rank, const void* buf, size_t nbytes) {
    if (tp_world_ <= 1 || tp_rank_ != 0 || nbytes == 0) return true;
    const int idx = worker_rank - 1;
    if (idx < 0 || idx >= static_cast<int>(worker_fds_.size())) return false;
    return write_exact(worker_fds_[idx], buf, nbytes) || control_failed("send_to_worker"); // [AF:AF_PEER_WATCH]
}

bool TpCommunicator::recv_from_master(void* buf, size_t nbytes) {
    if (tp_world_ <= 1 || tp_rank_ == 0 || master_fd_ < 0 || nbytes == 0) return true;
    return read_exact(master_fd_, buf, nbytes) || control_failed("recv_from_master"); // [AF:AF_PEER_WATCH]
}

} // namespace nc
