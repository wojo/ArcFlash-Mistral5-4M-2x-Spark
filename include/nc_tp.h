// Modified for ArcFlash (2026), see NOTICE.
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "nc_rdma.h"

namespace nc {

// Work command opcodes broadcast from rank 0 to worker ranks 1..tp_world-1 over TCP_NODELAY CX7 control sockets.
enum class TpOp : uint32_t {
    NONE                   = 0,
    RESET_SLOT             = 1,
    KV_COPY_PAGE           = 2,
    KV_SYNC_TABLE          = 3,
    SAVE_PREFIX            = 4,
    RESTORE_PREFIX         = 5,
    COMMIT_GDP             = 6,
    FLUSH_GDP              = 7,
    FORWARD_TRUNK_RANGE    = 8,
    FORWARD_TRUNK_LANES    = 9,
    FORWARD_MTP_LAYER      = 10,
    FORWARD_MTP_LANES      = 11,
    FORWARD_MTP_CACHE_ONLY = 12,
    FORWARD_MTP_CACHE_LANES= 13,
    RUN_LM_HEAD            = 14,
    RUN_LM_HEAD_ARGMAX     = 15,
    RUN_LM_HEAD_DRAFT_DIST = 16,
    RUN_LM_HEAD_VERIFY_DIST= 17,
    RUN_MTP_STEP_FLASH     = 18,
    RUN_MTP_CHAIN_FLASH    = 19,
    RUN_TRUNK_VERIFY_FLASH = 20,
    RUN_FUSED_SPEC_FLASH   = 21,
    RUN_FUSED_MULTI_SPEC_FLASH = 22,
    VISION_ENCODE          = 23,
    AF_CATCHUP_COMMIT      = 41, // [AF:AF_CATCHUP_GRAPH] rank-local catch-up and GDP rotation
    AF_MTP_CATCHUP         = 40, // [AF:AF_MTP_CATCHUP_NOBCAST]
    // [AF:SESSION_DISK] a = entry, b = tokens, payload = TierWire (src/af/af_session_disk.cu)
    AF_TIER_PERSIST        = 64,
    AF_TIER_RESTORE        = 65,
    AF_TIER_CANCEL         = 67,
    // [/AF]
    AF_WIDE_SWAP           = 66, // [AF:PREFILL_YIELD] a = first row, b = rows, c = 1 to bring them back [/AF]
    AF_CYCLE_FLUSH         = 81, // [AF:AF_CYCLE_TRACE] drain worker timing records at the idle boundary [/AF]
    SHUTDOWN               = 99
};

struct TpLaneWire {
    int32_t slot_id   = 0;
    int32_t row0      = 0;
    int32_t rows      = 0;
    int32_t start_pos = 0;
};

struct TpCmdHeader {
    uint32_t op           = 0; // TpOp
    int32_t  a            = 0; // slot_idx / num_lanes / src_phys
    int32_t  b            = 0; // T / total_rows / dst_phys / accepted_idx / target_idx
    int32_t  c            = 0; // start_block / record_spec / mtp_start_pos / from_page
    int32_t  d            = 0; // end_block / has_mm / mtp_valid
    int32_t  e            = 0; // use_cursor_buf / num_img_embeds
    uint32_t payload_bytes = 0; // trailing bytes (e.g. TpLaneWire[] or uint32_t page_ids[])
};

// Lightweight dynamic-dlopen NCCL 2 + CX7 TCP bootstrap/control communicator.
// Zero compile-time dependency on libnccl-dev; loads libnccl.so.2 at runtime when tp_world > 1.
class TpCommunicator {
public:
    TpCommunicator() = default;
    ~TpCommunicator();

    TpCommunicator(const TpCommunicator&) = delete;
    TpCommunicator& operator=(const TpCommunicator&) = delete;

    // Initialize TCP bootstrap ring + NCCL communicator across tp_world ranks.
    // No-op (returns true) when tp_world <= 1.
    bool init(int tp_world, int tp_rank, const std::string& master_addr, int master_port);
    void shutdown();

    bool active() const { return tp_world_ > 1 && (nccl_comm_ != nullptr || (rdma_mesh_ && rdma_mesh_->active())); }
    bool nccl_ready() const { return nccl_comm_ != nullptr; }
    bool ensure_nccl();
    bool rdma_active() const { return active() && rdma_mesh_ && rdma_mesh_->active(); }
    const RdmaDevChannel& rdma_dev() const { return rdma_mesh_->dev(); }
    size_t rdma_max_bytes() const { return rdma_mesh_ ? rdma_mesh_->max_bytes() : 0; }
    int world() const { return tp_world_; }
    int rank() const { return tp_rank_; }
    bool is_master() const { return tp_rank_ == 0; }
    int af_listen_fd() const { return listen_fd_; } // [AF:SESSION_DISK] rank 1 opens a second connection here [/AF]

    // GPU collectives (direct ConnectX-7 RDMA full-mesh when active, seamless NCCL fallback)
    void allreduce_bf16_inplace(void* d_buf, size_t count, cudaStream_t stream, bool profile_ar = true);
    void allreduce_f32_inplace(float* d_buf, size_t count, cudaStream_t stream);
    void broadcast_i32(int32_t* d_buf, size_t count, cudaStream_t stream);
    void broadcast_bf16(void* d_buf, size_t count, cudaStream_t stream);
    void allgather_f32(const float* d_send, float* d_recv, size_t count_per_rank, cudaStream_t stream);
    void allgather_i32(const int32_t* d_send, int32_t* d_recv, size_t count_per_rank, cudaStream_t stream);

    // Control plane: rank 0 sends TpCmdHeader + optional payload to all workers; workers receive in lockstep.
    bool send_cmd(const TpCmdHeader& hdr, const void* payload = nullptr);
    bool recv_cmd(TpCmdHeader& hdr, std::vector<uint8_t>& payload);
    // Point-to-point byte helpers (e.g. offloading Vision encoder to rank 1 on TP=2)
    bool send_to_master(const void* buf, size_t nbytes);
    bool recv_from_worker(int worker_rank, void* buf, size_t nbytes);
    bool send_to_worker(int worker_rank, const void* buf, size_t nbytes);
    bool recv_from_master(void* buf, size_t nbytes);

    // Optional zero-cost-when-off AllReduce profiler (NC_PREFILL_PROFILE=1)
    void set_ar_prof(bool on) { ar_prof_on_ = on; ar_prof_nccl_ms_ = 0.0; ar_prof_rdma_ms_ = 0.0; ar_prof_nccl_n_ = 0; ar_prof_rdma_n_ = 0; }
    void take_ar_prof(double& nccl_ms, int& nccl_n, double& rdma_ms, int& rdma_n) {
        nccl_ms = ar_prof_nccl_ms_; nccl_n = ar_prof_nccl_n_;
        rdma_ms = ar_prof_rdma_ms_; rdma_n = ar_prof_rdma_n_;
        ar_prof_nccl_ms_ = 0.0; ar_prof_rdma_ms_ = 0.0; ar_prof_nccl_n_ = 0; ar_prof_rdma_n_ = 0;
    }

private:
    bool ar_prof_on_        = false;
    double ar_prof_nccl_ms_ = 0.0;
    double ar_prof_rdma_ms_ = 0.0;
    int ar_prof_nccl_n_     = 0;
    int ar_prof_rdma_n_     = 0;
    int tp_world_      = 1;
    int tp_rank_       = 0;
    void* nccl_dl_     = nullptr;
    void* nccl_comm_   = nullptr;
    int listen_fd_     = -1;
    int master_fd_     = -1;          // Worker -> Rank 0 socket
    std::vector<int> worker_fds_;     // Rank 0 -> Workers [1..tp_world-1] sockets
    std::unique_ptr<RdmaMesh> rdma_mesh_;
    bool start_peer_watch();          // [AF:AF_PEER_WATCH]
    std::mutex mesh_mu_;              // [AF:AF_PEER_WATCH] guards the pointer rdma_mesh_ against the watch thread
};

} // namespace nc
