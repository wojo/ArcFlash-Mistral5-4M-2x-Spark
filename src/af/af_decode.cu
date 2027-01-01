// Decode side members of NemoChonkEngine that belong to the AF_ knobs of the "decode" block.

#include "af_knobs.h"
#include "af_catchup.cuh"
#include "af_multi_decide.h"
#include "af_rdma_order.h"
#include "nc_engine.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace nc {

namespace {

int env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : def;
}

} // namespace

void NemoChonkEngine::af_launch_graph(cudaGraphExec_t graph) {
    if (tp_.rdma_active()) rdma_graph_launch(tp_.rdma_dev(), "decode graph", graph, main_stream_);
    else NC_CUDA_CHECK(cudaGraphLaunch(graph, main_stream_));
}

int32_t NemoChonkEngine::af_multi_graph_flags() const {
    if (weights_.lm_head.mode != WeightQuantMode::FITQ2 || tp_.world() != 2) return 0;
    int32_t f = 0;
    if (af(AF_MULTI_CONF_CAP)) f |= afm::F_CONF_CAP | afm::F_ACTIVE;
    if (af(AF_MULTI_K0))       f |= afm::F_K0 | afm::F_ACTIVE;
    if (af(AF_MULTI_MIXED))    f |= afm::F_ACTIVE;
    if (af(AF_GRAPH_CANON))    f |= afm::F_CANON | afm::F_ACTIVE; // F_ACTIVE: its kernels fill the unused verify lanes
    if (af(AF_MULTI_B8_TP2))   f |= afm::F_B8;
    return f;
}

// AF_GRAPH_PREWARM: captures the next missing multi lane graph on both ranks and launches nothing. Called by the scheduler
// with no active session, one graph per call so that a new request waits for one capture at most. Returns false when there
// is nothing left to do (or nothing can be done yet).
bool NemoChonkEngine::af_prewarm_step() {
    if (!af(AF_GRAPH_PREWARM) || !tp_.active() || !tp_.is_master() || !tp_.rdma_active() || !tp4_graph_dedup_warmed_ ||
        weights_.lm_head.mode != WeightQuantMode::FITQ2 || tp_.world() != 2) {
        return false;
    }
    const int32_t fl = af_multi_graph_flags();
    if (fl != af_prewarm_flags_) {
        af_prewarm_flags_ = fl;
        af_prewarm_next_  = 0;
    }
    if (af_prewarm_next_ == INT_MAX) return false;

    const int  max_b = std::min(static_cast<int>(slots_.size()), (fl & afm::F_B8) ? 8 : 4);
    const bool canon = (fl & afm::F_CANON) != 0;
    int idx = 0, want_b = 0, want_rows = 0;
    bool want_long = false, want_even2 = false;
    for (int lc = 0; lc < 2 && want_b == 0; ++lc) {
        for (int B = 2; B <= max_b && want_b == 0; ++B) {
            // rows = 0 captures the draft part. Shared trunk graphs are requested once, by the smallest B that reaches them.
            const int r_lo = (canon && B > 2) ? (4 * (B - 1) + 1) : afm::first_trunk_rows(B, fl);
            for (int R = r_lo - 1; R <= 4 * B; ++R) {
                if (idx++ == af_prewarm_next_) {
                    want_b    = B;
                    want_rows = (R < r_lo) ? 0 : R;
                    want_long = (lc == 1);
                    break;
                }
            }
            // AF_MULTI_EVEN2 has one more short draft graph. Keep the regular one for ineligible batches.
            if (!want_b && !lc && B == 4 && af(AF_MULTI_EVEN2) && idx++ == af_prewarm_next_) {
                want_b = B;
                want_even2 = true;
            }
        }
    }
    if (want_b == 0) {
        if (af_prewarm_next_ > 0) std::printf("[graph] AF_GRAPH_PREWARM: all %d steps done\n", af_prewarm_next_);
        std::fflush(stdout);
        af_prewarm_next_ = INT_MAX;
        return false;
    }

    FusedMultiSpecCfg c{};
    c.B               = want_b;
    c.r_cap           = 4 * want_b;
    c.is_master       = 1;
    c.af_flags        = fl | afm::F_PREWARM;
    if (want_even2) c.af_flags |= afm::F_ACTIVE | afm::F_EVEN2;
    c.af_lanes        = std::min(static_cast<int>(slots_.size()), afm::MAX_LANES);
    c.af_prewarm_rows = want_rows;
    int32_t sids[8] = {}, pos[8] = {}, toks[8] = {};
    for (int b = 0; b < want_b; ++b) sids[b] = b;
    // Same shortlist size as compute_pca_loc_k() in the scheduler, or no step finds the graph: it is part of the graph key.
    const int want_k = (want_b <= 2 && env_int("NC_PCA_K", 4096) > 2048 && env_int("NC_FITQ2_PCA_KLOC", 1024) >= 2048) ? 2048 : 1024;
    const auto& ph   = weights_.pca_draft_head;
    const int tiles  = (ph.enabled && ph.tile_rows == 512) ? ph.vocab_local / 512 : 256;
    const int kloc   = (tiles > 0) ? tiles * ((want_k >= tiles * 8) ? 8 : 4) : want_k;
    if (!run_fused_multi_spec_flash_graph(want_b, sids, pos, toks, want_long, weights_.lm_head_draft.data != nullptr, kloc, c)) {
        af_prewarm_next_ = INT_MAX; // this configuration never uses the graph
        return false;
    }
    ++af_prewarm_next_;
    return true;
}

// AF_MTP_CATCHUP_NOBCAST: MTP cache rows for accepted tokens, with rank-local inputs. The worker already holds the hidden
// states of the last trunk pass and of every slot, so rank 0 sends lanes, tokens and row numbers instead of the states.
// src[i] >= 0 is a row of scratch_.final_hidden, src[i] < 0 the state of slot -1 - src[i] before this step's commit.
// Rank 0 must have filled scratch_.mtp_prev_h already. Runs before COMMIT_GDP, which overwrites the slot states.
void NemoChonkEngine::af_mtp_catchup(const SpecLane* lanes, int num_lanes, int total_rows,
                                     const int32_t* toks, const int32_t* src) {
    if (num_lanes <= 0 || total_rows <= 0) return;
    if (tp_.is_master()) {
        std::vector<int32_t> w(static_cast<size_t>(num_lanes) * 4 + static_cast<size_t>(total_rows) * 2);
        for (int l = 0; l < num_lanes; ++l) {
            w[l * 4 + 0] = lanes[l].slot_id;
            w[l * 4 + 1] = lanes[l].row0;
            w[l * 4 + 2] = lanes[l].rows;
            w[l * 4 + 3] = lanes[l].start_pos;
        }
        std::memcpy(w.data() + num_lanes * 4, toks, static_cast<size_t>(total_rows) * sizeof(int32_t));
        std::memcpy(w.data() + num_lanes * 4 + total_rows, src, static_cast<size_t>(total_rows) * sizeof(int32_t));
        TpCmdHeader hdr{};
        hdr.op = static_cast<uint32_t>(TpOp::AF_MTP_CATCHUP);
        hdr.a  = num_lanes;
        hdr.b  = total_rows;
        hdr.payload_bytes = static_cast<uint32_t>(w.size() * sizeof(int32_t));
        tp_.send_cmd(hdr, w.data());
    } else {
        const size_t dim = static_cast<size_t>(weights_.cfg.dim);
        for (int i = 0; i < total_rows; ++i) {
            const __nv_bfloat16* h = (src[i] >= 0) ? (scratch_.final_hidden + static_cast<size_t>(src[i]) * dim)
                                                   : slots_[-1 - src[i]].d_mtp_hidden;
            NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.mtp_prev_h + static_cast<size_t>(i) * dim, h,
                                          dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, main_stream_));
        }
    }
    // h_pin_acc has no other user in the serving path, and a full decode step lies between two uses of it.
    std::memcpy(scratch_.h_pin_acc, toks, static_cast<size_t>(total_rows) * sizeof(int32_t));
    NC_CUDA_CHECK(cudaMemcpyAsync(scratch_.d_tokens, scratch_.h_pin_acc, static_cast<size_t>(total_rows) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, main_stream_));
    af_mtp_inputs_local_ = true;
    forward_mtp_cache_only_lanes(scratch_.d_tokens, scratch_.mtp_prev_h, lanes, num_lanes, total_rows, /*allow_graph=*/false);
    af_mtp_inputs_local_ = false;
}

// [AF:AF_CATCHUP_GRAPH] The BOOT flag and model geometry are invariant for
// the lifetime of the draft and catch-up graph caches.
bool NemoChonkEngine::af_catchup_enabled() const {
    // A disabled BF16 TC path can dispatch the index projection to
    // shape-specific cuBLAS above 16 rows. Do not round up those calls.
    static const bool dense_tc = env_int("NC_DENSE_BF16_TC", 1) != 0;
    return af(AF_CATCHUP_GRAPH) && dense_tc && tp4_mtp_graph_enabled_ &&
           tp_.world() == 2 && tp_.rdma_active() &&
           weights_.cfg.is_flash() && weights_.lm_head.mode == WeightQuantMode::FITQ2 &&
           weights_.rt.max_batch_tokens >= afcu::ROWS && weights_.cfg.dim % 16 == 0 &&
           weights_.mtp.mtp_linear.mode == WeightQuantMode::MXFP8 &&
           weights_.mtp.smqa.wqkv.mode == WeightQuantMode::MXFP8;
}

void NemoChonkEngine::af_catchup_commit(const afcu::Command& cmd) {
    const bool master = tp_.is_master();
    const int dim = weights_.cfg.dim;
    const int slots = static_cast<int>(slots_.size());
    if (cmd.lanes < 1 || cmd.lanes > afcu::LANES || cmd.rows < 0 || cmd.rows > afcu::ROWS ||
        cmd.repairs < 0 || cmd.repairs > cmd.lanes) std::abort();

    // The previous step's upload precedes this step's distributed verification
    // on main_stream_ on both ranks. No pinned bytes are reused by draft setup.
    auto* h = new (scratch_.h_pin_dsa_shared_plan + 3) afcu::Post{};
    auto* d = reinterpret_cast<afcu::Post*>(scratch_.d_dsa_shared_plan + 3);
    h->lanes = cmd.lanes;
    h->rows = cmd.rows;
    h->repairs = cmd.repairs;
    for (int b = 0; b < cmd.lanes; ++b) {
        const auto& c = cmd.commit[b];
        if (c.slot < 0 || c.slot >= slots || c.last < 0 || c.last >= afcu::ROWS ||
            c.accepted < -1 || c.accepted >= SequenceState::GDP_RING_SLOTS) std::abort();
        h->commit[b] = {slots_[c.slot].d_mtp_hidden,
                        master ? scratch_.slot_mtp_hidden + size_t(c.slot) * dim : nullptr,
                        scratch_.final_hidden + size_t(c.last) * dim};
        if (!master && c.accepted >= 0) commit_gdp_spec_snapshot(c.accepted, c.slot, false);
    }
    int rows = 0;
    for (int l = 0; l < cmd.repairs; ++l) {
        const auto& r = cmd.repair[l];
        if (r.slot < 0 || r.slot >= slots || r.row0 != rows || r.count < 1 || r.count > cmd.rows - rows) std::abort();
        const auto& st = slots_[r.slot];
        h->stride = st.kv_layer_stride_rows;
        h->repair[l] = {st.smqa_kv_cache, st.smqa_idx_cache, st.smqa_page_table, r.row0, r.count, r.pos};
        rows += r.count;
    }
    if (rows != cmd.rows) std::abort();
    for (int i = 0; i < rows; ++i) {
        const int r = cmd.src[i];
        if (r < -slots || r >= afcu::ROWS) std::abort();
        h->prev[i] = r < 0 ? slots_[-1 - r].d_mtp_hidden : scratch_.final_hidden + size_t(r) * dim;
        h->token[i] = cmd.token[i];
    }
    if (master) {
        TpCmdHeader hdr{};
        hdr.op = static_cast<uint32_t>(TpOp::AF_CATCHUP_COMMIT);
        hdr.payload_bytes = sizeof(cmd);
        if (!tp_.send_cmd(hdr, &cmd)) std::abort();
    }
    const size_t bytes = rows ? sizeof(*h) : offsetof(afcu::Post, repair);
    NC_CUDA_CHECK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, main_stream_));
    if (!rows) {
        afcu::launch_post(d, 0, dim, nullptr, nullptr, nullptr, main_stream_);
        return;
    }
    // Five shapes. MXFP8 uses scalar rows for 1/2, then separate dispatch
    // ranges for 3/4, 5..8, 9..16 and 17..32. Preserve those boundaries,
    // including the change of BF16 index projection reduction at row 9.
    const int cap = afcu::bucket(rows);
    const uint64_t key = (1ULL << 63) | static_cast<uint64_t>(cap);
    auto& exec = mtp_cache_only_graphs_[key];
    if (!exec) {
        graph_cache_make_room(1);
        auto& slot_exec = mtp_cache_only_graphs_[key];
        auto* batch = scratch_.d_smqa_lane_batch + Scratchpad::SMQA_CATCHUP_SLOT;
        cudaGraph_t graph = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(main_stream_, cudaStreamCaptureModeThreadLocal));
        afcu::launch_post(d, cap, dim, scratch_.d_tokens, scratch_.mtp_prev_h, batch, main_stream_);
        emit_mtp_cache_only_dev_kernels_flash_tp(cap, batch);
        NC_CUDA_CHECK(cudaStreamEndCapture(main_stream_, &graph));
        NC_CUDA_CHECK(cudaGraphInstantiate(&slot_exec, graph, nullptr, nullptr, 0));
        NC_CUDA_CHECK(cudaGraphDestroy(graph));
        graph_lru_.touch(GK_MTP_CACHE, key);
        af_launch_graph(slot_exec);
        return;
    }
    graph_lru_.touch(GK_MTP_CACHE, key);
    af_launch_graph(exec);
}

} // namespace nc
