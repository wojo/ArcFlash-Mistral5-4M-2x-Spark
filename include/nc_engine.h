// Modified for ArcFlash (2026), see NOTICE.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "af_ablit.h"       // [AF:AF_ABLIT_SIDECAR] [/AF]
#include "af_cycle_trace.h" // [AF:AF_CYCLE_TRACE] [/AF]
#include "af_page_plan.h"
#include "af_pf_pack.h" // [AF:AF_PF_PACK] [/AF]
#include "af_sched_policy.h"
#include "af_upload_ring.h"
#include "af_kv_split.cuh"
#include "af_mtp_trace.h" // [AF:MTP_ADAPTER] [/AF]
#include "af_trunk_plan.h" // [AF]
#include "af_seq_trunk.h"   // [AF:SEQ_TRUNK] [/AF]
#include "af_mem.h"           // [AF:MEM]
#include "af_scratch_arena.h" // [/AF]
#include "nc_attic.h"
#include "nc_config.h"
#include "nc_graph_lru.h"
#include "nc_json_constraint.h"
#include "nc_kernels.cuh"
#include "nc_think_budget.h"
#include "nc_time_accounting.h"
#include "nc_tool_choice.h"
#include "nc_tp.h"
#include "nc_types.h"
#include "nc_vision.h"
// [AF:ADMIN]
#include "af_admin.h"
#include "af_pair.h"
// [/AF]

namespace nc {

struct GenerationStats {
    int prompt_tokens        = 0;
    int cached_tokens        = 0;
    int generated_tokens     = 0;
    int mtp_cycles           = 0;
    int mtp_drafted          = 0;
    int mtp_accepted         = 0;
    int copy_draft_proposed  = 0;
    int copy_draft_accepted  = 0;
    int copy_len_prop[4]     = {0, 0, 0, 0}; // match len buckets: 3, 4, 5, 6+
    int copy_len_acc[4]      = {0, 0, 0, 0};
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;
    std::string error;       // [AF:ADMIT] why a request ended without a full reply, empty if it did not [/AF]
    double prefill_tok_s() const {
        int uncached = prompt_tokens - cached_tokens;
        int eff = (uncached > 0) ? uncached : prompt_tokens;
        return prefill_ms > 0 ? (eff * 1000.0 / prefill_ms) : 0.0;
    }
    double decode_tok_s()  const { return decode_ms  > 0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
    double mtp_accept_rate() const {
        int tot_d = mtp_drafted + copy_draft_proposed;
        int tot_a = mtp_accepted + copy_draft_accepted;
        return tot_d > 0 ? (100.0 * tot_a / tot_d) : 0.0;
    }
};

struct EngineMetricsSnapshot {
    int max_slots                    = 0;
    int active_sessions              = 0;
    int pending_requests             = 0;
    int max_seq_len                  = 0;
    int64_t kv_used_tokens           = 0;
    int64_t kv_capacity_tokens       = 0; // Round 7: total physical pool capacity (paged) or max_slots*max_seq_len (flat)
    int kv_used_pages                = 0;
    int kv_total_pages               = 0;
    bool kv_paged                    = false;
    // [AF:AF_KV_SPLIT]
    int kv_page_tokens               = KV_PAGE_TOKENS; // sequence tokens per page of kv_used_pages and kv_total_pages
    int kv_split                     = 0;
    uint64_t kvs_gathers             = 0;              // history gathers since startup, one per SMQA layer call
    uint64_t kvs_gathers_ahead       = 0;              // of those, started behind the GDP block before
    uint64_t kvs_messages            = 0;
    uint64_t kvs_bundles             = 0;
    // [/AF]
    uint64_t prompt_tokens_total     = 0;
    uint64_t cached_tokens_total     = 0;
    uint64_t generation_tokens_total = 0;
    uint64_t prefix_cache_hits       = 0;
    uint64_t prefix_cache_queries    = 0;
    uint64_t mtp_drafted_total       = 0;
    uint64_t mtp_accepted_total      = 0;
    uint64_t copy_draft_proposed     = 0;
    uint64_t copy_draft_accepted     = 0;
    uint64_t gpu_prefill_us_total    = 0;
    uint64_t gpu_decode_us_by_b[GPU_DECODE_BUCKETS] = {};
    uint64_t gpu_idle_us_total       = 0;
    uint64_t gpu_overhead_us_total   = 0;
    uint64_t graph_capture_us_total  = 0;
    uint64_t graph_capture_count_total = 0;
    std::string af_session_disk;          // [AF:SESSION_DISK] a JSON member, empty with session files off [/AF]
};

struct SpecLane {
    int slot_id   = 0;
    int row0      = 0; // starting row offset in packed [total_rows, ...] activation buffer
    int rows      = 1; // 1..4 verify/draft tokens for this lane
    int start_pos = 0; // slot starting position (cur_pos for trunk, mtp_pos for MTP)
};

using AfPack = AfPfPlan<SpecLane>; // [AF:AF_PF_PACK] [/AF]

namespace afcu { struct Command; }
struct AfParkedReply; // [AF:PARK] engine.cu [/AF]
// [AF:SESSION_DISK] af_session_disk.h
struct AfDiskAsk;
struct AfSessionDisk;
struct CkptRef;
// [/AF]

struct ConcurrentRequest {
    std::shared_ptr<AfScoreSink> af_score;  // [AF:SCORE] set for a score request, filled in chunk by chunk [/AF]
    ToolHeader tool_header;
    ThinkBudget think_budget;
    JsonConstraint json_constraint;
    std::vector<int> prompt_ids;
    std::vector<int> prediction_ids; // Optional OpenAI "prediction" tokens for instant copy-drafting!
    std::vector<ImageInput> images;
    SamplingParams params;
    std::function<bool(int)> on_token;
    std::function<void(const GenerationStats&)> on_done;
    int cache_before_suffix = 0;  // Transient assistant prefix, still part of prompt_ids.
    // [AF:SESS]
    std::function<bool()> cancelled;  // AF_CANCEL_PROBE: true when the client has left. Called by the scheduler thread.
    struct AfQueued {                 // filled in by the engine
        uint64_t id = 0, match_epoch = UINT64_MAX;
        int match_idx = -1, match_len = 0;
        std::chrono::steady_clock::time_point since;
        GenerationStats stats;        // of a request that ends in the queue
        int generated = 0;            // AF_PARK: reply tokens sent before it had to give way
        std::shared_ptr<AfParkedReply> parked;
        std::shared_ptr<AfDiskAsk> disk;  // AF_SESSION_DISK, null if the request does not look there
        bool long_prompt = false;     // AF_PARK gave back the slot of a long prompt. It stays one, whatever part is stored by now
    } af_q;
    // [/AF]
};

class NemoChonkEngine {
public:
    NemoChonkEngine() = default;
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    // Initialize hardware handles, load checkpoint weights, allocate KV/GDP states & scratchpads.
    bool init(const RuntimeConfig& rt);

    // Run prefill on prompt_ids (with optional multimodal images) and autoregressively generate (slot 0).
    // Calls on_token(token_id) as each token is committed; return false from callback to abort early.
    GenerationStats generate(
        const std::vector<int>& prompt_ids,
        const SamplingParams& params,
        const std::function<bool(int)>& on_token,
        const std::vector<ImageInput>& images = {});

    // Multi-slot continuous-batching server API (thread-safe enqueue + single-GPU-thread scheduler loop)
    void enqueue_request(ConcurrentRequest req);
    void run_concurrent_scheduler(std::atomic<bool>& stop_flag);
    // [AF:GRACEFUL_STOP] both can be called from any thread
    void af_request_stop(std::atomic<bool>& stop_flag);  // run_concurrent_scheduler() ends its sessions and returns
    bool af_drain(double seconds);                       // refuse new requests, wait until none is running
    // [/AF]
    // TP worker follower loop (ranks 1..tp_world-1)
    void run_tp_worker_loop();
    int tp_world() const { return tp_.world(); }
    int tp_rank() const { return tp_.rank(); }
    bool tp_active() const { return tp_.active(); }
    int max_slots() const { return static_cast<int>(slots_.size()); }
    int active_sessions() const { return active_sessions_.load(std::memory_order_relaxed); }
    EngineMetricsSnapshot metrics_snapshot() const;
    // [AF:ADMIN] src/af/af_admin_engine.cu, callable from any thread
    std::string af_admin(const std::string& line);  // one {"af":...} line, returns the reply line
    std::string af_health_fields() const;           // JSON fields with a leading comma, or "" with AF_HEALTH=0
    bool af_has_vision() const;
    bool af_wait_idle(double seconds);              // true when no request is active or queued
    // [/AF]

    // Expose low-level forward pass for testing / verification
    // Runs main 40-block trunk for tokens[0..T-1] on `slot_idx` starting at slots_[slot_idx].cur_pos.
    // Writes final normalized hidden states [T, 3072] into out_final_hidden and updates cur_pos += T.
    // If record_spec_snapshots=true (T <= 4), records per-step GDP snapshots for rollback!
    void forward_trunk(
        const int* d_token_ids,
        int T,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    // Round 9 W1B: Block-range resumable forward_trunk for PrefillCursor (bitwise identical to forward_trunk!).
    // Runs blocks [start_block, end_block) on `wide_buf` (private 36 MiB cursor_wide_streams or scratch_.wide_streams).
    // When start_block == 0, initializes embeddings; when end_block == n_blocks, writes out_final_hidden & advances cur_pos += T.
    void forward_trunk_range(
        const int* d_token_ids,
        int T,
        int start_block,
        int end_block,
        __nv_bfloat16* wide_buf,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0,
        int v5_seq_override = -1,
        const AfPack* pack = nullptr); // [AF:AF_PF_PACK] [/AF]

    // Batched 1-token-per-slot decode across B >= 2 concurrent slots simultaneously!
    // Shares EVERY dense weight matrix read (GDP, Sparse MQA, MoE, Dense FFN) across all B slots!
    void forward_trunk_batched(
        const int* d_token_ids,
        const int* slot_ids,
        int B,
        __nv_bfloat16* out_final_hidden);

    // Ragged multi-stream speculative verify OR packed short prefill pass across `num_lanes` concurrent sessions!
    void forward_trunk_lanes(
        const int* d_token_ids,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        bool allow_graph = true);

    // Runs 1-layer MTP drafter for T tokens on `slot_idx`
    void forward_mtp_layer(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        int T,
        int mtp_start_pos,
        __nv_bfloat16* out_mtp_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0,
        bool draft = false); // [AF:AF_MTP_MXFP4] [/AF]

    // Batched multi-stream 1-layer MTP pass (shared drafting & post-verify KV catch-up across lanes!)
    void forward_mtp_lanes(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        __nv_bfloat16* out_mtp_hidden,
        bool draft = false); // [AF:AF_MTP_MXFP4] [/AF]

    // Round 2: Cache-Only MTP Layer (populates smqa_kv_cache[8] & smqa_idx_cache[8] bit-identically,
    // skipping Q[0..4095], DSA scoring, SMQA attention, wo, shared expert, and MTP routed MoE!)
    void forward_mtp_cache_only_layer(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        int T,
        int mtp_start_pos,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0,
        int row_par_override = -1,
        bool worker_mm_slice_bcast = false,
        int pack_row = -1); // [AF:AF_PF_PACK] [/AF]

    void forward_mtp_cache_only_lanes(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool allow_graph = true);

    // [AF:AF_DECODE] src/af/af_decode.cu
    int32_t af_multi_graph_flags() const;
    bool af_prewarm_step();
    void af_mtp_catchup(const SpecLane* lanes, int num_lanes, int total_rows, const int32_t* toks, const int32_t* src);
    // [/AF]

    const DeviceProfile& device() const { return device_; }
    const ModelWeights& weights() const { return weights_; }
    bool has_vision() const { return has_vision_; }

private:
    void allocate_scratchpads();
    void free_scratchpads();
    // [AF:AF_KV_SPLIT] defined in src/af/af_kv_split.cu
    bool   kvs_configure(const RuntimeConfig& rt);                  // knobs, rank agreement, refusals. Before the pool is allocated
    void   kvs_use_caller_scratch();                                // after kvs_configure(), before the pool: kvs_attach() will supply the scratch
    size_t kvs_scratch_need() const;                                // bytes of a caller supplied gather scratch (0 with the split off)
    bool   kvs_attach(void* scratch, size_t scratch_bytes);         // after the scratchpads. The arguments are unused for "own"
    void   kvs_release();
    void   kvs_gather(int layer, const KvsLanes& ln, const int* slots, cudaStream_t stream);
    void   kvs_prelaunch(int layer, int slot, int start, int rows); // gather on rdma_stream_ behind the block before the layer
    void   kvs_gather_on_rdma_stream(int layer, int slot, int start, int rows); // the same without looking at the knob, see af_kv_split.cuh
    void   kvs_wait_open_collective();
    KvsLayer kvs_layer(int layer, int slot, int start, int rows);   // history ready on main_stream_, returns what the kernels need
    bool   kvs_lanes_fit(const SpecLane* lanes, int num_lanes) const;
    void   kvs_lanes(int layer, const SpecLane* lanes, SmqaLaneBatch& idx_batch, SmqaLaneBatch& kv_batch);
    void   kvs_unsupported(const char* path) const;                 // aborts when the split is on
    void   kvs_poll() const { if (kvs_.on) kvs_stop_on_error(kvs_.dev); } // aborts when a kernel has found the ranks out of step
    // Query parallel decode (af_kvs_decode.cuh): kvs_qp_begin() once per emitter call, then kvs_qp_layer() in place of the index,
    // K/V and attention kernels of every SMQA layer. Both do nothing with the split off, kvs_qp_layer() then returns false.
    void   kvs_qp_attach();
    void   kvs_qp_begin(const SmqaLaneBatch* d_batch, int num_lanes, int total_rows, bool long_ctx);
    bool   kvs_qp_layer(int layer, const SmqaLaneBatch* d_batch, int num_lanes, int max_rows, int total_rows, bool long_ctx,
                        const LinearWeight* wo = nullptr, bool* wo_a8_done = nullptr);
    bool   kvs_qp_takes(int rows) const { return kvs_.on && kvs_.cfg.decode != 0 && rows <= KVS_QP_ROWS && kvs_.ready_layer < 0; }
    bool   kvs_qp_lanes(int layer, const SpecLane* lanes, int num_lanes, int total_rows); // the same for a call outside a graph
    // [/AF]
    // [AF:MEM] scratch arena and its debug modes, src/af/mem_arena.cu
    std::string af_arena_refusal() const;                   // why the arena table does not fit this configuration, or ""
    bool        af_arena_wanted() const;                    // valid once the weights are loaded, before the arena exists
    bool        af_arena_begin();                           // true: the buffers of af_arena.def go into the arena
    void        af_arena_add(AfBuf b, size_t bytes);
    void        af_arena_commit(const std::function<void*(size_t)>& alloc);
    // May a RUNTIME switch that needs `feature` (AF_AR_EARLY, AF_AR_PAUSE) be used now? Always without the arena
    bool        af_arena_allows(uint32_t feature) const { return !af_sa_on_ || (af_sa_.features() & feature) == feature; }
    size_t      af_vision_work_bytes() const;               // work buffers of the largest image, 0 without a tower on this rank
    // memory plan, src/af/mem_report.cu
    void        af_mem_mark(const char* when);              // AF_MEM_REPORT: remembers MemAvailable
    void        af_mem_begin(const RuntimeConfig& rt, bool attic_held);
    bool        af_mem_admit(const RuntimeConfig& rt, const ModelConfig& cfg, const std::vector<AfTensorSize>& tensors, bool attic_held);
    bool        af_mem_exchange(int64_t mine, int64_t& peer);
    int         af_shadow_step(int i);
    void        af_prepare_fq3p5();
    size_t      af_shadow_avail(size_t avail) const;        // memory the optional shadows may use, from MemAvailable
    void        af_mem_note(const char* id, uint64_t bytes);  // memory that only its owner knows, for the report
    void        af_mem_report(const char* when);
    void        af_mem_request();
    // vision tower, src/af/mem_vision.cu
    void        af_vision_bind();
    bool        af_vision_worker(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload);
    bool        af_vision_reply();
    void        af_request_start();
    AfPhase     af_mixer_phase(bool gdp, bool precomputed, bool before_attention, bool moe_block) const;
    void        af_phase(AfPhase ph, int rows) { if (af_dbg_ != 0) af_phase_enter(ph, rows); }
    void        af_phase_enter(AfPhase ph, int rows);
    void        af_phase_attention(int rows);
    // For run_seq_trunk: QE replaces EMB, then per block step 0 before work, 1 behind mixer launch, 2 after latent_/a_last (QB2/QD2 when seq_slim)
    void        af_phase_seq(int block, int step, int rows, bool hist_early = false);
    std::string af_phase_counts() const;
    // [/AF]
    void prepare_prefill_dense_weights();

    // Round 3 Bet 1B helper: dispatches cuBLASLt MXFP8 (with optional pre-quantized X_fp8/X_sf_lt)
    // when enabled for family_bit & M > 16, else falls back cleanly to strict BF16 launch_linear!
    void run_prefill_dense_linear(
        const __nv_bfloat16* X_bf16,
        const uint8_t* opt_X_fp8,
        const uint8_t* opt_X_sf_lt,
        const LinearWeight& W,
        int family_bit,
        __nv_bfloat16* Y,
        int M,
        bool accumulate_y,
        cudaStream_t stream);

    void run_gdp_layer(
        const GdpLayerWeights& gdp,
        int gdp_idx,
        const __nv_bfloat16* normed_in,
        int T,
        bool record_spec_snapshots,
        __nv_bfloat16* out,
        int slot_idx,
        bool defer_allreduce = false,
        bool precomputed_qkv_db = false,
        bool skip_wo = false,
        const AfPack* pack = nullptr); // [AF:AF_PF_PACK] [/AF]

    void run_gdp_layer_lanes(
        const GdpLayerWeights& gdp,
        int gdp_idx,
        const __nv_bfloat16* normed_in,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool record_spec_snapshots,
        __nv_bfloat16* out,
        bool defer_allreduce = false);

    void run_sparse_mqa_layer(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_in,
        int T,
        int start_pos,
        __nv_bfloat16* out,
        int slot_idx,
        bool defer_allreduce = false,
        bool precomputed_qkv = false);

    // [AF:AF_PF_PACK] src/af/pf_pack.cu
    AfPackLimits af_pack_limits() const;
    AfPack af_pack_ready_;  // ownership of final_hidden for the shifted, rank-local MTP fills
    void af_pack_forward(const AfPack& plan, const int* const* host_tokens);
    void af_pack_gdp(const AfPack& plan, const GdpLayerWeights& gdp, int layer);
    void af_pack_smqa(const AfPack& plan, const SparseMqaLayerWeights& smqa, int layer,
                      const __nv_bfloat16* normed, __nv_bfloat16* out, bool defer, bool projected);
    // [/AF]

    // [AF:SEQ_TRUNK] Two-rank sequence-parallel prefill trunk, src/af/seq_engine.cu
    bool seq_configure(const RuntimeConfig& rt);   // before the weights are loaded: both ranks must hold the same settings
    bool seq_attach();                             // after allocate_scratchpads
    bool seq_takes_chunk(int T, bool whole_model, bool spec_snapshots, const __nv_bfloat16* wide_buf, const __nv_bfloat16* out_final_hidden) const;
    void run_seq_trunk(int T, __nv_bfloat16* wide_buf, __nv_bfloat16* out_final_hidden, int slot_idx);
    // [/AF]

    // [AF:AF_QP_SMQA] Sequence trunk only, QKV and index keys already projected.
    void run_sparse_mqa_layer_qp_tp2(const SparseMqaLayerWeights& smqa, int layer, const __nv_bfloat16* owned,
                                      int T, int start, __nv_bfloat16* partials, int slot);
    // [/AF]

    // Round 20 Bet 3: Query-Parallel 32-head SMQA on compact RDMA owner rows (ZERO normed_a AG / topk AG / wo RS!)
    void run_sparse_mqa_layer_qp(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_owned,
        int T_full,
        int start_pos,
        __nv_bfloat16* out_owned,
        int slot_idx);

    void run_sparse_mqa_layer_lanes(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_in,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        __nv_bfloat16* out,
        bool defer_allreduce = false);

    void run_routed_moe_pre_ar(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        cudaStream_t stream,
        bool* out_deferred_og10 = nullptr,
        size_t wdq_off = 0); // [AF:MOE_EARLY] where routed_down is expanded in w_dequant

    void run_routed_moe_pre_ar_sharded_post(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        cudaStream_t stream);

    void run_routed_moe_pre_ar_sharded_finish(
        const MoeLayerWeights& moe,
        int T,
        cudaStream_t stream,
        bool skip_f32_to_bf16 = false,
        cudaEvent_t after_unpack_ev = nullptr,
        bool* out_deferred_og10 = nullptr);

    void run_routed_moe_post_ar(
        const MoeLayerWeights& moe,
        int T,
        __nv_bfloat16* out,
        cudaStream_t stream);

    void run_routed_moe_post_ar_sharded(
        const MoeLayerWeights& moe,
        int T,
        __nv_bfloat16* out_local,
        cudaStream_t stream);

    void run_routed_moe(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        __nv_bfloat16* out,
        cudaStream_t stream);

    void run_shared_expert(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* ffn_normed,
        int T,
        __nv_bfloat16* out,
        bool defer_allreduce = false,
        cudaStream_t stream = nullptr);

    // Unified LM head helper: runs local full-vocab on Nano/TP=1, or 4-rank TP-sharded LM head
    // + Direct-RDMA Row AllGather (4x bandwidth, -1.67 GiB rank 0 VRAM, 100% bit-exact logits!) on Flash TP>1.
    void run_lm_head_logits(
        const __nv_bfloat16* hidden,
        int T,
        bool use_draft,
        int src_buf_id,
        int row_offset = 0);

    // Distributed sharded greedy argmax: computes exact global argmax across TP ranks using only
    // 8*T bytes/worker inline RDMA (32,000x less traffic than gathering [T, 65536] FP32 logits!).
    // Returns false if unsharded/RDMA unavailable (caller falls back to run_lm_head_logits).
    bool run_lm_head_argmax(
        const __nv_bfloat16* hidden,
        int T,
        bool use_draft,
        int src_buf_id,
        int row_offset,
        int32_t* out_argmax);

    // P4: Distributed T > 0 sharded stochastic draft sampling & block-verify (eliminates 5.25 MiB/cycle logit gather!)
    bool run_lm_head_draft_dist(
        int B_d,
        bool use_draft,
        int draft_depth,
        int active_props,
        int max_local_k,
        const DraftLaneDesc* h_descs,
        DraftLaneDesc* d_descs,
        bool use_pca = false);

    bool run_lm_head_verify_dist(
        int R,
        int B,
        bool use_block_verify,
        const ParallelVerifyRowDesc* h_rows,
        const ParallelVerifyLaneDesc* h_lanes,
        const int32_t* h_copy_win,
        uint32_t copy_lane_mask,
        bool want_oracle);

    // Roll back GDP conv/ssm states to snapshot slot `accepted_idx` (0..T-1)
    void emit_trunk_dev_kernels(int num_lanes, int max_rows, int total_rows, bool long_ctx,
                                const SmqaLaneBatch* d_smqa_batch,
                                const DsaSharedPlan* d_dsa_plan = nullptr);
    void emit_trunk_dev_kernels_flash_tp(int num_lanes, int max_rows, int total_rows, bool long_ctx,
                                         const SmqaLaneBatch* d_smqa_batch);
    void emit_mtp_dev_kernels_flash_tp(int B_d, bool long_ctx, const SmqaLaneBatch* d_smqa_batch,
                                       bool use_pca = false);
    bool run_mtp_step_flash_graph(
        int B_d, int draft_depth, bool use_draft, bool all_greedy, bool long_ctx,
        bool skip_bcast_h, bool skip_bcast_tok, int active_props, int max_local_k,
        const SpecLane* lanes, const int32_t* h_map_d, int32_t* d_map_d,
        const DraftLaneDesc* h_descs, DraftLaneDesc* d_descs,
        bool use_pca = false);
    bool run_mtp_chain_flash_graph(
        int B_d, int K_chain, bool use_draft, bool all_greedy, bool long_ctx,
        bool skip_bcast_h, int active_props, int max_local_k,
        const SpecLane* lanes, const int32_t* h_init_toks,
        const int32_t* h_maps_all, const DraftLaneDesc* h_descs_all,
        bool use_pca, int start_depth = 0);
    bool run_trunk_verify_flash_graph(
        const SpecLane* lanes, int B, int total_rows, bool record_spec_snapshots,
        bool all_greedy, bool use_block_verify, bool skip_bcast_tok,
        uint32_t gpu_draft_synced_mask,
        const int32_t* h_pack_map, int32_t* d_pack_map,
        const int32_t* h_win,
        const ParallelVerifyRowDesc* h_pv_rows,
        const ParallelVerifyLaneDesc* h_pv_lanes);
    // Round 6 + Round 13 + v1.3: Zero-sync CUDA 13 Conditional Super-Graph (MTP d=0..5 + GPU IF/SWITCH gate + TRUNK+VERIFY R=2..7)
    bool run_fused_spec_flash_graph(
        int slot_id, int pos_before, int mtp_base_pos, int32_t init_tok,
        bool long_ctx, bool use_draft, int max_local_k,
        const FusedSpecCondCfg& cond_cfg,
        const DraftLaneDesc h_draft_descs[6],
        const ParallelVerifyRowDesc h_pv_rows[7],
        const ParallelVerifyLaneDesc* h_pv_lane0);
    // Round 7 Bet C + Round 18 D4: Multi-lane (B=2..8) Zero-Sync 4-Rank CUDA 13 Conditional Super-Graph
    //   MTP(d=0) -> SWITCH(d=1, m1=0..B) -> SWITCH(d=2, m2=0..B) -> SWITCH/SPLIT(TRUNK+VERIFY, R=2B..4B)
    bool run_fused_multi_spec_flash_graph(
        int B, const int32_t slot_ids[8], const int32_t pos_before[8], const int32_t init_toks[8],
        bool long_ctx, bool use_draft, int max_local_k,
        const FusedMultiSpecCfg& multi_cfg);
    void emit_mtp_dev_kernels(int B_d, bool long_ctx, const SmqaLaneBatch* d_smqa_batch,
                              const DsaSharedPlan* d_dsa_plan = nullptr);
    bool af_catchup_enabled() const;
    void af_catchup_commit(const afcu::Command& cmd);
    void emit_mtp_cache_projections(const int* tokens, const __nv_bfloat16* prev, int rows);
    void emit_mtp_cache_only_dev_kernels_flash_tp(int cap, const SmqaLaneBatch* batch);
    void emit_mtp_cache_only_dev_kernels(int num_lanes, int max_rows, int total_rows,
                                         const SmqaLaneBatch* d_smqa_batch);
    void instantiate_fitq2_tp4_trunk_graph(cudaGraph_t graph, int total_rows, cudaGraphExec_t* out_exec);
    void build_dsa_shared_plan(const SmqaLaneBatch& sb, const int* lane_slot_ids,
                               int topk, DsaSharedPlan& out) const;

    void commit_gdp_spec_snapshot(int accepted_idx, int slot_idx, bool broadcast = true);
    void flush_gdp_pending(int slot_idx);
    void tp_sync_slot_table(int slot_idx, int from_page, cudaStream_t stream);
    void reset_slot_state(int slot_idx);
    // [AF:ADMIN]
    void af_run_admin();                                                                      // scheduler thread, no request active
    bool af_worker_command(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload);      // true when it was one of ours
    void af_score_rows(ConcurrentRequest& req, int pos, int row0, int n);
    // [/AF]

    // Round 7 Frontier 1: Dynamic Paged KV + Cross-Slot Global Prefix Pool helpers
    bool ensure_slot_kv_pages(int slot_idx, int needed_tokens, cudaStream_t stream);
    void cow_slot_last_page_if_shared(int slot_idx, int cur_pos, cudaStream_t stream);
    bool evict_one_global_prefix();
    void clear_global_prefix_entry(PrefixCheckpoint& e);
    void publish_global_prefix(int slot_idx, const std::vector<int>& toks,
                               const std::vector<ImageSpanKey>& img_spans,
                               const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                               bool will_continue_writing, uint64_t lru_seq, cudaStream_t stream,
                               PrefixKind af_kind = PrefixKind::PLAIN);
    // [AF:SESS] src/af/af_session.cu
    PoolView af_pool_view() const;
    std::vector<PrefixView> af_prefix_views(bool find_superseded = true) const;
    // Frees pages until `want` are free, or evicts nothing and returns false. `yield`: may take pages from the session tier.
    bool af_make_room(int want, bool yield = true);
    bool af_evict_one();
    int  af_prefix_target() const;                  // entry a new prefix goes to, -1 if all are pinned
    bool af_tail_shared(int slot, int pos) const;   // is the page of row pos - 1 shared?
    bool af_admit_front(int active_sessions, int owed_pages, std::vector<ConcurrentRequest>& ended);
    void af_match_prefix(ConcurrentRequest& req) const;  // engine.cu
    void af_wide_swap(int row0, int rows, bool back);    // rows of wide_streams to or from cursor_wide_streams, on both ranks
    int  af_forget_sequence(const std::vector<int>& toks, const std::vector<ImageSpanKey>& spans);  // clears every stored prefix of this text, also on disk
    void af_end_queue(const char* why, std::vector<ConcurrentRequest>& ended);  // caller holds queue_mu_
    static AdmitLimits af_admit_limits(const KvPagePool& pool, int max_seq_len);
    // [/AF]
    // [AF:MTP_ADAPTER] src/af/mtp_adapter.cu. Nothing is launched and nothing copied unless AF_MTP_ADAPTER or AF_MTP_TRACE_OUT is set.
    static constexpr int AF_MTP_TRACE_DEPTHS = 5;
    bool af_mtp_setup();                                                    // after the scratch buffers, false: refuse to start
    void af_mtp_anchor(int rows, const DraftLaneDesc* desc);                // in front of depth 0, while mtp_hidden holds the trunk states
    const __nv_bfloat16* af_mtp_head_in(int rows, const DraftLaneDesc* desc);   // what the PCA draft head reads in place of mtp_hidden
    void af_mtp_trace_row(int lane, int depth, bool accepted, float temp, const __nv_bfloat16* anchor, const __nv_bfloat16* trunk);
    void af_mtp_trace_flush();                                              // once per decode step
    AfMtpTraceWriter af_mtp_out_;
    int af_mtp_rows_ = 0;                                                   // records of this step
    // [/AF]
    // [AF:NAN_GUARD] src/af/af_row_guard.cu: sets bad[row] for rows of `hidden` that no token can be read from. Rank 1 does nothing.
    void af_row_guard(const __nv_bfloat16* hidden, int rows, int32_t* bad);
    // [/AF]
    // [AF:SESSION_DISK] src/af/af_session_disk.cu. Everything returns at once with session files off.
    void af_disk_start();                                                              // both ranks, last step of init()
    void af_disk_command(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload);  // rank 1
    void af_disk_prepare(ConcurrentRequest& req) const;                                // any thread
    std::vector<ImageSpanKey> af_image_spans(const ConcurrentRequest& req) const;      // engine.cu
    // The rest belongs to the scheduler thread
    void af_disk_published(int idx);
    bool af_disk_due(int pos, int published) const;
    void af_disk_forget(PrefixCheckpoint& e);
    void af_disk_forget_text(const std::vector<int>& toks, const std::vector<ImageSpanKey>& spans);  // deletes every stored prefix of this text
    void af_disk_round(int active_sessions, int owed_pages, uint64_t& lru);
    void af_disk_events(uint64_t& lru);
    bool af_disk_begin_write(int idx);
    enum class AfDiskStart : uint8_t { STARTED, PAGES, GONE, NEVER };
    AfDiskStart af_disk_begin_read(size_t at, const CkptRef& ref, int len, int active_sessions, int owed_pages);
    void af_disk_cancel(uint64_t job);
    void af_disk_tell(TpOp op, uint64_t job, int entry, int len, const CkptRef& ref, const std::vector<uint32_t>& phys, const std::vector<uint8_t>& skip);
    bool af_disk_yield();
    bool af_disk_holds(const ConcurrentRequest& r) const;
    bool af_disk_in_line(ConcurrentRequest& r, bool could_start) const;
    int  af_disk_owed(uint64_t id) const;
    bool af_disk_woken() const;
    void af_disk_wait();
    void af_disk_flush(uint64_t& lru);
    bool af_disk_busy() const;                                                         // any thread
    std::string af_disk_metrics() const;                                               // any thread
    // [/AF]
    bool encode_vision_image(const ImageInput& img, __nv_bfloat16* d_dst, cudaStream_t stream);
    // [AF:ORDERED_UPLOAD] host to device copy in main_stream_ order. upstream_async picks the upstream call for knob value 0.
    void af_upload(void* d_dst, const void* h_src, size_t bytes, bool upstream_async = true);
    // [/AF]
    void af_launch_graph(cudaGraphExec_t graph); // [AF:RDMA_ORDER] on main_stream_; its collectives take their turn on the channel [/AF]

    DeviceProfile device_;
    TpCommunicator tp_;
    ModelWeights weights_;
    bool has_vision_    = false;
    bool remote_vision_ = false;
    VisionConfig vision_cfg_{};
    std::vector<SequenceState> slots_;
    bool paged_kv_enabled_ = false;
    KvPagePool kv_pool_;
    AfUploadRing af_ring_; // [AF:ORDERED_UPLOAD] used by the thread that issues the GPU work [/AF]
    KvsState kvs_; // [AF:AF_KV_SPLIT] [/AF]
    std::vector<PrefixCheckpoint> global_prefixes_;
    AtticRange prefix_attic_; // display carveout holding global_prefixes_' buffers (NC_SPARK_ATTIC=1, when AF_KV_ATTIC=0)
    std::shared_ptr<AfSessionDisk> af_disk_; // [AF:SESSION_DISK] null with session files off [/AF]
    uint64_t af_prefix_epoch_ = 0; // [AF:ADMIT] counts changes of global_prefixes_ [/AF]
    uint64_t af_request_seq_  = 0; // [AF:ADMIT] guarded by queue_mu_ [/AF]
    bool af_draining_ = false, af_closed_ = false; // [AF:GRACEFUL_STOP] guarded by queue_mu_ [/AF]
    bool mtp_cache_only_graph_enabled_ = true;
    bool tp4_trunk_graph_enabled_      = false;
    bool tp4_mtp_graph_enabled_        = false;
    bool tp4_graph_dedup_warmed_       = false;
    bool enable_sharded_moe_up_        = false;
    bool enable_sharded_moe_pre_       = false;
    bool enable_sharded_mtp_linear_    = false;
    bool enable_dist_stoch_verify_     = false;
    uint32_t rdma_l2pf_bytes_          = 0;
    int      pf_plan_ctas_             = 0;
    uint32_t pf_plan_kib_              = 4096;
    bool     af_mtp_inputs_local_      = false; // [AF:AF_MTP_CATCHUP_NOBCAST] inputs are on every rank already
    int32_t  af_prewarm_flags_         = -1;    // [AF:AF_GRAPH_PREWARM]
    int      af_prewarm_next_          = 0;     // [AF:AF_GRAPH_PREWARM]
    long     af_held_rounds_           = 0;     // [AF:PF_BURST_HOLD] rounds without a decode step, for the tests
    std::atomic<long> af_packed_passes_{0};     // [AF:AF_PF_PACK] complete held prefill passes, also read by health
    std::atomic<long> af_packed_lanes_{0};      // number of pieces inside them
    std::atomic<long> af_packed_faults_{0};     // lanes stopped at the all-row guard [/AF]
    long     af_short_rounds_          = 0;     // [AF:PF_SHORT_SHARE] rounds with the larger share, for the tests

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    AfAdminQueue af_admin_; // [AF:ADMIN] [/AF]
    std::deque<ConcurrentRequest> pending_queue_;
    std::atomic<int> active_sessions_{0};
    std::atomic<int> pending_requests_{0};
    std::atomic<int64_t> kv_used_tokens_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> cached_tokens_total_{0};
    std::atomic<uint64_t> generation_tokens_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_{0};
    std::atomic<uint64_t> prefix_cache_queries_{0};
    std::atomic<uint64_t> mtp_drafted_total_{0};
    std::atomic<uint64_t> mtp_accepted_total_{0};
    std::atomic<uint64_t> copy_draft_proposed_total_{0};
    std::atomic<uint64_t> copy_draft_accepted_total_{0};
    std::atomic<uint64_t> gpu_prefill_us_total_{0};
    std::atomic<uint64_t> gpu_decode_us_by_b_[GPU_DECODE_BUCKETS] = {};
    std::atomic<uint64_t> gpu_idle_us_total_{0};
    std::atomic<uint64_t> gpu_overhead_us_total_{0};
    std::atomic<uint64_t> graph_capture_us_total_{0};
    std::atomic<uint64_t> graph_capture_count_total_{0};

    cudaStream_t main_stream_ = nullptr;
    cudaStream_t moe_stream_  = nullptr;
    cudaStream_t rdma_stream_ = nullptr;
    cudaStream_t proj_stream_ = nullptr; // [AF:AF_RDMA_PRIO] only with 2: projections of the next GDP mixer in the prefill trunk [/AF]
    JsonVocab json_vocab_;
    std::string model_dir_;
    uint32_t* d_json_mask_ = nullptr;
    size_t d_json_mask_words_ = 0;
    std::vector<uint32_t> h_json_mask_;
    bool ensure_json_vocab();
    void constrain_json_row(const JsonConstraint& jc, float* row, int vocab);
    cudaEvent_t shortcut_ready_ev_    = nullptr;
    cudaEvent_t moe_done_ev_          = nullptr;
    cudaEvent_t ffn_local_ready_ev_   = nullptr;
    cudaEvent_t stripe0_ready_ev_     = nullptr;
    cudaEvent_t stripe0_early_ev_ = nullptr; // Round 16: first 1024 rows of an RS+AG stripe landed
    cudaEvent_t stripe0_gemm_done_ev_ = nullptr;
    cudaEvent_t rdma_done_ev_         = nullptr;
    cudaEvent_t dsa_local_ready_ev_   = nullptr;
    cudaEvent_t dsa_ag_done_ev_       = nullptr;
    // Round 19: Dedicated events for FITQ2 TP=4 Stage 2/3 prefill pipelining (zero event-in-flight reuse)
    cudaEvent_t pf_s2_in_ev_          = nullptr;
    cudaEvent_t pf_s2_ar_ev_          = nullptr;
    cudaEvent_t pf_s2_sh0_ev_         = nullptr;
    cudaEvent_t pf_s2_sh1_ev_         = nullptr;
    cudaEvent_t pf_s2_sh2_ev_         = nullptr;
    cudaEvent_t pf_s2_l0_ev_          = nullptr;
    cudaEvent_t pf_s2_l1_ev_          = nullptr;
    cudaEvent_t pf_s2_l2_ev_          = nullptr;
    cudaEvent_t pf_s2_ru_ev_          = nullptr;
    cudaEvent_t pf_s2_s1_ev_          = nullptr;
    cudaEvent_t pf_s2_s2a_ev_         = nullptr;
    cudaEvent_t pf_s2_s2_ev_          = nullptr;
    cudaEvent_t pf_s2_exp_wq_ev_      = nullptr;
    cudaEvent_t pf_s2_wq_ev_          = nullptr;
    // Round 23 Bet 3a: Per-stripe events for Stage 3 A8 AG -> wqkv_gate train + last-pack event for decay_beta/shortcut
    static constexpr int PF_S3_MAX_STRIPES = 12;
    cudaEvent_t pf_s3_stripe_ev_[PF_S3_MAX_STRIPES] = {};
    cudaEvent_t pf_s3_last_pack_ev_   = nullptr;
    // Round 24 Bet 1: Dedicated decode Split-AR#1 events (safe across CUDA graphs & eager)
    cudaEvent_t dec_unpack_ev_        = nullptr;
    cudaEvent_t dec_mix_ar_ev_        = nullptr;
    // [AF:AR_TRAIN] [AF:MOE_EARLY]
    cudaEvent_t af_train_ev_[AF_TRAIN_MAX] = {};
    cudaEvent_t af_moe_in_ev_         = nullptr;
    // [/AF]
    cublasLtHandle_t lt_handle_    = nullptr;

    // Round 3 Prefill Dense controls (Track A shadow default ON; Track B MX8 default OFF!)
    int dense_prefill_mx8_mask_       = 0;
    int dense_prefill_fuse_mask_      = 0;
    uint32_t prefill_numeric_mode_tag_ = 0;
    // [AF:KNOBS] Bits 21 to 31 and 9 to 11: the PREFILL_NUM knobs that are on (af_mode_tag). After init and after every knob change, on both ranks
    void af_update_mode_tag() { prefill_numeric_mode_tag_ = af_mode_tag(prefill_numeric_mode_tag_, af_prefill_num_bits()); }
    // [/AF]
    SeqTrunkWire seq_wire_;
    SeqTrunk     seq_trunk_;                             // [/AF]

    // Round 4 P-B + Round 5 v5.4: Device-Resident Trunk+LM+PV & Static MTP Draft CUDA Graphs
    bool trunk_graph_enabled_         = false;
    bool mtp_graph_enabled_           = false;
    bool moe_small_dedup_warmed_      = false;
    std::unordered_map<uint64_t, cudaGraphExec_t> trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> ext_trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_draft_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> fused_spec_graphs_;
    std::unordered_map<uint64_t, std::vector<cudaGraphExec_t>> fused_spec_trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_cache_only_graphs_;
    nc::GraphLru graph_lru_;
    uint64_t     graph_evictions_ = 0;
    void graph_cache_make_room(size_t incoming);

    // Reusable device scratchpads (allocated once at init, zero dynamic malloc during inference!)
    struct Scratch {
        int* d_tokens                = nullptr; // [max_batch]
        __nv_bfloat16* wide_streams  = nullptr; // [max_batch, 3, 3072]
        __nv_bfloat16* normed_a      = nullptr; // [max_batch, 3072]
        __nv_bfloat16* normed_a_owned = nullptr; // [max_owned, 5632] (Round 20 Bet 1/3 compact owner normed_a)
        __nv_bfloat16* normed_b      = nullptr; // [max_batch, 3072] (shortcut_moe input)
        __nv_bfloat16* normed_b_owned = nullptr; // [max_owned, 5632] (Round 5 P7A/P7B owned shortcut_moe input)
        __nv_bfloat16* normed_ffn    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* normed_ffn_owned = nullptr; // [max_owned, 5632] (Round 20 Bet 2 compact owner normed_ffn)
        __nv_bfloat16* moe_latent_o_owned = nullptr; // [max_owned, 1536] (Round 20 Bet 2 compact RS-only latent_o)
        __nv_bfloat16* gdp_dec_beta_owned = nullptr; // [max_owned, 160] (Round 20 Bet 1 owner decay_beta)
        __nv_bfloat16* mixer_out     = nullptr; // [max_batch, 3072]
        __nv_bfloat16* routed_out    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* shared_out    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* final_hidden  = nullptr; // [max_batch, 3072]

        // GDP scratch
        __nv_bfloat16* gdp_qkv_gate  = nullptr; // [max_batch, 18432]
        __nv_bfloat16* gdp_qkv_conv  = nullptr; // [max_batch, 16896]
        __nv_bfloat16* gdp_dec_beta  = nullptr; // [max_batch, 96]
        __nv_bfloat16* gdp_attn_out  = nullptr; // [max_batch, 1536]
        __nv_bfloat16* gdp_norm_out  = nullptr; // [max_batch, 1536]

        // Sparse MQA + DSA Indexer scratch
        __nv_bfloat16* smqa_qkv      = nullptr; // [max_batch, 4608]
        __nv_bfloat16* smqa_attn_out = nullptr; // [max_batch, 4096]
        __nv_bfloat16* idx_q_norm    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* idx_q_raw     = nullptr; // [max_batch, 512]
        __nv_bfloat16* idx_kw_raw    = nullptr; // [max_batch, 132]
        __nv_bfloat16* idx_k_norm    = nullptr; // [max_batch, 128]
        uint8_t* idx_q_fp8           = nullptr; // [max_batch, 512]
        float* idx_weights           = nullptr; // [max_batch, 4]
        float* idx_scores            = nullptr; // [max_score_rows, max_seq_len]
        int32_t* idx_topk            = nullptr; // [max_batch, 2048]

        // MoE & Dense FFN scratch (dedicated buffers so moe_stream never aliases main_stream!)
        float* moe_router_logits     = nullptr; // [max_batch, 512]
        int32_t* moe_topk_ids        = nullptr; // [max_batch, 10]
        float* moe_topk_weights      = nullptr; // [max_batch, 10]
        __nv_bfloat16* moe_latent_in = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_in_owned = nullptr; // [max_owned, 1536] (Round 5 P7B)
        int32_t* moe_topk_ids_owned        = nullptr; // [max_owned, 10]
        float* moe_topk_weights_owned      = nullptr; // [max_owned, 10]
        __nv_bfloat16* moe_inter     = nullptr; // [max_batch * 10, 4096]
        float* moe_accum_f32         = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_o  = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_n  = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_x_grouped = nullptr; // [max_batch * 10, 768]
        __nv_bfloat16* moe_o_grouped = nullptr; // [max_batch * 10, 768]
        int32_t* moe_gather_idx      = nullptr; // [max_batch * 10]
        float* moe_gather_wt         = nullptr; // [max_batch * 10]
        __nv_bfloat16* ffn_inter     = nullptr; // [ffn_inter_rows, max_ffn_d]
        int ffn_inter_rows           = 0;

        // Dequant tile workspace for cuBLAS prefill GEMM (128 MiB -> fits wqkv_gate [18432,3072] in 1 tile!)
        __nv_bfloat16* w_dequant     = nullptr;
        size_t w_dequant_bytes       = 0;

        // Round 3 Bet 1B: Optional MXFP8 activation scratch (allocated ONLY when NC_DENSE_PREFILL_MX8 != 0)
        uint8_t* act_fp8             = nullptr; // [max_batch * act_k]
        uint8_t* act_scale_lt        = nullptr; // mxfp8_lt_scale_bytes(max_batch, act_k)
        size_t act_fp8_bytes         = 0;
        size_t act_scale_lt_bytes    = 0;
        size_t gdp_qkv_gate_elems    = 0;

        // MTP & LM Head & PCA draft scratch
        __nv_bfloat16* mtp_embed     = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_concat    = nullptr; // [max_batch, 6144]
        __nv_bfloat16* mtp_x         = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_res       = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_hidden    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_prev_h    = nullptr; // [max_logits_rows, 3072] (batched multi-stream MTP input)
        __nv_bfloat16* prev_chunk_h  = nullptr; // [3072] (cross-chunk MTP boundary hidden)
        // [AF:MTP_ADAPTER] all null while the knobs are empty
        __nv_bfloat16* mtp_h_hat     = nullptr; // [16, dim] corrected rows for the draft head
        __nv_bfloat16* mtp_h_anc     = nullptr; // [slots, dim] anchor by logical lane
        float*         mtp_ad_z      = nullptr; // [16, 256]
        __nv_bfloat16* mtp_trace_h   = nullptr; // [AF_MTP_TRACE_DEPTHS, slots, dim] rank 0
        AfMtpTraceRec* h_pin_mtp_trace = nullptr; // pinned [AF_MTP_TRACE_DEPTHS * slots]
        // [/AF]
        float* logits_f32            = nullptr; // [max(16, max_slots*4), 262144]
        float* logits_local_f32      = nullptr; // [max(16, max_slots*4), 262144 / tp] for sharded LM head
        float* mtp_draft_probs       = nullptr; // [max_slots*3, 262144] (exact multi-stream stochastic verify!)
        float* pca_h_proj            = nullptr; // [128]
        float* pca_approx            = nullptr; // [262144]
        int32_t* pca_short_ids       = nullptr; // [4096]
        float* pca_short_logits      = nullptr; // [4096]
        int32_t* d_sampled_tok       = nullptr; // [max_logits_rows]
        int32_t* d_spec_accepted     = nullptr; // [max_logits_rows]
        float* d_sampled_prob        = nullptr; // [max_logits_rows]
        int32_t* d_verify_window     = nullptr; // [max_logits_rows] (GPU-resident multi-draft window!)
        int32_t* d_idx_map           = nullptr; // [4 * max_logits_rows] (3 draft gather maps + 1 pack map)
        int32_t* h_pin_win           = nullptr; // pinned [max_logits_rows]
        int32_t* h_pin_map           = nullptr; // pinned [4 * max_logits_rows]
        int32_t* h_pin_toks          = nullptr; // pinned [max_logits_rows]
        int32_t* h_pin_acc           = nullptr; // pinned [max_logits_rows]
        static constexpr int WIN_STRIDE        = 8;  // root + up to 7 draft slots per lane (supports K=6 MTP & K_copy<=6!)
        static constexpr int PROP_STRIDE       = 4;  // up to 4 GPU MTP proposal slots per lane (multi-lane invariant!)
        static constexpr int PACK_MAP_SLOT     = 4;  // idx_map slot for pack_verify_tokens ([0..3]=MTP d=0..3)
        static constexpr int MTP_D4_MAP_SLOT   = 5;  // Round 13 B=1 K=5: dedicated d=4 gather map slot (zero collision!)
        static constexpr int MTP_D5_MAP_SLOT   = 6;  // v1.3 B=1 K=6: dedicated d=5 gather map slot (zero collision!)
        static constexpr int SMQA_TRUNK_SLOT   = 4;  // d_smqa_lane_batch[4]=Trunk, [5]=MTP catchup, [6]=d=4, [7]=d=5
        static constexpr int SMQA_CATCHUP_SLOT = 5;
        static constexpr int SMQA_MTP_D4_SLOT  = 6;
        static constexpr int SMQA_MTP_D5_SLOT  = 7;
        int max_logits_rows          = 32; // max verify rows (<= 32)
        int max_win_slots            = 64; // max_slots * WIN_STRIDE (verify_window & idx_map stride)

        // P0.1 & P0.2: Sparse Draft Arena + Parallel Block Verify Scratch
        SparseDraftArena draft_arena;
        ParallelVerifyScratch pv_scratch;
        // P4: Distributed T > 0 sampling & block-verify scratch (~1 MiB total)
        RdmaSparsePair*    dist_local_pairs   = nullptr; // [max_logits_rows * 1024]
        int32_t*           dist_local_cnts    = nullptr; // [max_logits_rows]
        int32_t*           dist_row_prop_slots= nullptr; // [max_logits_rows]
        RdmaVerifySummary* dist_summaries     = nullptr; // [max_logits_rows]
        int32_t*           dist_single_owner  = nullptr; // [max_logits_rows]
        int32_t*           dist_pair_cnt      = nullptr; // [1]
        float*             dist_single_lgt    = nullptr; // [max_logits_rows]
        float*             dist_target_lgt    = nullptr; // [max_props * SPARSE_DRAFT_MAX_K]
        int                dist_max_pairs_cap = 0;
        DraftLaneDesc* d_draft_descs          = nullptr; // [max_slots]
        DraftLaneDesc* h_pin_draft_descs      = nullptr; // pinned [max_slots]
        ParallelVerifyRowDesc* d_pv_rows      = nullptr; // [max_logits_rows]
        ParallelVerifyRowDesc* h_pin_pv_rows  = nullptr; // pinned [max_logits_rows]
        ParallelVerifyLaneDesc* d_pv_lanes    = nullptr; // [max_slots]
        ParallelVerifyLaneDesc* h_pin_pv_lanes= nullptr; // pinned [max_slots]
        int32_t* d_pv_accepted                = nullptr; // [max_slots]
        int32_t* d_pv_next_tok                = nullptr; // [max_slots]
        float*   d_pv_sw                      = nullptr; // [max_slots * 3] Round 3 zero-sync s_w[1..3]
        DraftRowStats* d_draft_stats          = nullptr; // [max_slots * 3] Round 3 DraftRowStats
        FusedSpecCondCfg*    d_cond_cfg       = nullptr; // [1] Round 6 GPU conditional super-graph config
        int32_t*             d_chosen_k       = nullptr; // [MAX_LANES] Round 6/7 GPU-chosen K per lane
        FusedSpecCondCfg*    h_pin_cond_cfg   = nullptr; // pinned [1]
        int32_t*             h_pin_chosen_k   = nullptr; // pinned [MAX_LANES]
        FusedMultiSpecCfg*   d_multi_cfg      = nullptr; // [1] Round 7 Bet C multi-lane conditional config
        FusedMultiSpecCfg*   h_pin_multi_cfg  = nullptr; // pinned [1]
        FusedMultiSpecState* d_multi_state    = nullptr; // [1] Round 7 Bet C device scratch state
        PvOracleStats* d_pv_oracle            = nullptr; // [max_slots] Round 4 Step 0 oracle telemetry
        int32_t* d_moe_uniq_sum               = nullptr; // [1] Round 4 Step 0 GPU unique-expert counter
        GdpRingLaneBatch* d_gdp_lane_batch    = nullptr; // [1] Round 4 P-B device-resident GDP batch desc
        SmqaLaneBatch*    d_smqa_lane_batch   = nullptr; // [4] Round 4 P-B device-resident SMQA batch desc
        DsaSharedPlan*    d_dsa_shared_plan   = nullptr; // [4] Round 10 P1-C shared-prefix DSA plan
        int32_t* h_pin_pv_accepted            = nullptr; // pinned [max_slots]
        int32_t* h_pin_pv_next_tok            = nullptr; // pinned [max_slots]
        float*   h_pin_pv_sw                  = nullptr; // pinned [max_slots * 3]
        DraftRowStats* h_pin_draft_stats      = nullptr; // pinned [max_slots * 3]
        PvOracleStats* h_pin_pv_oracle        = nullptr; // pinned [max_slots]
        int32_t* h_pin_moe_uniq_sum           = nullptr; // pinned [1]
        int32_t* h_pin_row_bad                = nullptr; // pinned [max_logits_rows], RowFault of the rows a decode step verified [AF:NAN_GUARD]
        int32_t* h_pin_first_bad              = nullptr; // pinned [MAX_LANES], the same for the rows of first tokens [/AF]
        int32_t* h_pin_pack_bad               = nullptr; // [AF:AF_PF_PACK] rank 0 only, one entry per packed row [/AF]
        GdpRingLaneBatch* h_pin_gdp_lane_batch = nullptr; // pinned [1]
        SmqaLaneBatch*    h_pin_smqa_lane_batch= nullptr; // pinned [4]
        DsaSharedPlan*    h_pin_dsa_shared_plan= nullptr; // pinned [4] Round 10 P1-C

        int max_score_rows           = 16;
        // Round 9 W1B: Zero admission cudaMalloc + Resumable PrefillCursor (36 MiB) + Persistent Vision Embed Slab
        __nv_bfloat16* slot_mtp_hidden     = nullptr; // [max_slots, dim]
        __nv_bfloat16* slot_prev_chunk_h   = nullptr; // [max_slots, dim]
        __nv_bfloat16* cursor_wide_streams = nullptr; // [cursor_max_t, 3, dim] private resumable prefill state
        int*           cursor_d_tokens     = nullptr; // [cursor_max_t]
        int            cursor_max_t        = 0;
        __nv_bfloat16* vision_embed_slab   = nullptr; // [vision_embed_cap, dim] (17.72 MiB persistent 1540px slab)
        int            vision_embed_cap    = 0;
        int*           vision_img_idx_buf  = nullptr; // [vision_img_idx_cap]
        int            vision_img_idx_cap  = 0;
        uint8_t*       kvs_hist            = nullptr; // [AF:MEM] arena only: gather scratch of the split KV cache
        uint8_t*       vision_work         = nullptr; // arena only: work buffers of the vision tower [/AF]
        std::vector<void*> allocs;
        std::vector<void*> host_allocs;
        size_t total_bytes           = 0;
    } scratch_;
    // [AF:AF_CYCLE_TRACE]
    afcycle::Trace af_cycle_;
    void af_cycle_peer(int batch, int graph, int draft_mask = -1); // [AF:AF_MULTI_COPY6] [/AF]
    void af_cycle_flush();
    // [/AF]
    using Scratchpad = Scratch;

    // [AF:MEM]
    AfScratchArena af_sa_;
    bool af_sa_on_    = false;                   // the arena holds the buffers of af_arena.def
    int  af_dbg_      = 0;                       // debug modes, 0 = af_phase() does nothing
    int  af_dbg_phase_ = -1;                     // phase entered last, -1 = unknown
    uint64_t af_dbg_steps_[AF_PHASE_COUNT] = {};
    AfMemItems af_mem_marks_, af_mem_shadows_, af_mem_notes_;
    int      af_shadow_kinds_[3] = {0, 1, 2};
    uint64_t af_shadow_cut_ = 0, af_shadow_mark_ = 0;
    AfOptcBudget af_optc_budget_; // [AF:AF_SHADOW_RECHECK] [/AF]
    std::vector<DecoderBlockWeights> af_decode_blocks_; // shallow views, allocations owned by weights_
    afablit::Sidecar af_ablit_; // [AF:AF_ABLIT_SIDECAR] opt-in 3.2 MB rank-1 corrections (zero overhead when empty)
    int af_ablit_block_of(const GdpLayerWeights* p) const {
        if (!af_ablit_.active()) return -1;
        for (int i = 0; i < static_cast<int>(weights_.blocks.size()); ++i) if (&weights_.blocks[i].gdp == p) return i;
        for (int i = 0; i < static_cast<int>(af_decode_blocks_.size()); ++i) if (&af_decode_blocks_[i].gdp == p) return i;
        return -1;
    }
    int af_ablit_block_of(const SparseMqaLayerWeights* p) const {
        if (!af_ablit_.active()) return -1;
        for (int i = 0; i < static_cast<int>(weights_.blocks.size()); ++i) if (&weights_.blocks[i].smqa == p) return i;
        for (int i = 0; i < static_cast<int>(af_decode_blocks_.size()); ++i) if (&af_decode_blocks_[i].smqa == p) return i;
        return -1;
    }
    int af_ablit_block_of(const MoeLayerWeights* p) const {
        if (!af_ablit_.active()) return -1;
        for (int i = 0; i < static_cast<int>(weights_.blocks.size()); ++i) if (&weights_.blocks[i].moe == p) return i;
        for (int i = 0; i < static_cast<int>(af_decode_blocks_.size()); ++i) if (&af_decode_blocks_[i].moe == p) return i;
        return -1;
    }
    // [/AF]
    uint64_t af_fq3p5_pairs_ = 0; // admitted pair counts by family, for session identity
    int      af_mem_requests_ = 0;
    std::string af_vision_error_;               // why encode_vision_image() returned false [/AF]
};

} // namespace nc
