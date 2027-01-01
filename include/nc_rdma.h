// Modified for ArcFlash (2026), see NOTICE.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nc {

// ============================================================================
// Bare-Metal Direct ConnectX-7 Full-Mesh RDMA Collectives (DGX Spark GB10 TP=2/4)
//
// Design:
//   - Single unified HOST_NUMA slab allocated via cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA):
//     GPU accesses at full LPDDR5X bandwidth (~236 GB/s) AND ConnectX-7 NICs register it directly
//     via ibv_reg_mr (zero cudaMemcpy, zero NCCL launch overhead).
//   - Direct 1-hop switched full-mesh RC QPs to every peer across up to 2 PCIe domains
//     (rocep1s0f1 + roceP2p1s0f1 on DGX Spark):
//       * Small decode/verify payloads (< 64 KiB): single-rail 1-hop RDMA_WRITE + 8B inline Flag
//       * Large prefill/LM-head payloads (>= 64 KiB): dual-rail 50/50 striped RDMA_WRITE (~196 Gb/s)
//   - Strict GB10 system-scope ordering:
//       * Every CTA runs fence.acq_rel.sys before atomicAdd(arrive), last CTA st.release.sys doorbell
//       * Receiver waits on 8-byte aligned inline flag via ld.acquire.sys + fence.acq_rel.gpu + ld.global.cv
//       * ch.seq updated via fence.acq_rel.gpu + st.release.gpu, read via ld.acquire.gpu
//   - Fused Mistral Flash collectives:
//       * Single-CTA fast path for <= 16 KiB BF16 AllReduce (zero grid arrival/departure atomics)
//       * Coalesced Shortcut-MoE [mixer_out | moe_latent_o] AllReduce + Fused WideResidualWrite + DualRMSNorm
//       * Gather-to-Root FP32 Row Gather for TP-sharded LM head (75% less wire traffic + root ACK slot safety)
// ============================================================================

static constexpr int      RDMA_MAX_RANKS         = 4;
static constexpr int      RDMA_MAX_RAILS         = 2;
static constexpr int      RDMA_SLOTS             = 4;
static constexpr size_t   RDMA_SLOT_CAP          = 2ULL * 1024ULL * 1024ULL; // 2 MiB per rank per slot
static constexpr uint32_t RDMA_DUAL_RAIL_BYTES   = 32768u;                   // >= 32 KiB stripes across both CX7 rails (env NC_RDMA_DUAL_RAIL_BYTES)

static constexpr uint32_t RDMA_OP_MASK           = 0xFFu;
static constexpr uint32_t RDMA_FLAG_FORCE_1RAIL  = 0x100u;                   // Force single-rail (for variable-length sparse gathers)
static constexpr uint32_t RDMA_FLAG_SIGNAL_TX    = 0x200u;                   // Signal trailing WR to update rs_tx_done[seq&1]

enum RdmaOp : uint32_t {
    RDMA_OP_ALLREDUCE   = 0, // Full-mesh: every rank sends nbytes to every other rank
    RDMA_OP_GATHER_ROOT = 1, // Workers (rank != 0) send nbytes ONLY to rank 0
    RDMA_OP_GATHER_ACK  = 2, // Rank 0 sends 8-byte inline ACK flag ONLY to workers (0 payload bytes)
    RDMA_OP_BCAST       = 3, // Rank 0 sends nbytes ONLY to workers (1..world-1)
    RDMA_OP_BCAST_ACK   = 4, // Workers (rank != 0) send 8-byte inline ACK flag ONLY to rank 0
    RDMA_OP_RS          = 5  // Reduce-Scatter: rank sends distinct rs_tx[s&1][peer] shard to each peer
};

struct alignas(64) RdmaFlag {
    uint64_t seq;
    uint32_t nbytes;
    uint32_t op; // RdmaOp
    uint32_t pad[12];
};

// Plain-old-data handle passed by value into CUDA kernels (100% CUDA-Graph-safe)
struct RdmaDevChannel {
    int rank      = 0;
    int world     = 1;
    int num_rails = 0;
    uint32_t cap  = 0;
    uint32_t dual_rail_bytes = RDMA_DUAL_RAIL_BYTES;
    uint8_t*  src[RDMA_SLOTS][RDMA_MAX_RANKS];                  // [slot][rank] data staging
    uint8_t*  rs_tx[2][RDMA_MAX_RANKS];                         // [s&1][peer] Reduce-Scatter TX staging
    uint64_t* rs_tx_done[2];                                    // [s&1] HOST_NUMA TX verbs completion seq per RS bank
    RdmaFlag* wait[RDMA_SLOTS][RDMA_MAX_RANKS][RDMA_MAX_RAILS]; // [slot][peer_rank][rail] arrival flags
    RdmaFlag* post[RDMA_SLOTS];                                 // [slot] GPU -> CPU proxy doorbell
    unsigned long long* seq    = nullptr;                       // device mem: last completed collective seq
    unsigned long long* ready  = nullptr;                       // device mem: last arrived collective seq
    unsigned int*       arrive = nullptr;                       // device mem: post_grid barrier counter
    unsigned int*       depart = nullptr;                       // device mem: finish_grid barrier counter
};

class RdmaMesh {
public:
    RdmaMesh();
    ~RdmaMesh();

    RdmaMesh(const RdmaMesh&) = delete;
    RdmaMesh& operator=(const RdmaMesh&) = delete;

    // Unanimous collective bootstrap of full-mesh ConnectX-7 RC QPs using TpCommunicator's TCP sockets.
    // Either ALL ranks activate RDMA together after passing single-rail, dual-rail, and gather-to-root
    // self-tests, or ALL ranks fall back cleanly to NCCL together (never deadlocks on partial failure).
    bool init(int world, int rank, const std::vector<int>& worker_fds, int master_fd);
    void shutdown();

    bool active() const;
    const RdmaDevChannel& dev() const;
    size_t max_bytes() const { return RDMA_SLOT_CAP; }

    // [AF:AF_PEER_WATCH] failure path (include/af_peer.h). Until arm() is called a failure only makes the self tests fail.
    void arm(std::function<void(const std::string& why)> on_fail); // on_fail runs on the proxy thread, once
    void release_gpu();   // the proxy stops sending and plays the missing peer, so that no kernel waits for ever
    bool failed() const;
    // [/AF]

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// --- GPU Collective Kernels (src/kernels/rdma_collectives.cu) ---

void launch_rdma_allreduce_bf16(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    size_t count,
    cudaStream_t stream);

// [AF:AF_SPLIT_AR1_FUSED] Single-kernel fused AR#1b for routed MoE latent output:
//   Ingests moe_accum_f32 (R<=16), planar og10 (R=17..32, fusing fitq_moe_reduce_og10_bf16_kernel), or BF16;
//   rounds to BF16, AllReduces 2*L*T bytes over RDMA (respecting ch.dual_rail_bytes), runs routed_norm
//   (FP32 sum-of-squares -> BF16), and executes sign_in + WHT-128 + dynamic INT8 quant + exact block warp sum
//   directly into moe_ws a8_q / a8_scale / a8_sum (1 CTA/row, 256 threads, L <= 2048, L % 128 == 0, SAME_BITS).
void launch_rdma_fused_ar_latent_rmsnorm_a8(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in_bf16,           // [T, L] BF16 input (used iff in_f32 == nullptr && og10_buf == nullptr)
    const float* in_f32,                    // [T, L] FP32 input (R<=16 skip_f32_to_bf16 path, nullable)
    const uint8_t* og10_buf,                // planar og10 scratch (R=17..32 deferred og10 path, nullable)
    const int32_t* tok_to_slot,             // [T, 10] slot indices (required iff og10_buf != nullptr)
    const int32_t* topk_ids,                // [T, 10] expert ids (required iff og10_buf != nullptr)
    const uint32_t* w2_sign_out,            // [E, L/32] W2 output signs (required iff og10_buf != nullptr)
    const __nv_bfloat16* norm_weight,       // [L] routed_norm weight
    const uint32_t* sign_in,                // [L/32] routed_up_proj.fitq_sign_in (nullable)
    uint32_t* out_a8_q,                     // [T, L/4] packed int8x4
    float* out_a8_scale,                    // [T, L/128] block scales
    float* out_a8_sum,                      // [T] FQ5 block sum (nullable)
    int T, int L, float eps,
    cudaStream_t stream);
// [/AF]

// Dual-Rail Direct-RDMA Reduce-Scatter + AllGather for large prefill tensors (1.5x optimal wire traffic,
// 100% strictly lossless FP32 rank-order 0..world-1 reduction, handles arbitrarily large tensors with zero NCCL!)
// Optional `custom_q_elems` overrides the quarter size (e.g. 128*5632 = 1.375 MiB for exact 1024-row pairs)
// and optional `split_after_pairs` + `split_event` records `split_event` right after Pair (split_after_pairs-1)
// finishes AG unpack so downstream Stripe-0 compute overlaps seamlessly behind Stripe-1 wire transfer!
void launch_rdma_allreduce_bf16_rs_ag(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    size_t count,
    cudaStream_t stream,
    size_t custom_q_elems = 0,
    size_t split_after_pairs = 0,
    cudaEvent_t split_event = nullptr,
    size_t early_split_after_pairs = 0,   // Round 16: optional earlier split (< split_after_pairs)
    cudaEvent_t early_split_event = nullptr,
    // [AF:AR_TRAIN] train_evs[i] is recorded once train_after_pairs[i] pairs (ascending) are complete in `out`, at the latest
    // when the call is done. Every event is recorded exactly once on every path.
    const size_t* train_after_pairs = nullptr,
    const cudaEvent_t* train_evs = nullptr,
    int n_train = 0);
    // [/AF]

// Round 5 Bet 1 (P7A): Sequence-Parallel Fused RS-Reduce + Owner WideResidual + AG(out1_normed)
//   - Each rank exclusively updates its owned interleaved 128-row quarters (plus variable-quarter tail)
//     inside `wide_streams [T, 3, D]`, cutting WideResidual DRAM traffic by 75% and eliminating 100%
//     of intermediate update buffer writes/reads!
//   - Preserves bit-exact FP32 rank-order 0..3 RS reduction, BF16 update rounding, 3-stream FMA rounding,
//     and 256-thread `d = tid + 256*j` RMS reduction tree matching `wide_write_dual_read_rmsnorm_kernel`.
//   - Optional `out2_owned` writes contiguous `[N_owned_padded, D]` shortcut-normed rows for P7B!
void launch_rdma_allreduce_bf16_rs_ag_wide(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,            // [T, 3, D] (only rank-owned rows read/updated)
    const __nv_bfloat16* in_partial,        // [T, D] local partial to Reduce-Scatter
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_normed,             // [T, D] full AllGathered output
    const __nv_bfloat16* read2_logit,       // [3] (nullable -> single read)
    const __nv_bfloat16* norm2_weight,      // [D]
    __nv_bfloat16* out2_owned,              // [N_owned_padded, D] contiguous owner rows (nullable)
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_pairs = 0,
    cudaEvent_t split_event = nullptr,
    __nv_bfloat16* out1_owned = nullptr,    // Round 20 Bet 2a: optional compact owner copy of out1_normed
    int train_pairs = 0,                    // [AF:SEQ_PART] event i of train_evs[0..n_train) fires when rows
    cudaEvent_t* train_evs = nullptr,       //   [0, min(T, (i + 1) * train_pairs * 256 * world)) of all outputs are done;
    int n_train = 0,                        //   all n_train events are always recorded
    bool owned_wide = false);               // [AF:AF_ARENA_SEQ_SLIM] wide_streams indexed by compact owned row [/AF]

// Round 20 Bet 1: Fused RS + WideResidual + Dual RMSNorm + bit-exact FITQ2 A8 rot-quant + A8 Row AG
//   - Cuts AG wire by 48.3% (5,824 B/row vs 11,264 B/row BF16) and eliminates receiver fitq_rot_quant_a8_decode!
//   - Separate dual_rail_rs and dual_rail_ag prevents deadlock on T % 512 in [9..20]!
//   - Writes compact BF16 `out1_bf16_owned[N_owned_padded, D]` for owner-computed `w_decay_beta_full`!
void launch_rdma_allreduce_bf16_rs_ag_wide_a8(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_partial,        // [T, D]
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    const uint32_t* sign_in_a8,             // [D/32] (next GDP wqkv_gate.fitq_sign_in)
    uint32_t* out1_aq,                      // [T, D/4] packed int8x4
    float* out1_asc,                        // [T, D/128]
    float* out1_asum,                       // [T]
    __nv_bfloat16* out1_bf16_owned,         // [N_owned_padded, D] compact BF16 owner rows (nullable)
    const __nv_bfloat16* read2_logit,       // [3] (nullable)
    const __nv_bfloat16* norm2_weight,      // [D]
    __nv_bfloat16* out2_owned,              // [N_owned_padded, D] (nullable)
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_pairs = 0,
    cudaEvent_t split_event = nullptr,
    int train_pairs = 0,                    // [AF:SEQ_PART] see launch_rdma_allreduce_bf16_rs_ag_wide
    cudaEvent_t* train_evs = nullptr,
    int n_train = 0,
    bool owned_wide = false);               // [AF:AF_ARENA_SEQ_SLIM] wide_streams indexed by compact owned row [/AF]

// Round 20 Bet 1: Tiny AllGather of owner-computed rank-grouped `w_decay_beta_full` ([N_owned_padded, 4*db_local])
//   scatters each rank's `[rank*db_local .. (rank+1)*db_local)` slice directly into `db_out[global_t, db_local]`!
void launch_rdma_allgather_decay_beta(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* db_owned,          // [N_owned_padded, world * db_local]
    __nv_bfloat16* db_out,                  // [T, db_local]
    int T, int db_local,
    cudaStream_t stream);

// Round 20 Bet 2: RS-Only of [T, L] BF16 into compact owner rows [N_owned_padded, L] (e.g. moe_latent_o)
//   Uses 2-in-flight sliding window with pre-final-chunk barrier + wait_tx_delta(2) + TX drain!
void launch_rdma_reducescatter_bf16_rows(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in_full,           // [T, L]
    __nv_bfloat16* out_owned,               // [N_owned_padded, L]
    int T, int L,
    cudaStream_t stream);

// [AF:AF_OWNER_FFN] A8 output of the reduce-scatter below for the rows of this rank. Row r of macro m goes to row
// OwnerFfn::a8_row(m, unit_rows, n_units) + r. Rows past T are not written.
struct RdmaA8Owned {
    const uint32_t* sign_in = nullptr;          // [D/32]
    uint32_t* aq = nullptr;                     // [T, D/4]
    float *asc = nullptr, *asum = nullptr;      // [T, D/128], [T]
    int unit_rows = 0, n_units = 0;
};
// [/AF]

// [AF:AF_QP_LOCAL_FFN] Both input partials and the A8 output are packed by owner.
// The wide residual has all rows of the stripe. No RDMA resources are touched.
void launch_qp_local_ffn_stripe(
    int rank, __nv_bfloat16* wide, const __nv_bfloat16* p0, const __nv_bfloat16* p1,
    const __nv_bfloat16* write, const __nv_bfloat16* retention, float forget,
    const __nv_bfloat16* read, const __nv_bfloat16* norm, const uint32_t* signs,
    uint32_t* codes, float* scales, float* sums, int rows, int D, int streams, float eps, cudaStream_t stream,
    bool owned_wide = false); // [AF:AF_ARENA_SEQ_SLIM] [/AF]
// [/AF]

// Round 20 Bet 2b/3: RS-Only + WideResidual + Read1 (optional Read2) RMSNorm -> compact owner rows (drops AG!)
void launch_rdma_reducescatter_bf16_wide_owned(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_partial,        // [T, D]
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_owned,              // [N_owned_padded, D]
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    const __nv_bfloat16* read2_logit = nullptr,
    const __nv_bfloat16* norm2_weight = nullptr,
    __nv_bfloat16* out2_owned = nullptr,
    int stripe_step_macros = 0, cudaEvent_t* stripe_events = nullptr, int max_stripe_events = 0, // [AF:AF_QP_SMQA] [/AF]
    const RdmaA8Owned* a8 = nullptr, // [AF:AF_OWNER_FFN] read 1 as A8, out1_owned and read 2 stay optional [/AF]
    bool owned_wide = false);        // [AF:AF_ARENA_SEQ_SLIM] wide_streams indexed by compact owned row [/AF]

// [AF:AF_QP_SMQA] Split history may place KV and index rows on different physical pages.
void launch_rdma_smqa_kv_idx_allgather(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* qkv_owned, int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* idx_k_norm_owned, uint8_t* kv_cache, uint8_t* idx_cache,
    const uint32_t* page_table, const uint32_t* idx_page_table,
    int T, int start_pos, cudaStream_t stream);
// [/AF]

// Round 20 Bet 3: Query-Parallel SMQA packed FP8 KV (528 B) + idx_k (132 B) AllGather (672 B/row, 40x smaller!)
//   Quantizes owned K/V and idx_k byte-identically, scatters all 4 ranks through page_table (gt < T guarded)!
void launch_rdma_smqa_kv_idx_allgather(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* qkv_owned,         // [N_owned_padded, qkv_stride] (K/V at +kv_col_offset)
    int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* idx_k_norm_owned,  // [N_owned_padded, 128]
    uint8_t* kv_cache,                      // paged FP8 KV layer base
    uint8_t* idx_cache,                     // paged planar IndexPage layer base
    const uint32_t* page_table,
    int T, int start_pos,
    cudaStream_t stream);

// Round 22 Bet 1: Contiguous-slice variant (n_full_macros=0, q_tail=ceil(T/4)) for Row-Parallel MTP cache fill.
//   Each rank k owns global rows [k*q_tail + s_off, k*q_tail + s_off + q_slice_rows) guarded by gt < T_eff (= T - s_off).
void launch_rdma_smqa_kv_idx_allgather_contiguous(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* qkv_owned,         // [q_slice_rows, qkv_stride] (valid rows < T_eff - rank*q_tail)
    int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* idx_k_norm_owned,  // [q_slice_rows, 128]
    uint8_t* kv_cache,                      // paged FP8 KV layer base
    uint8_t* idx_cache,                     // paged planar IndexPage layer base
    const uint32_t* page_table,
    int q_slice_rows, int q_tail,
    int T_eff, int start_pos_eff,
    cudaStream_t stream, bool owner_only = false); // [AF:AF_KV_MTP_WRITES] [/AF]

// Round 20 Bet 3: Local WideResidual write + Read1 RMSNorm on compact owner rows (ZERO RDMA after QP SMQA wo_full!)
void launch_wide_write_read1_owned(
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_owned,          // [N_owned_padded, D]
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_owned,              // [N_owned_padded, D]
    int T, int D, int num_streams, float eps,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    int world = 4);                         // [AF:SEQ_PART] ranks that share the rows (af_seq_part.h)

// Round 23 Bet 2: Local WideResidual write + Dual Read RMSNorm on compact owner rows (pre-QP_SMQA GDP owner-wo!)
//   Writes BOTH out1_owned (next SMQA normed_a_owned) and out2_owned (next MoE normed_b_owned), zeroing padded tail rows.
void launch_wide_write_dual_read_owned(
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_owned,          // [N_owned_padded, D]
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_owned,              // [N_owned_padded, D]
    const __nv_bfloat16* read2_logit,       // [3] (nullable -> single read)
    const __nv_bfloat16* norm2_weight,      // [D] (nullable)
    __nv_bfloat16* out2_owned,              // [N_owned_padded, D] (nullable)
    int T, int D, int num_streams, float eps,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    int world = 4);                         // [AF:SEQ_PART] ranks that share the rows (af_seq_part.h)

// Round 23 Bet 5 + R24 Bet 5: Pure local owned wide write (no read, no RDMA; optional FP32 in_owned + in_owned_b)
void launch_wide_write_only_owned(
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_owned,          // [N_owned_padded, D]
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    int T, int D, int num_streams,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    const __nv_bfloat16* in_owned_b = nullptr,
    int world = 4);                         // [AF:SEQ_PART]

// Round 23 Bet 2: Single-shot dual-rail RDMA_OP_RS All-to-All for pre-QP_SMQA GDP Owner-wo (K_loc=640 -> K_full=2560).
//   Fuses gdp_gated_rmsnorm(head_dim=64) + wo.sign_in + WHT-128 + A8 quant (672 B/row) and shuffles heads -> owner rows!
//   Requires K_loc == 640, world == 4, n_owned_padded * 672 <= ch.cap (valid up to T <= 12,480).
void launch_rdma_gdp_owner_wo_a8_rs(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* gdp_attn_out,      // [T, 640]
    const __nv_bfloat16* gdp_gate,          // [T, gate_stride] (pointing to gate column offset)
    int gate_stride,
    const __nv_bfloat16* o_norm,            // [640]
    const uint32_t* sign_in_local,          // [640/32 = 20]
    uint32_t* out_aq_owned,                 // [N_owned_padded, 2560/4 = 640]
    float* out_asc_owned,                   // [N_owned_padded, 2560/128 = 20]
    float* out_asum_owned,                  // [N_owned_padded]
    int T, float eps,
    cudaStream_t stream);

// [AF:AF_GDP_OWNER_WO] TP=2 chunked RDMA_OP_RS exchange for GDP owner-wo (K_loc=1280, 1328 B/row A8 instead of 11264 B BF16).
//   Outputs rank 0's and rank 1's 1280-dim WHT-128 A8 inputs separately so both WO halves keep exact TP=2 quantization domains.
//   Inspired by PlusTen-AI/Mistral-5-Flash-TP2 v1.0.34 P4861 gdp_owo (Apache 2.0), adapted to 0-ULP SAME_BITS paired partials.
void launch_rdma_gdp_owner_wo_a8_rs_tp2(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* gdp_attn_out,      // [T, 1280]
    const __nv_bfloat16* gdp_gate,          // [T, gate_stride]
    int gate_stride,
    const __nv_bfloat16* o_norm,            // [1280]
    const uint32_t* sign_in_local,          // [1280/32 = 40]
    uint32_t* out_aq0,                      // [N_owned, 320] (rank 0 half)
    float* out_asc0,                        // [N_owned, 10]
    float* out_asum0,                       // [N_owned]
    uint32_t* out_aq1,                      // [N_owned, 320] (rank 1 half)
    float* out_asc1,                        // [N_owned, 10]
    float* out_asum1,                       // [N_owned]
    int T, float eps,
    cudaStream_t stream);

void launch_qp_local_next_smqa_stripe(
    int rank, __nv_bfloat16* wide, const __nv_bfloat16* p0, const __nv_bfloat16* p1,
    const __nv_bfloat16* write, const __nv_bfloat16* retention, float forget,
    const __nv_bfloat16* read1, const __nv_bfloat16* norm1, __nv_bfloat16* out1_owned,
    const __nv_bfloat16* read2, const __nv_bfloat16* norm2, __nv_bfloat16* out2_owned,
    int rows, int D, int streams, float eps, cudaStream_t stream, bool owned_wide = false);

// Round 20 Bet 2: Owner-FFN Local WideResidual + Pure A8 Row AG (ZERO shared_out RS!)
void launch_rdma_wide_local_ag_a8(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_owned,          // [N_owned_padded, D] complete owner FFN output
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    const uint32_t* sign_in_a8,             // [D/32]
    uint32_t* out1_aq,                      // [T, D/4]
    float* out1_asc,                        // [T, D/128]
    float* out1_asum,                       // [T]
    __nv_bfloat16* out1_bf16_owned,         // [N_owned_padded, D] (nullable)
    const __nv_bfloat16* read2_logit,       // [3] (nullable)
    const __nv_bfloat16* norm2_weight,      // [D]
    __nv_bfloat16* out2_owned,              // [N_owned_padded, D] (nullable)
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_macros = 0,
    cudaEvent_t split_event = nullptr,
    int stripe_step_macros = 0,
    cudaEvent_t* stripe_events = nullptr,
    int max_stripe_events = 0,
    cudaEvent_t last_pack_event = nullptr,
    const __nv_bfloat16* in_owned_b = nullptr,
    bool round_pair = false, // [AF:AF_QP_SMQA] round the local WO sum as in TP2 reduce-scatter [/AF]
    // [AF:AF_OWNER_FFN] two ranks: in_owned and in_owned_b are the partial results of rank 0 and rank 1 for the owned rows. The
    // kernel of launch_rdma_allreduce_bf16_rs_ag_wide_a8 adds them, so every output has the bits of the distributed sum.
    bool pair_as_reduce = false,
    bool owned_wide = false); // [AF:AF_ARENA_SEQ_SLIM] wide_streams indexed by compact owned row [/AF]

// Round 20 Bet 2: Owner-FFN Local WideResidual + Pure BF16 Row AG (non-GDP next block / final block)
void launch_rdma_wide_local_ag_bf16(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,            // [T, 3, D]
    const __nv_bfloat16* in_owned,          // [N_owned_padded, D]
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3]
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_normed,             // [T, D]
    const __nv_bfloat16* read2_logit,       // [3] (nullable)
    const __nv_bfloat16* norm2_weight,      // [D]
    __nv_bfloat16* out2_owned,              // [N_owned_padded, D] (nullable)
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_macros = 0,
    cudaEvent_t split_event = nullptr,
    const __nv_bfloat16* in_owned_b = nullptr);

// Round 5 Bet 1 (P7B): Chunked Overlapped AllGather of owner-computed MoE shortcut outputs
//   - Packs [latent_owned (L BF16) | topk_ids_owned (top_k i32) | topk_wt_owned (top_k f32)]
//     in <= 512-row chunks (1.539 MiB/chunk <= 2 MiB RDMA_SLOT_CAP), unpacks directly into original
//     token rows [0..T-1] of `latent_full`, `topk_ids_full`, `topk_wt_full`!
void launch_rdma_shortcut_allgather(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* latent_owned,      // [N_owned_padded, L]
    const int32_t* topk_ids_owned,          // [N_owned_padded, top_k]
    const float* topk_wt_owned,             // [N_owned_padded, top_k]
    __nv_bfloat16* latent_full,             // [T, L]
    int32_t* topk_ids_full,                 // [T, top_k]
    float* topk_wt_full,                    // [T, top_k]
    int T, int L, int top_k,
    cudaStream_t stream);

// Round 7 Bet B: Sequence-Parallel DSA Top-K Ownership Round + Balanced 512-Row Packed uint16_t / int32_t AG
struct DsaSpRound {
    int row_off[RDMA_MAX_RANKS]; // Starting row in idx_topk_long for each rank 0..3
    int row_len[RDMA_MAX_RANKS]; // Valid owned rows for each rank 0..3 in this round (<= 512 u16, <= 256 i32)
    int xfer_rows;               // Common padded transfer rows across all 4 ranks (<= 512 u16, <= 256 i32)
};

// Build exact causal-balanced contiguous-macro ownership plan for TP=4:
//   - Complete 2048-row groups (4x512 macros) with exact snake / 3-group balanced permutations
//     (G=2: 0.0% imbalance, G=3 @ 8K: +/-1.7%, G=4 @ 16K: 0.0%)
//   - Residual T_long % 2048 split evenly into 4 contiguous <=512-row shares
//   - Every row in [0, T_long) belongs to exactly ONE (round, rank); every round <= 2 MiB RDMA_SLOT_CAP!
inline void build_dsa_sp_plan(
    int T_long,
    int rank,
    bool use_u16,
    std::vector<int>& out_seg_offs,
    std::vector<int>& out_seg_lens,
    std::vector<DsaSpRound>& out_rounds)
{
    out_seg_offs.clear();
    out_seg_lens.clear();
    out_rounds.clear();
    if (T_long <= 0) return;

    const int max_chunk = use_u16 ? 512 : 256;
    const int G   = T_long / 2048;
    const int rem = T_long % 2048;

    static constexpr int kPermG3[3][4] = {
        {0, 1, 2, 3},
        {1, 2, 3, 0},
        {3, 2, 0, 1},
    };

    for (int g = 0; g < G; ++g) {
        int slot_of_r[4];
        for (int r = 0; r < 4; ++r) {
            if (G == 3) {
                slot_of_r[r] = kPermG3[g][r];
            } else {
                slot_of_r[r] = ((g & 1) == 0) ? r : (3 - r);
            }
        }
        int my_m = 4 * g + slot_of_r[rank];
        out_seg_offs.push_back(my_m * 512);
        out_seg_lens.push_back(512);

        for (int sub = 0; sub < 512; sub += max_chunk) {
            DsaSpRound rd{};
            rd.xfer_rows = max_chunk;
            for (int r = 0; r < 4; ++r) {
                rd.row_off[r] = (4 * g + slot_of_r[r]) * 512 + sub;
                rd.row_len[r] = max_chunk;
            }
            out_rounds.push_back(rd);
        }
    }

    if (rem > 0) {
        const int tail_base = G * 2048;
        const int q_tail    = (rem + 3) / 4; // 1..512
        int tr_of_r[4];
        for (int r = 0; r < 4; ++r) {
            tr_of_r[r] = ((G & 1) == 1) ? (3 - r) : r;
        }
        int my_s = tail_base + tr_of_r[rank] * q_tail;
        int my_e = tail_base + (tr_of_r[rank] + 1) * q_tail;
        if (my_e > T_long) my_e = T_long;
        if (my_e > my_s) {
            out_seg_offs.push_back(my_s);
            out_seg_lens.push_back(my_e - my_s);
        }

        for (int sub = 0; sub < q_tail; sub += max_chunk) {
            int xr = q_tail - sub;
            if (xr > max_chunk) xr = max_chunk;
            DsaSpRound rd{};
            rd.xfer_rows = xr;
            for (int r = 0; r < 4; ++r) {
                int rs = tail_base + tr_of_r[r] * q_tail + sub;
                int re = tail_base + (tr_of_r[r] + 1) * q_tail;
                if (re > T_long) re = T_long;
                int rl = (re > rs) ? (re - rs) : 0;
                if (rl > xr) rl = xr;
                rd.row_off[r] = rs;
                rd.row_len[r] = rl;
            }
            out_rounds.push_back(rd);
        }
    }
}

// TP=2 Sequence-Parallel DSA Indexer Plan (FITQ2 TP=2; leaves TP=4 build_dsa_sp_plan 100% untouched!)
// Alternates 512-row (u16, 2 MiB) / 256-row (i32, 2 MiB) ownership between rank 0 and rank 1 for causal load balance!
inline void build_dsa_sp_plan_tp2(
    int T_long,
    int rank,
    bool use_u16,
    std::vector<int>& out_seg_offs,
    std::vector<int>& out_seg_lens,
    std::vector<DsaSpRound>& out_rounds)
{
    out_seg_offs.clear();
    out_seg_lens.clear();
    out_rounds.clear();
    if (T_long <= 0) return;

    const int max_chunk = use_u16 ? 512 : 256;
    const int pair_rows = 2 * max_chunk; // 1024 (u16) or 512 (i32)
    const int G   = T_long / pair_rows;
    const int rem = T_long % pair_rows;

    for (int g = 0; g < G; ++g) {
        int slot_of_r[2] = { (g & 1) ? 1 : 0, (g & 1) ? 0 : 1 };
        int my_off = g * pair_rows + slot_of_r[rank] * max_chunk;
        out_seg_offs.push_back(my_off);
        out_seg_lens.push_back(max_chunk);

        DsaSpRound rd{};
        rd.xfer_rows = max_chunk;
        for (int r = 0; r < 2; ++r) {
            rd.row_off[r] = g * pair_rows + slot_of_r[r] * max_chunk;
            rd.row_len[r] = max_chunk;
        }
        out_rounds.push_back(rd);
    }

    if (rem > 0) {
        const int tail_base = G * pair_rows;
        const int q_tail    = (rem + 1) / 2; // 1..max_chunk
        int tr_of_r[2]      = { (G & 1) ? 1 : 0, (G & 1) ? 0 : 1 };
        int my_s = tail_base + tr_of_r[rank] * q_tail;
        int my_e = std::min(T_long, tail_base + (tr_of_r[rank] + 1) * q_tail);
        if (my_e > my_s) {
            out_seg_offs.push_back(my_s);
            out_seg_lens.push_back(my_e - my_s);
        }
        DsaSpRound rd{};
        rd.xfer_rows = q_tail;
        for (int r = 0; r < 2; ++r) {
            int rs = tail_base + tr_of_r[r] * q_tail;
            int re = std::min(T_long, tail_base + (tr_of_r[r] + 1) * q_tail);
            rd.row_off[r] = rs;
            rd.row_len[r] = (re > rs) ? (re - rs) : 0;
        }
        out_rounds.push_back(rd);
    }
}

void launch_rdma_dsa_topk_allgather(
    const RdmaDevChannel& ch,
    int32_t* idx_topk_long,     // [T_long, topk] (in-place: owned rows populated, peer rows filled by AG)
    int topk,
    const DsaSpRound* rounds,
    int n_rounds,
    bool use_u16,
    cudaStream_t stream);

// Single-GPU unit-test & microbenchmark entry point for P7A fused RS-Reduce + WideResidual kernel
void launch_test_rdma_pipe_reduce_wide(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_partial,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int row_base, int owned_base, int q_rows, int T, int D, int num_streams, float eps,
    uint32_t rs_seq_off, uint32_t ag_seq_off, int post_ag_now,
    cudaStream_t stream);

// Coalesced 2-buffer BF16 AllReduce in 1 single RDMA hop (e.g. [mixer_out | moe_latent_o] in MTP!)
void launch_rdma_coalesced_allreduce_bf16(
    const RdmaDevChannel& ch,
    __nv_bfloat16* a_io,
    size_t count_a,
    __nv_bfloat16* b_io,
    size_t count_b,
    cudaStream_t stream);

void launch_rdma_allreduce_f32(
    const RdmaDevChannel& ch,
    const float* in,
    float* out,
    size_t count,
    cudaStream_t stream);

// Gather-to-Root FP32 Row Gather: workers send [T, cols_local] ONLY to rank 0 (75% less wire traffic
// than full-mesh AllGather!), rank 0 reconstructs [T, world * cols_local] and sends 8B inline ACK to workers.
void launch_rdma_gather_rows_f32_to_root(
    const RdmaDevChannel& ch,
    const float* in_local,   // [T, cols_local]
    float* out_full,         // [T, world * cols_local] (only written on rank 0; may be null on workers)
    int T,
    int cols_local,
    cudaStream_t stream);

// Direct ConnectX-7 Broadcast from Rank 0 to all workers (1-hop RDMA write + 8B worker ACK for slot safety).
void launch_rdma_broadcast_bytes(
    const RdmaDevChannel& ch,
    void* buf,               // [nbytes] read on rank 0, overwritten on workers
    size_t nbytes,
    cudaStream_t stream);

// Distributed Sharded FP32 Argmax: each rank reduces its local [T, cols_local] shard to T (val, global_id)
// pairs (8 bytes/row!), gathers ONLY 8*T bytes/worker inline to rank 0, and rank 0 writes exact out_argmax[T].
// Requires tile_val_scratch[T * 32] and tile_idx_scratch[T * 32] (e.g. pv_scratch.tile_max/tile_argmax).
void launch_rdma_sharded_argmax_f32(
    const RdmaDevChannel& ch,
    const float* in_local,       // [T, cols_local]
    int T,
    int cols_local,
    float* tile_val_scratch,     // [T * 32]
    int32_t* tile_idx_scratch,   // [T * 32]
    int32_t* out_argmax,         // [T] (written on rank 0; may be null on workers)
    cudaStream_t stream);

// Round 17: Band-interleaved L2 weight prefetch plan executed by extra CTAs while an AllReduce waits on the NIC.
struct RdmaPfSegment {
    const uint8_t* ptr  = nullptr;
    uint32_t bands      = 1;
    uint32_t band_lines = 0;
};
struct RdmaPfPlan {
    static constexpr int MAX_SEG = 4;
    RdmaPfSegment seg[MAX_SEG];
    int      n_seg     = 0;
    uint32_t max_lines = 0;   // budget in 128-byte cache lines
    int      ctas      = 0;   // extra prefetch-only CTAs appended to the AllReduce grid
};

// Round 17: Optional fused FITQ2 A8 epilogue for AR#1 -> FFN (eliminates normed_ffn roundtrip & rot_quant_a8 launch!).
struct RdmaFitqA8Out {
    const uint32_t* sign_in      = nullptr; // [D/32]
    uint32_t*       a8_q         = nullptr; // [T, D/4]
    float*          a8_scale     = nullptr; // [T, D/128]
    float*          a8_sum       = nullptr; // [T] (nullable if W1 is not fq5)
    float*          zero_sum_out = nullptr; // [T] (zeroed for W2 fq5 atomicAdd accumulation!)
};

// Fused AllReduce (with optional Shortcut-MoE coalesced moe_latent_o OR piggybacked output-sharded
// extra_update AllGather) + WideResidual Write + Dual Read RMSNorm + optional L2 weight prefetching!
void launch_rdma_fused_allreduce_wide_residual(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,            // [T, 3, D] (updated in-place)
    const __nv_bfloat16* mixer_partial,     // [T, D] local partial to AllReduce
    const __nv_bfloat16* extra_update,      // [T, D] (replicated) or [T, D/world] (if extra_sharded=true)
    __nv_bfloat16* moe_latent_io,           // optional [T, L] local partial to coalesce-AllReduce in-place!
    int L,                                  // moe_latent_dim (0 if moe_latent_io == nullptr)
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3] (nullable -> write-only)
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_normed,             // [T, D]
    const __nv_bfloat16* read2_logit,       // [3] (nullable -> single read)
    const __nv_bfloat16* norm2_weight,      // [D]
    __nv_bfloat16* out2_normed,             // [T, D]
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    const void* pf_ptr = nullptr,
    uint32_t pf_bytes = 0,
    bool extra_sharded = false,
    const RdmaPfPlan* pf_plan = nullptr,
    const float* moe_latent_f32_in = nullptr,
    const RdmaFitqA8Out* fitq_a8_out = nullptr);

// Producer-first split RDMA AllGather for output-sharded MoE pre-AR projections:
//   Step 1 (on high-prio main_stream_): pack [T, L_local BF16 | T, E_local FP32] and ring CX7 doorbell
//   Step 2 (on moe_stream_, overlapped with GDP/SMQA): 1-CTA wait + unpack into full [T, L] & [T, E] and advance ch.seq!
void launch_rdma_post_moe_proj(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* latent_local,      // [T, L_local]
    const float* router_local,              // [T, E_local]
    int T, int L_local, int E_local,
    cudaStream_t stream);

void launch_rdma_wait_unpack_moe_proj(
    const RdmaDevChannel& ch,
    __nv_bfloat16* latent_full,             // [T, world * L_local]
    float* router_full,                     // [T, world * E_local]
    int T, int L_local, int E_local,
    cudaStream_t stream,
    bool use_flat = false);

// Fused MTP post-AR: AR(shared_partial [T, D]) + AG(routed_local [T, D/world]) + add2_rmsnorm(residual, weight -> out)
// Bitwise identical to separate AR + add2_rmsnorm(routed_out, shared_out, residual, weight, out)!
void launch_rdma_ar_ag_add2_rmsnorm(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* shared_partial,    // [T, D]
    const __nv_bfloat16* routed_local,      // [T, D / world]
    __nv_bfloat16* residual,                // [T, D] (updated in-place)
    const __nv_bfloat16* weight,            // [D]
    __nv_bfloat16* out,                     // [T, D]
    int T, int D, float eps,
    cudaStream_t stream,
    const void* pf_ptr = nullptr,
    uint32_t pf_bytes = 0);

// Fused output-sharded AG + RMSNorm (e.g. sharded mtp_linear [T, D/world] -> full mtp_res [T, D] + normed_a [T, D])
void launch_rdma_ag_rmsnorm(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* local_in,          // [T, D / world]
    __nv_bfloat16* out_full,                // [T, D]
    const __nv_bfloat16* weight,            // [D]
    __nv_bfloat16* out_normed,              // [T, D]
    int T, int D, float eps,
    cudaStream_t stream,
    const void* pf_ptr = nullptr,
    uint32_t pf_bytes = 0);

// Round 6: Fused AR + (optional residual add) + RMSNorm + L2PF (eliminates 6 launches & adds L2PF in Flash MTP!)
void launch_rdma_ar_rmsnorm(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in_partial,        // [T, D]
    __nv_bfloat16* residual_io,             // nullable: if non-null, residual_io += AR(in_partial) then RMSNorm
    const __nv_bfloat16* weight,            // [D]
    __nv_bfloat16* out_normed,              // [T, D]
    int T, int D, float eps,
    cudaStream_t stream,
    const void* pf_ptr = nullptr,
    uint32_t pf_bytes = 0);

// --- P4: 2-Hop Distributed T > 0 Stochastic Sampling & Block-Verify Primitives ---

struct alignas(8) RdmaSparsePair {
    int32_t id;
    float   val;
};

struct alignas(8) RdmaVerifySummary {
    double  z_in;
    double  z_out;
    double  best_key;
    int32_t best_id;
    float   single_lgt;
};

// Hop 1: Local 32-tile max/argmax over [T, cols_local] -> 8*T byte full-mesh AR -> global (gmax, gargmax)
// written into tile_max[r * tile_stride + 0] and tile_argmax[r * tile_stride + 0] on ALL ranks!
void launch_rdma_dist_global_max_f32(
    const RdmaDevChannel& ch,
    const float* in_local,                  // [T, cols_local]
    int T, int cols_local,
    float* tile_max,                        // [T * tile_stride]
    int32_t* tile_argmax,                   // [T * tile_stride]
    int tile_stride,                        // >= 32 (e.g. PARALLEL_VERIFY_TILES=64)
    cudaStream_t stream);

// Hop 2 (Draft): Full-mesh AllGather of compacted sparse draft survivors (< 60 KiB single-rail) into
// identical SparseDraftArena (ids, raw f64 logits in probs, counts) on ALL ranks!
void launch_rdma_dist_draft_allgather(
    const RdmaDevChannel& ch,
    const RdmaSparsePair* local_pairs,      // [B_d * max_local_k]
    const int32_t* local_cnts,              // [B_d]
    const int32_t* row_prop_slots,          // [B_d] (-1 for greedy/inactive)
    int B_d, int max_local_k, int sparse_max_k,
    int32_t* arena_ids,                     // [max_props * sparse_max_k]
    double* arena_probs,                    // [max_props * sparse_max_k] (stores raw f64 logit before finalize)
    int32_t* arena_counts,                  // [max_props]
    cudaStream_t stream);

// Hop 2 (Verify): Gather-to-Root of per-rank RdmaVerifySummary[R] + owned sparse draft-support target logits!
void launch_rdma_dist_verify_gather(
    const RdmaDevChannel& ch,
    const RdmaVerifySummary* local_summaries, // [R]
    const RdmaSparsePair* local_pairs,        // [<= max_pairs] (id = (prop_slot << 12) | m, val = logit)
    const int32_t* local_pair_cnt,            // [1]
    const int32_t* single_owner_per_row,      // [R] (owning rank for draft token xi)
    int R, int tile_stride, int sparse_max_k,
    double* out_tile_z_in,                    // [R * tile_stride] (Rank 0; nullable on workers)
    double* out_tile_z_out,                   // [R * tile_stride]
    double* out_tile_best_key,                // [R * tile_stride]
    int32_t* out_tile_best_id,                // [R * tile_stride]
    float* out_single_lgt,                    // [R]
    float* out_target_lgt,                    // [max_props * sparse_max_k]
    cudaStream_t stream,
    int max_pairs = 16384);                   // [AF:AF_PAIR_CAP_FIX] size limit of local_pairs, equal on all ranks

} // namespace nc
