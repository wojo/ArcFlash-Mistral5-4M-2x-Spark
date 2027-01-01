#pragma once
// Sequence-parallel prefill trunk for two ranks (AF_TP2_SEQ_TRUNK). Implementation in src/af/seq_trunk.cu.
//
// The upstream two-rank path all-reduces every mixer and FFN output, then both ranks run the wide residual, the norms, the
// router, routed_down and routed_up on all rows. Here a rank owns every second block of 128 rows (af_seq_part.h):
//   * the wide residual stream is only valid on owned rows, its update is fused with the reduce-scatter
//   * what the next projection needs of the other rows arrives as FITQ A8 (5,824 bytes per row instead of 11,264)
//   * router, top-k, routed_down and decay/beta run on owned rows, an all-gather distributes the results
//   * routed_up runs on this rank's half of the latent columns and is added to the shared expert before the reduction
// The default keeps the tensor-parallel weight split except full decay/beta (160 x 5632 BF16 per GDP layer).
// AF_QP_SMQA additionally keeps the other half of WQ and WO for prefill on the owners of the SMQA rows.
// AF_OWNER_FFN additionally keeps the other half of the shared expert: the owner of a row computes both halves of the FFN
// output of a block with experts, which then needs no reduce-scatter (af_owner_ffn.h). The all-gather of the FFN input goes as well,
// except behind an AF_QP_SMQA mixer, where AF_QP_LOCAL_FFN can remove the last input exchange.

#include "af_owner_ffn.h"
#include "af_seq_plan.h"
#include "af_qp_smqa.h"
#include "nc_rdma.h"
#include "nc_types.h"

#include <cublasLt.h>
#include <functional>
#include <string>
#include <vector>

namespace nc {

// Engine scratch the trunk works in. Nothing is allocated for it: B = max_batch, all sizes are those of allocate_scratchpads.
struct SeqTrunkBufs {
    int            max_batch        = 0;
    __nv_bfloat16* normed_a         = nullptr;   // [B, D]  A8 set of the running stage, or BF16 rows for an SMQA mixer
    __nv_bfloat16* normed_b         = nullptr;   // [B, D]  first half: owned rows of the MoE input, second half: owned rows of the mixer input
    __nv_bfloat16* mixer_out        = nullptr;   // [B, D]
    __nv_bfloat16* routed_out       = nullptr;   // [B/2, D] when seq_slim: owned rows of the mixer input (own_a_)
    __nv_bfloat16* shared_out       = nullptr;   // [B, D], or [shared_out_rows, D] ring buffer when seq_slim
    size_t         shared_out_rows  = 0;         // 0 = max_batch
    __nv_bfloat16* gdp_qkv_gate     = nullptr;   // [B, wqkv_gate.N]
    __nv_bfloat16* gdp_dec_beta     = nullptr;   // [B, w_decay_beta.N]
    __nv_bfloat16* gdp_norm_out     = nullptr;   // [B, gdp_out]  owned decay/beta, top-k ids and weights
    size_t         gdp_norm_out_bytes = 0;
    __nv_bfloat16* smqa_qkv         = nullptr;   // [B, wqkv.N]
    __nv_bfloat16* idx_kw_raw       = nullptr;   // [B, idx_wk_wproj.N]
    float*         router_logits    = nullptr;   // [B, experts]
    int32_t*       topk_ids         = nullptr;   // [B, top_k]
    float*         topk_weights     = nullptr;   // [B, top_k]
    __nv_bfloat16* latent_in        = nullptr;   // [B, L]
    __nv_bfloat16* latent_o         = nullptr;   // [B, L]
    __nv_bfloat16* latent_n         = nullptr;   // [B, L]  owned rows of latent_in
    __nv_bfloat16* moe_inter        = nullptr;   // expert hidden activations, free for weight expansions once the experts are done
    size_t         moe_inter_bytes  = 0;
    float*         moe_accum_f32    = nullptr;
    __nv_bfloat16* moe_x_grouped    = nullptr;
    __nv_bfloat16* moe_o_grouped    = nullptr;
    int32_t*       moe_gather_idx   = nullptr;
    float*         moe_gather_wt    = nullptr;
    __nv_bfloat16* w_dequant        = nullptr;
    size_t         w_dequant_bytes  = 0;
    bool           qp_smqa          = false;
    bool           owner_ffn        = false;
    bool           qp_local_ffn     = false;
    bool           seq_slim         = false;     // AF_ARENA_SEQ_SLIM: owned wide_streams, A8 normed_a, own_a_ in routed_out, block 0 in out_final
    bool           gdp_owner_wo     = false;     // AF_GDP_OWNER_WO: TP2 peer gdp.wo on owned rows, compact 1328 B/row A8 exchange
};

// proj (AF_RDMA_PRIO=2, nullptr = off): the projections of the next mixer leave main. Those of a GDP mixer run on proj, which needs no FITQ2
// workspace and no cuBLAS handle, those of an SMQA mixer need both and run on moe.
struct SeqTrunkStreams { cudaStream_t main = nullptr, moe = nullptr, rdma = nullptr, proj = nullptr; };

// AF_QP_LOCAL_FFN schedules the wide update and local A8 for each stripe.
// The caller records the final event as on the gathered path.
void launch_qp_local_ffn(const SeqStripes& sp, int rank, const DecoderBlockWeights& blk, int D, int S, float forget, float eps,
                         __nv_bfloat16* wide, const __nv_bfloat16* partials, uint32_t* aq, float* asc, float* asum,
                         cudaEvent_t* ready, cudaStream_t stream, bool owned_wide = false);

// AF_GDP_OWNER_WO schedules local wide update + dual owned RMSNorm (own_a_ and optional own_b_) for is_none -> QP_SMQA.
void launch_qp_local_next_smqa(const SeqStripes& sp, int rank, const DecoderBlockWeights& blk, const DecoderBlockWeights& nb,
                               int D, int S, float forget, float eps, __nv_bfloat16* wide, const __nv_bfloat16* partials,
                               __nv_bfloat16* own_a, __nv_bfloat16* own_b, cudaEvent_t* ready, cudaStream_t stream,
                               bool owned_wide = false);

class SeqTrunk {
public:
    // Runs the mixer of block bi on T rows, leaving this rank's part of the sum in `out`. In QP SMQA, normed contains
    // the compact owner rows, and out contains two compact WO results in logical rank order (each SeqPart.n_owned x D).
    // precomputed: the projections of `normed` (gdp_qkv_gate and gdp_dec_beta, or smqa_qkv and idx_kw_raw) are already there.
    using Mixer = std::function<void(int bi, const __nv_bfloat16* normed, int T, __nv_bfloat16* out, bool precomputed)>;
    // Sums a BF16 buffer over both ranks in place.
    using AllReduce = std::function<void(__nv_bfloat16* buf, size_t count, cudaStream_t stream)>;
    // Debug marks: step 0 before all work of block bi, 1 behind the launch of its mixer, 2 after latent_/a_last (QB2/QD2 when seq_slim).
    using Mark = std::function<void(int bi, int step)>;

    SeqTrunk() = default;
    ~SeqTrunk();
    SeqTrunk(const SeqTrunk&) = delete;
    SeqTrunk& operator=(const SeqTrunk&) = delete;

    // Why the trunk cannot run with this model and scratch, or an empty string. Looks at shapes and modes only, so both
    // ranks get the same answer for the same model.
    static std::string refusal(const ModelWeights& w, const SeqTrunkBufs& b, int world);

    // ffn_ahead (AF_SEQ_FFN_AHEAD): shared FFN units of a block with experts that run before the expert latents are waited for, besides the first
    void init(const ModelWeights& w, const SeqTrunkBufs& b, int stripe_pairs, int unit_stripes, int ffn_ahead = 0);
    bool ready() const { return ready_; }
    // Valid from the preceding projection through both WO calls on main.
    uint4* qp_other_wo(int d) const {
        return reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(b_.w_dequant) + slots_.next + QpSmqa::wo_offset(d));
    }

    // All blocks of the model on T >= SEQ_MIN_ROWS rows. On entry `wide` holds the embeddings of all rows and normed_a the
    // mixer input of block 0, both valid on the main stream. On return the main stream waits for everything that was launched.
    // out_final (nullable) receives the final normalised hidden state of all rows.
    void run(const ModelWeights& w, const RdmaDevChannel& ch, const SeqTrunkStreams& st, cublasLtHandle_t lt, int T,
             __nv_bfloat16* wide, __nv_bfloat16* out_final, const Mixer& mixer, const AllReduce& allreduce, const Mark& mark = {});

private:
    SeqTrunkBufs b_{};
    bool         ready_ = false;
    int          stripe_pairs_ = 4, unit_stripes_ = 2, ffn_ahead_ = 0;
    SeqSlots     slots_{0, 0, 0, 0, 0};
    OwnerFfn::Slots own_slots_;
    __nv_bfloat16 *own_a_ = nullptr, *own_b_ = nullptr, *own_db_ = nullptr, *own_latent_ = nullptr;
    int32_t*     own_ids_ = nullptr;
    float*       own_wts_ = nullptr;
    // a_: rows for the FFN complete per stripe, y_: FFN output of a unit, n_: rows for the next mixer complete per stripe
    std::vector<cudaEvent_t> a_, y_, n_;
    cudaEvent_t mixed_ = nullptr, experts_ = nullptr, latent_ = nullptr, db_ = nullptr, db_all_ = nullptr;
    cudaEvent_t short_ = nullptr, short_all_ = nullptr, done_ = nullptr;
    cudaEvent_t expanded_ = nullptr, projected_ = nullptr;   // only with SeqTrunkStreams::proj: weights of the next projection, last stripe done
};

} // namespace nc
