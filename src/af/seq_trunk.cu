// Sequence-parallel prefill trunk for two ranks, see include/af_seq_trunk.h.
//
// Three streams, all launches of a block are enqueued by one host thread:
//   main  mixers and the projections of the next mixer
//   moe   router, top-k and routed_down of owned rows, experts, shared expert, routed_up
//   rdma  every collective, in one order that is the same on both ranks
//
//   block with FFN:
//     moe   [wait short_all_] experts -> experts_                       (GDP: overlaps the mixer. SMQA: waits for mixed_)
//     main  mixer -> mixed_, expand the next projection
//     rdma  [mixed_] reduce mixer_out, wide write, gather A8 rows for the FFN -> a_[stripe]
//     rdma  [experts_] reduce the expert latents -> latent_
//     moe   per unit u: [a_] FFN pair, [latent_] routed_up slice -> y_[u]      (AF_SEQ_FFN_AHEAD: FFN pairs of the next units before latent_)
//     rdma  per unit u: [y_[u]] reduce shared_out, wide write, gather the rows for the next mixer -> n_[stripe]
//     main  per stripe: [n_] next projection; decay/beta of owned rows before the last stripe -> db_ -> rdma -> db_all_
//     moe   [last n_] router, top-k, routed_down for the next block -> short_ -> rdma -> short_all_
//   block without FFN: the reduction of mixer_out feeds the next mixer directly.
//
// AF_OWNER_FFN=1, blocks with experts: the A8 rows for the FFN stay on their owner (behind an AF_QP_SMQA mixer they are still
// gathered, and each unit quantises its own set), the expert latents are reduce-scattered, and per
// unit moe runs FFN pair and routed_up slice of both ranks on the owned rows. The reduction of the unit is then local, only the rows
// for the next mixer travel. Streams, events and the order of the collectives stay as above.
//
// AF_RDMA_PRIO=2 gives a fourth stream, one priority level below main and rdma, and takes the projections away from main:
//     main        expand the next projection -> expanded_; [last n_] decay/beta -> db_
//     proj | moe  [expanded_] per stripe: [n_] next projection -> projected_            (GDP on proj, SMQA on moe)
//     main        [projected_] next mixer
#include "af_seq_trunk.h"
#include "af_shared16.cuh"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace nc {
namespace {

using bf16 = __nv_bfloat16;

bool fitq_rot(const LinearWeight& W) { return W.mode == WeightQuantMode::FITQ2 && W.fitq_rot_out > 1 && W.fitq_sign_in != nullptr; }
bool wide_code(const LinearWeight& W) { return W.fitq_code == FitqCode::FQ5 || W.fitq_code == FitqCode::FQ6; }
bool blocks128(const LinearWeight& W) { return (W.N & 127) == 0 && (W.K & 127) == 0; }
size_t s8_bytes(const LinearWeight& W) { return W.mode == WeightQuantMode::FITQ2 ? static_cast<size_t>(W.N) * static_cast<size_t>(W.K) : 0; }
// Weight that a prefill GEMM can use as INT8 tiles once they are expanded, and that has no resident expansion.
bool expandable(const LinearWeight& W) {
    return W.mode == WeightQuantMode::FITQ2 && W.fitq_optc_shadow == nullptr && W.data != nullptr && wide_code(W) && blocks128(W);
}

// [AF:AF_OWNER_FFN] The other rank's half of a matrix goes through the same kernels as the local one.
bool same_kind(const LinearWeight& a, const LinearWeight& b) {
    return a.N == b.N && a.K == b.K && a.fitq_code == b.fitq_code && a.data != nullptr && a.fitq_s_row != nullptr && fitq_rot(a) && expandable(a);
}
OwnerFfn::Slots plan_owner(const ModelWeights& w) {
    size_t w1 = 0, w2 = 0, up = 0;
    for (const auto& b : w.blocks) {
        if (b.spec.ffn != FfnType::MOE) continue;
        w1 = std::max(w1, s8_bytes(b.moe.shared_w1));
        w2 = std::max(w2, s8_bytes(b.moe.shared_w2));
        up = std::max(up, s8_bytes(b.moe.routed_up_proj) / SEQ_TRUNK_WORLD);
    }
    return OwnerFfn::Slots(w1, w2, up);
}
// [/AF]

SeqSlots plan_slots(const ModelWeights& w) {
    size_t mixer = 0, w2 = 0, up = 0, down = 0, next = 0;
    for (const auto& b : w.blocks) {
        if (b.spec.mixer == MixerType::GDP) {
            mixer = std::max(mixer, s8_bytes(b.gdp.wo));
            if (b.gdp.peer_wo.data != nullptr) mixer = std::max(mixer, SeqSlots::align(s8_bytes(b.gdp.wo)) + s8_bytes(b.gdp.peer_wo));
            next  = std::max(next, s8_bytes(b.gdp.wqkv_gate));
        } else {
            mixer = std::max({mixer, s8_bytes(b.smqa.wo), s8_bytes(b.smqa.idx_wq_b)});
            next  = std::max(next, s8_bytes(b.smqa.wqkv));
            if (b.smqa.qp_wq.data != nullptr) next = std::max(next, QpSmqa::bytes(w.cfg.dim));
        }
        if (b.spec.ffn == FfnType::MOE) {
            w2   = std::max(w2, s8_bytes(b.moe.shared_w2));
            up   = std::max(up, s8_bytes(b.moe.routed_up_proj) / SEQ_TRUNK_WORLD);
            down = std::max(down, s8_bytes(b.moe.routed_down_proj));
        }
    }
    return SeqSlots(mixer, w2, up, down, next);
}

void make_event(cudaEvent_t& e) { NC_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
void record(cudaEvent_t e, cudaStream_t s) { NC_CUDA_CHECK(cudaEventRecord(e, s)); }
void wait(cudaStream_t s, cudaEvent_t e) { NC_CUDA_CHECK(cudaStreamWaitEvent(s, e, 0)); }

// Same switch as the upstream overlap path: persistent CTAs of the expert reduction on the RDMA stream, 0 = inside the experts.
int reduce_grid() {
    static const int v = []() {
        const char* e = std::getenv("NC_FITQ2_OVERLAP_RED_SH");
        const int n = e ? std::atoi(e) : 8;
        return n <= 0 ? 0 : (n == 1 ? 16 : std::max(4, std::min(48, n)));
    }();
    return v;
}

} // namespace

void launch_qp_local_ffn(const SeqStripes& sp, int rank, const DecoderBlockWeights& blk, int D, int S, float forget, float eps,
                         __nv_bfloat16* wide, const __nv_bfloat16* partials, uint32_t* aq, float* asc, float* asum,
                         cudaEvent_t* ready, cudaStream_t stream, bool owned_wide)
{
    const size_t d = static_cast<size_t>(D);
    const bf16* p1 = partials + QpSmqa::partial(SeqPart(sp.T, SEQ_TRUNK_WORLD).n_owned, 1, D);
    for (int s = 0; s < sp.n_stripes(); ++s) {
        const size_t r = sp.stripe_base(s), o = r / SEQ_TRUNK_WORLD;
        const size_t a = OwnerFfn::stripe_a8_row(sp, s);
        launch_qp_local_ffn_stripe(rank, wide + (owned_wide ? o : r) * S * d, partials + o * d, p1 + o * d,
            blk.attn_res.write_logit, blk.attn_res.retention_logit, forget, blk.ffn_res.read_logit, blk.ffn_norm,
            blk.moe.shared_w1.fitq_sign_in, aq + a * (d >> 2), asc + a * (d >> 7), asum + a,
            sp.stripe_rows(s), D, S, eps, stream, owned_wide);
        if (s + 1 < sp.n_stripes()) record(ready[s], stream);
    }
}

void launch_qp_local_next_smqa(const SeqStripes& sp, int rank, const DecoderBlockWeights& blk, const DecoderBlockWeights& nb,
                               int D, int S, float forget, float eps, __nv_bfloat16* wide, const __nv_bfloat16* partials,
                               __nv_bfloat16* own_a, __nv_bfloat16* own_b, cudaEvent_t* ready, cudaStream_t stream,
                               bool owned_wide)
{
    const size_t d = static_cast<size_t>(D);
    const bf16* p1 = partials + QpSmqa::partial(SeqPart(sp.T, SEQ_TRUNK_WORLD).n_owned, 1, D);
    const bool two = (nb.spec.ffn == FfnType::MOE);
    const bf16* r2 = two ? nb.moe.shortcut_read_logit : nullptr;
    const bf16* n2 = two ? nb.moe.shortcut_norm : nullptr;
    for (int s = 0; s < sp.n_stripes(); ++s) {
        const size_t r = sp.stripe_base(s), o = r / SEQ_TRUNK_WORLD;
        launch_qp_local_next_smqa_stripe(rank, wide + (owned_wide ? o : r) * S * d, partials + o * d, p1 + o * d,
            blk.attn_res.write_logit, blk.attn_res.retention_logit, forget, nb.attn_res.read_logit, nb.attn_norm,
            own_a + o * d, r2, n2, two ? (own_b + o * d) : nullptr,
            sp.stripe_rows(s), D, S, eps, stream, owned_wide);
        record(ready[s], stream);
    }
}

SeqTrunk::~SeqTrunk() {
    for (auto* v : {&a_, &y_, &n_}) for (cudaEvent_t e : *v) cudaEventDestroy(e);
    for (cudaEvent_t e : {mixed_, experts_, latent_, db_, db_all_, short_, short_all_, done_, expanded_, projected_}) if (e != nullptr) cudaEventDestroy(e);
}

std::string SeqTrunk::refusal(const ModelWeights& w, const SeqTrunkBufs& b, int world) {
    const auto& c = w.cfg;
    const int D = c.dim, L = c.moe_latent_dim, n = static_cast<int>(w.blocks.size());
    if (world != SEQ_TRUNK_WORLD) return "it runs on two ranks only";
    if (const std::string r = seq_batch_refusal(b.max_batch, true); !r.empty()) return r;
    if (n == 0 || (D & 127) != 0 || D > 6144 || c.num_residual_streams != 3) return "unsupported model width";
    if (b.qp_smqa && (D != 5632 || c.attn_n_heads != QpSmqa::heads || c.attn_head_dim != QpSmqa::head_dim ||
                      c.attn_n_kv_heads != 1 || c.dsa_head_dim != QpSmqa::index_dim || c.dsa_topk != QpSmqa::topk ||
                      (c.dsa_n_heads != 8 && c.dsa_n_heads != 4) || !b.smqa_qkv || !b.idx_kw_raw || !b.mixer_out)) {
        return "AF_QP_SMQA requires 32 query heads, one KV head, a 2048-key indexer and Flash scratch";
    }
    if (L % (SEQ_TRUNK_WORLD * 128) != 0) return "the latent dimension does not split into blocks of 128";
    if (b.normed_a == nullptr || b.normed_b == nullptr || b.gdp_norm_out == nullptr || b.latent_n == nullptr || b.moe_inter == nullptr ||
        b.moe_x_grouped == nullptr || b.moe_o_grouped == nullptr || (fitq_moe_wave_accum() && b.moe_accum_f32 == nullptr) || b.w_dequant == nullptr) return "engine scratch is missing";
    if (b.seq_slim && (!b.qp_smqa || b.routed_out == nullptr))
        return "AF_ARENA_SEQ_SLIM requires AF_QP_SMQA and routed_out scratch";
    for (int i = 0; i < n; ++i) {
        const auto& k = w.blocks[i];
        const std::string at = " (block " + std::to_string(i) + ")";
        if (k.spec.mixer == MixerType::GDP) {
            const auto& g = k.gdp;
            if (!fitq_rot(g.wqkv_gate)) return "wqkv_gate is not FITQ2" + at;
            // The fused gated norm of this wo leaves gdp_norm_out unused, the trunk keeps owned rows there.
            if (!fitq_rot(g.wo) || c.gdp_v_head_dim != 64 || g.wo.K != c.local_gdp_heads(world) * 64) return "gdp.wo is not FITQ2 with 64 wide heads" + at;
            if (b.gdp_owner_wo && (D != 5632 || g.wo.K != 1280 || !same_kind(g.peer_wo, g.wo)))
                return "AF_GDP_OWNER_WO: peer gdp.wo is missing or of unsupported shape" + at;
            if (i > 0 && (g.w_decay_beta_full.data == nullptr || g.w_decay_beta_full.mode != WeightQuantMode::BF16 ||
                          g.w_decay_beta_full.N != SEQ_TRUNK_WORLD * g.w_decay_beta.N)) return "the full decay/beta matrix is not loaded" + at;
        } else {
            if (i == 0 || w.blocks[i - 1].spec.ffn != FfnType::NONE) return "an SMQA block does not follow a block without FFN" + at;
            if (!fitq_rot(k.smqa.wqkv) || k.smqa.idx_wk_wproj.mode != WeightQuantMode::BF16) return "wqkv is not FITQ2 or idx_wk is not BF16" + at;
            if (b.qp_smqa) {
                const auto& q = k.smqa;
                auto fits = [](const LinearWeight& x, int rows, int cols) {
                    return x.N == rows && x.K == cols && fitq_rot(x) && wide_code(x) &&
                           (x.data || x.fitq_optc_shadow) && x.fitq_s_row && x.fitq_sign_out;
                };
                if (k.spec.ffn != FfnType::MOE || w.blocks[i - 1].spec.mixer != MixerType::GDP ||
                    !fits(q.wqkv, QpSmqa::qkv, D) || !fits(q.qp_wq, QpSmqa::q, D) ||
                    !fits(q.wo, D, QpSmqa::q) || !fits(q.qp_wo, D, QpSmqa::q) ||
                    !fits(q.idx_wq_b, c.dsa_q_dim(), D) || !q.idx_wk_wproj.data ||
                    q.idx_wk_wproj.N != c.dsa_kw_dim() || q.idx_wk_wproj.K != D ||
                    !q.idx_k_norm_w || !q.idx_k_norm_b || !q.idx_q_norm_w || !q.idx_q_norm_b) {
                    return "unsupported AF_QP_SMQA projections or block layout" + at;
                }
            }
        }
        if (k.spec.ffn == FfnType::MOE) {
            const auto& m = k.moe;
            if (i == 0 || i == n - 1) return "the first or the last block has experts" + at;
            if (!m.experts.is_fitq2 || !fitq_rot(m.shared_w1) || !fitq_rot(m.shared_w2) || !fitq_rot(m.routed_up_proj)) return "experts, shared expert or routed_up are not FITQ2" + at;
            if (!wide_code(m.routed_up_proj) || !blocks128(m.routed_up_proj)) return "routed_up cannot be split by columns" + at;
            if (m.shortcut_read_logit == nullptr || m.shortcut_norm == nullptr) return "the expert input has no reader of its own" + at;
            if (b.owner_ffn && (!same_kind(m.peer_w1, m.shared_w1) || !same_kind(m.peer_w2, m.shared_w2))) return "AF_OWNER_FFN: the other half of the shared expert is missing or of another kind" + at;
        } else if (k.spec.ffn == FfnType::DENSE) {
            if (!fitq_rot(k.dense_ffn.w1) || !fitq_rot(k.dense_ffn.w2)) return "the dense FFN is not FITQ2" + at;
        }
    }
    const SeqSlots slots = plan_slots(w);
    if (slots.end > b.w_dequant_bytes) return "the weight expansions do not fit into the dequant scratch";
    if (b.qp_smqa && slots.next + QpSmqa::bytes(D) > b.w_dequant_bytes)
        return "AF_QP_SMQA projections do not fit in scratch";
    if (b.owner_ffn && plan_owner(w).end > b.moe_inter_bytes)
        return "AF_OWNER_FFN needs " + std::to_string(plan_owner(w).end) + " bytes of expert scratch for the weight expansions, raise MAX_BATCH";
    const size_t own = static_cast<size_t>(b.max_batch / SEQ_TRUNK_WORLD);
    if (own * (static_cast<size_t>(c.gdp_n_v_heads * (1 + c.gdp_num_householder)) * 2 + static_cast<size_t>(c.moe_top_k) * 8) > b.gdp_norm_out_bytes)
        return "gdp_norm_out is too small for the owned rows";
    return "";
}

void SeqTrunk::init(const ModelWeights& w, const SeqTrunkBufs& b, int stripe_pairs, int unit_stripes, int ffn_ahead) {
    b_ = b;
    stripe_pairs_ = std::max(1, stripe_pairs);
    unit_stripes_ = std::max(1, unit_stripes);
    ffn_ahead_    = std::max(0, ffn_ahead);
    slots_ = plan_slots(w);
    if (b.owner_ffn) own_slots_ = plan_owner(w);

    // A rank owns at most max_batch / 2 rows: max_batch is a multiple of the 256 row macro (seq_batch_refusal).
    const size_t own = static_cast<size_t>(b.max_batch / SEQ_TRUNK_WORLD), D = static_cast<size_t>(w.cfg.dim);
    own_b_      = b.normed_b;
    own_a_      = b.seq_slim ? b.routed_out : (b.normed_b + own * D);
    own_latent_ = b.latent_n;
    own_db_     = b.gdp_norm_out;
    own_ids_    = reinterpret_cast<int32_t*>(own_db_ + own * static_cast<size_t>(w.cfg.gdp_n_v_heads * (1 + w.cfg.gdp_num_householder)));
    own_wts_    = reinterpret_cast<float*>(own_ids_ + own * static_cast<size_t>(w.cfg.moe_top_k));

    const SeqStripes most(b.max_batch, stripe_pairs_, unit_stripes_);
    a_.assign(static_cast<size_t>(most.n_stripes()), nullptr);
    n_.assign(static_cast<size_t>(most.n_stripes()), nullptr);
    y_.assign(static_cast<size_t>(most.n_units()), nullptr);
    for (auto* v : {&a_, &y_, &n_}) for (cudaEvent_t& e : *v) make_event(e);
    for (cudaEvent_t* e : {&mixed_, &experts_, &latent_, &db_, &db_all_, &short_, &short_all_, &done_}) make_event(*e);
    ready_ = true;
}

void SeqTrunk::run(const ModelWeights& w, const RdmaDevChannel& ch, const SeqTrunkStreams& st, cublasLtHandle_t lt, int T,
                   __nv_bfloat16* wide, __nv_bfloat16* out_final, const Mixer& mixer, const AllReduce& allreduce, const Mark& mark)
{
    const auto& cfg = w.cfg;
    if (!ready_ || T <= 0 || T > b_.max_batch || ch.world != SEQ_TRUNK_WORLD) throw std::runtime_error("[seq_trunk] called without init, with a bad row count or world size");
    const int    D = cfg.dim, S = cfg.num_residual_streams, L = cfg.moe_latent_dim, top_k = cfg.moe_top_k;
    const int    n_blocks = static_cast<int>(w.blocks.size());
    const int    n_owned  = SeqPart(T, SEQ_TRUNK_WORLD).n_owned;
    const float  eps = cfg.norm_eps, forget = cfg.wide_max_forget;
    const size_t d = static_cast<size_t>(D);
    const SeqStripes sp(T, stripe_pairs_, unit_stripes_);
    const int    last_stripe = sp.n_stripes() - 1;

    // One A8 set for all rows of the chunk: codes, block scales, row sums.
    uint32_t* aq   = reinterpret_cast<uint32_t*>(b_.normed_a);
    float*    asc  = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(b_.normed_a) + static_cast<size_t>(b_.max_batch) * d);
    float*    asum = asc + static_cast<size_t>(b_.max_batch) * (d >> 7);
    uint8_t*  dq   = reinterpret_cast<uint8_t*>(b_.w_dequant);
    auto slot = [&](size_t off) { return reinterpret_cast<uint4*>(dq + off); };
    const bool apart = st.proj != nullptr;   // [AF:AF_RDMA_PRIO] 2: projections off the main stream
    if (apart && projected_ == nullptr) for (cudaEvent_t* e : {&expanded_, &projected_}) make_event(*e);

    // Copy of W with a transient expansion attached. Unchanged when W has a resident one or cannot be expanded.
    auto expanded = [&](const LinearWeight& W, uint4* dst, cudaStream_t s) {
        LinearWeight x = W;
        if (dst != nullptr && expandable(W)) { launch_fitq_expand_optc_s8(W, dst, s); x.fitq_optc_shadow = dst; }
        return x;
    };

    // Reduces rows [r0, r0 + rows) of `partial` (already pointing at row r0) into the wide stream and prepares the inputs of block nb (nullptr: final norm).
    // Event s of `ev` fires when the rows of stripe s are complete on this rank.
    const bool owned_wide = b_.seq_slim;
    auto reduce_for_next = [&](const bf16* in, const WideResidualParams& res, const DecoderBlockWeights* nb, int r0, int rows, cudaEvent_t* ev, int n_ev) {
        const size_t r = static_cast<size_t>(r0), o = r / SEQ_TRUNK_WORLD;
        bf16* wd = wide + (owned_wide ? o : r) * static_cast<size_t>(S) * d;
        const bool  two = nb != nullptr && nb->spec.ffn == FfnType::MOE;
        const bf16* r2 = two ? nb->moe.shortcut_read_logit : nullptr;
        const bf16* n2 = two ? nb->moe.shortcut_norm : nullptr;
        bf16*       o2 = two ? own_b_ + o * d : nullptr;
        if (nb != nullptr && nb->spec.mixer == MixerType::GDP) {
            launch_rdma_allreduce_bf16_rs_ag_wide_a8(
                ch, wd, in, res.write_logit, res.retention_logit, forget, nb->attn_res.read_logit, nb->attn_norm, nb->gdp.wqkv_gate.fitq_sign_in,
                aq + r * (d >> 2), asc + r * (d >> 7), asum + r, own_a_ + o * d, r2, n2, o2,
                rows, D, S, eps, st.rdma, 0, nullptr, stripe_pairs_, ev, n_ev - 1, owned_wide);
        } else if (nb != nullptr && b_.qp_smqa) {
            // Keep both normalizations on the owner. Only packed KV/index
            // rows are exchanged by this mixer, after history is ready.
            launch_rdma_reducescatter_bf16_wide_owned(
                ch, wd, in, res.write_logit, res.retention_logit, forget, nb->attn_res.read_logit, nb->attn_norm, own_a_ + o * d,
                rows, D, S, eps, st.rdma, r2, n2, o2, QpSmqa::stripe_macros(stripe_pairs_), ev, n_ev - 1, nullptr, owned_wide);
        } else if (nb != nullptr) {
            launch_rdma_allreduce_bf16_rs_ag_wide(
                ch, wd, in, res.write_logit, res.retention_logit, forget, nb->attn_res.read_logit, nb->attn_norm, b_.normed_a + r * d, r2, n2, o2,
                rows, D, S, eps, st.rdma, 0, nullptr, nullptr, stripe_pairs_, ev, n_ev - 1, owned_wide);
        } else if (out_final != nullptr) {
            launch_rdma_allreduce_bf16_rs_ag_wide(
                ch, wd, in, res.write_logit, res.retention_logit, forget, w.wide_readout_logit, w.final_norm, out_final + r * d, nullptr, nullptr, nullptr,
                rows, D, S, eps, st.rdma, 0, nullptr, nullptr, stripe_pairs_, ev, n_ev - 1, owned_wide);
        }   // else: nobody reads the wide stream after the last block
        record(ev[n_ev - 1], st.rdma);   // the last stripe ends with the rows of this call, not at a multiple of the stripe length
    };

    auto launch_experts = [&](const MoeLayerWeights& m) -> bool {
        bool deferred = false;
        launch_moe_mxfp4_latent(
            b_.latent_in, b_.topk_ids, b_.topk_weights, m.experts, b_.moe_inter, b_.moe_accum_f32, b_.latent_o, T, cfg.clamp_scale, st.moe,
            b_.w_dequant, b_.w_dequant_bytes, b_.moe_x_grouped, b_.moe_o_grouped, b_.moe_gather_idx, b_.moe_gather_wt,
            /*skip_f32_to_bf16=*/false, (reduce_grid() > 0 && !fitq_moe_wave_accum()) ? &deferred : nullptr);
        record(experts_, st.moe);
        return deferred;
    };

    // Router, top-k and routed_down of the owned rows, then every rank gets all rows.
    auto launch_shortcut = [&](const MoeLayerWeights& m) {
        LinearWeight gate;
        gate.data = m.gate_weight; gate.scale = nullptr; gate.N = cfg.moe_num_experts; gate.K = D; gate.mode = WeightQuantMode::BF16;
        launch_linear_f32_out(own_b_, gate, b_.router_logits, n_owned, st.moe);
        launch_sigmoid_bias_topk(b_.router_logits, m.router_biases, own_ids_, own_wts_, n_owned, cfg.moe_num_experts, top_k,
                                 cfg.moe_routed_scale, st.moe, cfg.moe_router_bias_logit);
        if (m.routed_down_proj.mode == WeightQuantMode::FITQ2) {
            const LinearWeight down = expanded(m.routed_down_proj, slot(slots_.down), st.moe);
            launch_fitq_linear_preexpanded(own_b_, down, down.fitq_optc_shadow, own_latent_, n_owned, false, st.moe);
        } else {
            launch_linear(lt, own_b_, m.routed_down_proj, own_latent_, nullptr, 0, n_owned, false, st.moe);
        }
        record(short_, st.moe);
    };
    auto gather_shortcut = [&] {
        wait(st.rdma, short_);
        launch_rdma_shortcut_allgather(ch, own_latent_, own_ids_, own_wts_, b_.latent_in, b_.topk_ids, b_.topk_weights, T, L, top_k, st.rdma);
        record(short_all_, st.rdma);
    };

    bool precomputed = false;
    for (int bi = 0; bi < n_blocks; ++bi) {
        const DecoderBlockWeights& blk = w.blocks[bi];
        const DecoderBlockWeights* nb  = (bi + 1 < n_blocks) ? &w.blocks[bi + 1] : nullptr;
        const bool is_moe = blk.spec.ffn == FfnType::MOE, is_none = blk.spec.ffn == FfnType::NONE;
        const bool smqa   = blk.spec.mixer != MixerType::GDP;
        const bool qp = smqa && b_.qp_smqa;
        const bool gdp_owo = !smqa && b_.gdp_owner_wo;
        const bool owner = is_moe && b_.owner_ffn;   // [AF:AF_OWNER_FFN]
        const bool local_ffn = (qp && owner && b_.qp_local_ffn) || (gdp_owo && owner);
        bool deferred = false;

        if (mark) mark(bi, 0);
        if (is_moe && !qp) {
            wait(st.moe, short_all_);
            if (!smqa) deferred = launch_experts(blk.moe);
        }
        const bf16* mixer_in = (bi == 0 && b_.seq_slim) ? out_final : (qp ? own_a_ : b_.normed_a);
        mixer(bi, mixer_in, T, b_.mixer_out, precomputed);
        record(mixed_, st.main);
        if (mark) mark(bi, 1);
        if (is_moe && smqa) {   // the scratch of the SMQA mixer lies inside moe_inter
            if (qp) {
                // KV/index comes first on RDMA. Its completion event lets main
                // score while the shortcut travels. Wait on the freshly recorded
                // shortcut event before experts can consume the gathered rows.
                gather_shortcut();
                wait(st.moe, short_all_);
            }
            wait(st.moe, mixed_);
            deferred = launch_experts(blk.moe);
        }
        const LinearWeight* proj = nb == nullptr ? nullptr : (nb->spec.mixer == MixerType::GDP ? &nb->gdp.wqkv_gate : &nb->smqa.wqkv);
        LinearWeight next_proj;
        if (proj != nullptr) next_proj = expanded(*proj, slot(slots_.next), st.main);
        if (proj != nullptr && apart) record(expanded_, st.main);

        wait(st.rdma, mixed_);
        if (is_none) {
            if (gdp_owo && nb != nullptr && nb->spec.mixer == MixerType::SPARSE_MQA && b_.qp_smqa) {
                launch_qp_local_next_smqa(sp, ch.rank, blk, *nb, D, S, forget, eps, wide, b_.mixer_out,
                                          own_a_, own_b_, n_.data(), st.rdma, owned_wide);
            } else {
                reduce_for_next(b_.mixer_out, blk.attn_res, nb, 0, T, n_.data(), sp.n_stripes());
            }
        } else {
            LinearWeight w1 = is_moe ? blk.moe.shared_w1 : blk.dense_ffn.w1;
            LinearWeight w2 = is_moe ? blk.moe.shared_w2 : blk.dense_ffn.w2;
            if (local_ffn) {
                // No other rank reads these rows. Write the A8 input once into its unit
                // and signal the same stripes as the gather, before waiting for experts.
                launch_qp_local_ffn(sp, ch.rank, blk, D, S, forget, eps, wide, b_.mixer_out, aq, asc, asum, a_.data(), st.rdma, owned_wide);
            } else if (qp || gdp_owo) {
                // [AF:AF_OWNER_FFN] also keeps the BF16 rows, from which each unit quantises its own set
                launch_rdma_wide_local_ag_a8(
                    ch, wide, b_.mixer_out, blk.attn_res.write_logit, blk.attn_res.retention_logit, forget, blk.ffn_res.read_logit, blk.ffn_norm, w1.fitq_sign_in,
                    aq, asc, asum, owner ? own_b_ : nullptr, nullptr, nullptr, nullptr, T, D, S, eps, st.rdma, 0, nullptr,
                    QpSmqa::stripe_macros(stripe_pairs_), a_.data(), last_stripe, nullptr, b_.mixer_out + QpSmqa::partial(n_owned, 1, D),
                    /*round_pair=*/true, /*pair_as_reduce=*/false, owned_wide);
            } else if (owner) {   // [AF:AF_OWNER_FFN]
                const RdmaA8Owned rows{w1.fitq_sign_in, aq, asc, asum, sp.per_unit * sp.stripe, sp.n_units()};
                launch_rdma_reducescatter_bf16_wide_owned(
                    ch, wide, b_.mixer_out, blk.attn_res.write_logit, blk.attn_res.retention_logit, forget, blk.ffn_res.read_logit, blk.ffn_norm, nullptr,
                    T, D, S, eps, st.rdma, nullptr, nullptr, nullptr, QpSmqa::stripe_macros(stripe_pairs_), a_.data(), last_stripe, &rows, owned_wide);
            } else {
                launch_rdma_allreduce_bf16_rs_ag_wide_a8(
                    ch, wide, b_.mixer_out, blk.attn_res.write_logit, blk.attn_res.retention_logit, forget, blk.ffn_res.read_logit, blk.ffn_norm, w1.fitq_sign_in,
                    aq, asc, asum, nullptr, nullptr, nullptr, nullptr, T, D, S, eps, st.rdma, 0, nullptr, stripe_pairs_, a_.data(), last_stripe, owned_wide);
            }
            record(a_[static_cast<size_t>(last_stripe)], st.rdma);
            if (is_moe) {
                wait(st.rdma, experts_);
                if (deferred) {
                    launch_moe_fitq2_reduce_og10(b_.moe_o_grouped, reinterpret_cast<const int32_t*>(b_.moe_x_grouped), b_.topk_ids, blk.moe.experts,
                                                 b_.latent_o, T, reduce_grid(), st.rdma);
                }
                if (owner) launch_rdma_reducescatter_bf16_rows(ch, b_.latent_o, own_latent_, T, L, st.rdma);   // [AF:AF_OWNER_FFN] free since the gather of this block
                else       allreduce(b_.latent_o, static_cast<size_t>(T) * static_cast<size_t>(L), st.rdma);
                record(latent_, st.rdma);
            }
            // [AF:AF_ARENA_SEQ_SLIM] mixer_out (and moe_o_grouped/moe_latent_in for MoE) are dead on st.rdma after this point, before gdp_qkv_gate is written.
            if (b_.seq_slim && nb != nullptr && mark) mark(bi, 2);

            // The mixer has read its own expansion at offset 0 by now, so the FFN may use that range.
            wait(st.moe, mixed_);
            const uint4* up_slice = nullptr;
            const int half = L / SEQ_TRUNK_WORLD, other = 1 - ch.rank;
            LinearWeight peer1, peer2;   // [AF:AF_OWNER_FFN]
            const uint4* peer_up = nullptr;
            if (is_moe) {
                w2 = expanded(w2, slot(slots_.w2), st.moe);
                launch_fitq_expand_optc_s8_kslice(blk.moe.routed_up_proj, slot(slots_.up), ch.rank * (L / SEQ_TRUNK_WORLD), L / SEQ_TRUNK_WORLD, st.moe);
                up_slice = slot(slots_.up);
                if (s8_bytes(w1) <= b_.moe_inter_bytes) w1 = expanded(w1, reinterpret_cast<uint4*>(b_.moe_inter), st.moe);
                if (owner) {   // [AF:AF_OWNER_FFN]
                    auto at = [&](size_t off) { return reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(b_.moe_inter) + off); };
                    peer1 = expanded(blk.moe.peer_w1, at(own_slots_.peer_w1), st.moe);
                    peer2 = expanded(blk.moe.peer_w2, at(own_slots_.peer_w2), st.moe);
                    launch_fitq_expand_optc_s8_kslice(blk.moe.routed_up_proj, at(own_slots_.peer_up), other * half, half, st.moe);
                    peer_up = at(own_slots_.peer_up);
                }   // [/AF]
            } else {
                // Without a next mixer the whole dequant scratch is free. moe_inter may hold out_final then, so it is not used.
                uint8_t* base = nb == nullptr ? dq : reinterpret_cast<uint8_t*>(b_.moe_inter);
                const size_t cap = nb == nullptr ? b_.w_dequant_bytes : b_.moe_inter_bytes, need1 = SeqSlots::align(s8_bytes(w1));
                const size_t off2 = expandable(w1) && need1 <= cap ? need1 : 0;
                if (need1 <= cap) w1 = expanded(w1, reinterpret_cast<uint4*>(base), st.moe);
                if (off2 + s8_bytes(w2) <= cap) w2 = expanded(w2, reinterpret_cast<uint4*>(base + off2), st.moe);
            }

            // [AF:AF_SEQ_FFN_AHEAD] The FFN of a unit needs its own rows (a_) and nothing of the experts, so the first units run while the latents
            // are still on their way: F0 F1 [latent_] U0 U1 F2 U2 ... with 1. A unit is only touched by its own FFN, routed_up and reduction.
            const int ahead = is_moe ? std::min(ffn_ahead_, sp.n_units() - 1) : 0;
            // [AF:AF_ARENA_SEQ_SLIM] When shared_out holds fewer than max_batch rows, ring-buffer it in unit-sized slots.
            const int cap_shared = b_.shared_out_rows > 0 ? static_cast<int>(b_.shared_out_rows) : b_.max_batch;
            const bool ring_shared = cap_shared < b_.max_batch;
            const int slot_rows = ring_shared ? seq_shared_slot_rows(b_.max_batch, stripe_pairs_, unit_stripes_) : b_.max_batch;
            const int n_slots = ring_shared ? std::max(1, cap_shared / slot_rows) : 1;
            auto unit_y = [&](int u) -> bf16* {
                return ring_shared ? (b_.shared_out + static_cast<size_t>(u % n_slots) * static_cast<size_t>(slot_rows) * d)
                                   : (b_.shared_out + static_cast<size_t>(sp.unit_base(u)) * d);
            };
            // [AF:AF_OWNER_FFN] Rows [r0, r0 + rows) of the chunk, as the rows this rank owns of them: `own` counts them from owned row
            // r0 / 2 on. partial(k, u) is what rank k would have added to the reduce-scatter.
            auto partial = [&](int k, int u) -> bf16* {
                if (ring_shared) {
                    const size_t base = static_cast<size_t>(u % n_slots) * static_cast<size_t>(slot_rows) +
                                        static_cast<size_t>(k) * static_cast<size_t>(slot_rows / SEQ_TRUNK_WORLD);
                    return b_.shared_out + base * d;
                }
                return b_.shared_out + OwnerFfn::partial(b_.max_batch, k, D) + static_cast<size_t>(sp.unit_base(u) / SEQ_TRUNK_WORLD) * d;
            };
            auto owner_ffn = [&](int u, int r0, int rows) {
                const int own = SeqPart(rows, SEQ_TRUNK_WORLD).n_valid(ch.rank);
                const size_t f = static_cast<size_t>(r0);
                uint32_t* q = aq + f * (d >> 2);
                float *sc = asc + f * (d >> 7), *su = asum + f;
                if (qp && !local_ffn) launch_fitq_a8_rows(own_b_ + f / SEQ_TRUNK_WORLD * d, w1, q, sc, su, own, st.moe);
                launch_fitq_ffn_pair_a8_prefill(q, sc, su, w1, w2, partial(ch.rank, u), own, cfg.clamp_scale, st.moe);
                launch_fitq_ffn_pair_a8_prefill(q, sc, su, peer1, peer2, partial(other, u), own, cfg.clamp_scale, st.moe);
            };
            auto owner_up = [&](int u, int r0, int rows) {
                const int own = SeqPart(rows, SEQ_TRUNK_WORLD).n_valid(ch.rank);
                const bf16* x = own_latent_ + static_cast<size_t>(r0 / SEQ_TRUNK_WORLD) * static_cast<size_t>(L);
                for (int k : {ch.rank, other}) {
                    launch_fitq_rmsnorm_linear_kslice_accum(x, blk.moe.routed_norm, eps, blk.moe.routed_up_proj, k == ch.rank ? up_slice : peer_up,
                                                            partial(k, u), own, k * half, half, st.moe, /*accumulate_y=*/true);
                }
            };
            auto owner_reduce = [&](const WideResidualParams& res, const DecoderBlockWeights& next, int u, int r0, int rows, cudaEvent_t* ev, int n_ev) {
                const size_t r = static_cast<size_t>(r0), o = r / SEQ_TRUNK_WORLD;
                const bool two = next.spec.ffn == FfnType::MOE;
                launch_rdma_wide_local_ag_a8(
                    ch, wide + (owned_wide ? o : r) * static_cast<size_t>(S) * d, partial(0, u), res.write_logit, res.retention_logit, forget, next.attn_res.read_logit, next.attn_norm,
                    next.gdp.wqkv_gate.fitq_sign_in, aq + r * (d >> 2), asc + r * (d >> 7), asum + r, own_a_ + o * d, two ? next.moe.shortcut_read_logit : nullptr,
                    two ? next.moe.shortcut_norm : nullptr, two ? own_b_ + o * d : nullptr, rows, D, S, eps, st.rdma, 0, nullptr,
                    QpSmqa::stripe_macros(stripe_pairs_), ev, n_ev - 1, nullptr, partial(1, u), /*round_pair=*/false, /*pair_as_reduce=*/true, owned_wide);
                record(ev[n_ev - 1], st.rdma);
            };
            // [/AF]
            int       next_ffn = 0;   // units below this one have their FFN launched
            for (int u = 0; u < sp.n_units(); ++u) {
                const int    r0 = sp.unit_base(u), rows = sp.unit_rows(u), s0 = sp.unit_stripe0(u), ns = sp.unit_n_stripes(u);
                const size_t r = static_cast<size_t>(r0);
                bf16* y = unit_y(u);
                bool joined = false;
                for (; next_ffn <= std::max(u, ahead); ++next_ffn) {
                    const size_t f = static_cast<size_t>(sp.unit_base(next_ffn));
                    wait(st.moe, a_[static_cast<size_t>(sp.unit_stripe0(next_ffn) + sp.unit_n_stripes(next_ffn) - 1)]);
                    if (ring_shared && next_ffn >= n_slots) {
                        const int prev = next_ffn - n_slots;
                        wait(st.moe, n_[static_cast<size_t>(sp.unit_stripe0(prev) + sp.unit_n_stripes(prev) - 1)]);
                    }
                    if (owner) { owner_ffn(next_ffn, sp.unit_base(next_ffn), sp.unit_rows(next_ffn)); continue; }   // [AF:AF_OWNER_FFN]
                    // Leave the entire run-ahead group independent of latent_.
                    // A joined first unit waits after W1 and before the routed RMSNorm.
                    if (is_moe && next_ffn == u && (ahead == 0 || u > ahead)) {
                        const int slice = L / SEQ_TRUNK_WORLD;
                        joined = af_shared16_prefill(aq + f * (d >> 2), asc + f * (d >> 7), asum + f,
                            w1, w2, y, rows, cfg.clamp_scale, st.moe,
                            {b_.latent_o + f * size_t(L), blk.moe.routed_norm, eps, blk.moe.routed_up_proj,
                             up_slice, ch.rank * slice, slice, u == 0 ? latent_ : nullptr});
                        if (joined) continue;
                    }
                    launch_fitq_ffn_pair_a8_prefill(aq + f * (d >> 2), asc + f * (d >> 7), asum + f, w1, w2, unit_y(next_ffn), sp.unit_rows(next_ffn), cfg.clamp_scale, st.moe);
                }
                if (is_moe && !joined) {
                    if (u == 0) wait(st.moe, latent_);
                    if (owner) owner_up(u, r0, rows); else   // [AF:AF_OWNER_FFN]
                    launch_fitq_rmsnorm_linear_kslice_accum(b_.latent_o + r * static_cast<size_t>(L), blk.moe.routed_norm, eps, blk.moe.routed_up_proj, up_slice,
                                                            y, rows, ch.rank * (L / SEQ_TRUNK_WORLD), L / SEQ_TRUNK_WORLD, st.moe, /*accumulate_y=*/true);
                }
                record(y_[static_cast<size_t>(u)], st.moe);
                wait(st.rdma, y_[static_cast<size_t>(u)]);
                // Overwrites the A8 rows of this unit only, which the FFN pair above was the last to read.
                if (owner) owner_reduce(blk.ffn_res, *nb, u, r0, rows, n_.data() + s0, ns); else   // [AF:AF_OWNER_FFN]
                reduce_for_next(y, blk.ffn_res, nb, r0, rows, n_.data() + s0, ns);
            }
        }
        if (nb == nullptr) break;

        // [AF:AF_RDMA_PRIO] stream of the projections, main unless they run apart
        const cudaStream_t ps = !apart ? st.main : nb->spec.mixer == MixerType::GDP ? st.proj : st.moe;
        if (apart) wait(ps, expanded_);
        if (nb->spec.mixer == MixerType::GDP) {
            const GdpLayerWeights& g = nb->gdp;
            for (int s = 0; s <= last_stripe; ++s) {
                const size_t r = static_cast<size_t>(sp.stripe_base(s));
                wait(ps, n_[static_cast<size_t>(s)]);
                if (s == last_stripe) {   // all owned rows are there; the all-gather then hides behind the last projection
                    if (apart) wait(st.main, n_[static_cast<size_t>(s)]);
                    launch_linear(lt, own_a_, g.w_decay_beta_full, own_db_, nullptr, 0, n_owned, false, st.main);
                    record(db_, st.main);
                    wait(st.rdma, db_);
                    launch_rdma_allgather_decay_beta(ch, own_db_, b_.gdp_dec_beta, T, g.w_decay_beta.N, st.rdma);
                    record(db_all_, st.rdma);
                }
                launch_fitq_linear_prequant(aq + r * (d >> 2), asc + r * (d >> 7), asum + r, next_proj, next_proj.fitq_optc_shadow,
                                            b_.gdp_qkv_gate + r * static_cast<size_t>(g.wqkv_gate.N), sp.stripe_rows(s), false, ps);
            }
            wait(st.main, db_all_);
        } else {
            const SparseMqaLayerWeights& q = nb->smqa;
            const auto other = b_.qp_smqa ? expanded(q.qp_wq, slot(slots_.next + QpSmqa::wq_offset(D)), ps) : LinearWeight{};
            const bf16* input = b_.qp_smqa ? own_a_ : b_.normed_a;
            for (int s = 0; s <= last_stripe; ++s) {
                const size_t r = static_cast<size_t>(sp.stripe_base(s)) / (b_.qp_smqa ? SEQ_TRUNK_WORLD : 1);
                const int rows = b_.qp_smqa ? SeqPart::owned_rows(sp.stripe_rows(s), SEQ_TRUNK_WORLD) : sp.stripe_rows(s);
                wait(ps, n_[static_cast<size_t>(s)]);
                launch_fitq_linear_preexpanded(input + r * d, next_proj, next_proj.fitq_optc_shadow,
                                               b_.smqa_qkv + r * static_cast<size_t>(q.wqkv.N), rows, false, ps);
                if (b_.qp_smqa) {
                    launch_fitq_linear_preexpanded(input + r * d, other, other.fitq_optc_shadow,
                                                   b_.smqa_qkv + QpSmqa::other_q(n_owned) + r * QpSmqa::q, rows, false, ps);
                }
                launch_linear(lt, input + r * d, q.idx_wk_wproj, b_.idx_kw_raw + r * static_cast<size_t>(q.idx_wk_wproj.N),
                              nullptr, 0, rows, false, ps);
            }
        }
        if (apart) {   // before the shortcut joins moe, which the mixer does not need
            record(projected_, ps);
            wait(st.main, projected_);
        }
        precomputed = true;
        if (nb->spec.ffn == FfnType::MOE) {
            wait(st.moe, n_[static_cast<size_t>(last_stripe)]);
            launch_shortcut(nb->moe);
            if (!b_.qp_smqa || nb->spec.mixer == MixerType::GDP) gather_shortcut();
        }
    }
    record(done_, st.rdma);   // the last collective waited for the last launch of the moe stream
    wait(st.main, done_);
}

} // namespace nc
