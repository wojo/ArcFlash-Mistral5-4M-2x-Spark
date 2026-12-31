// Engine side of the two-rank sequence-parallel prefill trunk (AF_TP2_SEQ_TRUNK): both ranks compare their settings before the
// weights are loaded, the trunk borrows the prefill scratch, and forward_trunk_range hands whole-model chunks to it.
#include "af_knobs.h"
#include "nc_engine.h"

#include <cstdio>
#include <cstdlib>

namespace nc {
namespace {

// Sends `mine` to the other of two ranks and receives its counterpart.
bool swap_with_peer(TpCommunicator& tp, const SeqTrunkWire& mine, SeqTrunkWire& peer) {
    return tp.is_master() ? (tp.recv_from_worker(1, &peer, sizeof(peer)) && tp.send_to_worker(1, &mine, sizeof(mine)))
                          : (tp.send_to_master(&mine, sizeof(mine)) && tp.recv_from_master(&peer, sizeof(peer)));
}

bool refuse(const std::string& why) {
    std::fprintf(stderr, "[seq-trunk] Refusing to start: %s.\n", why.c_str());
    std::fflush(stderr);
    return false;
}

} // namespace

// Runs before the weights are loaded, because AF_TP2_SEQ_TRUNK changes what the loader keeps. Always compared between two
// ranks, also with the trunk off: a rank that got other settings would enter other collectives and both would hang.
bool NemoChonkEngine::seq_configure(const RuntimeConfig& rt) {
    seq_wire_              = SeqTrunkWire{};
    seq_wire_.enabled      = static_cast<int32_t>(af(AF_TP2_SEQ_TRUNK));
    if (af(AF_QP_SMQA)) seq_wire_.enabled |= 2;
    if (af(AF_OWNER_FFN)) seq_wire_.enabled |= 4;
    if (af(AF_QP_LOCAL_FFN)) seq_wire_.enabled |= 8;
    if (af(AF_ARENA_SEQ_SLIM)) seq_wire_.enabled |= 16;
    seq_wire_.stripe_pairs = static_cast<int32_t>(af(AF_TP2_SEQ_STRIPE_PAIRS));
    seq_wire_.unit_stripes = static_cast<int32_t>(af(AF_TP2_SEQ_UNIT_STRIPES));
    seq_wire_.max_batch    = rt.max_batch_tokens;
    if (!tp_.active() || tp_.world() != SEQ_TRUNK_WORLD) {
        return seq_wire_.enabled == 0 || refuse("AF_TP2_SEQ_TRUNK=1 needs two ranks");
    }
    SeqTrunkWire peer;
    if (!swap_with_peer(tp_, seq_wire_, peer)) return refuse("no settings received from the other rank");
    if (const std::string diff = seq_first_difference(seq_wire_, peer); !diff.empty()) return refuse(diff + " differs between the two ranks");
    if (seq_wire_.qp_local_ffn() && !(seq_wire_.qp_smqa() && seq_wire_.owner_ffn()))
        return refuse("AF_QP_LOCAL_FFN=1 needs AF_QP_SMQA=1 and AF_OWNER_FFN=1");
    if ((seq_wire_.enabled & 1) == 0 && seq_wire_.enabled != 0) {
        const char* which = seq_wire_.qp_smqa() ? "AF_QP_SMQA"
                          : seq_wire_.owner_ffn() ? "AF_OWNER_FFN"
                          : seq_wire_.qp_local_ffn() ? "AF_QP_LOCAL_FFN"
                          : "AF_ARENA_SEQ_SLIM";
        return refuse(std::string(which) + "=1 needs AF_TP2_SEQ_TRUNK=1");
    }
    if (const std::string why = seq_batch_refusal(rt.max_batch_tokens, seq_wire_.enabled != 0); !why.empty()) {
        if (seq_wire_.enabled != 0) return refuse(why);
        std::fprintf(stderr, "[seq-trunk] Warning: %s.\n", why.c_str());   // upstream starts with any MAX_BATCH, so the off setting does too
    }
    return true;
}

// Runs after allocate_scratchpads.
bool NemoChonkEngine::seq_attach() {
    if (seq_wire_.enabled == 0) return true;
    const auto& cfg = weights_.cfg;
    const int   tp  = tp_.world();
    const size_t B  = static_cast<size_t>(weights_.rt.max_batch_tokens);

    const bool seq_slim_on = af_sa_on_ && (af_sa_.features() & AF_AR_SEQSLIM) != 0;
    if (seq_slim_on) seq_wire_.enabled |= 16; else seq_wire_.enabled &= ~16;

    SeqTrunkBufs b;
    b.qp_smqa            = seq_wire_.qp_smqa();
    b.owner_ffn          = seq_wire_.owner_ffn();
    b.qp_local_ffn       = seq_wire_.qp_local_ffn();
    b.seq_slim           = seq_slim_on;
    b.max_batch          = weights_.rt.max_batch_tokens;
    b.normed_a           = scratch_.normed_a;
    b.normed_b           = scratch_.normed_b;
    b.mixer_out          = scratch_.mixer_out;
    b.routed_out         = scratch_.routed_out;
    b.shared_out         = scratch_.shared_out;
    b.shared_out_rows    = af_sa_on_ ? af_sa_.bytes(AfBuf::shared_out) / (static_cast<size_t>(cfg.dim) * sizeof(__nv_bfloat16)) : B;
    b.gdp_qkv_gate       = scratch_.gdp_qkv_gate;
    b.gdp_dec_beta       = scratch_.gdp_dec_beta;
    b.gdp_norm_out       = scratch_.gdp_norm_out;
    b.gdp_norm_out_bytes = af_sa_on_ ? af_sa_.bytes(AfBuf::gdp_norm_out) : B * static_cast<size_t>(cfg.local_gdp_out_dim(tp)) * sizeof(__nv_bfloat16);
    b.smqa_qkv           = scratch_.smqa_qkv;
    b.idx_kw_raw         = scratch_.idx_kw_raw;
    b.router_logits      = scratch_.moe_router_logits;
    b.topk_ids           = scratch_.moe_topk_ids;
    b.topk_weights       = scratch_.moe_topk_weights;
    b.latent_in          = scratch_.moe_latent_in;
    b.latent_o           = scratch_.moe_latent_o;
    b.latent_n           = scratch_.moe_latent_n;
    b.moe_inter          = scratch_.moe_inter;
    b.moe_inter_bytes    = af_sa_on_ ? af_sa_.bytes(AfBuf::moe_inter) : B * static_cast<size_t>(cfg.moe_top_k) * static_cast<size_t>(cfg.local_moe_expert_hidden(tp));
    b.moe_accum_f32      = scratch_.moe_accum_f32;
    b.moe_x_grouped      = scratch_.moe_x_grouped;
    b.moe_o_grouped      = scratch_.moe_o_grouped;
    b.moe_gather_idx     = scratch_.moe_gather_idx;
    b.moe_gather_wt      = scratch_.moe_gather_wt;
    b.w_dequant          = scratch_.w_dequant;
    b.w_dequant_bytes    = scratch_.w_dequant_bytes;

    std::string why;
    if (!tp_.rdma_active() || rdma_stream_ == nullptr || moe_stream_ == nullptr) why = "the RDMA mesh is not active";
    else if (dense_prefill_mx8_mask_ != 0) why = "NC_DENSE_PREFILL_MX8 is on";
    else if (b.qp_smqa && (!scratch_.smqa_attn_out || !scratch_.idx_q_norm || !scratch_.idx_q_raw ||
             !scratch_.idx_k_norm || !scratch_.idx_q_fp8 || !scratch_.idx_weights || !scratch_.idx_scores ||
             !scratch_.idx_topk || scratch_.max_score_rows < 1 || !dsa_local_ready_ev_ || !dsa_ag_done_ev_))
        why = "AF_QP_SMQA needs DSA scratch and both gather events";
    else if (b.qp_smqa && tp_.rdma_dev().cap < SEQ_QUARTER_ROWS * size_t(cfg.dim) * sizeof(__nv_bfloat16))
        why = "AF_QP_SMQA needs an RDMA slot for 128 BF16 residual rows";
    else why = SeqTrunk::refusal(weights_, b, tp);
    if (!why.empty()) std::fprintf(stderr, "[seq-trunk] AF_TP2_SEQ_TRUNK=1 cannot be used on rank %d: %s.\n", tp_.rank(), why.c_str());

    seq_wire_.usable = why.empty() ? 1 : 0;
    seq_wire_.blocks = static_cast<int32_t>(weights_.blocks.size());
    SeqTrunkWire peer;
    if (!swap_with_peer(tp_, seq_wire_, peer)) return refuse("no answer from the other rank");
    if (const std::string diff = seq_first_difference(seq_wire_, peer); !diff.empty()) return refuse(diff + " differs between the two ranks");
    if (seq_wire_.usable == 0) return refuse("AF_TP2_SEQ_TRUNK=1 does not fit this model, build or configuration, set it to 0");

    // AF_SEQ_FFN_AHEAD is not part of the agreement: it reorders the MoE stream of a rank and no collective.
    const int ahead = static_cast<int>(af(AF_SEQ_FFN_AHEAD));
    seq_trunk_.init(weights_, b, seq_wire_.stripe_pairs, seq_wire_.unit_stripes, ahead);
    if (b.qp_smqa) std::printf("[seq-trunk] AF_QP_SMQA=1, 32 heads per owned row, packed KV and index exchange.\n");
    std::printf("[seq-trunk] Two-rank sequence-parallel prefill on for chunks of %d to %d rows (stripes of %d rows, units of %d stripes).\n",
                SEQ_MIN_ROWS, b.max_batch, seq_wire_.stripe_pairs * SEQ_PAIR_ROWS, seq_wire_.unit_stripes);
    if (b.qp_local_ffn) std::printf("[seq-trunk] AF_QP_LOCAL_FFN=1, A8 rows stay local after query-parallel SMQA.\n");
    if (b.owner_ffn) {
        uint64_t bytes = 0;
        for (const auto& k : weights_.blocks) {
            if (k.spec.ffn != FfnType::MOE) continue;
            for (const LinearWeight* m : {&k.moe.peer_w1, &k.moe.peer_w2})
                bytes += static_cast<uint64_t>(m->N) * static_cast<uint64_t>(m->K) * (m->fitq_code == FitqCode::FQ5 ? 5 : 6) / 8 + OwnerFfn::side_bytes(static_cast<uint64_t>(m->N), static_cast<uint64_t>(m->K));
        }
        std::printf("[seq-trunk] AF_OWNER_FFN=1: the owner of a row computes the whole shared expert, %.1f MiB of packed weights more on this rank.\n", static_cast<double>(bytes) / 1048576.0);
    }
    if (ahead > 0) std::printf("[seq-trunk] AF_SEQ_FFN_AHEAD=%d: up to %d shared FFN units run before the expert latents are waited for.\n", ahead, ahead + 1);
    if (af(AF_PREFILL_YIELD) > 0) std::printf("[seq-trunk] AF_PREFILL_YIELD has no effect: this trunk runs every idle chunk whole (idle_chunk_path in include/af_sched_policy.h).\n");
    if (af(AF_WIN3_PIPE) > 0 || af(AF_FFN_PIPE) > 0)
        std::printf("[seq-trunk] AF_WIN3_PIPE and AF_FFN_PIPE have no effect on whole idle chunks of %d rows and more: this trunk runs them and has no such pipeline.\n", SEQ_MIN_ROWS);
    std::fflush(stdout);
    return true;
}

// Rank 0 decides per chunk and tells rank 1 in the FORWARD_TRUNK_RANGE header.
bool NemoChonkEngine::seq_takes_chunk(int T, bool whole_model, bool spec_snapshots, const __nv_bfloat16* wide_buf, const __nv_bfloat16* out_final_hidden) const {
    return !af_ablit_.active() && seq_trunk_.ready() && whole_model && !spec_snapshots && T >= SEQ_MIN_ROWS && T <= seq_wire_.max_batch &&
           wide_buf == scratch_.wide_streams && out_final_hidden != nullptr;
}

void NemoChonkEngine::run_seq_trunk(int T, __nv_bfloat16* wide_buf, __nv_bfloat16* out_final_hidden, int slot_idx) {
    auto& st = slots_[slot_idx];
    seq_trunk_.run(
        weights_, tp_.rdma_dev(), SeqTrunkStreams{main_stream_, moe_stream_, rdma_stream_, proj_stream_}, lt_handle_, T, wide_buf, out_final_hidden,
        [&](int bi, const __nv_bfloat16* normed, int rows, __nv_bfloat16* out, bool precomputed) {
            const auto& blk = weights_.blocks[bi];
            // [AF:AF_KV_SPLIT_PRELAUNCH] The history of the next block, gathered on the RDMA stream while this mixer runs. A block without
            // FFN has no experts, so nothing else needs the scratch pages or the channel now.
            const DecoderBlockWeights* nb = bi + 1 < static_cast<int>(weights_.blocks.size()) ? &weights_.blocks[bi + 1] : nullptr;
            if (blk.spec.ffn == FfnType::NONE && nb != nullptr && nb->spec.mixer == MixerType::SPARSE_MQA) {
                kvs_prelaunch(nb->spec.smqa_idx, slot_idx, st.cur_pos, rows);
            }
            // [/AF]
            if (blk.spec.mixer == MixerType::GDP) {
                run_gdp_layer(blk.gdp, blk.spec.gdp_idx, normed, rows, /*record_spec_snapshots=*/false, out, slot_idx,
                              /*defer_allreduce=*/true, precomputed);
            } else {
                // [AF:AF_KV_SPLIT] Late history goes on the RDMA stream with the other collectives. [/AF]
                if (kvs_.on && kvs_.ready_layer < 0) kvs_gather_on_rdma_stream(blk.spec.smqa_idx, slot_idx, st.cur_pos, rows);
                if (seq_wire_.qp_smqa()) {
                    run_sparse_mqa_layer_qp_tp2(blk.smqa, blk.spec.smqa_idx, normed, rows, st.cur_pos, out, slot_idx);
                    return;
                }
                run_sparse_mqa_layer(blk.smqa, blk.spec.smqa_idx, normed, rows, st.cur_pos, out, slot_idx,
                                     /*defer_allreduce=*/true, precomputed);
            }
        },
        [&](__nv_bfloat16* buf, size_t count, cudaStream_t stream) { tp_.allreduce_bf16_inplace(buf, count, stream, /*profile_ar=*/false); },
        // [AF:MEM] the history of a block behind one without FFN is gathered ahead
        [&](int bi, int step) {
            const auto& bl    = weights_.blocks;
            const int   none  = bl[bi].spec.mixer == MixerType::SPARSE_MQA ? bi - 1 : bi;
            const bool  early = (af_sa_.features() & AF_AR_KVS) != 0 && none >= 0 && none + 1 < static_cast<int>(bl.size()) &&
                                bl[none].spec.ffn == FfnType::NONE && bl[none + 1].spec.mixer == MixerType::SPARSE_MQA;
            af_phase_seq(bi, step, T, early);
        });
        // [/AF]
}

} // namespace nc
