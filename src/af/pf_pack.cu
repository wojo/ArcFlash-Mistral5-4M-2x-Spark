// Whole short text chunks on the ordinary TP2 prefill trunk. Only the projections and FFN share rows.
// Each lane retains its own GDP state, position, paged keys and causal attention boundary.
#include "af_knobs.h"
#include "nc_engine.h"
#include "nc_kernels.cuh"

#include <algorithm>
#include <cstdlib>

namespace nc {

AfPackLimits NemoChonkEngine::af_pack_limits() const {
    const bool supported = tp_.active() && tp_.world() == 2 && paged_kv_enabled_ &&
                           weights_.lm_head.mode == WeightQuantMode::FITQ2 && af(AF_FFN_ROWS_FIX) &&
                           af(AF_ORDERED_UPLOAD) && af(AF_KV_TXN) && af(AF_COW_STRICT);
    return {supported ? std::min(static_cast<int>(af(AF_PF_PACK)), weights_.rt.max_batch_tokens) : 0,
            std::min({weights_.cfg.dsa_topk, AF_PACK_SHORT, weights_.rt.max_seq_len}), static_cast<int>(slots_.size()),
            static_cast<int>(weights_.blocks.size())};
}

// Called on rank 0 only and always from an idle whole-chunk pass. The main stream owns these rows until the
// last lane is finished. The worker receives all token slices again for MTP, so it can reuse d_tokens then.
void NemoChonkEngine::af_pack_forward(const AfPack& plan, const int* const* host_tokens) {
    set_moe_prefill_allow_persist_l2((prefill_numeric_mode_tag_ & 0x100u) != 0);
    for (int i = 0; i < plan.n; ++i) {
        const auto& x = plan.lane[i];
        af_upload(scratch_.d_tokens + x.row0, host_tokens[i], x.rows * sizeof(int), false);
    }
    std::fill_n(scratch_.h_pin_pack_bad, plan.rows, 0);
    forward_trunk_range(scratch_.d_tokens, plan.rows, 0, static_cast<int>(weights_.blocks.size()), scratch_.wide_streams,
                        false, scratch_.final_hidden, nullptr, nullptr, plan.lane[0].slot_id, 0, &plan);
    af_row_guard(scratch_.final_hidden, plan.rows, scratch_.h_pin_pack_bad);
    NC_CUDA_CHECK(cudaStreamSynchronize(main_stream_));
}

void NemoChonkEngine::af_pack_gdp(const AfPack& plan, const GdpLayerWeights& gdp, int layer) {
    const auto& cfg = weights_.cfg;
    const int tp = weights_.rt.tp_world;
    const int heads = cfg.local_gdp_heads(tp);
    const int conv = cfg.local_gdp_conv_dim(tp);
    const int qkvg = cfg.local_gdp_qkv_gate_dim(tp);
    static const bool fuse = []() {
        const char* e = std::getenv("NC_GDP_WY_FUSE_CONV");
        return !e || std::atoi(e) != 0;
    }();
    const bool wy = fuse && (heads == 24 || (weights_.rt.enable_flash_tc_prefill && (heads == 10 || heads == 20)));
    for (int i = 0; i < plan.n; ++i) {
        const auto& x = plan.lane[i];
        auto& st = slots_[x.slot_id];
        const size_t row = static_cast<size_t>(x.row0);
        auto* cv = st.gdp_conv_state_ptr() + static_cast<size_t>(layer) * st.conv_layer_elems();
        auto* ss = st.gdp_ssm_state_ptr() + static_cast<size_t>(layer) * st.ssm_layer_elems();
        auto* input = scratch_.gdp_qkv_gate + row * qkvg;
        auto* beta = scratch_.gdp_dec_beta + row * cfg.local_gdp_dec_beta_dim(tp);
        auto* out = scratch_.gdp_attn_out + row * cfg.local_gdp_out_dim(tp);
        if (wy && x.rows >= 32) {
            launch_gdp_fused_conv_wy(input, qkvg, gdp.conv_weight, cv, beta, gdp.A_log, gdp.dt_bias,
                                     ss, out, x.rows, main_stream_, 0, -1, heads, cfg.gdp_decay_lower_bound);
        } else {
            // The temporary can be shorter than the aggregate. It is dead after each recurrence on main_stream_.
            launch_gdp_causal_conv1d_silu(input, qkvg, gdp.conv_weight, cv, nullptr,
                                          scratch_.gdp_qkv_conv, x.rows, conv, main_stream_);
            launch_gdp_householder3_recurrent(scratch_.gdp_qkv_conv, beta, gdp.A_log, gdp.dt_bias,
                                               ss, nullptr, out, x.rows, main_stream_, heads, cfg.gdp_decay_lower_bound);
        }
    }
}

void NemoChonkEngine::af_pack_smqa(const AfPack& plan, const SparseMqaLayerWeights& smqa, int layer,
                                    const __nv_bfloat16* normed, __nv_bfloat16* out, bool defer, bool projected) {
    const auto& cfg = weights_.cfg;
    const int tp = weights_.rt.tp_world;
    const int q = cfg.local_attn_q_dim(tp), qkv = cfg.local_smqa_qkv_dim(tp);
    const int T = plan.rows;
    static_assert(AF_PACK_LANES <= SmqaLaneBatch::MAX_LANES && AF_PACK_LANES <= KVS_MAX_LANES);
    SmqaLaneBatch idx{};
    idx.num_lanes = plan.n;
    idx.total_rows = T;
    for (int i = 0; i < plan.n; ++i) {
        const auto& x = plan.lane[i];
        const auto& st = slots_[x.slot_id];
        idx.row0[i] = x.row0;
        idx.rows[i] = x.rows;
        idx.start_pos[i] = x.start_pos;
        idx.max_rows = std::max(idx.max_rows, x.rows);
        idx.page_table[i] = st.smqa_page_table;
        idx.idx_cache[i] = st.smqa_idx_cache + static_cast<size_t>(layer) * idx_cache_bytes_for_rows(st.kv_layer_stride_rows);
        idx.kv_cache[i] = st.smqa_kv_cache + static_cast<size_t>(layer) * st.kv_layer_stride_rows * SPARSE_MQA_FP8_ROW_BYTES;
    }
    SmqaLaneBatch kv = idx;
    // The split gathers all partial last pages before the first write and provides separate index and KV tables.
    kvs_lanes(layer, plan.lane, idx, kv);
    if (!projected) {
        launch_linear(lt_handle_, normed, smqa.idx_wk_wproj, scratch_.idx_kw_raw,
                      scratch_.w_dequant, scratch_.w_dequant_bytes, T, false, main_stream_);
    }
    launch_layernorm(scratch_.idx_kw_raw, smqa.idx_k_norm_w, smqa.idx_k_norm_b, scratch_.idx_k_norm,
                     T, cfg.dsa_head_dim, cfg.dsa_norm_eps, main_stream_, cfg.dsa_kw_dim());
    for (int i = 0; i < plan.n; ++i) {
        const auto& x = plan.lane[i];
        launch_dsa_indexer_cache_k_only(scratch_.idx_k_norm + static_cast<size_t>(x.row0) * cfg.dsa_head_dim,
                                        idx.idx_cache[i], x.rows, x.start_pos, main_stream_, idx.page_table[i]);
    }
    // In the arena the attention phase can reuse index inputs. Every index write must precede this point.
    if (af_dbg_ != 0) af_phase_attention(T);
    if (!projected) {
        run_prefill_dense_linear(normed, nullptr, nullptr, smqa.wqkv, 2, scratch_.smqa_qkv, T, false, main_stream_);
    }
    for (int i = 0; i < plan.n; ++i) {
        const auto& x = plan.lane[i];
        auto* input = scratch_.smqa_qkv + static_cast<size_t>(x.row0) * qkv;
        auto* dst = scratch_.smqa_attn_out + static_cast<size_t>(x.row0) * q;
        launch_sparse_mqa_write_fp8_kv_strided(input, qkv, q, kv.kv_cache[i], x.rows, x.start_pos,
                                                main_stream_, kv.page_table[i]);
        // Every logical end was checked against dsa_topk on both ranks. No long-row top-k scratch is read.
        launch_sparse_mqa_fp8_attn(input, kv.kv_cache[i], scratch_.idx_topk, dst, x.rows, x.start_pos,
                                   cfg.dsa_topk, main_stream_, kv.page_table[i], cfg.local_attn_heads(tp));
    }
    run_prefill_dense_linear(scratch_.smqa_attn_out, nullptr, nullptr, smqa.wo, 2, out, T, false, main_stream_);
    if (const int bi = af_ablit_block_of(&smqa); bi >= 0) {
        af_ablit_.apply(bi, afablit::Kind::WO, scratch_.smqa_attn_out, smqa.wo.K, out, cfg.dim, T, 0, cfg.dim, main_stream_);
    }
    if (!defer) tp_.allreduce_bf16_inplace(out, static_cast<size_t>(T) * cfg.dim, main_stream_);
}

} // namespace nc
