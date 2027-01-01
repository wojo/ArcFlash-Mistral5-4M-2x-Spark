// Memory plan of one rank: the same arithmetic as tools/memplan.py for the engine's own checks (AF_MEM_ADMIT, AF_MEM_DEBT,
// AF_MEM_REPORT). Everything here is host code that runs before or beside the allocations it describes.
#include "af_mem.h"
#include "af_kv_attic.h"

#include "af_scratch_arena.h"
#include "af_vision_plan.h"

#include <algorithm>
#include <cstdio>
#include <fstream>

namespace nc {
namespace {

constexpr uint64_t MiB = 1ULL << 20;
constexpr int      TP  = 2;

uint64_t al(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
bool     has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
bool     starts(const std::string& s, const char* part) { return s.rfind(part, 0) == 0; }

// The buffers the arena replaces, in upstream's layout with its alias pool (allocate_scratchpads(), TP=2 FITQ2)
uint64_t scratch_upstream(const AfMemSetup& s) {
    const auto&    c = s.cfg;
    const uint64_t B = static_cast<uint64_t>(s.max_batch), D2 = static_cast<uint64_t>(c.dim) * 2, L = static_cast<uint64_t>(c.moe_latent_dim);
    const uint64_t K = static_cast<uint64_t>(c.moe_top_k), H = static_cast<uint64_t>(c.local_moe_expert_hidden(TP));
    const uint64_t qkvg = static_cast<uint64_t>(std::max({c.local_gdp_qkv_gate_dim(TP), c.local_dense_hidden(TP), c.local_moe_shared_hidden(TP), c.dim})) * 2;
    const uint64_t ffn  = static_cast<uint64_t>(std::max({c.local_dense_hidden(TP), c.local_moe_shared_hidden(TP), c.dim})) * 2;
    const uint64_t ro = B * D2, attn_out = B * static_cast<uint64_t>(c.local_attn_q_dim(TP)) * 2;
    const uint64_t off_fh  = 16 * MiB + al(ro, MiB);
    const uint64_t off_iqf = std::max(2 * MiB + al(attn_out, MiB), off_fh) + al(ro, MiB) + al(B * static_cast<uint64_t>(c.dsa_topk) * 4, MiB) +
                             al(B * static_cast<uint64_t>(c.dsa_q_dim()) * 2, MiB);
    const uint64_t og10 = ((L >> 7) * 164 + 31) & ~31ULL;
    uint64_t t = B * 3 * D2 + ro + ro + (s.ffn_full ? B : std::min<uint64_t>(B, 1024)) * D2 + ro + ro;          // wide, normed_a/b, normed_ffn, mixer, shared
    t += B * qkvg + std::min<uint64_t>(B, 2048) * static_cast<uint64_t>(c.local_gdp_conv_dim(TP)) * 2;           // gdp_qkv_gate, gdp_qkv_conv
    t += B * static_cast<uint64_t>(c.local_gdp_dec_beta_dim(TP)) * 2 + 2 * B * static_cast<uint64_t>(c.local_gdp_out_dim(TP)) * 2;
    t += B * static_cast<uint64_t>(c.dsa_n_heads) * 4 + 32ULL * static_cast<uint64_t>(s.max_seq_len) * 4;        // idx_weights, idx_scores
    t += B * static_cast<uint64_t>(c.moe_num_experts) * 4 + B * K * 8 + 3 * B * L * 2;                           // router, top-k, latents
    t += std::max({B * K * H, 32 * K * H * 2, off_fh + ro, off_iqf + B * static_cast<uint64_t>(c.dsa_q_dim())});                                 // moe_inter and its aliases
    t += std::min<uint64_t>(B, 2048) * L * 4 + std::max(B * K * 4, 32 * K * L * 2) + std::max(B * K * og10, 32 * K * L * 2) + B * K * 8;
    t += (s.ffn_full ? B : std::min<uint64_t>(B, 1024)) * ffn + std::min<uint64_t>(B, 2048) * 4 * D2;             // ffn_inter, MTP
    return t;
}

// Buffers that never move into the arena
uint64_t scratch_separate(const AfMemSetup& s) {
    const uint64_t B = static_cast<uint64_t>(s.max_batch), D2 = static_cast<uint64_t>(s.cfg.dim) * 2, V = static_cast<uint64_t>(s.cfg.vocab_size);
    const uint64_t slots = static_cast<uint64_t>(std::max(1, s.slots)), win = std::max<uint64_t>(32, slots * 8), props = std::max<uint64_t>(5, slots * 4);
    uint64_t t = B * 4 + 128 * MiB + std::min<uint64_t>(B, 2048) * D2 + std::max<uint64_t>(win, 2048) * D2 + 32 * V * 4 + 32 * (V / 2) * 4 + 4 * V * 4;
    const uint64_t cursor = std::min<uint64_t>(B, s.pf_cursor ? 4096 : 2048);                                    // Scratch::cursor_max_t
    t += cursor * 3 * D2;
    t += D2 + 16 * 256 * 4 + V * 4 + 2 * 16 * 4096 * 4 + win * 4 * (4 + 6) + props * (4096 * 4 + 4096 * 8 + 4 + 8 + 8192 * 4) + 32 * 64 * (4 + 4 + 8 * 3 + 4);
    t += 32 * 2048 * 8 + props * 4096 * 4 + slots * D2 * 2 + cursor * 4;
    if (s.vision_here()) t += 55 * 55 * D2;
    if (s.vision) t += 16384 * 4;
    return t;
}

} // namespace

std::function<bool(const ModelConfig&, const std::vector<AfTensorSize>&)> g_af_admit;

uint64_t af_fitq_workspace_bytes(int max_batch, bool inter_slim) {
    const uint64_t r = static_cast<uint64_t>((std::max(4096, max_batch) + 4095) / 4096);
    const uint64_t r_inter = inter_slim ? 1ULL : r;
    return r * 4096 * 2048 + r * 4096 * 2048 / 128 * 4 + r * 4096 * 4 + 16 * 5632 * 4 + 64 + 2 * 512 * 22528 * 2 + 512 * 4 * 3 + 513 * 4 + 8 +
           2 * 8192 * 16 + r_inter * 40960 * 32 * 4;
}

uint64_t af_fq3p5_bytes(int n, int k) {
    if (n <= 0 || k <= 0 || n % 128 || k % 128) return 0;
    return uint64_t(n) * k / 256 * fitq_tile_words(FitqCode::FQ3P5) * sizeof(uint32_t) + uint64_t(n) * sizeof(float);
}

uint64_t af_mem_available() {
    std::ifstream mi("/proc/meminfo");
    std::string key, unit;
    uint64_t kb = 0;
    while (mi >> key >> kb >> unit) if (key == "MemAvailable:") return kb * 1024;
    return 0;
}

uint64_t af_mem_sum(const AfMemItems& items) {
    uint64_t t = 0;
    for (const auto& i : items) t += i.second;
    return t;
}

std::string af_slow_prefill_switch() {
#define AF_ASWITCH(name) if (!nc_env_on(#name, true)) return #name "=0";
#include "af_arena.def"
    if (const char* e = std::getenv("NC_DENSE_PREFILL_MX8"); e && (std::atoi(e) & 15) != 0) return "NC_DENSE_PREFILL_MX8";
    return "";
}

AfMemSetup af_mem_setup(const RuntimeConfig& rt, const ModelConfig& cfg) {
    AfMemSetup s;
    s.cfg         = cfg;
    s.rank        = rt.tp_rank;
    s.max_batch   = rt.max_batch_tokens;
    s.slots       = std::max(1, std::min(32, rt.max_slots));
    s.max_seq_len = rt.max_seq_len;
    s.mtp_steps   = rt.mtp_steps;
    s.mtp_mxfp4   = rt.tp_world == TP && cfg.is_flash() && af(AF_MTP_MXFP4) != 0;
    if (const char* e = std::getenv("NC_PREFIX_GLOBAL_LRU")) s.prefix_entries = std::max(1, std::min(64, std::atoi(e)));
    if (const char* e = std::getenv("NC_KV_POOL_PAGES")) if (std::atoi(e) > 0) s.pool_pages = std::atoi(e);
    s.kv_split      = af_opt("AF_KV_SPLIT", 0);
    s.kv_own        = af_str(AF_KV_SPLIT_SCRATCH) == "own";
    s.union_tokens  = af_opt("AF_KV_SPLIT_UNION_TOKENS", 0);
    const bool slow = !af_slow_prefill_switch().empty();                                                 // then the engine runs without the arena
    s.ffn_full      = slow && af(AF_FFN_ROWS_FIX) != 0;
    s.arena         = slow ? 0 : static_cast<int>(af(AF_SCRATCH_ARENA));
    s.arena_slim    = s.arena != 0 && af(AF_ARENA_QB_SLIM) != 0;
    s.arena_seq_slim = s.arena != 0 && af(AF_ARENA_SEQ_SLIM) != 0;
    s.moe_wave_accum = s.arena_slim && af(AF_MOE_WAVE_ACCUM) != 0;
    s.canary        = s.arena != 0 && af(AF_SCRATCH_CANARY) != 0;
    s.moe_early     = af_opt("AF_MOE_EARLY", 0) != 0;
    s.seq_trunk     = af_opt("AF_TP2_SEQ_TRUNK", 0) != 0;
    s.qp_smqa       = af(AF_QP_SMQA) != 0;
    s.owner_ffn     = af(AF_OWNER_FFN) != 0;
    s.gdp_owner_wo  = af(AF_GDP_OWNER_WO) != 0;
    s.prefill_yield = af_opt("AF_PREFILL_YIELD", 0) != 0;
    s.pf_cursor     = af_opt("AF_PF_CURSOR_TP2", 0) != 0;
    s.ws_lazy       = af(AF_FITQ_WS_LAZY) != 0;
    s.win3_pipe     = af(AF_WIN3_PIPE) != 0;
    s.vision_rank   = nc_env_on("NC_FITQ2_TP2_VISION_RANK1", true) ? 1 : 0;
    s.vis_compact   = af(AF_VISION_COMPACT) != 0;
    s.vis_alias     = s.arena != 0 && af(AF_VISION_ARENA_ALIAS) != 0;
    const std::string& residency = af_str(AF_VISION_RESIDENCY);  // the loader keeps the tower in memory for any other word
    s.vis_streamed  = (residency == "cached" || residency == "stream") && af(AF_VISION_STATUS) != 0;
    s.debt_mib      = af(AF_MEM_DEBT_MIB);
    if (!af_arena_rows_ok(s.max_batch)) { s.arena = 0; s.arena_slim = false; s.arena_seq_slim = false; s.moe_wave_accum = false; s.canary = false; }
    if (!s.seq_trunk || !s.qp_smqa) s.arena_seq_slim = false;
    if (s.arena == 0 || s.vision_rank != 1) s.vis_alias = false;
    s.session_mib   = af(AF_SESSION_DISK) != 0 ? af(AF_SESSION_STAGING_MIB) : 0;
    return s;
}

AfMemItems af_mem_early(const AfMemSetup& s, std::string& err) {
    const auto& c = s.cfg;
    AfMemItems it;
    const bool     split  = s.kv_split != 0;
    const uint64_t bundle = static_cast<uint64_t>(c.n_smqa_total_layers()) * (AF_KV_PAGE_BYTES + AF_IDX_PAGE_BYTES);
    const uint64_t pages  = static_cast<uint64_t>(s.pool_pages), ctx = static_cast<uint64_t>(s.max_seq_len);
    const uint64_t local = split ? pages / 2 + 1 : pages;
    const uint64_t window = s.union_tokens > 0 ? s.union_tokens : s.max_seq_len;
    const bool own_hist = split && (!s.arena || s.kv_attic) && s.kv_own;
    const uint64_t extra = own_hist ? (window + 511) / 512 : 0;
    const uint64_t kv = local * c.n_smqa_total_layers() * AF_KV_PAGE_BYTES;
    const uint64_t saved = s.kv_attic ? af_attic_saved(kv + extra * AF_KV_PAGE_BYTES) : 0;
    if (s.kv_attic && (!saved || kv <= AF_ATTIC_LOAN)) {
        err = "AF_KV_ATTIC requires more than 2044 MiB of KV pages before scratch";
        return {};
    }
    it.emplace_back("kv", local * bundle - saved);
    it.emplace_back("kv_tables", static_cast<uint64_t>(s.slots) * (split ? 2 : 1) * al(ctx, split ? 512 : 256) / 256 * 4);
    const uint64_t hist = af_hist_bytes(s.union_tokens > 0 ? s.union_tokens : s.max_seq_len);
    if (own_hist) it.emplace_back("kv_split_aux", hist);

    const uint64_t gdp = static_cast<uint64_t>(c.n_gdp_layers()), heads = static_cast<uint64_t>(c.local_gdp_heads(TP)), D2 = static_cast<uint64_t>(c.dim) * 2;
    const uint64_t conv = gdp * static_cast<uint64_t>(c.local_gdp_conv_dim(TP)) * 3 * 2;                 // SequenceState::CONV_HIST rows
    const uint64_t ssm  = gdp * heads * static_cast<uint64_t>(c.gdp_v_head_dim) * static_cast<uint64_t>(c.gdp_qk_head_dim) * 4;
    const uint64_t replay = 2 * 6 * gdp * heads * (1 + 3 * 128 + 3 * 64) * 4;                            // two banks of GDP_SPEC_MAX rows
    it.emplace_back("slots", static_cast<uint64_t>(s.slots) * (8 * conv + ssm + replay + D2));
    it.emplace_back("prefix", static_cast<uint64_t>(s.prefix_entries) * (conv + ssm + D2));

    uint64_t scratch = scratch_separate(s);
    if (s.arena == 0) {
        scratch += scratch_upstream(s);
    } else {
        AfScratchArena a;
        const uint64_t B = static_cast<uint64_t>(s.max_batch);
        a.configure(s.max_batch, af_arena_features(s.arena, s.kv_attic ? 0 : s.kv_split, s.moe_early, s.seq_trunk, s.prefill_yield, s.vis_alias && s.vision_here(), s.arena_slim, s.arena_seq_slim && s.seq_trunk && s.qp_smqa, s.moe_wave_accum),
                    s.canary ? AF_ARENA_GUARD : 0);
        for (int i = 0; i < AF_BUF_COUNT; ++i) {
            const AfArenaBufDef& d = af_arena_buf(i);
            if ((d.feature & ~a.features()) != 0) continue;
            const AfBuf b = static_cast<AfBuf>(i);
            const bool all = d.rows == 0 || ((d.flags & AF_AR_SEQFULL) && (a.features() & AF_AR_SEQ)) ||
                             ((d.flags & AF_AR_WACCFULL) && (a.features() & AF_AR_WACC));
            uint64_t bytes = std::max(d.row_bytes * (all ? B : std::min<uint64_t>(B, static_cast<uint64_t>(d.rows))), d.fixed_bytes);
            if (b == AfBuf::idx_scores)  bytes = 32 * ctx * 4;
            if (b == AfBuf::kvs_hist)    bytes = hist;
            if (b == AfBuf::vision_work) bytes = af_vision_layout(AF_VIS_MAX_SIDE, AF_VIS_MAX_SIDE, s.vis_compact).total + (s.vis_streamed ? AF_VIS_SLOTS * af_vis_slot_bytes() : 0);
            // Only the number of experts can differ from the table
            const uint64_t row = b == AfBuf::moe_router_logits ? static_cast<uint64_t>(c.moe_num_experts) * 4 : d.row_bytes;
            if (b == AfBuf::moe_router_logits) bytes = row * B;
            if (!a.add(b, nullptr, (d.flags & AF_AR_EXT) ? 0 : row, bytes, err)) return {};
        }
        if (!a.plan(err)) return {};
        scratch += a.total();
    }
    it.emplace_back("scratch", scratch);
    it.emplace_back("rdma", 48 * MiB);
    it.emplace_back("fitq_ws", (s.ws_lazy ? 2 : 4) * af_fitq_workspace_bytes(s.max_batch, s.arena != 0 && s.arena_slim));
    it.emplace_back("dsa", 70 * MiB);
    it.emplace_back("wy", static_cast<uint64_t>(16.3 * 1048576.0));
    return it;
}

AfMemItems af_mem_late(const AfMemSetup& s) {
    AfMemItems it;
    it.emplace_back("cublas", (96 + (s.win3_pipe ? 64 : 0)) * MiB);  // 32 MiB per stream, two helper streams in src/af/win3_pipe.cu
    if (s.kv_split != 0) it.emplace_back("kv_split_exchange", 7 * MiB);
    if (s.rank == 0) it.emplace_back("http", static_cast<uint64_t>((2 * 280 + 81.4) * 1048576.0));      // two HTTP workers and the image ring
    if (s.vision_here()) {
        const uint64_t slots = s.vis_streamed ? AF_VIS_SLOTS * af_vis_slot_bytes() : 0;
        if (!s.vis_alias) it.emplace_back("vision_arena", s.vis_compact ? af_vision_layout(AF_VIS_MAX_SIDE, AF_VIS_MAX_SIDE, true).total
                                                                       : af_vision_upstream_bytes(AF_VIS_MAX_SIDE, AF_VIS_MAX_SIDE));
        if (s.vis_streamed) it.emplace_back("vision_stream", AF_VIS_STAGES * AF_VIS_STAGE_BYTES + (s.vis_alias ? 0 : slots));
    }
    if (s.session_mib > 0) it.emplace_back("sessions", static_cast<uint64_t>(std::min<int64_t>(1024, std::max<int64_t>(32, s.session_mib))) / 16 * 16 * MiB);  // whole buffers of 8 MiB, two lanes
    it.emplace_back("debt_mib", static_cast<uint64_t>(std::max<int64_t>(0, s.debt_mib)) * MiB);
    return it;
}

uint64_t af_mem_tensor_bytes(const AfMemSetup& s, const std::string& name, uint64_t bytes, int64_t rows) {
    if (has(name, "__fitq_") || starts(name, "__")) return 0;                                             // padding
    if (starts(name, "vision_encoder.") || starts(name, "vision_language_adapter.") || starts(name, "patch_merger.") || starts(name, "pre_mm_projector_norm."))
        return !s.vision_here() || (s.vis_streamed && has(name, ".transformer.layers.")) ? 0 : bytes;
    const bool mtp = starts(name, "mtp_");
    if (mtp && s.mtp_steps <= 0) return 0;
    const auto shared_kv = [&] { return (has(name, "attention.wk.weight") || has(name, "attention.wv.weight")) && rows <= 256; };
    if (mtp) {
        const auto mxfp8 = [](uint64_t bf16) { return bf16 / 2 + bf16 / 64; };                            // values plus one scale per 32
        // [AF:AF_MTP_MXFP4] Each 64 bytes of BF16 becomes 16 bytes of
        // E2M1 and one UE8M0 scale. Only the shared pair is stored sharded.
        if (s.mtp_mxfp4) {
            const uint64_t copy = bytes / 64 * 17;
            if (name == "mtp_linear.weight") return mxfp8(bytes) + copy;
            if (name == "mtp_layers.0.shared_experts.w1.weight" || name == "mtp_layers.0.shared_experts.w2.weight")
                return (mxfp8(bytes) + copy) / TP;
            if (name == "mtp_layers.0.routed_expert_down_proj.weight" || name == "mtp_layers.0.routed_expert_up_proj.weight")
                return bytes + copy;
        }
        // [/AF]
        if (has(name, ".experts.")) return bytes / TP;
        if (has(name, "mtp_linear.") || has(name, "indexer.wq_b.") || shared_kv()) return mxfp8(bytes);
        if (has(name, ".attention.w") || has(name, ".shared_experts.")) return mxfp8(bytes) / TP;
        return bytes;
    }
    if (has(name, ".experts.") && has(name, ".streams")) {
        // Each rank holds half of the 128 wide hidden blocks, rank 0 takes an odd one. The hidden width differs from layer to layer.
        const uint64_t block = static_cast<uint64_t>(s.cfg.moe_latent_dim) / 16 * 8 * 28 * 4, n = bytes / block;
        return n * block != bytes ? bytes / TP : (n / TP + (s.rank == 0 ? n % TP : 0)) * block;
    }
    if (s.seq_trunk && (has(name, ".attention.w_decay.") || has(name, ".attention.w_beta."))) return bytes;  // the trunk computes both halves
    if (s.qp_smqa && (has(name, ".attention.wq.weight.streams") || has(name, ".attention.wo.weight.streams"))) {
        // A full SMQA stream has 8192 * D codes. GDP's narrower WQ and WO
        // cannot match either supported size. Charge the extra slice's row
        // scales and both sign vectors here, above the ordinary TP estimate.
        const uint64_t q = s.cfg.local_attn_q_dim(1), d = s.cfg.dim;
        if (bytes == q * d * 5 / 8 || bytes == q * d * 6 / 8) {
            const uint64_t n = has(name, ".attention.wq.") ? q / TP : d;
            return bytes + n * 4 + (q / TP + d) / 8;
        }
    }
    // [AF:AF_OWNER_FFN] Both halves of the codes. The other half has row scales and two sign vectors of its own, as in load_fitq2_pieces.
    if (s.owner_ffn && has(name, ".shared_experts.w") && has(name, ".weight.streams")) {
        const uint64_t half = static_cast<uint64_t>(s.cfg.local_moe_shared_hidden(TP)), d = static_cast<uint64_t>(s.cfg.dim);
        return bytes + (has(name, ".w1.") ? half : d) * 4 + (half + d) / 8;
    }
    // [AF:AF_GDP_OWNER_WO] Both halves of GDP wo (2560 * D codes). Charge peer slice + row scales + sign vectors (+172.8 MiB/rank).
    if (s.gdp_owner_wo && has(name, ".attention.wo.weight.streams")) {
        const uint64_t g = static_cast<uint64_t>(s.cfg.gdp_n_v_heads) * static_cast<uint64_t>(s.cfg.gdp_v_head_dim), d = static_cast<uint64_t>(s.cfg.dim);
        if (bytes == g * d * 5 / 8 || bytes == g * d * 6 / 8) {
            return bytes + d * 4 + (g / TP + d) / 8;
        }
    }
    // [/AF]
    if (has(name, ".down.s_row") || has(name, ".indexer.") || shared_kv()) return bytes;
    if (starts(name, "output.weight") || has(name, ".experts.") || has(name, ".attention.w") || has(name, "_conv1d.") || has(name, ".attention.o_norm") ||
        has(name, ".ffn.ffn.") || has(name, ".shared_experts."))
        return bytes / TP;
    return bytes;
}

uint64_t af_mem_draft_head_bytes(const AfMemSetup& s) {
    const uint64_t rows = static_cast<uint64_t>(s.cfg.vocab_size) / TP, D = static_cast<uint64_t>(s.cfg.dim);
    if (s.pca) return 256 * D * 2 + rows * 256 + rows * 4;
    return s.mtp_steps > 0 ? rows * (D / 2) + rows * (D / 32) : 0;
}

bool af_shadow_order(const std::string& text, int order[3]) {
    static const char* const names[3] = {"bf16", "u8", "optc"};
    int n = 0, seen = 0;
    for (size_t a = 0; a <= text.size();) {
        const size_t b = std::min(text.find(',', a), text.size());
        int k = 0;
        while (k < 3 && text.compare(a, b - a, names[k]) != 0) ++k;
        if (k == 3 || (seen >> k & 1) != 0 || n == 3) return false;
        seen |= 1 << k;
        order[n++] = k;
        a = b + 1;
    }
    return n == 3;
}

std::string af_mem_text(const AfMemItems& items) {
    std::string out;
    char buf[96];
    for (const auto& [id, bytes] : items) {
        if (bytes < 52 * MiB) continue;
        std::snprintf(buf, sizeof buf, "%s%s %.2f", out.empty() ? "" : ", ", id.c_str(), static_cast<double>(bytes) / 1073741824.0);
        out += buf;
    }
    return out + " GiB";
}

} // namespace nc
