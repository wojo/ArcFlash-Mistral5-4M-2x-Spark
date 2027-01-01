// Modified for ArcFlash (2026), see NOTICE.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "nc_config.h"
#include "af_kv_split.h"
#include "af_kv_attic.h" // [AF:AF_KV_ATTIC] [/AF]

#define NC_CUDA_CHECK(call)                                                      \
    do {                                                                         \
        cudaError_t err__ = (call);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",               \
                         __FILE__, __LINE__, #call, cudaGetErrorString(err__));  \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                        \
    } while (0)

namespace nc {

class AfUploadRing; // [AF:ORDERED_UPLOAD] include/af_upload_ring.h [/AF]

// Exact FP8 Sparse MQA KV Cache row layout (matching Mistral5 sparse_mqa_fp8_cache.py):
//   bytes [0..255]   : K quantized to FP8 E4M3 (256 elements)
//   bytes [256..511] : V quantized to FP8 E4M3 (256 elements)
//   bytes [512..527] : 4x float32 power-of-two (UE8M0) scales [k_s0, k_s1, v_s0, v_s1] (per-128 group)
constexpr int SPARSE_MQA_FP8_ROW_BYTES = 528;
constexpr int KV_PAGE_TOKENS           = 256;
constexpr size_t KV_PAGE_BYTES         = static_cast<size_t>(KV_PAGE_TOKENS) * SPARSE_MQA_FP8_ROW_BYTES; // 135,168 B

// Exact FP8 DSA Indexer K Cache planar page layout (Round 6 Frontier 2):
//   256 tokens per 128B-aligned IndexPage = 33,792 bytes (exact 132 B/tok, 0 extra VRAM!):
//     bytes [0..32767]     : K_idx[256][128] FP8 E4M3 (every row 128B aligned for cp.async.cg.16!)
//     bytes [32768..33791] : scale[256] float32 power-of-two (UE8M0)
constexpr int INDEXER_FP8_ROW_BYTES = 132;
constexpr int INDEXER_PAGE_TOKENS   = 256;
constexpr int INDEXER_PAGE_K_BYTES  = INDEXER_PAGE_TOKENS * 128; // 32,768 B
constexpr int INDEXER_PAGE_BYTES    = INDEXER_PAGE_K_BYTES + INDEXER_PAGE_TOKENS * 4; // 33,792 B
static_assert(INDEXER_PAGE_BYTES == INDEXER_PAGE_TOKENS * INDEXER_FP8_ROW_BYTES,
              "IndexPage must preserve exact 132 B/tok footprint");
static_assert(KV_PAGE_TOKENS == INDEXER_PAGE_TOKENS,
              "Bundled KV and Indexer pages must share 256-token page geometry");
constexpr size_t BUNDLED_9L_PAGE_BYTES = 9ULL * (KV_PAGE_BYTES + INDEXER_PAGE_BYTES); // 1,520,640 B / page

inline int idx_cache_aligned_rows(int rows) {
    return ((rows + INDEXER_PAGE_TOKENS - 1) / INDEXER_PAGE_TOKENS) * INDEXER_PAGE_TOKENS;
}

inline size_t idx_cache_bytes_for_rows(int rows) {
    return static_cast<size_t>(idx_cache_aligned_rows(rows)) * INDEXER_FP8_ROW_BYTES;
}

// Generic quantized linear weight matrix W of logical shape [N, K] (row-major).
// - BF16  : data is __nv_bfloat16[N * K], scale is nullptr.
// - MXFP8 : data is uint8_t (fp8_e4m3)[N * K], scale is uint8_t (UE8M0)[N * (K / 32)].
// - MXFP4 : data is uint8_t (2x fp4_e2m1 per byte)[N * (K / 2)], scale is uint8_t (UE8M0)[N * (K / 32)].
struct LinearWeight {
    void* data       = nullptr;
    uint8_t* scale   = nullptr; // UE8M0 exponents: real_scale = 2^(e - 127)
    int N            = 0;       // Output features (rows)
    int K            = 0;       // Input features (cols, divisible by 32)
    WeightQuantMode mode = WeightQuantMode::BF16;
    __nv_bfloat16* bf16_shadow = nullptr; // Round 3 Bet 1A: optional VRAM-gated pre-dequant BF16 shadow (M > 16)
    uint8_t* scale_lt          = nullptr; // Round 3 Bet 1B: optional 128x4 cuBLASLt MXFP8 tiled scales (M > 16)
    bool mx8_rebase_ok         = false;   // Round 8 W1B: certified all UE8M0 scales in {0} U [10,142] & finite FP8

    // Native FITQ 2.0 fields (active iff mode == WeightQuantMode::FITQ2):
    //   data            : uint32_t* streams repacked to output_major [N/16, K/16, W]
    //   fitq_s_row      : float* [N], pre-multiplied by code unit (s_row[n] * unit)
    //   fitq_sign_in    : uint32_t* [K/32], bit-packed input signs (1 = negate)
    //   fitq_sign_out   : uint32_t* [N/32], bit-packed output signs (nullptr iff fitq_rot_out == 1)
    float*    fitq_s_row       = nullptr;
    uint32_t* fitq_sign_in     = nullptr;
    uint32_t* fitq_sign_out    = nullptr;
    uint8_t*  fitq_u8_shadow   = nullptr; // Round 11 Bet #2: 0-ULP row-contiguous uint8_t [N, K] shadow for fq6 PCA rerank
    uint4*    fitq_optc_shadow = nullptr; // Round 11 Bet #3: 0-ULP pre-expanded Option-C INT8 [N/128, K/64, 512] shadow for K128 prefill
    FitqCode  fitq_code        = FitqCode::NONE;
    uint16_t  fitq_rot_out     = 128;

    size_t data_bytes() const {
        if (mode == WeightQuantMode::BF16)  return static_cast<size_t>(N) * K * 2;
        if (mode == WeightQuantMode::MXFP8) return static_cast<size_t>(N) * K;
        if (mode == WeightQuantMode::FITQ2) {
            return static_cast<size_t>(N / 16) * static_cast<size_t>(K / 16) *
                   static_cast<size_t>(fitq_tile_words(fitq_code)) * sizeof(uint32_t);
        }
        return static_cast<size_t>(N) * (K / 2); // MXFP4, INT4_G32, INT4_G16
    }
    size_t scale_bytes() const {
        if (mode == WeightQuantMode::BF16)     return 0;
        if (mode == WeightQuantMode::FITQ2)    return static_cast<size_t>(N) * sizeof(float);
        if (mode == WeightQuantMode::INT4_G32) return static_cast<size_t>(N) * (K / 32) * 4; // __nv_bfloat162 (scale, bias)
        if (mode == WeightQuantMode::INT4_G16) return static_cast<size_t>(N) * (K / 16) * 4; // __nv_bfloat162 (scale, bias)
        return static_cast<size_t>(N) * (K / 32);
    }
};

// Round 10 P0-A: Single-copy K-major BN=256 striped MXFP4 W2 block (exact 4,352 B = 34 x 128B bursts!).
//   - code[k_in=0..31][p=0..127] : packed (fp4[n_lo] | (fp4[n_hi] << 4)),
//     where n_lo = 16 * (p >> 3) + (p & 7), n_hi = n_lo + 8.
//   - scale[n_local=0..255]      : UE8M0 scale for (k_blk, n_stripe * 256 + n_local).
//   - Total size per expert (128 K-blocks x 3 N-stripes) = 1,671,168 B == 768*2048 + 768*128 (0 B extra!).
struct alignas(128) W2StripeK32 {
    uint8_t code[32][128];
    uint8_t scale[256];
};
static_assert(sizeof(W2StripeK32) == 4352, "W2StripeK32 must be exactly 4352 bytes (34 x 128B)");

// Stacked MXFP4 routed expert weights for one MoE layer:
//   w1_data   : [E, N=4096, K/2=384]   uint8 (packed 2x FP4 E2M1)
//   w1_scale  : [E, N=4096, K/32=24]   uint8 (UE8M0)
//   w2_data   : [E, N=768,  K/2=2048]  uint8 (legacy row-major; nullptr when w2_kmajor is active)
//   w2_scale  : [E, N=768,  K/32=128]  uint8 (legacy row-major; nullptr when w2_kmajor is active)
//   w2_kmajor : [E, 128, 3] W2StripeK32 (single-copy K-major BN=256 layout; 0 B extra GPU memory!)
struct MoeRoutedWeights {
    uint8_t* w1_data       = nullptr;
    uint8_t* w1_scale      = nullptr;
    uint8_t* w2_data       = nullptr;
    uint8_t* w2_scale      = nullptr;
    int num_experts        = 512;
    int hidden_dim         = 4096; // expert_hidden_dim (local per-layer H_local)
    int latent_dim         = 768;  // expert_latent_dim
    W2StripeK32* w2_kmajor = nullptr;

    // Native FITQ 2.0 routed MoE experts (fq3p5, output_major [E, N/16, K/16, 28]):
    bool      is_fitq2         = false;
    uint32_t* fitq_w1_streams  = nullptr; // [E, H_local/16, L/16, 28]
    float*    fitq_w1_srow     = nullptr; // [E, H_local] (pre-multiplied by unit)
    uint32_t* fitq_w1_sign_in  = nullptr; // [L/32] (shared across all E experts)
    uint32_t* fitq_w1_sign_out = nullptr; // [E, H_local/32]
    uint32_t* fitq_w2_streams  = nullptr; // [E, L/16, H_local/16, 28]
    float*    fitq_w2_srow     = nullptr; // [E, L] (pre-multiplied by unit)
    uint32_t* fitq_w2_sign_in  = nullptr; // [E, H_local/32] (per-expert!)
    uint32_t* fitq_w2_sign_out = nullptr; // [E, L/32]
};

// Wide residual connection parameters (num_streams = 3)
struct WideResidualParams {
    __nv_bfloat16* read_logit      = nullptr; // [3]
    __nv_bfloat16* write_logit     = nullptr; // [3]
    __nv_bfloat16* retention_logit = nullptr; // [3]
};

// Per-layer GDP (Gated DeltaProduct) weights (32 layers)
struct GdpLayerWeights {
    LinearWeight wqkv_gate;     // Stacked [wq(3072), wk(9216), wv(4608), wo_gate(1536)] -> [18432, 3072]
    LinearWeight w_decay_beta;  // Stacked [w_decay(24), w_beta(72)] -> [96, 3072] (always BF16)
    LinearWeight w_decay_beta_full; // Round 20 Bet 1 (FITQ2 TP=4): full rank-grouped [160, 5632] BF16 for owner decay_beta
    LinearWeight wo;            // [3072, 1536]
    LinearWeight wo_full;       // Round 23 Bet 2 (FITQ2 TP=4, 12 pre-QP_SMQA blocks): full [5632, 2560] FQ5 for owner wo
    LinearWeight peer_wo;       // [AF:AF_GDP_OWNER_WO] TP2 peer half of wo [5632, 1280] FQ5 (+176 MiB/rank across 40 GDP blocks) [/AF]
    __nv_bfloat16* conv_weight = nullptr; // Stacked [q_conv(3072), k_conv(9216), v_conv(4608)] x 4 -> [16896, 4]
    __nv_bfloat16* A_log       = nullptr; // [24]
    __nv_bfloat16* dt_bias     = nullptr; // [24]
    __nv_bfloat16* o_norm      = nullptr; // [1536]
};

// Per-layer DSA Indexer + Sparse MQA weights (8 main layers + 1 MTP layer)
struct SparseMqaLayerWeights {
    LinearWeight wqkv;          // Stacked [wq(4096), wk(256), wv(256)] -> [4608, 3072]
    LinearWeight wo;            // [3072, 4096]
    LinearWeight wqkv_full;     // Round 20 Bet 3 (FITQ2 TP=4): full [8704, 5632] (32 Q + K + V) for QP SMQA
    LinearWeight wo_full;       // Round 20 Bet 3 (FITQ2 TP=4): full [5632, 8192] for QP SMQA
    // DSA Indexer
    __nv_bfloat16* idx_q_norm_w = nullptr; // [3072] LayerNorm weight
    __nv_bfloat16* idx_q_norm_b = nullptr; // [3072] LayerNorm bias
    LinearWeight idx_wq_b;                 // [512, 3072] (4 heads x 128)
    LinearWeight idx_wk_wproj;             // Stacked [wk(128), weights_proj(4)] -> [132, 3072] (BF16)
    __nv_bfloat16* idx_k_norm_w = nullptr; // [128] LayerNorm weight
    __nv_bfloat16* idx_k_norm_b = nullptr; // [128] LayerNorm bias
    // [AF:AF_QP_SMQA] Only the missing TP2 slices. Decode and short chunks keep using wqkv and wo.
    LinearWeight qp_wq; // [4096, 5632], no duplicate K or V
    LinearWeight qp_wo; // [5632, 4096], includes the other column slice's input signs
    // [/AF]
};

// Per-layer Latent Shortcut MoE weights (28 main layers + 1 MTP layer)
struct MoeLayerWeights {
    __nv_bfloat16* shortcut_read_logit = nullptr; // [3] (main layers only; nullptr for MTP)
    __nv_bfloat16* shortcut_norm       = nullptr; // [3072]
    __nv_bfloat16* gate_weight         = nullptr; // [512, 3072] BF16 (compute in FP32)
    float* router_biases               = nullptr; // [512] FP32
    LinearWeight routed_down_proj;                // [768, 3072]
    __nv_bfloat16* routed_norm         = nullptr; // [768]
    LinearWeight routed_up_proj;                  // [3072, 768]
    MoeRoutedWeights experts;                     // 512 MXFP4 experts (768 <-> 4096)
    LinearWeight shared_w1;                       // [4096, 3072]
    LinearWeight shared_w2;                       // [3072, 4096]
    LinearWeight shared_w1_full;                  // Round 20 Bet 2 (FITQ2 TP=4): full [7168, 5632] permanent Option-C INT8 shadow
    LinearWeight shared_w2_full;                  // Round 20 Bet 2 (FITQ2 TP=4): full [5632, 7168] permanent Option-C INT8 shadow
    // [AF:AF_OWNER_FFN] The other rank's halves, packed. Only the two-rank sequence trunk reads them.
    LinearWeight peer_w1;                         // [3584, 5632]
    LinearWeight peer_w2;                         // [5632, 3584]
    // [/AF]
};

// Per-layer Dense FFN weights (4 layers)
struct DenseFfnLayerWeights {
    LinearWeight w1; // [12288, 3072]
    LinearWeight w2; // [3072, 12288]
};

// Complete Decoder Block (40 blocks in main trunk)
struct DecoderBlockWeights {
    BlockSpec spec;
    __nv_bfloat16* attn_norm = nullptr; // [3072]
    WideResidualParams attn_res;
    __nv_bfloat16* ffn_norm  = nullptr; // [3072] (if ffn != NONE)
    WideResidualParams ffn_res;

    GdpLayerWeights gdp;
    SparseMqaLayerWeights smqa;
    MoeLayerWeights moe;
    DenseFfnLayerWeights dense_ffn;
};

// MTP Drafter Layer weights (1 layer, standard single residual stream, depth=3)
struct MtpWeights {
    __nv_bfloat16* norm_e     = nullptr; // [3072]
    __nv_bfloat16* norm_h     = nullptr; // [3072]
    LinearWeight mtp_linear;             // [3072, 6144] ([e, h] -> dim)
    __nv_bfloat16* attn_norm  = nullptr; // [3072]
    __nv_bfloat16* ffn_norm   = nullptr; // [3072]
    __nv_bfloat16* final_norm = nullptr; // [3072]
    SparseMqaLayerWeights smqa;
    MoeLayerWeights moe;
};

// Optional Two-Stage PCA Draft LM Head (cuts 3x MTP draft LM head traffic by ~70x!)
// Output logits approx: h_proj = h @ V_r^T ([r]), score_v = U_r[v] . h_proj -> top-K_short exact!
struct PcaDraftHead {
    bool enabled         = false;
    int vocab_size       = 262144;
    int dim              = 3072;
    int rank             = 64;
    __nv_bfloat16* V_r   = nullptr; // [rank, dim] BF16 (right singular vectors)
    uint8_t* U_r_fp8     = nullptr; // [vocab_local, rank] FP8 E4M3 (left singular vectors * singular values)
    float* U_r_scale     = nullptr; // [vocab_local] FP32 per-row scale
    bool strided_tiles   = false;   // True when U_r rows are stored as [num_tiles, tile_rows] with local_v = r*num_tiles + tile
    int vocab_local      = 262144;  // Sharded rows per rank on TP>1 (65536 on Flash TP=4; 262144 on Nano TP=1)
    int vocab_row0       = 0;       // Global vocab row offset for this rank (rank * vocab_local)
    int tile_rows        = 1024;    // 512 on Flash TP=4 (128 tiles/rank), 1024 on Nano TP=1 (256 tiles)
};

// [AF:MTP_ADAPTER] include/af_mtp_adapter.h, off unless AF_MTP_ADAPTER names a file
struct MtpAdapterWeights {
    bool enabled = false;
    int dim = 0, rank = 0, depths = 0;
    const __nv_bfloat16 *A = nullptr, *C = nullptr;                             // [rank, dim]
    const __nv_bfloat16 *B = nullptr;                                           // [dim, rank]
    const float *b = nullptr;                                                   // [depths, rank]
    const __nv_bfloat16 *alpha = nullptr, *beta = nullptr, *g = nullptr;        // [depths, dim]
};
// [/AF]

// Top-level Model Weights container
struct VisionWeights;

struct ModelWeights {
    ModelConfig cfg;
    RuntimeConfig rt;
    std::vector<BlockSpec> block_specs;

    __nv_bfloat16* tok_embeddings       = nullptr; // [262144, 3072] BF16
    __nv_bfloat16* wide_readout_logit   = nullptr; // [3] BF16
    __nv_bfloat16* final_norm           = nullptr; // [3072] BF16
    LinearWeight lm_head;                          // [262144, 3072] BF16 or MXFP8 (exact target)
    LinearWeight lm_head_draft;                    // [262144, 3072] MXFP4 (428 MB full-vocab fast MTP drafter!)
    PcaDraftHead pca_draft_head;
    MtpAdapterWeights mtp_adapter; // [AF:MTP_ADAPTER] [/AF]

    std::vector<DecoderBlockWeights> blocks;       // 40 blocks
    MtpWeights mtp;
    // [AF:AF_MTP_MXFP4] Shares everything except five projections. Device
    // allocations belong to device_allocs. Above 16 rows launch_linear would
    // expand MXFP4 into scratch shared by the overlapping MoE and FFN streams.
    MtpWeights mtp_mxfp4;
    const MtpWeights& mtp_for_draft(int rows) const {
        return rows <= 16 && mtp_mxfp4.mtp_linear.data ? mtp_mxfp4 : mtp;
    }
    // [/AF]
    VisionWeights* vision               = nullptr; // Pixtral 30-layer Vision Encoder (~3.11 GiB)

    // Single arena / slab allocations tracked for clean teardown
    std::vector<void*> device_allocs;
    size_t total_gpu_bytes = 0;

    void free_all();
};

// Image span inside a cached token prefix (for safe multimodal prefix reuse & Vision skip!)
struct ImageSpanKey {
    int start_pos     = 0;
    int end_pos       = 0; // exclusive token position of last image_token_id + 1
    int num_tokens    = 0;
    uint64_t hash     = 0;
    uint64_t hash2    = 0; // [AF:IMG_SHA] second half of the digest, 0 with the upstream hash [/AF]
    bool operator==(const ImageSpanKey& o) const {
        return start_pos == o.start_pos && end_pos == o.end_pos &&
               num_tokens == o.num_tokens && hash == o.hash && hash2 == o.hash2;
    }
};

enum class DiskCopy : uint8_t; // [AF:SESSION_DISK] af_session_disk.h [/AF]

// Lightweight Mistral Hybrid Prefix Checkpoint (27.10 MiB for ALL 32 GDP layers + 6 KiB last_hidden!)
// In Paged KV mode, also holds refcounted physical page IDs for ZERO-COPY cross-slot prefix sharing!
struct PrefixCheckpoint {
    int len                         = 0;
    bool mtp_valid                  = false;
    uint32_t numeric_mode_tag       = 0; // Round 3: isolates Track A vs Track B (MX8/QMMA) prefix caches!
    uint64_t lru_seq                = 0; // Round 7: global LRU timestamp for cross-slot prefix pool
    std::vector<int> tokens;
    std::vector<ImageSpanKey> image_spans;
    std::vector<uint32_t> pages;         // Round 7: refcounted physical page IDs (empty in legacy flat mode)
    __nv_bfloat16* gdp_conv_state   = nullptr; // [32, CONV_DIM, 3] (3.09 MiB)
    float* gdp_ssm_state            = nullptr; // [32, 24, 64, 128] (24.00 MiB)
    __nv_bfloat16* last_hidden      = nullptr; // [3072] BF16 (6 KiB)
    // [AF:KV_TXN]
    int     af_pins                 = 0; // > 0: in use by a copy, must not be evicted
    uint8_t af_kind                 = 0; // PrefixKind, for the eviction order
    // [/AF]
    DiskCopy af_disk{};                  // [AF:SESSION_DISK] [/AF]
};

// Round 7 Frontier 1: Dynamic Bundled 9-Layer Paged FP8 KV + Planar IndexPage Pool
//   Physical pool layout:
//     kv_base  : [9, page_capacity, 135168] uint8 (256 rows x 528 B per page)
//     idx_base : [9, page_capacity,  33792] uint8 (existing planar IndexPage!)
//     d_tables : [max_slots, table_stride]  uint32 (logical_page -> physical_page)
struct KvPagePool {
    uint8_t*  kv_base        = nullptr;
    uint8_t*  idx_base       = nullptr;
    uint32_t* d_page_tables  = nullptr;
    int       num_layers     = 9; // 9 for Nano (8+1), 13 for Flash (12+1)
    int       page_capacity  = 0;
    int       max_slots      = 0;
    int       table_stride   = 0; // (max_seq_len + 255) / 256 (e.g. 4096 for 1M ctx)
    size_t    total_bytes    = 0;
    // [AF:SESS]
    AfUploadRing* af_ring    = nullptr;                    // ordered table uploads, owned by the engine
    // [AF:AF_KV_SPLIT] With the split on, page_capacity counts 512 token bundles, every layer has one more page (the dump page, id
    // page_capacity) and scratch_pages follow the last layer. See af_kv_split.h.
    int       split_rank     = -1; // rank of this engine, -1 = every rank stores every row
    int       scratch_pages  = 0;
    int page_tokens() const { return split_rank >= 0 ? KVS_BUNDLE_TOKENS : KV_PAGE_TOKENS; } // sequence tokens per entry of slot_pages
    int layer_pages() const { return page_capacity + (split_rank >= 0 ? 1 : 0); }            // physical pages from one layer to the next
    int max_slot_pages() const { return table_stride / (page_tokens() / KV_PAGE_TOKENS); }
    // Bank R of a slot: bundle number -> physical page. Same as slot_table_dev with the split off.
    uint32_t* slot_bundles_dev(int slot) const {
        return d_page_tables ? (d_page_tables + static_cast<size_t>(slot) * table_stride) : nullptr;
    }
    // [/AF]

    std::vector<uint32_t> refcount;
    // [AF:SESSION_DISK] a number for the contents of each page, new with every allocation. Empty with session files off.
    std::vector<uint64_t> page_uid;
    uint64_t uid_seq = 0;
    // [/AF]
    std::vector<uint32_t> free_list;
    std::vector<std::vector<uint32_t>> slot_pages;

    // [AF:AF_KV_ATTIC]
    AfAtticPtr af_attic;
    bool allocate(int capacity_pages, int num_slots, int max_seq_len, int n_smqa_layers = 9, AfAtticPtr loan = {});
    // [/AF]
    void free_all();

    int free_page_count() const { return static_cast<int>(free_list.size()); }
    int used_page_count() const { return page_capacity - static_cast<int>(free_list.size()); }
    int kv_layer_stride_rows() const { return layer_pages() * KV_PAGE_TOKENS; } // [AF:AF_KV_SPLIT] was page_capacity [/AF]

    uint32_t* slot_table_dev(int slot) const {
        // [AF:AF_KV_SPLIT] bank W: logical page -> own page or dump page
        if (split_rank >= 0 && d_page_tables) return d_page_tables + static_cast<size_t>(max_slots + slot) * table_stride;
        // [/AF]
        return d_page_tables ? (d_page_tables + static_cast<size_t>(slot) * table_stride) : nullptr;
    }

    uint32_t alloc_page();
    void inc_ref(uint32_t phys);
    void dec_ref(uint32_t phys);
    void release_slot(int slot);
    void sync_slot_table(int slot, int from_page, cudaStream_t stream);
    bool verify_invariants() const;
};

// Recurrent & KV state for one active sequence (single-stream / multi-slot)
struct SequenceState {
    int max_seq_len = 0;
    int cur_pos     = 0; // Current committed token count

    // Default Nano-95B compile-time constants (kept for legacy tests & Nano fast paths)
    static constexpr int CONV_DIM  = 3072 + 9216 + 4608; // 16896
    static constexpr int CONV_HIST = 3;                  // kernel_size - 1
    static constexpr int GDP_RING_SLOTS = 8;             // 8-slot conv ring (zero-copy rollback up to K=6!)
    static constexpr int GDP_SPEC_MAX   = 6;             // max speculative rows t=1..6 per step
    static constexpr size_t CONV_LAYER_ELEMS = static_cast<size_t>(CONV_DIM) * CONV_HIST;
    static constexpr size_t SSM_LAYER_ELEMS  = 24ULL * 64ULL * 128ULL;
    static constexpr size_t SSM_REPLAY_LAYER_FLOATS = 24ULL + 24ULL * 3ULL * 128ULL + 24ULL * 3ULL * 64ULL;
    static constexpr size_t SSM_REPLAY_BANK_FLOATS  = static_cast<size_t>(GDP_SPEC_MAX) * 32ULL * SSM_REPLAY_LAYER_FLOATS;

    // Runtime-parameterized GDP & SMQA geometry (supports both Nano TP=1 and Flash TP=4!)
    int    n_gdp_layers = 32;
    int    n_gdp_heads  = 24;
    int    conv_dim     = CONV_DIM;
    int    n_smqa_total = 9;
    size_t conv_layer_elems() const { return static_cast<size_t>(conv_dim) * CONV_HIST; }
    size_t ssm_layer_elems()  const { return static_cast<size_t>(n_gdp_heads) * 64ULL * 128ULL; }
    size_t ssm_replay_layer_floats() const {
        size_t g_pad = (static_cast<size_t>(n_gdp_heads) + 3ULL) & ~3ULL; // 16-byte aligned for float4 K loads
        return g_pad + static_cast<size_t>(n_gdp_heads) * (3ULL * 128ULL + 3ULL * 64ULL);
    }
    size_t ssm_replay_bank_floats() const {
        return static_cast<size_t>(GDP_SPEC_MAX) * static_cast<size_t>(n_gdp_layers) * ssm_replay_layer_floats();
    }

    __nv_bfloat16* gdp_conv_ring  = nullptr; // [5, n_gdp_layers, conv_dim, 3]
    float*         gdp_ssm_anchor = nullptr; // [n_gdp_layers, n_gdp_heads, 64, 128]
    float*         gdp_ssm_replay = nullptr; // [2, 3, n_gdp_layers, ssm_replay_layer_floats]
    int     gdp_committed_buf     = 0;       // Active committed conv ring index in 0..4
    uint8_t gdp_pending_tau       = 0;       // 0..3 accepted spec rows pending deferred replay into anchor
    uint8_t gdp_replay_read_bank  = 0;       // 0 or 1: bank holding pending replay records

    __nv_bfloat16* gdp_conv_state_ptr() const {
        return gdp_conv_ring + static_cast<size_t>(gdp_committed_buf) * static_cast<size_t>(n_gdp_layers) * conv_layer_elems();
    }
    float* gdp_ssm_state_ptr() const {
        return gdp_ssm_anchor;
    }

    // Main Sparse MQA layers + 1 MTP Sparse MQA layer (9 for Nano, 13 for Flash)
    uint8_t* smqa_kv_cache     = nullptr;
    uint8_t* smqa_idx_cache    = nullptr;
    uint32_t* smqa_page_table  = nullptr; // non-null in Paged KV mode (device pointer [table_stride])
    int kv_layer_stride_rows   = 0;       // max_seq_len in flat mode; pool.page_capacity * 256 in paged mode
    bool owns_kv_alloc         = true;
    int mtp_pos                = 0;
    __nv_bfloat16* d_mtp_hidden = nullptr; // [dim] BF16 worker-resident MTP prev hidden (eliminates d=0 RDMA broadcast!)
    bool mtp_hidden_synced      = false;   // Master-side flag: all TP ranks hold identical d_mtp_hidden for this slot

    // Native Mistral Hybrid Prefix Cache (legacy slot-local checkpoints, allocated ONLY in flat mode;
    // in Paged KV mode, global_prefixes_ holds cross-slot shared checkpoints!)
    PrefixCheckpoint prompt_ckpt;
    PrefixCheckpoint gen_ckpt;
    uint64_t last_used_seq  = 0;

    size_t total_state_bytes = 0;

    void allocate(const ModelConfig& cfg, int max_len, bool paged_mode = false, int tp_world = 1);
    void reset(cudaStream_t stream);
    void clear_prefix_cache();
    void save_checkpoint(PrefixCheckpoint& dst, const std::vector<int>& toks,
                         const std::vector<ImageSpanKey>& img_spans,
                         const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                         int dim, cudaStream_t stream, uint32_t numeric_mode_tag = 0);
    void restore_checkpoint(const PrefixCheckpoint& src, __nv_bfloat16* d_last_hidden_out,
                            int dim, cudaStream_t stream);
    void free_all();
};

// Round 6 + Round 13 + v1.3: Bit-identical multi-rank GPU conditional stopping-time config for Fused MTP+Trunk+Verify Super-Graph!
struct FusedSpecCondCfg {
    float   sw_ema[6];      // session Rao-Blackwellized survival EMAs (0..5)
    int32_t k_min;          // minimum draft depth (1..6)
    int32_t k_max;          // maximum draft depth (1..6 on FITQ2 TP=2 with AF_MTP_ADAPT_K6, 1..5 default, 1..4 on TP=4)
    float   rho;            // opportunity cost (tok/ms)
    float   cost_k2_ms;     // marginal latency K=1 -> K=2
    float   cost_k3_ms;     // marginal latency K=2 -> K=3
    float   cost_k4_ms;     // marginal latency K=3 -> K=4
    float   q_k4_thresh;    // min q & p_max across d=0..2 to trigger K=4
    float   cost_k5_ms;     // Round 13 FITQ2 TP=2: marginal latency K=4 -> K=5 (R=6 stays NM=1 + W2 SPLIT_K=2!)
    float   q_k5_thresh;    // Round 13 FITQ2 TP=2: min q across d=0..3 to trigger K=5
    float   cost_k6_ms;     // v1.3 AF_MTP_ADAPT_K6: marginal latency K=5 -> K=6
    float   q_k6_thresh;    // v1.3 AF_MTP_ADAPT_K6: min q across d=0..4 to trigger K=6
    int32_t is_master;      // 1 on rank 0, 0 on workers
    int32_t is_greedy;      // 1 when B=1 lane runs greedy T=0 with P809 T=1 argmax confidence
};

// Round 7 Bet C + Round 18 D4: Multi-lane (B=2..8) zero-sync 4-rank CUDA 13 conditional super-graph config & device state!
struct FusedMultiSpecCfg {
    int32_t B;                       // 2..8
    int32_t r_cap;                   // max total trunk rows R (<= 4*B, <= 32)
    int32_t is_master;               // 1 on rank 0, 0 on workers
    int32_t mtp_score_stride;
    int32_t kv_layer_stride_rows;
    float   rho;                     // aggregate opportunity cost (agg tok/ms)
    float   cost_k2_ms;              // marginal latency per lane K=1 -> K=2
    float   cost_k3_ms;              // marginal latency per lane K=2 -> K=3
    float   cost_k4_ms;              // Round 13 R3 (FITQ2 TP=2): marginal latency per lane K=3 -> K=4 (within r_cap=4*B!)
    float   q_k4_thresh;             // Round 13 R3 (FITQ2 TP=2): min q across d=0..2 to promote 1 hot lane to K=4
    float   cliff_16_ms;             // Round 18 D4 (FITQ2 TP=4 B=5..8): fixed latency cliff when crossing R=16 -> 17+ (NM=2->3 + d=1 wave)
    int32_t k_min[8];                // per-lane min depth (1..3)
    int32_t k_max[8];                // per-lane max depth (1..4 on FITQ2 TP=2, 1..3 elsewhere)
    int32_t mtp_base_pos[8];
    float   sw_ema[8][4];            // [b][d] survival EMA
    float   draft_temp[8][4];        // [b][d] proposal temperature
    float   draft_minp[8][4];        // [b][d] proposal min_p
    float   target_temp[8];
    float   target_minp[8];
    uint64_t rng_key[8];
    uint64_t rng_step[8];
    uint8_t*        kv_cache[8];
    uint8_t*        idx_cache[8];
    const uint32_t* page_table[8];
    // [AF:AF_MULTI] All zero = upstream. Meaning of the bits: include/af_multi_decide.h.
    int32_t af_flags;                // nc::afm::F_*
    int32_t af_lanes;                // lane count captured in the trunk graph (AF_GRAPH_CANON), 0 = B
    int32_t af_prewarm_rows;         // trunk row count to capture with F_PREWARM
    float   af_cost_k1_ms;           // cost of the first draft row (AF_MULTI_K0)
    int32_t af_kind[8];              // nc::afm::KIND_*
    int32_t af_copy_k[8];            // draft length of copy lanes
    int32_t af_copy_tok[8][4];       // draft tokens of copy lanes
    // [/AF]
};

struct FusedMultiSpecState {
    int32_t m1;
    int32_t m2;
    int32_t m3;
    int32_t active_d1[8];  // logical lane indices continuing to d=1
    int32_t active_d2[8];  // logical lane indices continuing to d=2
    int32_t active_d3[8];  // logical lane indices continuing to d=3 (Round 13 R3: m3 in {0, 1})
    float   w1_est[8];     // per-lane d=0 estimated w1 (used at d=2 decision)
    float   w2_est[8];     // per-lane d=1 estimated w2 (used at d=2/d=3 decision)
};

// Sampling parameters (defaults match Mistral5 README recommendations)
struct SamplingParams {
    float temperature = 1.0f;
    float top_p       = 1.0f;
    float min_p       = 0.005f;
    int max_tokens    = 512;
    uint64_t seed     = 42;
    bool greedy       = false;
    std::vector<int> stop_token_ids;
};

} // namespace nc
