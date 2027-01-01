// Modified for ArcFlash (2026), see NOTICE.
#include "af_knobs.h"
#include "af_mtp_adapter.h" // [AF:MTP_ADAPTER] [/AF]
#include "af_tensor_pages.h" // [AF:AF_TENSOR_PAGES] [/AF]
#include "nc_weights.h"
#include "nc_kernels.cuh"
#include "nc_vision.h"
#include "nc_weight_overlay.h"
#include "af_mem.h" // [AF:MEM]
#include "af_vision_stream.h" // [/AF]

#include <algorithm>
#include <cctype>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <malloc.h>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

namespace nc {

namespace {

// Minimal JSON field extractors for params.json (zero external dependencies)
bool extract_json_int_field(const std::string& text, const std::string& key, int& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p = text.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) ++p;
    if (p >= text.size() || (!std::isdigit(static_cast<unsigned char>(text[p])) && text[p] != '-')) return false;
    out = std::atoi(text.c_str() + p);
    return true;
}

bool extract_json_float_field(const std::string& text, const std::string& key, float& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p = text.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) ++p;
    if (p >= text.size() || (!std::isdigit(static_cast<unsigned char>(text[p])) && text[p] != '-' && text[p] != '.')) return false;
    out = std::strtof(text.c_str() + p, nullptr);
    return true;
}

bool extract_json_string_field(const std::string& text, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p = text.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = text.find('"', p + 1);
    if (p == std::string::npos) return false;
    size_t e = text.find('"', p + 1);
    if (e == std::string::npos) return false;
    out = text.substr(p + 1, e - p - 1);
    return true;
}

std::string extract_json_object_block(const std::string& text, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t p = text.find(pat);
    if (p == std::string::npos) return {};
    p = text.find('{', p + pat.size());
    if (p == std::string::npos) return {};
    int depth = 1;
    size_t i = p + 1;
    while (i < text.size() && depth > 0) {
        if (text[i] == '"') {
            ++i;
            while (i < text.size() && text[i] != '"') {
                if (text[i] == '\\') ++i;
                ++i;
            }
        } else if (text[i] == '{') {
            ++depth;
        } else if (text[i] == '}') {
            --depth;
        }
        ++i;
    }
    return text.substr(p, i - p);
}

bool load_config_json_fallback(const std::string& model_dir, ModelConfig& cfg) {
    std::ifstream f(model_dir + "/config.json");
    if (!f.is_open()) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string txt = ss.str();

    extract_json_int_field(txt, "hidden_size", cfg.dim);
    extract_json_int_field(txt, "head_dim", cfg.attn_head_dim);
    extract_json_int_field(txt, "intermediate_size", cfg.dense_hidden_dim);
    extract_json_int_field(txt, "num_attention_heads", cfg.attn_n_heads);
    extract_json_int_field(txt, "num_key_value_heads", cfg.attn_n_kv_heads);
    extract_json_int_field(txt, "vocab_size", cfg.vocab_size);
    extract_json_int_field(txt, "max_position_embeddings", cfg.max_position_embeddings);
    extract_json_float_field(txt, "rms_norm_eps", cfg.norm_eps);
    extract_json_float_field(txt, "activation_tanh_clamp_scale", cfg.clamp_scale);
    extract_json_string_field(txt, "hybrid_layer_pattern", cfg.hybrid_layer_pattern);
    cfg.n_sublayers = static_cast<int>(cfg.hybrid_layer_pattern.size());

    extract_json_int_field(txt, "index_topk", cfg.dsa_topk);
    extract_json_int_field(txt, "index_n_heads", cfg.dsa_n_heads);
    extract_json_int_field(txt, "index_head_dim", cfg.dsa_head_dim);
    extract_json_float_field(txt, "indexer_norm_eps", cfg.dsa_norm_eps);

    extract_json_int_field(txt, "n_routed_experts", cfg.moe_num_experts);
    extract_json_int_field(txt, "num_experts_per_tok", cfg.moe_top_k);
    extract_json_float_field(txt, "routed_scaling_factor", cfg.moe_routed_scale);
    extract_json_int_field(txt, "moe_intermediate_size", cfg.moe_expert_hidden_dim);
    extract_json_int_field(txt, "moe_latent_size", cfg.moe_latent_dim);
    std::string bias_space;
    if (extract_json_string_field(txt, "router_bias_space", bias_space)) {
        cfg.moe_router_bias_logit = (bias_space == "logit");
    }
    cfg.moe_shared_hidden_dim = cfg.moe_expert_hidden_dim;

    extract_json_int_field(txt, "linear_num_key_heads", cfg.gdp_n_qk_heads);
    extract_json_int_field(txt, "linear_num_value_heads", cfg.gdp_n_v_heads);
    extract_json_int_field(txt, "linear_key_head_dim", cfg.gdp_qk_head_dim);
    extract_json_int_field(txt, "linear_value_head_dim", cfg.gdp_v_head_dim);
    extract_json_int_field(txt, "linear_conv_kernel_dim", cfg.gdp_conv_kernel);
    extract_json_int_field(txt, "linear_num_householder", cfg.gdp_num_householder);
    extract_json_float_field(txt, "linear_decay_lower_bound", cfg.gdp_decay_lower_bound);

    extract_json_int_field(txt, "num_residual_streams", cfg.num_residual_streams);
    extract_json_float_field(txt, "wide_residual_max_forget", cfg.wide_max_forget);
    cfg.mtp_n_layers = 1;
    cfg.mtp_depth    = 3;

    cfg.n_blocks = cfg.n_gdp_layers() + cfg.n_smqa_layers();
    // [AF:TINY_MODEL] a cut down test checkpoint keeps the Flash code paths
    if (cfg.dim == 5632 && (cfg.n_blocks == 52 || af(AF_TINY_MODEL))) {
    // [/AF]
        cfg.profile = ModelProfile::FLASH_422B;
    } else if (cfg.dim == 3072 && cfg.n_blocks == 40) {
        cfg.profile = ModelProfile::NANO_95B;
    } else {
        cfg.profile = ModelProfile::GENERIC;
    }
    std::printf("[loader] Parsed config.json [%s]: dim=%d, blocks=%d (%d GDP + %d SMQA, %d MoE + %d Dense), "
                "attn_heads=%d, dsa_heads=%d, gdp_heads=%d, moe=(E=%d, L=%d, H=%d, bias=%s), gdp_decay_lb=%.1f\n",
                cfg.profile_name(),
                cfg.dim, cfg.n_blocks, cfg.n_gdp_layers(), cfg.n_smqa_layers(),
                cfg.n_moe_layers(), cfg.n_dense_layers(),
                cfg.attn_n_heads, cfg.dsa_n_heads, cfg.gdp_n_v_heads,
                cfg.moe_num_experts, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim,
                cfg.moe_router_bias_logit ? "logit" : "score",
                cfg.gdp_decay_lower_bound);
    return true;
}

bool load_params_json(const std::string& model_dir, ModelConfig& cfg) {
    std::ifstream f(model_dir + "/params.json");
    if (!f.is_open()) {
        if (load_config_json_fallback(model_dir, cfg)) return true;
        std::printf("[loader] params.json and config.json not found in %s, using Nano-95B defaults.\n", model_dir.c_str());
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string txt = ss.str();

    extract_json_int_field(txt, "dim", cfg.dim);
    extract_json_int_field(txt, "n_layers", cfg.n_sublayers);
    extract_json_int_field(txt, "head_dim", cfg.attn_head_dim);
    extract_json_int_field(txt, "hidden_dim", cfg.dense_hidden_dim);
    extract_json_int_field(txt, "n_heads", cfg.attn_n_heads);
    extract_json_int_field(txt, "n_kv_heads", cfg.attn_n_kv_heads);
    extract_json_int_field(txt, "vocab_size", cfg.vocab_size);
    extract_json_int_field(txt, "max_position_embeddings", cfg.max_position_embeddings);
    extract_json_float_field(txt, "norm_eps", cfg.norm_eps);
    extract_json_float_field(txt, "squared_relu_tanh_clamp_scale", cfg.clamp_scale);
    extract_json_string_field(txt, "hybrid_layer_pattern", cfg.hybrid_layer_pattern);

    std::string dsa_blk = extract_json_object_block(txt, "dsa");
    if (!dsa_blk.empty()) {
        extract_json_int_field(dsa_blk, "topk", cfg.dsa_topk);
        extract_json_int_field(dsa_blk, "n_heads", cfg.dsa_n_heads);
        extract_json_int_field(dsa_blk, "head_dim", cfg.dsa_head_dim);
        extract_json_float_field(dsa_blk, "norm_eps", cfg.dsa_norm_eps);
    }

    std::string moe_blk = extract_json_object_block(txt, "moe");
    if (!moe_blk.empty()) {
        extract_json_int_field(moe_blk, "num_experts", cfg.moe_num_experts);
        extract_json_int_field(moe_blk, "num_experts_per_tok", cfg.moe_top_k);
        extract_json_float_field(moe_blk, "routed_scale", cfg.moe_routed_scale);
        extract_json_int_field(moe_blk, "expert_hidden_dim", cfg.moe_expert_hidden_dim);
        extract_json_int_field(moe_blk, "expert_latent_dim", cfg.moe_latent_dim);
        std::string bias_space;
        if (extract_json_string_field(moe_blk, "router_bias_space", bias_space)) {
            cfg.moe_router_bias_logit = (bias_space == "logit");
        }
        cfg.moe_shared_hidden_dim = cfg.moe_expert_hidden_dim;
    }

    std::string gdp_blk = extract_json_object_block(txt, "gdp");
    if (!gdp_blk.empty()) {
        extract_json_int_field(gdp_blk, "n_qk_heads", cfg.gdp_n_qk_heads);
        extract_json_int_field(gdp_blk, "n_v_heads", cfg.gdp_n_v_heads);
        extract_json_int_field(gdp_blk, "qk_head_dim", cfg.gdp_qk_head_dim);
        extract_json_int_field(gdp_blk, "v_head_dim", cfg.gdp_v_head_dim);
        extract_json_int_field(gdp_blk, "conv_kernel_size", cfg.gdp_conv_kernel);
        extract_json_int_field(gdp_blk, "num_householder", cfg.gdp_num_householder);
        std::string decay_blk = extract_json_object_block(gdp_blk, "decay");
        if (!decay_blk.empty()) {
            extract_json_float_field(decay_blk, "lower_bound", cfg.gdp_decay_lower_bound);
        }
    }

    std::string mtp_blk = extract_json_object_block(txt, "mtp");
    if (!mtp_blk.empty()) {
        extract_json_int_field(mtp_blk, "n_layers", cfg.mtp_n_layers);
        extract_json_int_field(mtp_blk, "depth", cfg.mtp_depth);
    }

    cfg.n_blocks = cfg.n_gdp_layers() + cfg.n_smqa_layers();
    // [AF:TINY_MODEL] a cut down test checkpoint keeps the Flash code paths
    if (cfg.dim == 5632 && (cfg.n_blocks == 52 || af(AF_TINY_MODEL))) {
    // [/AF]
        cfg.profile = ModelProfile::FLASH_422B;
    } else if (cfg.dim == 3072 && cfg.n_blocks == 40) {
        cfg.profile = ModelProfile::NANO_95B;
    } else {
        cfg.profile = ModelProfile::GENERIC;
    }
    std::printf("[loader] Parsed params.json [%s]: dim=%d, blocks=%d (%d GDP + %d SMQA, %d MoE + %d Dense), "
                "attn_heads=%d, dsa_heads=%d, gdp_heads=%d, moe=(E=%d, L=%d, H=%d, bias=%s), gdp_decay_lb=%.1f\n",
                cfg.profile_name(),
                cfg.dim, cfg.n_blocks, cfg.n_gdp_layers(), cfg.n_smqa_layers(),
                cfg.n_moe_layers(), cfg.n_dense_layers(),
                cfg.attn_n_heads, cfg.dsa_n_heads, cfg.gdp_n_v_heads,
                cfg.moe_num_experts, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim,
                cfg.moe_router_bias_logit ? "logit" : "score",
                cfg.gdp_decay_lower_bound);
    return true;
}

// Minimal, zero-dependency Safetensors header parser (handles 77,432+ tensors cleanly & fast)
struct TensorView {
    int shard_idx      = -1;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_off  = 0;
    uint64_t data_size = 0;
};

struct MappedShard {
    int fd        = -1;
    void* base    = nullptr;
    size_t length = 0;
    uint64_t data_start = 0;
};

// [AF:AF_TENSOR_PAGES] Keep mapped uploads live until their stream is done.
// A group can include a matrix plus scales, or a stack of Q/K/V slices.
// The destructor also covers an early return with copies already queued.
struct AfPageUploads {
    const AfTensorPages& pages;
    cudaStream_t stream;
    std::vector<AfTensorPages::Read> reads;

    AfPageUploads(const AfTensorPages& p, cudaStream_t s) : pages(p), stream(s) {}
    void hold(const void* ptr, size_t bytes) {
        if (pages.enabled()) reads.emplace_back(pages.read(ptr, bytes));
    }
    ~AfPageUploads() {
        if (!reads.empty() && pages.evicting()) {
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
};
// [/AF]

class SafetensorsArchive {
public:
    // [AF:AF_TENSOR_PAGES]
    explicit SafetensorsArchive(bool evict) : pages(af(AF_TENSOR_PAGES) != 0, evict) {}
    AfTensorPages pages;
    // [/AF]
    ~SafetensorsArchive() { close_all(false); }

    bool open_dir(const std::string& dir) {
        std::vector<std::string> files;
        DIR* dp = opendir(dir.c_str());
        if (!dp) {
            std::fprintf(stderr, "[loader] Failed to open directory: %s\n", dir.c_str());
            return false;
        }
        while (struct dirent* ent = readdir(dp)) {
            std::string name = ent->d_name;
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                files.push_back(dir + "/" + name);
            }
        }
        closedir(dp);
        std::sort(files.begin(), files.end());
        if (files.empty()) {
            std::fprintf(stderr, "[loader] No .safetensors files found in %s\n", dir.c_str());
            return false;
        }

        for (const auto& fpath : files) {
            int fd = open(fpath.c_str(), O_RDONLY);
            if (fd < 0) {
                std::fprintf(stderr, "[loader] Failed to open %s\n", fpath.c_str());
                return false;
            }
            struct stat st{};
            if (fstat(fd, &st) != 0 || st.st_size < 16) {
                close(fd);
                return false;
            }
            void* base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (base == MAP_FAILED) {
                close(fd);
                std::fprintf(stderr, "[loader] mmap failed for %s\n", fpath.c_str());
                return false;
            }
            // [AF:AF_TENSOR_PAGES] Avoid whole-file lookahead for rank-local slices.
            pages.add(fd, base, static_cast<size_t>(st.st_size));
            madvise(base, static_cast<size_t>(st.st_size), pages.enabled() ? MADV_RANDOM : MADV_SEQUENTIAL);
            posix_fadvise(fd, 0, 0, pages.enabled() ? POSIX_FADV_RANDOM : POSIX_FADV_SEQUENTIAL);
            // [/AF]
            uint64_t hlen = 0;
            std::memcpy(&hlen, base, sizeof(uint64_t));
            if (8 + hlen > static_cast<uint64_t>(st.st_size)) {
                munmap(base, static_cast<size_t>(st.st_size));
                close(fd);
                return false;
            }

            int shard_idx = static_cast<int>(shards_.size());
            shards_.push_back({fd, base, static_cast<size_t>(st.st_size), 8 + hlen});

            auto header_pages = pages.read(base, 8 + hlen); // [AF:AF_TENSOR_PAGES] [/AF]
            std::string header(static_cast<const char*>(base) + 8, static_cast<size_t>(hlen));
            if (!parse_header(header, shard_idx, tensors_)) {
                std::fprintf(stderr, "[loader] Failed to parse safetensors header in %s\n", fpath.c_str());
                return false;
            }
        }
        std::printf("[loader] Indexed %zu tensors across %zu safetensors shards.\n",
                    tensors_.size(), shards_.size());
        return true;
    }

    bool apply_overlay(const std::string& overlay_path) {
        if (overlay_path.empty()) return true;
        std::string fpath = resolve_weight_overlay_path(overlay_path);
        int fd = open(fpath.c_str(), O_RDONLY);
        if (fd < 0) {
            std::fprintf(stderr, "[loader] Failed to open weight overlay: %s\n", fpath.c_str());
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            close(fd);
            std::fprintf(stderr, "[loader] Invalid weight overlay file: %s\n", fpath.c_str());
            return false;
        }
        void* base = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            close(fd);
            std::fprintf(stderr, "[loader] mmap failed for weight overlay: %s\n", fpath.c_str());
            return false;
        }
        madvise(base, static_cast<size_t>(st.st_size), pages.enabled() ? MADV_RANDOM : MADV_SEQUENTIAL);
        posix_fadvise(fd, 0, 0, pages.enabled() ? POSIX_FADV_RANDOM : POSIX_FADV_SEQUENTIAL);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, sizeof(uint64_t));
        if (8 + hlen > static_cast<uint64_t>(st.st_size)) {
            munmap(base, static_cast<size_t>(st.st_size));
            close(fd);
            std::fprintf(stderr, "[loader] Truncated header in weight overlay: %s\n", fpath.c_str());
            return false;
        }
        pages.add(fd, base, static_cast<size_t>(st.st_size)); // [AF:AF_TENSOR_PAGES] [/AF]

        int shard_idx = static_cast<int>(shards_.size());
        shards_.push_back({fd, base, static_cast<size_t>(st.st_size), 8 + hlen});

        auto header_pages = pages.read(base, 8 + hlen); // [AF:AF_TENSOR_PAGES] [/AF]
        std::string header(static_cast<const char*>(base) + 8, static_cast<size_t>(hlen));
        std::unordered_map<std::string, TensorView> overlay_tensors;
        if (!parse_header(header, shard_idx, overlay_tensors)) {
            std::fprintf(stderr, "[loader] Failed to parse safetensors header in overlay %s\n", fpath.c_str());
            return false;
        }

        OverlayApplyStats stats{};
        if (!validate_and_apply_weight_overlay(tensors_, overlay_tensors, fpath, &stats)) {
            return false;
        }
        std::printf("[loader] Applied weight overlay %s (%zu tensors overridden%s).\n",
                    fpath.c_str(), stats.overridden,
                    stats.qscales_invalidated > 0
                        ? (", " + std::to_string(stats.qscales_invalidated) + " base qscales invalidated").c_str()
                        : "");
        return true;
    }

    const TensorView* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it == tensors_.end()) ? nullptr : &it->second;
    }

    // [AF:AF_VISION_RESIDENCY] file of a tensor and its position there
    int      file(const TensorView& tv) const { return shards_[tv.shard_idx].fd; }
    uint64_t file_offset(const TensorView& tv) const { return shards_[tv.shard_idx].data_start + tv.data_off; }
    // [/AF]
    // [AF:AF_MEM_ADMIT]
    std::vector<AfTensorSize> sizes() const {
        std::vector<AfTensorSize> out;
        out.reserve(tensors_.size());
        for (const auto& [name, tv] : tensors_) out.push_back({name, tv.data_size, tv.shape.empty() ? 1 : tv.shape[0]});
        return out;
    }
    // [/AF]

    const uint8_t* ptr(const TensorView& tv) const {
        const auto& sh = shards_[tv.shard_idx];
        return static_cast<const uint8_t*>(sh.base) + sh.data_start + tv.data_off;
    }

    void evict_pages_now() {
        for (auto& sh : shards_) {
            if (sh.base) madvise(sh.base, sh.length, MADV_DONTNEED);
            if (sh.fd >= 0) posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }

    void close_all(bool evict_page_cache) {
        for (auto& sh : shards_) {
            if (sh.base) {
                if (evict_page_cache) {
                    madvise(sh.base, sh.length, MADV_DONTNEED);
                }
                munmap(sh.base, sh.length);
                sh.base = nullptr;
            }
            if (sh.fd >= 0) {
                if (evict_page_cache) {
                    posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
                }
                close(sh.fd);
                sh.fd = -1;
            }
        }
        shards_.clear();
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }

    static bool parse_string(const std::string& s, size_t& i, std::string& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        return true;
    }

    static bool parse_int64(const std::string& s, size_t& i, int64_t& out) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') { neg = true; ++i; }
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        int64_t val = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            val = val * 10 + (s[i++] - '0');
        }
        out = neg ? -val : val;
        return true;
    }

    static void skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        if (s[i] == '"') {
            std::string tmp;
            parse_string(s, i, tmp);
        } else if (s[i] == '{' || s[i] == '[') {
            char open_c = s[i], close_c = (open_c == '{') ? '}' : ']';
            int depth = 1;
            ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') {
                    std::string tmp;
                    parse_string(s, i, tmp);
                } else {
                    if (s[i] == open_c) ++depth;
                    else if (s[i] == close_c) --depth;
                    ++i;
                }
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        }
    }

    bool parse_header(const std::string& s, int shard_idx,
                      std::unordered_map<std::string, TensorView>& out_map) {
        size_t i = 0;
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') return false;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') break;
            std::string key;
            if (!parse_string(s, i, key)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;

            if (key == "__metadata__") {
                skip_value(s, i);
            } else {
                skip_ws(s, i);
                if (i >= s.size() || s[i] != '{') return false;
                ++i;
                TensorView tv;
                tv.shard_idx = shard_idx;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == '}') { ++i; break; }
                    std::string fkey;
                    if (!parse_string(s, i, fkey)) return false;
                    skip_ws(s, i);
                    if (i >= s.size() || s[i] != ':') return false;
                    ++i;
                    if (fkey == "dtype") {
                        parse_string(s, i, tv.dtype);
                    } else if (fkey == "shape") {
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == '[') ++i;
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (s[i] == ']') { ++i; break; }
                            int64_t dim = 0;
                            parse_int64(s, i, dim);
                            tv.shape.push_back(dim);
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                    } else if (fkey == "data_offsets") {
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == '[') ++i;
                        int64_t a = 0, b = 0;
                        parse_int64(s, i, a);
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ',') ++i;
                        parse_int64(s, i, b);
                        skip_ws(s, i);
                        if (i < s.size() && s[i] == ']') ++i;
                        tv.data_off = static_cast<uint64_t>(a);
                        tv.data_size = static_cast<uint64_t>(b - a);
                    } else {
                        skip_value(s, i);
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
                out_map.emplace(std::move(key), std::move(tv));
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') ++i;
        }
        return true;
    }

    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorView> tensors_;
};

void* alloc_gpu(ModelWeights& w, size_t bytes) {
    void* ptr = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&ptr, bytes));
    w.device_allocs.push_back(ptr);
    w.total_gpu_bytes += bytes;
    return ptr;
}

template <typename T>
T* upload_tensor(const SafetensorsArchive& arc, ModelWeights& w, const std::string& name, cudaStream_t stream) {
    const TensorView* tv = arc.find(name);
    if (!tv) {
        std::fprintf(stderr, "[loader] Missing required tensor: %s\n", name.c_str());
        return nullptr;
    }
    void* dst = alloc_gpu(w, tv->data_size);
    // [AF:AF_TENSOR_PAGES]
    AfPageUploads uploads(arc.pages, stream);
    uploads.hold(arc.ptr(*tv), tv->data_size);
    // [/AF]
    NC_CUDA_CHECK(cudaMemcpyAsync(dst, arc.ptr(*tv), tv->data_size, cudaMemcpyHostToDevice, stream));
    return static_cast<T*>(dst);
}

template <typename T>
T* upload_tensor_slice(const SafetensorsArchive& arc, ModelWeights& w, const std::string& name,
                       size_t elem_off, size_t elem_count, cudaStream_t stream) {
    const TensorView* tv = arc.find(name);
    if (!tv) {
        std::fprintf(stderr, "[loader] Missing required tensor: %s\n", name.c_str());
        return nullptr;
    }
    size_t bytes = elem_count * sizeof(T);
    size_t byte_off = elem_off * sizeof(T);
    if (byte_off + bytes > tv->data_size) {
        std::fprintf(stderr, "[loader] Slice out of bounds for %s (off=%zu len=%zu size=%llu)\n",
                     name.c_str(), byte_off, bytes, static_cast<unsigned long long>(tv->data_size));
        return nullptr;
    }
    void* dst = alloc_gpu(w, bytes);
    // [AF:AF_TENSOR_PAGES]
    AfPageUploads uploads(arc.pages, stream);
    uploads.hold(arc.ptr(*tv) + byte_off, bytes);
    // [/AF]
    NC_CUDA_CHECK(cudaMemcpyAsync(dst, arc.ptr(*tv) + byte_off, bytes, cudaMemcpyHostToDevice, stream));
    return static_cast<T*>(dst);
}

struct LinearPiece {
    std::string weight_name;
    std::string scale_name; // optional
    int row_start = 0;      // -1 -> full rows
    int row_count = -1;     // -1 -> full rows
    int col_start = 0;      // -1 -> full cols
    int col_count = -1;     // -1 -> full cols
};

// ============================================================================
// Native FITQ 2.0 Helpers (repacks input_major [K/16, N/16, W] -> output_major [N/16, K/16, W])
// ============================================================================
inline FitqCode fitq_code_from_words(int w_words, float& out_unit) {
    if (w_words == 28) {
        out_unit = 0.14546477794647217f;
        return FitqCode::FQ3P5;
    }
    if (w_words == 40) {
        out_unit = 0.033017490059137344f;
        return FitqCode::FQ5;
    }
    if (w_words == 48) {
        out_unit = 0.03549775481224060f;
        return FitqCode::FQ6;
    }
    out_unit = 0.0f;
    return FitqCode::NONE;
}

// Load a (possibly row/col sliced & stacked) FITQ 2.0 packed linear matrix [N, K]
bool load_fitq2_pieces(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::vector<LinearPiece>& pieces,
    const std::string& sign_in_name,
    int N, int K,
    LinearWeight& out,
    cudaStream_t stream,
    bool expand_optc_and_drop_streams = false)
{
    if (pieces.empty() || (N % 128) != 0 || (K % 128) != 0) {
        std::fprintf(stderr, "[loader/fitq2] Invalid FITQ2 shape [%d, %d]\n", N, K);
        return false;
    }
    const TensorView* tv0 = arc.find(pieces[0].weight_name + ".streams");
    if (!tv0 || tv0->shape.size() != 3) {
        std::fprintf(stderr, "[loader/fitq2] Missing FITQ2 streams: %s.streams\n", pieces[0].weight_name.c_str());
        return false;
    }
    const int W_words = static_cast<int>(tv0->shape[2]);
    float unit = 0.0f;
    FitqCode code = fitq_code_from_words(W_words, unit);
    if (code == FitqCode::NONE) {
        std::fprintf(stderr, "[loader/fitq2] Unsupported FITQ2 tile words=%d for %s\n", W_words, pieces[0].weight_name.c_str());
        return false;
    }
    const bool has_out_signs = (arc.find(pieces[0].weight_name + ".out_signs") != nullptr);

    out.N            = N;
    out.K            = K;
    out.mode         = WeightQuantMode::FITQ2;
    out.scale        = nullptr;
    out.fitq_code    = code;
    out.fitq_rot_out = has_out_signs ? 128 : 1;

    const int n_tiles = N / 16;
    const int k_tiles = K / 16;
    const size_t total_stream_words = static_cast<size_t>(n_tiles) * k_tiles * W_words;
    std::vector<uint32_t> h_streams(total_stream_words);
    std::vector<float>    h_srow(static_cast<size_t>(N));
    std::vector<uint32_t> h_out_signs;
    if (has_out_signs) h_out_signs.resize(static_cast<size_t>(N / 32));

    int row_off = 0;
    int col_start_common = -1;

    for (const auto& pc : pieces) {
        const TensorView* tv_st = arc.find(pc.weight_name + ".streams");
        const TensorView* tv_sr = arc.find(pc.weight_name + ".s_row");
        if (!tv_st || !tv_sr || tv_st->shape.size() != 3) {
            std::fprintf(stderr, "[loader/fitq2] Missing FITQ2 parts for %s\n", pc.weight_name.c_str());
            return false;
        }
        const int full_kt = static_cast<int>(tv_st->shape[0]);
        const int full_nt = static_cast<int>(tv_st->shape[1]);
        const int full_N  = full_nt * 16;
        const int full_K  = full_kt * 16;
        if (static_cast<int>(tv_st->shape[2]) != W_words) {
            std::fprintf(stderr, "[loader/fitq2] Mismatched tile words in stacked FITQ2 piece %s\n", pc.weight_name.c_str());
            return false;
        }

        const int r0 = (pc.row_start >= 0 && pc.row_count > 0) ? pc.row_start : 0;
        const int nr = (pc.row_count > 0) ? pc.row_count : full_N;
        const int c0 = (pc.col_start >= 0 && pc.col_count > 0) ? pc.col_start : 0;
        const int nc = (pc.col_count > 0) ? pc.col_count : full_K;
        if (nc != K || (r0 % 128) != 0 || (nr % 128) != 0 || (c0 % 128) != 0 ||
            r0 + nr > full_N || c0 + nc > full_K) {
            std::fprintf(stderr, "[loader/fitq2] Bad slice for %s: full=[%d,%d] slice=[%d:+%d,%d:+%d] K=%d\n",
                         pc.weight_name.c_str(), full_N, full_K, r0, nr, c0, nc, K);
            return false;
        }
        if (col_start_common < 0) col_start_common = c0;

        // Repack input_major [full_kt, full_nt, W] slice -> output_major [nt_loc, kt_loc, W]
        const uint32_t* src_st = reinterpret_cast<const uint32_t*>(arc.ptr(*tv_st));
        const int nt_r0  = r0 / 16;
        const int nt_nr  = nr / 16;
        const int kt_c0  = c0 / 16;
        const int nt_dst0 = row_off / 16;
        // [AF:AF_TENSOR_PAGES] The file is K-major. Keep the span through
        // the last selected N tile until all repack threads have joined.
        const size_t tile_bytes = static_cast<size_t>(W_words) * sizeof(uint32_t);
        const auto* first_tile = src_st + (static_cast<size_t>(kt_c0) * full_nt + nt_r0) * W_words;
        auto st_pages = arc.pages.read(first_tile, af_strided_bytes(k_tiles, full_nt * tile_bytes, nt_nr * tile_bytes));
        // [/AF]
        const int n_threads = (static_cast<size_t>(nt_nr) * k_tiles >= 4096) ? 8 : 1;
        auto copy_range = [&](int nt_beg, int nt_end) {
            for (int nt = nt_beg; nt < nt_end; ++nt) {
                uint32_t* dst_row = h_streams.data() + static_cast<size_t>(nt_dst0 + nt) * k_tiles * W_words;
                for (int kt = 0; kt < k_tiles; ++kt) {
                    const uint32_t* src_tile = src_st +
                        (static_cast<size_t>(kt_c0 + kt) * full_nt + static_cast<size_t>(nt_r0 + nt)) * W_words;
                    std::memcpy(dst_row + static_cast<size_t>(kt) * W_words,
                                src_tile, static_cast<size_t>(W_words) * sizeof(uint32_t));
                }
            }
        };
        if (n_threads == 1) {
            copy_range(0, nt_nr);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(n_threads);
            for (int ti = 0; ti < n_threads; ++ti) {
                int b = (nt_nr * ti) / n_threads;
                int e = (nt_nr * (ti + 1)) / n_threads;
                ths.emplace_back(copy_range, b, e);
            }
            for (auto& th : ths) th.join();
        }

        // Pre-multiply s_row by unit
        const float* src_sr = reinterpret_cast<const float*>(arc.ptr(*tv_sr)) + r0;
        auto sr_pages = arc.pages.read(src_sr, nr * sizeof(float)); // [AF:AF_TENSOR_PAGES] [/AF]
        for (int r = 0; r < nr; ++r) {
            h_srow[row_off + r] = src_sr[r] * unit;
        }

        if (has_out_signs) {
            const TensorView* tv_so = arc.find(pc.weight_name + ".out_signs");
            if (!tv_so) {
                std::fprintf(stderr, "[loader/fitq2] Missing out_signs for %s\n", pc.weight_name.c_str());
                return false;
            }
            const uint32_t* src_so = reinterpret_cast<const uint32_t*>(arc.ptr(*tv_so)) + (r0 / 32);
            auto so_pages = arc.pages.read(src_so, (nr / 32) * sizeof(uint32_t)); // [AF:AF_TENSOR_PAGES] [/AF]
            std::memcpy(h_out_signs.data() + (row_off / 32), src_so, static_cast<size_t>(nr / 32) * sizeof(uint32_t));
        }

        row_off += nr;
    }

    if (row_off != N) {
        std::fprintf(stderr, "[loader/fitq2] Row count mismatch: got %d expected %d\n", row_off, N);
        return false;
    }

    // Upload sign_in slice [c0/32 .. (c0+K)/32)
    const TensorView* tv_si = arc.find(sign_in_name);
    if (!tv_si) {
        std::fprintf(stderr, "[loader/fitq2] Missing sign_in tensor: %s\n", sign_in_name.c_str());
        return false;
    }
    const size_t si_bytes = static_cast<size_t>(K / 32) * sizeof(uint32_t);
    out.fitq_sign_in = static_cast<uint32_t*>(alloc_gpu(w, si_bytes));
    // [AF:AF_TENSOR_PAGES]
    AfPageUploads signs(arc.pages, stream);
    signs.hold(reinterpret_cast<const uint32_t*>(arc.ptr(*tv_si)) + (col_start_common / 32), si_bytes);
    // [/AF]
    NC_CUDA_CHECK(cudaMemcpyAsync(
        out.fitq_sign_in,
        reinterpret_cast<const uint32_t*>(arc.ptr(*tv_si)) + (col_start_common / 32),
        si_bytes, cudaMemcpyHostToDevice, stream));

    // Upload streams, s_row, and optional out_signs
    const size_t st_bytes = total_stream_words * sizeof(uint32_t);
    if (expand_optc_and_drop_streams) {
        void* tmp_st = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&tmp_st, st_bytes));
        NC_CUDA_CHECK(cudaMemcpy(tmp_st, h_streams.data(), st_bytes, cudaMemcpyHostToDevice));
        out.data = tmp_st;
        const size_t optc_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
        out.fitq_optc_shadow = static_cast<uint4*>(alloc_gpu(w, optc_bytes));
        launch_fitq_expand_optc_s8(out, out.fitq_optc_shadow, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaFree(tmp_st));
        out.data = nullptr;
    } else {
        out.data = alloc_gpu(w, st_bytes);
        NC_CUDA_CHECK(cudaMemcpy(out.data, h_streams.data(), st_bytes, cudaMemcpyHostToDevice));
    }

    const size_t sr_bytes = static_cast<size_t>(N) * sizeof(float);
    out.fitq_s_row = static_cast<float*>(alloc_gpu(w, sr_bytes));
    NC_CUDA_CHECK(cudaMemcpy(out.fitq_s_row, h_srow.data(), sr_bytes, cudaMemcpyHostToDevice));

    if (has_out_signs) {
        const size_t so_bytes = static_cast<size_t>(N / 32) * sizeof(uint32_t);
        out.fitq_sign_out = static_cast<uint32_t*>(alloc_gpu(w, so_bytes));
        NC_CUDA_CHECK(cudaMemcpy(out.fitq_sign_out, h_out_signs.data(), so_bytes, cudaMemcpyHostToDevice));
    } else {
        out.fitq_sign_out = nullptr;
    }
    return true;
}

// Upload a (possibly row/col sliced and stacked) BF16 linear matrix [N, K] and quantize on GPU.
bool load_linear_pieces(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::vector<LinearPiece>& pieces,
    int N, int K,
    WeightQuantMode target_mode,
    LinearWeight& out,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream,
    LinearWeight* draft_mxfp4 = nullptr) // [AF:AF_MTP_MXFP4] [/AF]
{
    out.N = N;
    out.K = K;
    out.mode = target_mode;

    __nv_bfloat16* bf16_dst = staging_bf16;
    if (target_mode == WeightQuantMode::BF16) {
        out.data  = alloc_gpu(w, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));
        out.scale = nullptr;
        bf16_dst  = static_cast<__nv_bfloat16*>(out.data);
    }

    size_t row_off = 0;
    AfPageUploads uploads(arc.pages, stream); // [AF:AF_TENSOR_PAGES] [/AF]
    bool has_ckpt_scales = (target_mode == WeightQuantMode::MXFP8);
    for (const auto& pc : pieces) {
        if (pc.scale_name.empty() || !arc.find(pc.scale_name)) {
            has_ckpt_scales = false;
            break;
        }
    }

    for (const auto& pc : pieces) {
        const TensorView* tv = arc.find(pc.weight_name);
        if (!tv) {
            std::fprintf(stderr, "[loader] Missing linear weight: %s\n", pc.weight_name.c_str());
            return false;
        }
        int full_rows = 0, full_cols = 0;
        if (tv->shape.size() >= 2) {
            full_rows = static_cast<int>(tv->shape[0]);
            full_cols = static_cast<int>(tv->data_size / (static_cast<size_t>(full_rows) * sizeof(__nv_bfloat16)));
        } else {
            full_cols = K;
            full_rows = static_cast<int>(tv->data_size / (static_cast<size_t>(K) * sizeof(__nv_bfloat16)));
        }

        int r0 = (pc.row_start >= 0 && pc.row_count > 0) ? pc.row_start : 0;
        int nr = (pc.row_count > 0) ? pc.row_count : full_rows;
        int c0 = (pc.col_start >= 0 && pc.col_count > 0) ? pc.col_start : 0;
        int nc = (pc.col_count > 0) ? pc.col_count : full_cols;

        if (nc != K || r0 + nr > full_rows || c0 + nc > full_cols) {
            std::fprintf(stderr, "[loader] Shape mismatch for %s: full=[%d,%d] slice=[%d:+%d, %d:+%d] expected K=%d\n",
                         pc.weight_name.c_str(), full_rows, full_cols, r0, nr, c0, nc, K);
            return false;
        }

        const uint8_t* src = arc.ptr(*tv) +
            (static_cast<size_t>(r0) * full_cols + static_cast<size_t>(c0)) * sizeof(__nv_bfloat16);
        // [AF:AF_TENSOR_PAGES]
        uploads.hold(src, af_strided_bytes(nr, full_cols * sizeof(__nv_bfloat16), K * sizeof(__nv_bfloat16)));
        // [/AF]
        if (c0 == 0 && nc == full_cols) {
            NC_CUDA_CHECK(cudaMemcpyAsync(
                bf16_dst + row_off * K, src,
                static_cast<size_t>(nr) * K * sizeof(__nv_bfloat16),
                cudaMemcpyHostToDevice, stream));
        } else {
            NC_CUDA_CHECK(cudaMemcpy2DAsync(
                bf16_dst + row_off * K, static_cast<size_t>(K) * sizeof(__nv_bfloat16),
                src, static_cast<size_t>(full_cols) * sizeof(__nv_bfloat16),
                static_cast<size_t>(K) * sizeof(__nv_bfloat16),
                static_cast<size_t>(nr),
                cudaMemcpyHostToDevice, stream));
        }

        if (has_ckpt_scales) {
            const TensorView* sv = arc.find(pc.scale_name);
            int full_bk = full_cols / 32;
            int local_bk = K / 32;
            const uint8_t* ssrc = arc.ptr(*sv) +
                (static_cast<size_t>(r0) * full_bk + static_cast<size_t>(c0 / 32)) * sizeof(float);
            // [AF:AF_TENSOR_PAGES]
            uploads.hold(ssrc, af_strided_bytes(nr, full_bk * sizeof(float), local_bk * sizeof(float)));
            // [/AF]
            if (c0 == 0 && local_bk == full_bk) {
                NC_CUDA_CHECK(cudaMemcpyAsync(
                    staging_qscale + row_off * local_bk, ssrc,
                    static_cast<size_t>(nr) * local_bk * sizeof(float),
                    cudaMemcpyHostToDevice, stream));
            } else {
                NC_CUDA_CHECK(cudaMemcpy2DAsync(
                    staging_qscale + row_off * local_bk, static_cast<size_t>(local_bk) * sizeof(float),
                    ssrc, static_cast<size_t>(full_bk) * sizeof(float),
                    static_cast<size_t>(local_bk) * sizeof(float),
                    static_cast<size_t>(nr),
                    cudaMemcpyHostToDevice, stream));
            }
        }
        row_off += static_cast<size_t>(nr);
    }

    if (static_cast<int>(row_off) != N) {
        std::fprintf(stderr, "[loader] Row mismatch for %s: got %zu expected %d\n",
                     pieces[0].weight_name.c_str(), row_off, N);
        return false;
    }

    // [AF:AF_MTP_MXFP4] Consume the original BF16 slice before this stream
    // reuses staging. No extra checkpoint read or MXFP8 round trip.
    if (draft_mxfp4) {
        auto& d = *draft_mxfp4;
        d.N = N;
        d.K = K;
        d.mode = WeightQuantMode::MXFP4;
        d.data = alloc_gpu(w, d.data_bytes());
        d.scale = static_cast<uint8_t*>(alloc_gpu(w, d.scale_bytes()));
        launch_quantize_bf16_to_mxfp4(bf16_dst, static_cast<uint8_t*>(d.data), d.scale, N, K, stream);
    }
    // [/AF]
    if (target_mode == WeightQuantMode::BF16) {
        return true;
    }

    out.data  = alloc_gpu(w, out.data_bytes());
    out.scale = static_cast<uint8_t*>(alloc_gpu(w, out.scale_bytes()));

    if (target_mode == WeightQuantMode::MXFP8) {
        launch_quantize_bf16_to_mxfp8(
            bf16_dst, has_ckpt_scales ? staging_qscale : nullptr,
            static_cast<uint8_t*>(out.data), out.scale, N, K, stream);
        launch_certify_mxfp8_rebase(out, stream);
    } else if (is_int4_quant(target_mode)) {
        launch_quantize_bf16_to_int4(
            bf16_dst, static_cast<uint8_t*>(out.data), out.scale,
            N, K, int4_group_size(target_mode), stream);
    } else {
        launch_quantize_bf16_to_mxfp4(
            bf16_dst, static_cast<uint8_t*>(out.data), out.scale, N, K, stream);
    }
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

bool load_linear_stacked(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::vector<std::string>& weight_names,
    const std::vector<std::string>& scale_names,
    int N, int K,
    WeightQuantMode target_mode,
    LinearWeight& out,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream,
    LinearWeight* draft_mxfp4 = nullptr) // [AF:AF_MTP_MXFP4] [/AF]
{
    std::vector<LinearPiece> pieces;
    pieces.reserve(weight_names.size());
    for (size_t i = 0; i < weight_names.size(); ++i) {
        LinearPiece pc;
        pc.weight_name = weight_names[i];
        if (i < scale_names.size()) pc.scale_name = scale_names[i];
        pieces.push_back(std::move(pc));
    }
    return load_linear_pieces(arc, w, pieces, N, K, target_mode, out, staging_bf16, staging_qscale, stream, draft_mxfp4);
}

bool load_sparse_mqa(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::string& pfx,
    WeightQuantMode trunk_mode,
    SparseMqaLayerWeights& smqa,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream)
{
    const auto& cfg = w.cfg;
    const int tp   = w.rt.tp_world;
    const int rank = w.rt.tp_rank;
    const int D    = cfg.dim;
    const int q_local = cfg.local_attn_q_dim(tp);
    const int kv_dim  = cfg.attn_n_kv_heads * cfg.attn_head_dim; // 256 (MQA replicated)
    const int qkv_local = q_local + 2 * kv_dim;
    const int dsa_q_dim = cfg.dsa_q_dim();
    const int dsa_kw_dim = cfg.dsa_kw_dim();

    static const bool env_smqa_int4 = []() {
        const char* e = std::getenv("NC_SMQA_INT4");
        return e ? (std::atoi(e) != 0) : false;
    }();
    WeightQuantMode smqa_mode = (is_int4_quant(trunk_mode) && !env_smqa_int4)
        ? WeightQuantMode::MXFP8 : trunk_mode;

    std::vector<LinearPiece> qkv_pieces = {
        {pfx + ".attention.wq.weight", pfx + ".attention.wq.qscale_weight", rank * q_local, q_local, 0, D},
        {pfx + ".attention.wk.weight", pfx + ".attention.wk.qscale_weight", 0, kv_dim, 0, D},
        {pfx + ".attention.wv.weight", pfx + ".attention.wv.qscale_weight", 0, kv_dim, 0, D},
    };
    if (!load_linear_pieces(arc, w, qkv_pieces, qkv_local, D, smqa_mode, smqa.wqkv, staging_bf16, staging_qscale, stream))
        return false;

    std::vector<LinearPiece> wo_pieces = {
        {pfx + ".attention.wo.weight", pfx + ".attention.wo.qscale_weight", 0, D, rank * q_local, q_local},
    };
    if (!load_linear_pieces(arc, w, wo_pieces, D, q_local, smqa_mode, smqa.wo, staging_bf16, staging_qscale, stream))
        return false;

    // DSA Indexer is tiny & replicated across TP ranks so every rank produces identical top-2048 indices!
    smqa.idx_q_norm_w = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.q_input_norm.weight", stream);
    smqa.idx_q_norm_b = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.q_input_norm.bias", stream);
    smqa.idx_k_norm_w = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.k_norm.weight", stream);
    smqa.idx_k_norm_b = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.k_norm.bias", stream);

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.indexer.wq_b.weight"},
            {pfx + ".attention.indexer.wq_b.qscale_weight"},
            dsa_q_dim, D, smqa_mode, smqa.idx_wq_b, staging_bf16, staging_qscale, stream))
        return false;

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.indexer.wk.weight", pfx + ".attention.indexer.weights_proj.weight"},
            {},
            dsa_kw_dim, D, WeightQuantMode::BF16, smqa.idx_wk_wproj, staging_bf16, staging_qscale, stream))
        return false;

    return smqa.idx_q_norm_w && smqa.idx_q_norm_b && smqa.idx_k_norm_w && smqa.idx_k_norm_b;
}

bool load_sparse_mqa_fitq2(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    int layer_id,
    const std::string& pfx,
    SparseMqaLayerWeights& smqa,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream)
{
    const auto& cfg = w.cfg;
    const int tp   = w.rt.tp_world;
    const int rank = w.rt.tp_rank;
    const int D    = cfg.dim;
    const int q_local = cfg.local_attn_q_dim(tp);
    const int kv_dim  = cfg.attn_n_kv_heads * cfg.attn_head_dim; // 256
    const int qkv_local = q_local + 2 * kv_dim;
    const int dsa_q_dim = cfg.dsa_q_dim();
    const int dsa_kw_dim = cfg.dsa_kw_dim();
    const std::string ls = "L" + std::to_string(layer_id);

    std::vector<LinearPiece> qkv_pieces = {
        {pfx + ".attention.wq.weight", "", rank * q_local, q_local, 0, D},
        {pfx + ".attention.wk.weight", "", 0, kv_dim, 0, D},
        {pfx + ".attention.wv.weight", "", 0, kv_dim, 0, D},
    };
    if (!load_fitq2_pieces(arc, w, qkv_pieces, ls + ".in.attention.wq.signs", qkv_local, D, smqa.wqkv, stream))
        return false;

    std::vector<LinearPiece> wo_pieces = {
        {pfx + ".attention.wo.weight", "", 0, D, rank * q_local, q_local},
    };
    if (!load_fitq2_pieces(arc, w, wo_pieces, ls + ".in.attention.wo.signs", D, q_local, smqa.wo, stream))
        return false;

    // [AF:AF_QP_SMQA] Only the FITQ2 trunk reaches this loader. Keep the two WO quantization domains independent.
    if (tp == 2 && af(AF_QP_SMQA)) {
        const int other = (1 - rank) * q_local;
        if (!load_fitq2_pieces(arc, w, {{pfx + ".attention.wq.weight", "", other, q_local, 0, D}},
                               ls + ".in.attention.wq.signs", q_local, D, smqa.qp_wq, stream) ||
            !load_fitq2_pieces(arc, w, {{pfx + ".attention.wo.weight", "", 0, D, other, q_local}},
                               ls + ".in.attention.wo.signs", D, q_local, smqa.qp_wo, stream)) return false;
    }
    // [/AF]

    // Round 20 Bet 3 (FITQ2 TP=4 main 12 SMQA layers): Load full wqkv_full [8704, 5632] & wo_full [5632, 8192]
    // for Query-Parallel 32-head SMQA (+0.37 GiB net after dropping TP-sharded SMQA Option-C shadows).
    static const bool env_qp_smqa_weights = []() {
        const char* e = std::getenv("NC_FITQ2_QP_SMQA_WEIGHTS");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (env_qp_smqa_weights && tp == 4 && D == 5632) {
        const int q_full   = cfg.attn_n_heads * cfg.attn_head_dim; // 8192
        const int qkv_full = q_full + 2 * kv_dim;                  // 8704
        std::vector<LinearPiece> qkv_full_pieces = {
            {pfx + ".attention.wq.weight", "", 0, q_full, 0, D},
            {pfx + ".attention.wk.weight", "", 0, kv_dim, 0, D},
            {pfx + ".attention.wv.weight", "", 0, kv_dim, 0, D},
        };
        if (!load_fitq2_pieces(arc, w, qkv_full_pieces, ls + ".in.attention.wq.signs", qkv_full, D, smqa.wqkv_full, stream))
            return false;
        std::vector<LinearPiece> wo_full_pieces = {
            {pfx + ".attention.wo.weight", "", 0, D, 0, q_full},
        };
        if (!load_fitq2_pieces(arc, w, wo_full_pieces, ls + ".in.attention.wo.signs", D, q_full, smqa.wo_full, stream))
            return false;
    }

    smqa.idx_q_norm_w = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.q_input_norm.weight", stream);
    smqa.idx_q_norm_b = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.q_input_norm.bias", stream);
    smqa.idx_k_norm_w = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.k_norm.weight", stream);
    smqa.idx_k_norm_b = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".attention.indexer.k_norm.bias", stream);

    if (!load_fitq2_pieces(
            arc, w,
            {{pfx + ".attention.indexer.wq_b.weight", "", 0, dsa_q_dim, 0, D}},
            ls + ".in.attention.indexer.wq_b.signs", dsa_q_dim, D, smqa.idx_wq_b, stream))
        return false;

    if (!load_linear_stacked(
            arc, w,
            {pfx + ".attention.indexer.wk.weight", pfx + ".attention.indexer.weights_proj.weight"},
            {}, dsa_kw_dim, D, WeightQuantMode::BF16, smqa.idx_wk_wproj, staging_bf16, staging_qscale, stream))
        return false;

    return smqa.idx_q_norm_w && smqa.idx_q_norm_b && smqa.idx_k_norm_w && smqa.idx_k_norm_b;
}

bool load_moe_layer_fitq2(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    int layer_id,
    const std::string& pfx,
    bool has_wide_shortcut,
    const RuntimeConfig& rt,
    MoeLayerWeights& moe,
    cudaStream_t stream)
{
    const auto& cfg = w.cfg;
    const int tp    = rt.tp_world;
    const int rank  = rt.tp_rank;
    const int D     = cfg.dim;
    const int L     = cfg.moe_latent_dim;
    const int E     = cfg.moe_num_experts;
    const int SH_local = cfg.local_moe_shared_hidden(tp);
    const std::string ls = "L" + std::to_string(layer_id);

    if (has_wide_shortcut) {
        moe.shortcut_read_logit = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".shortcut_moe_reader.read_logit", stream);
    }
    if (arc.find(pfx + ".shortcut_moe_pre_norm.weight") != nullptr) {
        moe.shortcut_norm = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".shortcut_moe_pre_norm.weight", stream);
    } else {
        moe.shortcut_norm = nullptr;
    }
    moe.gate_weight   = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".gate.weight", stream);
    moe.router_biases = upload_tensor<float>(arc, w, pfx + ".router_biases", stream);
    moe.routed_norm   = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".routed_expert_norm.weight", stream);

    if (!load_fitq2_pieces(arc, w, {{pfx + ".routed_expert_down_proj.weight", "", 0, L, 0, D}},
                           ls + ".in.routed_expert_down_proj.signs", L, D, moe.routed_down_proj, stream))
        return false;
    if (!load_fitq2_pieces(arc, w, {{pfx + ".routed_expert_up_proj.weight", "", 0, D, 0, L}},
                           ls + ".in.routed_expert_up_proj.signs", D, L, moe.routed_up_proj, stream))
        return false;

    if (!load_fitq2_pieces(arc, w, {{pfx + ".shared_experts.w1.weight", "", rank * SH_local, SH_local, 0, D}},
                           ls + ".in.shared_experts.w1.signs", SH_local, D, moe.shared_w1, stream))
        return false;
    if (!load_fitq2_pieces(arc, w, {{pfx + ".shared_experts.w2.weight", "", 0, D, rank * SH_local, SH_local}},
                           ls + ".in.shared_experts.w2.signs", D, SH_local, moe.shared_w2, stream))
        return false;

    // [AF:AF_OWNER_FFN] The other half of the shared expert, in packed form and with its own signs and scales.
    if (tp == 2 && has_wide_shortcut && af(AF_OWNER_FFN)) {
        const int other = (1 - rank) * SH_local;
        if (!load_fitq2_pieces(arc, w, {{pfx + ".shared_experts.w1.weight", "", other, SH_local, 0, D}},
                               ls + ".in.shared_experts.w1.signs", SH_local, D, moe.peer_w1, stream) ||
            !load_fitq2_pieces(arc, w, {{pfx + ".shared_experts.w2.weight", "", 0, D, other, SH_local}},
                               ls + ".in.shared_experts.w2.signs", D, SH_local, moe.peer_w2, stream)) return false;
    }
    // [/AF]

    // Round 20 Bet 2 (FITQ2 TP=4 main MoE layers only): Load-and-expand full shared.w1/w2 Option-C INT8 shadows
    // (+2.37 GiB net after zero-copy aliasing shared_w1.fitq_optc_shadow and adjusting sym_cap in engine.cu).
    static const bool env_owner_ffn_shadow = []() {
        const char* e = std::getenv("NC_FITQ2_OWNER_FFN_SHADOW");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (env_owner_ffn_shadow && tp == 4 && D == 5632 && has_wide_shortcut) {
        const int SH_full = cfg.moe_shared_hidden_dim;
        if (!load_fitq2_pieces(arc, w, {{pfx + ".shared_experts.w1.weight", "", 0, SH_full, 0, D}},
                               ls + ".in.shared_experts.w1.signs", SH_full, D, moe.shared_w1_full, stream,
                               /*expand_optc_and_drop_streams=*/true))
            return false;
        if (!load_fitq2_pieces(arc, w, {{pfx + ".shared_experts.w2.weight", "", 0, D, 0, SH_full}},
                               ls + ".in.shared_experts.w2.signs", D, SH_full, moe.shared_w2_full, stream,
                               /*expand_optc_and_drop_streams=*/true))
            return false;
        // Zero-copy N-major sub-view for TP-sharded shared_w1 fallback!
        const size_t w1_slice_u4 = static_cast<size_t>(rank) * static_cast<size_t>(SH_local >> 7) *
                                   static_cast<size_t>(D >> 6) * 512ULL;
        moe.shared_w1.fitq_optc_shadow = moe.shared_w1_full.fitq_optc_shadow + w1_slice_u4;
    }

    // Detect per-layer expert hidden_dim (supports dead-neuron pruned layers!) from expert 0
    const TensorView* tv_e0 = arc.find(pfx + ".experts.0.gate_up.streams");
    if (!tv_e0 || tv_e0->shape.size() != 3) {
        std::fprintf(stderr, "[loader/fitq2] Missing %s.experts.0.gate_up.streams\n", pfx.c_str());
        return false;
    }
    constexpr int W_WORDS = 28; // fq3p5
    constexpr float UNIT_3P5 = 0.14546477794647217f;
    const int full_nt_w1 = static_cast<int>(tv_e0->shape[1]);
    const int H_full     = full_nt_w1 * 16;
    const int total_b128 = H_full / 128;
    const int base_b     = total_b128 / tp;
    const int rem_b      = total_b128 % tp;
    const int start_b    = rank * base_b + std::min(rank, rem_b);
    const int count_b    = base_b + (rank < rem_b ? 1 : 0);
    const int H_start    = start_b * 128;
    const int H_local    = count_b * 128;
    const int nt_h_start = H_start / 16;
    const int nt_h_local = H_local / 16;
    const int nt_l       = L / 16;

    moe.experts.is_fitq2    = true;
    moe.experts.num_experts = E;
    moe.experts.hidden_dim  = H_local;
    moe.experts.latent_dim  = L;

    const size_t W1_ST_WORDS = static_cast<size_t>(nt_h_local) * nt_l * W_WORDS;
    const size_t W2_ST_WORDS = static_cast<size_t>(nt_l) * nt_h_local * W_WORDS;
    const size_t W1_SO_WORDS = static_cast<size_t>(H_local / 32);
    const size_t W2_SO_WORDS = static_cast<size_t>(L / 32);

    moe.experts.fitq_w1_streams  = static_cast<uint32_t*>(alloc_gpu(w, static_cast<size_t>(E) * W1_ST_WORDS * sizeof(uint32_t)));
    moe.experts.fitq_w1_srow     = static_cast<float*>(alloc_gpu(w, static_cast<size_t>(E) * H_local * sizeof(float)));
    moe.experts.fitq_w1_sign_in  = upload_tensor<uint32_t>(arc, w, ls + ".in.experts.gate_up.signs", stream);
    moe.experts.fitq_w1_sign_out = static_cast<uint32_t*>(alloc_gpu(w, static_cast<size_t>(E) * W1_SO_WORDS * sizeof(uint32_t)));

    moe.experts.fitq_w2_streams  = static_cast<uint32_t*>(alloc_gpu(w, static_cast<size_t>(E) * W2_ST_WORDS * sizeof(uint32_t)));
    moe.experts.fitq_w2_srow     = static_cast<float*>(alloc_gpu(w, static_cast<size_t>(E) * L * sizeof(float)));
    moe.experts.fitq_w2_sign_in  = static_cast<uint32_t*>(alloc_gpu(w, static_cast<size_t>(E) * W1_SO_WORDS * sizeof(uint32_t)));
    moe.experts.fitq_w2_sign_out = static_cast<uint32_t*>(alloc_gpu(w, static_cast<size_t>(E) * W2_SO_WORDS * sizeof(uint32_t)));
    if (!moe.experts.fitq_w1_sign_in) return false;

    struct ExpPtrs {
        const uint32_t* w1_st;
        const float*    w1_sr;
        const uint32_t* w1_so;
        const uint32_t* w2_st;
        const float*    w2_sr;
        const uint32_t* w2_so;
        const uint32_t* w2_si;
    };
    std::vector<ExpPtrs> ep_ptrs(E);
    for (int e = 0; e < E; ++e) {
        std::string ep = pfx + ".experts." + std::to_string(e);
        const TensorView* w1s = arc.find(ep + ".gate_up.streams");
        const TensorView* w1r = arc.find(ep + ".gate_up.s_row");
        const TensorView* w1o = arc.find(ep + ".gate_up.out_signs");
        const TensorView* w2s = arc.find(ep + ".down.streams");
        const TensorView* w2r = arc.find(ep + ".down.s_row");
        const TensorView* w2o = arc.find(ep + ".down.out_signs");
        const TensorView* w2i = arc.find(ls + ".in.experts." + std::to_string(e) + ".down.signs");
        if (!w1s || !w1r || !w1o || !w2s || !w2r || !w2o || !w2i) {
            std::fprintf(stderr, "[loader/fitq2] Missing FITQ2 expert tensor for %s\n", ep.c_str());
            return false;
        }
        ep_ptrs[e] = {
            reinterpret_cast<const uint32_t*>(arc.ptr(*w1s)),
            reinterpret_cast<const float*>(arc.ptr(*w1r)),
            reinterpret_cast<const uint32_t*>(arc.ptr(*w1o)),
            reinterpret_cast<const uint32_t*>(arc.ptr(*w2s)),
            reinterpret_cast<const float*>(arc.ptr(*w2r)),
            reinterpret_cast<const uint32_t*>(arc.ptr(*w2o)),
            reinterpret_cast<const uint32_t*>(arc.ptr(*w2i)),
        };
    }

    constexpr int SLAB = 64;
    std::vector<uint32_t> h_w1_st(SLAB * W1_ST_WORDS);
    std::vector<float>    h_w1_sr(SLAB * H_local);
    std::vector<uint32_t> h_w1_so(SLAB * W1_SO_WORDS);
    std::vector<uint32_t> h_w2_st(SLAB * W2_ST_WORDS);
    std::vector<float>    h_w2_sr(SLAB * L);
    std::vector<uint32_t> h_w2_si(SLAB * W1_SO_WORDS);
    std::vector<uint32_t> h_w2_so(SLAB * W2_SO_WORDS);

    const int n_threads = 8;
    for (int e0 = 0; e0 < E; e0 += SLAB) {
        int eb = std::min(SLAB, E - e0);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int ti = 0; ti < n_threads; ++ti) {
            workers.emplace_back([&, ti, e0, eb]() {
                for (int i = ti; i < eb; i += n_threads) {
                    const auto& p = ep_ptrs[e0 + i];
                    // [AF:AF_TENSOR_PAGES] Each worker holds only its own expert.
                    // W1 strides the K-major file. W2 selects contiguous K tiles.
                    const size_t tile = W_WORDS * sizeof(uint32_t);
                    auto w1st = arc.pages.read(p.w1_st + static_cast<size_t>(nt_h_start) * W_WORDS,
                        af_strided_bytes(nt_l, full_nt_w1 * tile, nt_h_local * tile));
                    auto w1sr = arc.pages.read(p.w1_sr + H_start, H_local * sizeof(float));
                    auto w1so = arc.pages.read(p.w1_so + H_start / 32, W1_SO_WORDS * sizeof(uint32_t));
                    auto w2st = arc.pages.read(p.w2_st + static_cast<size_t>(nt_h_start) * nt_l * W_WORDS,
                        W2_ST_WORDS * sizeof(uint32_t));
                    auto w2sr = arc.pages.read(p.w2_sr, L * sizeof(float));
                    auto w2si = arc.pages.read(p.w2_si + H_start / 32, W1_SO_WORDS * sizeof(uint32_t));
                    auto w2so = arc.pages.read(p.w2_so, W2_SO_WORDS * sizeof(uint32_t));
                    // [/AF]
                    // W1 (gate_up): src [nt_l, full_nt_w1, 28] -> dst [nt_h_local, nt_l, 28]
                    uint32_t* d_w1 = h_w1_st.data() + static_cast<size_t>(i) * W1_ST_WORDS;
                    for (int nt = 0; nt < nt_h_local; ++nt) {
                        uint32_t* d_row = d_w1 + static_cast<size_t>(nt) * nt_l * W_WORDS;
                        for (int kt = 0; kt < nt_l; ++kt) {
                            const uint32_t* s_tile = p.w1_st +
                                (static_cast<size_t>(kt) * full_nt_w1 + static_cast<size_t>(nt_h_start + nt)) * W_WORDS;
                            std::memcpy(d_row + static_cast<size_t>(kt) * W_WORDS, s_tile, W_WORDS * sizeof(uint32_t));
                        }
                    }
                    float* d_sr1 = h_w1_sr.data() + static_cast<size_t>(i) * H_local;
                    for (int r = 0; r < H_local; ++r) d_sr1[r] = p.w1_sr[H_start + r] * UNIT_3P5;
                    std::memcpy(h_w1_so.data() + static_cast<size_t>(i) * W1_SO_WORDS,
                                p.w1_so + (H_start / 32), W1_SO_WORDS * sizeof(uint32_t));

                    // W2 (down): src [full_nt_w1, nt_l, 28] -> dst [nt_l, nt_h_local, 28]
                    uint32_t* d_w2 = h_w2_st.data() + static_cast<size_t>(i) * W2_ST_WORDS;
                    for (int nt = 0; nt < nt_l; ++nt) {
                        uint32_t* d_row = d_w2 + static_cast<size_t>(nt) * nt_h_local * W_WORDS;
                        for (int kt = 0; kt < nt_h_local; ++kt) {
                            const uint32_t* s_tile = p.w2_st +
                                (static_cast<size_t>(nt_h_start + kt) * nt_l + static_cast<size_t>(nt)) * W_WORDS;
                            std::memcpy(d_row + static_cast<size_t>(kt) * W_WORDS, s_tile, W_WORDS * sizeof(uint32_t));
                        }
                    }
                    float* d_sr2 = h_w2_sr.data() + static_cast<size_t>(i) * L;
                    for (int r = 0; r < L; ++r) d_sr2[r] = p.w2_sr[r] * UNIT_3P5;
                    std::memcpy(h_w2_si.data() + static_cast<size_t>(i) * W1_SO_WORDS,
                                p.w2_si + (H_start / 32), W1_SO_WORDS * sizeof(uint32_t));
                    std::memcpy(h_w2_so.data() + static_cast<size_t>(i) * W2_SO_WORDS,
                                p.w2_so, W2_SO_WORDS * sizeof(uint32_t));
                }
            });
        }
        for (auto& th : workers) th.join();

        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w1_streams  + static_cast<size_t>(e0) * W1_ST_WORDS, h_w1_st.data(), static_cast<size_t>(eb) * W1_ST_WORDS * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w1_srow     + static_cast<size_t>(e0) * H_local,     h_w1_sr.data(), static_cast<size_t>(eb) * H_local * sizeof(float),        cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w1_sign_out + static_cast<size_t>(e0) * W1_SO_WORDS, h_w1_so.data(), static_cast<size_t>(eb) * W1_SO_WORDS * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w2_streams  + static_cast<size_t>(e0) * W2_ST_WORDS, h_w2_st.data(), static_cast<size_t>(eb) * W2_ST_WORDS * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w2_srow     + static_cast<size_t>(e0) * L,           h_w2_sr.data(), static_cast<size_t>(eb) * L * sizeof(float),              cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w2_sign_in  + static_cast<size_t>(e0) * W1_SO_WORDS, h_w2_si.data(), static_cast<size_t>(eb) * W1_SO_WORDS * sizeof(uint32_t), cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.fitq_w2_sign_out + static_cast<size_t>(e0) * W2_SO_WORDS, h_w2_so.data(), static_cast<size_t>(eb) * W2_SO_WORDS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    return true;
}

bool load_moe_layer(
    const SafetensorsArchive& arc,
    ModelWeights& w,
    const std::string& pfx,
    bool has_wide_shortcut,
    const RuntimeConfig& rt,
    MoeLayerWeights& moe,
    __nv_bfloat16* staging_bf16,
    float* staging_qscale,
    cudaStream_t stream,
    MoeLayerWeights* draft_mxfp4 = nullptr) // [AF:AF_MTP_MXFP4] [/AF]
{
    const auto& cfg = w.cfg;
    const int tp    = rt.tp_world;
    const int rank  = rt.tp_rank;
    const int D     = cfg.dim;
    const int L     = cfg.moe_latent_dim;
    const int E     = cfg.moe_num_experts;
    const int H_full   = cfg.moe_expert_hidden_dim;
    const int H_local  = cfg.local_moe_expert_hidden(tp);
    const int SH_local = cfg.local_moe_shared_hidden(tp);

    if (has_wide_shortcut) {
        moe.shortcut_read_logit = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".shortcut_moe_reader.read_logit", stream);
    }
    if (arc.find(pfx + ".shortcut_moe_pre_norm.weight") != nullptr) {
        moe.shortcut_norm = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".shortcut_moe_pre_norm.weight", stream);
    } else {
        moe.shortcut_norm = nullptr;
    }
    moe.gate_weight   = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".gate.weight", stream);
    moe.router_biases = upload_tensor<float>(arc, w, pfx + ".router_biases", stream);
    moe.routed_norm   = upload_tensor<__nv_bfloat16>(arc, w, pfx + ".routed_expert_norm.weight", stream);

    if (!load_linear_stacked(
            arc, w, {pfx + ".routed_expert_down_proj.weight"}, {},
            L, D, rt.latent_quant, moe.routed_down_proj, staging_bf16, staging_qscale, stream,
            draft_mxfp4 ? &draft_mxfp4->routed_down_proj : nullptr))
        return false;

    if (!load_linear_stacked(
            arc, w, {pfx + ".routed_expert_up_proj.weight"}, {},
            D, L, rt.latent_quant, moe.routed_up_proj, staging_bf16, staging_qscale, stream,
            draft_mxfp4 ? &draft_mxfp4->routed_up_proj : nullptr))
        return false;

    // Shared expert: row-shard w1, col-shard w2 across TP ranks
    if (!load_linear_pieces(
            arc, w,
            {{pfx + ".shared_experts.w1.weight", pfx + ".shared_experts.w1.qscale_weight", rank * SH_local, SH_local, 0, D}},
            SH_local, D, rt.trunk_quant, moe.shared_w1, staging_bf16, staging_qscale, stream,
            draft_mxfp4 ? &draft_mxfp4->shared_w1 : nullptr))
        return false;

    if (!load_linear_pieces(
            arc, w,
            {{pfx + ".shared_experts.w2.weight", pfx + ".shared_experts.w2.qscale_weight", 0, D, rank * SH_local, SH_local}},
            D, SH_local, rt.trunk_quant, moe.shared_w2, staging_bf16, staging_qscale, stream,
            draft_mxfp4 ? &draft_mxfp4->shared_w2 : nullptr))
        return false;

    // Routed MXFP4 experts: TP-shard along hidden_dim (H_local = H_full / tp)
    //   w1_full [H_full, L/2]  -> slice rows [rank*H_local .. (rank+1)*H_local) (contiguous!)
    //   s1_full [H_full, L/32] -> slice rows [rank*H_local .. (rank+1)*H_local) (contiguous!)
    //   w2_full [L, H_full/2]  -> slice cols [rank*(H_local/2) .. (rank+1)*(H_local/2)) per row of L
    //   s2_full [L, H_full/32] -> slice cols [rank*(H_local/32) .. (rank+1)*(H_local/32)) per row of L
    const size_t W1_BYTES  = static_cast<size_t>(H_local) * (L / 2);
    const size_t S1_BYTES  = static_cast<size_t>(H_local) * (L / 32);
    const size_t W2_BYTES  = static_cast<size_t>(L) * (H_local / 2);
    const size_t S2_BYTES  = static_cast<size_t>(L) * (H_local / 32);
    const size_t W1_ROW_OFF = static_cast<size_t>(rank) * W1_BYTES;
    const size_t S1_ROW_OFF = static_cast<size_t>(rank) * S1_BYTES;
    const size_t W2_FULL_ROW_B  = static_cast<size_t>(H_full / 2);
    const size_t W2_LOCAL_ROW_B = static_cast<size_t>(H_local / 2);
    const size_t W2_COL_OFF_B   = static_cast<size_t>(rank) * W2_LOCAL_ROW_B;
    const size_t S2_FULL_ROW_B  = static_cast<size_t>(H_full / 32);
    const size_t S2_LOCAL_ROW_B = static_cast<size_t>(H_local / 32);
    const size_t S2_COL_OFF_B   = static_cast<size_t>(rank) * S2_LOCAL_ROW_B;

    const bool kmajor_eligible = ((L % 256) == 0) && ((H_local % 32) == 0) && (H_local <= 4096);
    static const bool env_w2_kmajor = []() {
        const char* e = std::getenv("NC_W2_KMAJOR");
        return e ? (std::atoi(e) != 0) : true;
    }();
    const bool use_w2_kmajor = env_w2_kmajor && kmajor_eligible;

    const size_t W2K_ELEMS_PER_EXPERT = static_cast<size_t>(H_local / 32) * static_cast<size_t>(L / 256);
    const size_t W2K_BYTES = W2K_ELEMS_PER_EXPERT * sizeof(W2StripeK32);

    moe.experts.num_experts = E;
    moe.experts.hidden_dim  = H_local;
    moe.experts.latent_dim  = L;
    moe.experts.w1_data  = static_cast<uint8_t*>(alloc_gpu(w, static_cast<size_t>(E) * W1_BYTES));
    moe.experts.w1_scale = static_cast<uint8_t*>(alloc_gpu(w, static_cast<size_t>(E) * S1_BYTES));
    if (use_w2_kmajor) {
        moe.experts.w2_data   = nullptr;
        moe.experts.w2_scale  = nullptr;
        moe.experts.w2_kmajor = static_cast<W2StripeK32*>(alloc_gpu(w, static_cast<size_t>(E) * W2K_BYTES));
    } else {
        moe.experts.w2_data   = static_cast<uint8_t*>(alloc_gpu(w, static_cast<size_t>(E) * W2_BYTES));
        moe.experts.w2_scale  = static_cast<uint8_t*>(alloc_gpu(w, static_cast<size_t>(E) * S2_BYTES));
        moe.experts.w2_kmajor = nullptr;
    }

    std::vector<const uint8_t*> w1_ptrs(E), s1_ptrs(E), w2_ptrs(E), s2_ptrs(E);
    for (int e = 0; e < E; ++e) {
        std::string ep = pfx + ".experts." + std::to_string(e);
        const TensorView* w1 = arc.find(ep + ".w1.weight");
        const TensorView* s1 = arc.find(ep + ".w1.weight_scale");
        const TensorView* w2 = arc.find(ep + ".w2.weight");
        const TensorView* s2 = arc.find(ep + ".w2.weight_scale");
        if (!w1 || !s1 || !w2 || !s2) {
            std::fprintf(stderr, "[loader] Missing expert tensor for %s\n", ep.c_str());
            return false;
        }
        w1_ptrs[e] = arc.ptr(*w1);
        s1_ptrs[e] = arc.ptr(*s1);
        w2_ptrs[e] = arc.ptr(*w2);
        s2_ptrs[e] = arc.ptr(*s2);
    }

    constexpr int SLAB = 64; // Keeps transient host buffer <= 256 MiB even for Flash-422B!
    std::vector<uint8_t> h_w1(SLAB * W1_BYTES);
    std::vector<uint8_t> h_s1(SLAB * S1_BYTES);
    std::vector<uint8_t> h_w2;
    std::vector<uint8_t> h_s2;
    std::vector<W2StripeK32> h_w2k;
    if (use_w2_kmajor) {
        h_w2k.resize(SLAB * W2K_ELEMS_PER_EXPERT);
    } else {
        h_w2.resize(SLAB * W2_BYTES);
        h_s2.resize(SLAB * S2_BYTES);
    }

    const int n_threads = 8;
    for (int e0 = 0; e0 < E; e0 += SLAB) {
        int eb = std::min(SLAB, E - e0);
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        for (int ti = 0; ti < n_threads; ++ti) {
            workers.emplace_back([&, ti, e0, eb]() {
                std::vector<uint8_t> tmp_w2, tmp_s2;
                if (use_w2_kmajor && tp > 1) {
                    tmp_w2.resize(W2_BYTES);
                    tmp_s2.resize(S2_BYTES);
                }
                for (int i = ti; i < eb; i += n_threads) {
                    int e = e0 + i;
                    // [AF:AF_TENSOR_PAGES] Packed W2 and its scales are sliced by column.
                    auto w1pages = arc.pages.read(w1_ptrs[e] + W1_ROW_OFF, W1_BYTES);
                    auto s1pages = arc.pages.read(s1_ptrs[e] + S1_ROW_OFF, S1_BYTES);
                    auto w2pages = arc.pages.read(w2_ptrs[e] + W2_COL_OFF_B,
                        af_strided_bytes(L, W2_FULL_ROW_B, W2_LOCAL_ROW_B));
                    auto s2pages = arc.pages.read(s2_ptrs[e] + S2_COL_OFF_B,
                        af_strided_bytes(L, S2_FULL_ROW_B, S2_LOCAL_ROW_B));
                    // [/AF]
                    std::memcpy(h_w1.data() + static_cast<size_t>(i) * W1_BYTES, w1_ptrs[e] + W1_ROW_OFF, W1_BYTES);
                    std::memcpy(h_s1.data() + static_cast<size_t>(i) * S1_BYTES, s1_ptrs[e] + S1_ROW_OFF, S1_BYTES);
                    if (use_w2_kmajor) {
                        const uint8_t* w2_use = w2_ptrs[e];
                        const uint8_t* s2_use = s2_ptrs[e];
                        if (tp > 1) {
                            for (int r = 0; r < L; ++r) {
                                std::memcpy(tmp_w2.data() + static_cast<size_t>(r) * W2_LOCAL_ROW_B,
                                            w2_ptrs[e] + static_cast<size_t>(r) * W2_FULL_ROW_B + W2_COL_OFF_B,
                                            W2_LOCAL_ROW_B);
                                std::memcpy(tmp_s2.data() + static_cast<size_t>(r) * S2_LOCAL_ROW_B,
                                            s2_ptrs[e] + static_cast<size_t>(r) * S2_FULL_ROW_B + S2_COL_OFF_B,
                                            S2_LOCAL_ROW_B);
                            }
                            w2_use = tmp_w2.data();
                            s2_use = tmp_s2.data();
                        }
                        repack_w2_to_kmajor_host(
                            w2_use, s2_use,
                            h_w2k.data() + static_cast<size_t>(i) * W2K_ELEMS_PER_EXPERT,
                            H_local, L);
                    } else {
                        uint8_t* dst_w2 = h_w2.data() + static_cast<size_t>(i) * W2_BYTES;
                        uint8_t* dst_s2 = h_s2.data() + static_cast<size_t>(i) * S2_BYTES;
                        if (tp == 1) {
                            std::memcpy(dst_w2, w2_ptrs[e], W2_BYTES);
                            std::memcpy(dst_s2, s2_ptrs[e], S2_BYTES);
                        } else {
                            for (int r = 0; r < L; ++r) {
                                std::memcpy(dst_w2 + static_cast<size_t>(r) * W2_LOCAL_ROW_B,
                                            w2_ptrs[e] + static_cast<size_t>(r) * W2_FULL_ROW_B + W2_COL_OFF_B,
                                            W2_LOCAL_ROW_B);
                                std::memcpy(dst_s2 + static_cast<size_t>(r) * S2_LOCAL_ROW_B,
                                            s2_ptrs[e] + static_cast<size_t>(r) * S2_FULL_ROW_B + S2_COL_OFF_B,
                                            S2_LOCAL_ROW_B);
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        NC_CUDA_CHECK(cudaMemcpy(moe.experts.w1_data  + static_cast<size_t>(e0) * W1_BYTES, h_w1.data(), static_cast<size_t>(eb) * W1_BYTES, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(moe.experts.w1_scale + static_cast<size_t>(e0) * S1_BYTES, h_s1.data(), static_cast<size_t>(eb) * S1_BYTES, cudaMemcpyHostToDevice));
        if (use_w2_kmajor) {
            NC_CUDA_CHECK(cudaMemcpy(moe.experts.w2_kmajor + static_cast<size_t>(e0) * W2K_ELEMS_PER_EXPERT,
                                     h_w2k.data(), static_cast<size_t>(eb) * W2K_BYTES, cudaMemcpyHostToDevice));
        } else {
            NC_CUDA_CHECK(cudaMemcpy(moe.experts.w2_data  + static_cast<size_t>(e0) * W2_BYTES, h_w2.data(), static_cast<size_t>(eb) * W2_BYTES, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(moe.experts.w2_scale + static_cast<size_t>(e0) * S2_BYTES, h_s2.data(), static_cast<size_t>(eb) * S2_BYTES, cudaMemcpyHostToDevice));
        }
    }
    return true;
}

} // namespace

void ModelWeights::free_all() {
    for (void* p : device_allocs) {
        if (p) cudaFree(p);
    }
    device_allocs.clear();
    if (vision) {
        delete vision;
        vision = nullptr;
    }
    total_gpu_bytes = 0;
}

DeviceProfile detect_device(int device_id) {
    DeviceProfile p;
    p.device_id = device_id;
    cudaDeviceProp prop{};
    NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    p.sm_major = prop.major;
    p.sm_minor = prop.minor;
    p.sm_count = prop.multiProcessorCount;
    p.total_mem_bytes = prop.totalGlobalMem;
    p.name = prop.name;
    p.is_spark   = (p.sm_major == 12 && p.sm_minor == 1);
    p.is_pro6000 = (p.sm_major == 12 && p.sm_minor == 0);
    return p;
}

// [AF:AF_VISION_RESIDENCY] cached and stream: remember where the encoder layers are in the checkpoint instead of loading them
bool vision_layers_on_disk(const SafetensorsArchive& arc, VisionWeights& vw) {
    const std::string& mode = af_str(AF_VISION_RESIDENCY);
    if (mode == "resident") return false;
    if ((mode != "cached" && mode != "stream") || af(AF_VISION_STATUS) == 0) {
        std::printf("[loader] AF_VISION_RESIDENCY=%s %s, the vision tower stays in memory.\n", mode.c_str(),
                    af(AF_VISION_STATUS) == 0 ? "needs AF_VISION_STATUS=1" : "is not resident, cached or stream");
        return false;
    }
    const auto     at = AfVisionLayerLayout::of(vw.cfg.hidden_size, vw.cfg.intermediate_size);
    const uint64_t D = static_cast<uint64_t>(vw.cfg.hidden_size), F = static_cast<uint64_t>(vw.cfg.intermediate_size);
    std::vector<std::vector<AfVisionPiece>> layers;
    std::unordered_map<int, int> fds;  // file of the archive, which closes it after loading -> file of the streamer
    std::string bad;
    for (int li = 0; li < vw.cfg.num_layers; ++li) {
        const std::string lp = "vision_encoder.transformer.layers." + std::to_string(li);
        auto& out = layers.emplace_back();
        const auto piece = [&](const char* name, uint64_t dst, uint64_t elems) {
            const TensorView* tv = arc.find(lp + name);
            if (tv == nullptr || tv->dtype != "BF16" || tv->data_size != elems * 2) { bad = lp + name; return; }
            const int src = arc.file(*tv);
            if (fds.find(src) == fds.end()) fds[src] = fcntl(src, F_DUPFD_CLOEXEC, 0);
            if (fds[src] < 0) bad = lp + name;
            out.push_back({fds[src], arc.file_offset(*tv), elems * 2, dst});
        };
        piece(".attention.wq.weight", at.wqkv, D * D);
        piece(".attention.wk.weight", at.wqkv + 2 * D * D, D * D);
        piece(".attention.wv.weight", at.wqkv + 4 * D * D, D * D);
        piece(".attention.wo.weight", at.wo, D * D);
        piece(".feed_forward.w1.weight", at.w13, F * D);
        piece(".feed_forward.w3.weight", at.w13 + 2 * F * D, F * D);
        piece(".feed_forward.w2.weight", at.w2, D * F);
        piece(".attention_norm.weight", at.attn_norm, D);
        piece(".ffn_norm.weight", at.ffn_norm, D);
    }
    if (!bad.empty()) {
        for (const auto& f : fds) if (f.second >= 0) close(f.second);
        std::printf("[loader] %s is not a complete BF16 matrix, the vision tower stays in memory.\n", bad.c_str());
        return false;
    }
    double reserve = 5.0;
    if (const char* e = std::getenv("NC_SPARK_MEM_RESERVE_GIB")) if (std::atof(e) >= 2.0 && std::atof(e) <= 64.0) reserve = std::atof(e);
    vw.af_stream = std::make_shared<AfVisionStreamer>(vw, std::move(layers), mode == "cached", static_cast<double>(af(AF_VISION_IDLE_S)),
                                                      static_cast<uint64_t>(reserve * 1073741824.0));
    std::printf("[loader] Vision encoder layers stay on disk (AF_VISION_RESIDENCY=%s).\n", mode.c_str());
    return true;
}
// [/AF]

bool load_pca_sidecar(const std::string& path, ModelWeights& w, cudaStream_t stream,
                      int vocab_row0 = 0, int vocab_local_req = 0, int tile_rows = 1024) {
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::fprintf(stderr, "[loader] Failed to open PCA sidecar %s\n", path.c_str());
        return false;
    }

    char magic[8]{};
    f.read(magic, 8);
    if (std::memcmp(magic, "NCPCA001", 8) != 0) {
        std::fprintf(stderr, "[loader] Invalid PCA sidecar magic in %s\n", path.c_str());
        return false;
    }
    int32_t vocab = 0, dim = 0, rank = 0;
    f.read(reinterpret_cast<char*>(&vocab), 4);
    f.read(reinterpret_cast<char*>(&dim), 4);
    f.read(reinterpret_cast<char*>(&rank), 4);
    if (vocab != w.cfg.vocab_size || dim != w.cfg.dim || rank <= 0 || rank > 256) {
        std::fprintf(stderr, "[loader] PCA sidecar shape mismatch (%d x %d, r=%d)\n", vocab, dim, rank);
        return false;
    }

    const int vocab_local = (vocab_local_req > 0) ? vocab_local_req : vocab;
    if (vocab_row0 < 0 || vocab_row0 + vocab_local > vocab) {
        std::fprintf(stderr, "[loader] Invalid PCA shard slice [%d, %d) for vocab=%d\n",
                     vocab_row0, vocab_row0 + vocab_local, vocab);
        return false;
    }

    const size_t v_bytes       = static_cast<size_t>(rank) * dim * sizeof(__nv_bfloat16);
    const size_t u_total_bytes = static_cast<size_t>(vocab) * rank;
    const size_t u_bytes       = static_cast<size_t>(vocab_local) * rank;
    const size_t s_bytes       = static_cast<size_t>(vocab_local) * sizeof(float);

    std::vector<uint8_t> h_v(v_bytes), h_u(u_bytes), h_s(s_bytes);
    f.read(reinterpret_cast<char*>(h_v.data()), v_bytes);
    // Seek directly to this rank's [vocab_row0 .. vocab_row0 + vocab_local) slice!
    if (vocab_row0 > 0) {
        f.seekg(static_cast<std::streamoff>(static_cast<size_t>(vocab_row0) * rank), std::ios::cur);
    }
    f.read(reinterpret_cast<char*>(h_u.data()), u_bytes);
    const size_t u_after = u_total_bytes - static_cast<size_t>(vocab_row0) * rank - u_bytes;
    const size_t s_before = static_cast<size_t>(vocab_row0) * sizeof(float);
    if (u_after + s_before > 0) {
        f.seekg(static_cast<std::streamoff>(u_after + s_before), std::ios::cur);
    }
    f.read(reinterpret_cast<char*>(h_s.data()), s_bytes);
    if (!f) {
        std::fprintf(stderr, "[loader] Truncated PCA sidecar %s\n", path.c_str());
        return false;
    }

    w.pca_draft_head.vocab_size  = vocab;
    w.pca_draft_head.vocab_local = vocab_local;
    w.pca_draft_head.vocab_row0  = vocab_row0;
    w.pca_draft_head.tile_rows   = tile_rows;
    w.pca_draft_head.dim         = dim;
    w.pca_draft_head.rank        = rank;
    w.pca_draft_head.V_r         = static_cast<__nv_bfloat16*>(alloc_gpu(w, v_bytes));
    w.pca_draft_head.U_r_fp8     = static_cast<uint8_t*>(alloc_gpu(w, u_bytes));
    w.pca_draft_head.U_r_scale   = static_cast<float*>(alloc_gpu(w, s_bytes));

    if (tile_rows > 0 && (vocab_local % tile_rows) == 0) {
        int num_tiles = vocab_local / tile_rows;
        std::vector<uint8_t> h_u_perm(u_bytes);
        std::vector<float>   h_s_perm(vocab_local);
        const float* h_s_f32 = reinterpret_cast<const float*>(h_s.data());
        for (int tile = 0; tile < num_tiles; ++tile) {
            for (int r = 0; r < tile_rows; ++r) {
                int src_v = r * num_tiles + tile;
                int dst_i = tile * tile_rows + r;
                std::memcpy(h_u_perm.data() + static_cast<size_t>(dst_i) * rank,
                            h_u.data() + static_cast<size_t>(src_v) * rank, rank);
                h_s_perm[dst_i] = h_s_f32[src_v];
            }
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_fp8, h_u_perm.data(), u_bytes, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_scale, h_s_perm.data(), s_bytes, cudaMemcpyHostToDevice, stream));
        w.pca_draft_head.strided_tiles = true;
    } else {
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_fp8, h_u.data(), u_bytes, cudaMemcpyHostToDevice, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.U_r_scale, h_s.data(), s_bytes, cudaMemcpyHostToDevice, stream));
        w.pca_draft_head.strided_tiles = false;
    }

    NC_CUDA_CHECK(cudaMemcpyAsync(w.pca_draft_head.V_r, h_v.data(), v_bytes, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    w.pca_draft_head.enabled = true;
    std::printf("[loader] Loaded PCA-%d fast MTP draft LM head sidecar (%.2f MiB, rows=[%d..%d), tile_rows=%d, strided=%d).\n",
                rank, (v_bytes + u_bytes + s_bytes) / (1024.0 * 1024.0),
                vocab_row0, vocab_row0 + vocab_local, tile_rows,
                w.pca_draft_head.strided_tiles ? 1 : 0);
    return true;
}

// [AF:MTP_ADAPTER] The offsets of the payload are multiples of 16, so the file goes to the device in one piece
bool load_mtp_adapter(const std::string& path, ModelWeights& w, cudaStream_t stream) {
    AfMtpAdapter a;
    if (const std::string why = af_mtp_adapter_read(path, w.cfg.dim, a); !why.empty()) {
        std::fprintf(stderr, "[loader] AF_MTP_ADAPTER: %s.\n", why.c_str());
        return false;
    }
    const AfMtpAdapterLayout l = a.at();
    const auto* p = static_cast<const uint8_t*>(alloc_gpu(w, l.bytes));
    NC_CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(p), a.payload.data(), l.bytes, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto bf = [&](size_t off) { return reinterpret_cast<const __nv_bfloat16*>(p + off); };
    w.mtp_adapter = MtpAdapterWeights{true, a.dim, a.rank, a.depths, bf(l.A), bf(l.C), bf(l.B), reinterpret_cast<const float*>(p + l.b),
                                      bf(l.alpha), bf(l.beta), bf(l.g)};
    std::printf("[loader] Loaded MTP hidden adapter %s (rank %d, %d depths, %.2f MiB).\n", path.c_str(), a.rank, a.depths, l.bytes / (1024.0 * 1024.0));
    return true;
}
// [/AF]

bool load_nemochonk_weights(const RuntimeConfig& rt, ModelWeights& w, cudaStream_t stream) {
    w.rt = rt;
    load_params_json(rt.model_dir, w.cfg);
    w.block_specs = parse_layer_pattern(w.cfg.hybrid_layer_pattern);
    w.blocks.resize(w.block_specs.size());

    const auto& cfg = w.cfg;
    const int tp    = rt.tp_world;
    const int rank  = rt.tp_rank;
    const int D     = cfg.dim;

    if (tp <= 0 || rank < 0 || rank >= tp) {
        std::fprintf(stderr, "[loader] Invalid TP config: tp=%d rank=%d\n", tp, rank);
        return false;
    }
    if ((cfg.gdp_n_v_heads % tp) != 0 || (cfg.attn_n_heads % tp) != 0 ||
        (cfg.dense_hidden_dim % tp) != 0 || (cfg.moe_expert_hidden_dim % tp) != 0 ||
        (cfg.moe_shared_hidden_dim % tp) != 0) {
        std::fprintf(stderr, "[loader] Model dims not divisible by TP=%d (gdp_h=%d attn_h=%d dense=%d moe_h=%d)\n",
                     tp, cfg.gdp_n_v_heads, cfg.attn_n_heads, cfg.dense_hidden_dim, cfg.moe_expert_hidden_dim);
        return false;
    }

    SafetensorsArchive arc(rt.evict_page_cache); // [AF:AF_TENSOR_PAGES] [/AF]
    if (!arc.open_dir(rt.model_dir)) return false;
    if (!rt.weight_overlay_path.empty() && !arc.apply_overlay(rt.weight_overlay_path)) return false;
    if (g_af_admit && !g_af_admit(cfg, arc.sizes())) return false; // [AF:AF_MEM_ADMIT] nothing is allocated yet [/AF]

    const bool is_fitq2 = (arc.find("output.weight.streams") != nullptr);
    if (is_fitq2 && rank == 0) {
        std::printf("[loader] Detected native FITQ 2.0 checkpoint (fq3p5/fq5/fq6 + lossless Vision/MTP)!\n");
    }

    // Reusable temporary GPU staging buffer (sized for 32768-row LM-head chunks and any single layer matrix)
    constexpr int MAX_STAGING_ROWS = 32768;
    const int max_k = std::max({D, cfg.local_dense_hidden(tp), 2 * D, 8192});
    const size_t staging_elems = std::max(
        static_cast<size_t>(MAX_STAGING_ROWS) * D,
        static_cast<size_t>(std::max({cfg.local_gdp_qkv_gate_dim(tp), cfg.local_dense_hidden(tp), 12288})) * max_k);
    __nv_bfloat16* staging_bf16 = nullptr;
    float* staging_qscale = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&staging_bf16, staging_elems * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&staging_qscale, (staging_elems / 32) * sizeof(float)));

    auto cleanup_staging = [&]() {
        if (staging_bf16) cudaFree(staging_bf16);
        if (staging_qscale) cudaFree(staging_qscale);
    };

    // 1. Embeddings, final norm, wide residual readout (replicated on all ranks)
    w.tok_embeddings     = upload_tensor<__nv_bfloat16>(arc, w, "tok_embeddings.weight", stream);
    w.wide_readout_logit = upload_tensor<__nv_bfloat16>(arc, w, "wide_residual_readout.read_logit", stream);
    w.final_norm         = upload_tensor<__nv_bfloat16>(arc, w, "norm.weight", stream);

    // 2. LM Head:
    //    - Flash-422B TP>1 with sharded LM head enabled: column-shard vocab_size/tp rows per rank
    //      (65,536 rows/rank on TP=4, 131,072 rows/rank on TP=2).
    //    - Nano-95B or unsharded mode: rank 0 only (exact legacy behavior).
    const bool shard_lm_head = cfg.is_flash() && (tp > 1) && rt.enable_sharded_lm_head && (cfg.vocab_size % tp == 0);
    if (shard_lm_head || rank == 0) {
        const int vocab_local = shard_lm_head ? (cfg.vocab_size / tp) : cfg.vocab_size;
        const int vocab_row0  = shard_lm_head ? (rank * vocab_local) : 0;

        if (is_fitq2) {
            if (!load_fitq2_pieces(
                    arc, w,
                    {{"output.weight", "", vocab_row0, vocab_local, 0, D}},
                    "HEAD.in.lm_head.signs", vocab_local, D, w.lm_head, stream)) {
                cleanup_staging();
                return false;
            }
            bool pca256_avail = false;
            if (!rt.pca_sidecar_path.empty()) {
                std::ifstream pf(rt.pca_sidecar_path, std::ios::binary);
                if (pf.is_open()) {
                    char magic[8]{};
                    int32_t pv = 0, pd = 0, pr = 0;
                    pf.read(magic, 8);
                    pf.read(reinterpret_cast<char*>(&pv), 4);
                    pf.read(reinterpret_cast<char*>(&pd), 4);
                    pf.read(reinterpret_cast<char*>(&pr), 4);
                    if (pf && std::memcmp(magic, "NCPCA001", 8) == 0 &&
                        pv == cfg.vocab_size && pd == D && pr == 256) {
                        pca256_avail = true;
                    }
                }
            }
            const char* env_use_pca = std::getenv("NC_USE_PCA_DRAFT");
            const bool pca_enabled_env = env_use_pca ? (std::atoi(env_use_pca) != 0) : true;
            const char* env_skip_draft = std::getenv("NC_SKIP_MXFP4_DRAFT_HEAD");
            const bool skip_mxfp4_draft = env_skip_draft
                ? (std::atoi(env_skip_draft) != 0)
                : (pca256_avail && pca_enabled_env);
            const bool build_mxfp4_draft_head = (rt.mtp_steps > 0) && !skip_mxfp4_draft;
            if (build_mxfp4_draft_head) {
                w.lm_head_draft.N     = vocab_local;
                w.lm_head_draft.K     = D;
                w.lm_head_draft.mode  = WeightQuantMode::MXFP4;
                w.lm_head_draft.data  = alloc_gpu(w, w.lm_head_draft.data_bytes());
                w.lm_head_draft.scale = static_cast<uint8_t*>(alloc_gpu(w, w.lm_head_draft.scale_bytes()));
                for (int r0 = 0; r0 < vocab_local; r0 += MAX_STAGING_ROWS) {
                    int nr = std::min(MAX_STAGING_ROWS, vocab_local - r0);
                    launch_fitq_dequant_unrotate_rows(w.lm_head, r0, nr, staging_bf16, stream);
                    launch_quantize_bf16_to_mxfp4(
                        staging_bf16,
                        static_cast<uint8_t*>(w.lm_head_draft.data) + static_cast<size_t>(r0) * (D / 2),
                        w.lm_head_draft.scale + static_cast<size_t>(r0) * (D / 32),
                        nr, D, stream);
                    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                if (rank == 0) {
                    std::printf("[loader/fitq2] Loaded fq6 LM head (%.1f MiB/rank) + built MXFP4 MTP draft head (%.1f MiB/rank, %d rows/rank).\n",
                                w.lm_head.data_bytes() / (1024.0 * 1024.0),
                                (w.lm_head_draft.data_bytes() + w.lm_head_draft.scale_bytes()) / (1024.0 * 1024.0),
                                vocab_local);
                }
            }
        } else {
        const TensorView* lm_tv = arc.find("output.weight");
        if (!lm_tv) {
            std::fprintf(stderr, "[loader] Missing output.weight\n");
            cleanup_staging();
            return false;
        }

        w.lm_head.N = vocab_local;
        w.lm_head.K = D;
        w.lm_head.mode = rt.lm_head_quant;
        w.lm_head.data = alloc_gpu(w, w.lm_head.data_bytes());
        if (rt.lm_head_quant != WeightQuantMode::BF16) {
            w.lm_head.scale = static_cast<uint8_t*>(alloc_gpu(w, w.lm_head.scale_bytes()));
        } else {
            w.lm_head.scale = nullptr;
        }

        bool pca128_available = false;
        if (!rt.pca_sidecar_path.empty()) {
            std::ifstream pf(rt.pca_sidecar_path, std::ios::binary);
            if (pf.is_open()) {
                char magic[8]{};
                int32_t pv = 0, pd = 0, pr = 0;
                pf.read(magic, 8);
                pf.read(reinterpret_cast<char*>(&pv), 4);
                pf.read(reinterpret_cast<char*>(&pd), 4);
                pf.read(reinterpret_cast<char*>(&pr), 4);
                if (pf && std::memcmp(magic, "NCPCA001", 8) == 0 &&
                    pv == cfg.vocab_size && pd == D &&
                    (shard_lm_head ? (pr == 256) : (pr >= 128))) {
                    pca128_available = true;
                }
            }
        }
        const char* env_use_pca = std::getenv("NC_USE_PCA_DRAFT");
        const bool pca_enabled_env = env_use_pca ? (std::atoi(env_use_pca) != 0) : true;
        const char* env_skip_draft = std::getenv("NC_SKIP_MXFP4_DRAFT_HEAD");
        const bool skip_mxfp4_draft = env_skip_draft
            ? (std::atoi(env_skip_draft) != 0)
            : (pca128_available && pca_enabled_env);

        const bool build_mxfp4_draft_head = (rt.mtp_steps > 0) && !skip_mxfp4_draft;
        if (build_mxfp4_draft_head) {
            w.lm_head_draft.N     = vocab_local;
            w.lm_head_draft.K     = D;
            w.lm_head_draft.mode  = WeightQuantMode::MXFP4;
            w.lm_head_draft.data  = alloc_gpu(w, w.lm_head_draft.data_bytes());
            w.lm_head_draft.scale = static_cast<uint8_t*>(alloc_gpu(w, w.lm_head_draft.scale_bytes()));
        }

        const uint8_t* src_base = arc.ptr(*lm_tv);
        for (int r0 = 0; r0 < vocab_local; r0 += MAX_STAGING_ROWS) {
            int nr = std::min(MAX_STAGING_ROWS, vocab_local - r0);
            int global_r0 = vocab_row0 + r0;
            size_t chunk_bytes = static_cast<size_t>(nr) * D * sizeof(__nv_bfloat16);
            // [AF:AF_TENSOR_PAGES] The chunk already has a stream sync before leaving this scope.
            auto head_pages = arc.pages.read(src_base + static_cast<size_t>(global_r0) * D * 2, chunk_bytes);
            // [/AF]
            NC_CUDA_CHECK(cudaMemcpyAsync(
                staging_bf16, src_base + static_cast<size_t>(global_r0) * D * 2,
                chunk_bytes, cudaMemcpyHostToDevice, stream));
            if (rt.lm_head_quant == WeightQuantMode::BF16) {
                NC_CUDA_CHECK(cudaMemcpyAsync(
                    static_cast<__nv_bfloat16*>(w.lm_head.data) + static_cast<size_t>(r0) * D,
                    staging_bf16, chunk_bytes, cudaMemcpyDeviceToDevice, stream));
            } else if (rt.lm_head_quant == WeightQuantMode::MXFP8) {
                launch_quantize_bf16_to_mxfp8(
                    staging_bf16, nullptr,
                    static_cast<uint8_t*>(w.lm_head.data) + static_cast<size_t>(r0) * D,
                    w.lm_head.scale + static_cast<size_t>(r0) * (D / 32),
                    nr, D, stream);
            } else if (is_int4_quant(rt.lm_head_quant)) {
                int gs = int4_group_size(rt.lm_head_quant);
                launch_quantize_bf16_to_int4(
                    staging_bf16,
                    static_cast<uint8_t*>(w.lm_head.data) + static_cast<size_t>(r0) * (D / 2),
                    w.lm_head.scale + static_cast<size_t>(r0) * (D / gs) * 4,
                    nr, D, gs, stream);
            } else {
                launch_quantize_bf16_to_mxfp4(
                    staging_bf16,
                    static_cast<uint8_t*>(w.lm_head.data) + static_cast<size_t>(r0) * (D / 2),
                    w.lm_head.scale + static_cast<size_t>(r0) * (D / 32),
                    nr, D, stream);
            }
            if (build_mxfp4_draft_head) {
                launch_quantize_bf16_to_mxfp4(
                    staging_bf16,
                    static_cast<uint8_t*>(w.lm_head_draft.data) + static_cast<size_t>(r0) * (D / 2),
                    w.lm_head_draft.scale + static_cast<size_t>(r0) * (D / 32),
                    nr, D, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        if (rt.lm_head_quant == WeightQuantMode::MXFP8) {
            launch_certify_mxfp8_rebase(w.lm_head, stream);
        }
        if (rank == 0 && build_mxfp4_draft_head) {
            std::printf("[loader] Built %s MXFP4 MTP draft LM head (%.1f MiB/rank, %d rows/rank).\n",
                        shard_lm_head ? "TP-sharded" : "full-vocab",
                        (w.lm_head_draft.data_bytes() + w.lm_head_draft.scale_bytes()) / (1024.0 * 1024.0),
                        vocab_local);
        }
        } // !is_fitq2
    }

    // 3. Load all Decoder Blocks (40 for Nano, 52 for Flash)
    const int gdp_h_loc   = cfg.local_gdp_heads(tp);
    const int gdp_q_loc   = cfg.local_gdp_q_dim(tp);
    const int gdp_k_loc   = cfg.local_gdp_k_dim(tp);
    const int gdp_v_loc   = cfg.local_gdp_v_dim(tp);
    const int gdp_o_loc   = cfg.local_gdp_out_dim(tp);
    const int gdp_conv_l  = cfg.local_gdp_conv_dim(tp);
    const int gdp_qkvg_l  = cfg.local_gdp_qkv_gate_dim(tp);
    const int gdp_db_l    = cfg.local_gdp_dec_beta_dim(tp);
    const int dense_h_loc = cfg.local_dense_hidden(tp);

    for (size_t bi = 0; bi < w.block_specs.size(); ++bi) {
        const auto& spec = w.block_specs[bi];
        auto& blk = w.blocks[bi];
        blk.spec = spec;
        std::string mpfx = "layers." + std::to_string(spec.mixer_sublayer_idx);

        blk.attn_norm                = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_norm.weight", stream);
        blk.attn_res.read_logit      = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_connection.reader.read_logit", stream);
        blk.attn_res.write_logit     = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_connection.writer.write_logit", stream);
        blk.attn_res.retention_logit = upload_tensor<__nv_bfloat16>(arc, w, mpfx + ".attention_connection.writer.discount.retention_logit", stream);

        if (spec.mixer == MixerType::GDP) {
            std::vector<LinearPiece> qkvg_pieces = {
                {mpfx + ".attention.wq.weight",      "", rank * gdp_q_loc, gdp_q_loc, 0, D},
                {mpfx + ".attention.wk.weight",      "", rank * gdp_k_loc, gdp_k_loc, 0, D},
                {mpfx + ".attention.wv.weight",      "", rank * gdp_v_loc, gdp_v_loc, 0, D},
                {mpfx + ".attention.wo_gate.weight", "", rank * gdp_o_loc, gdp_o_loc, 0, D},
            };
            if (is_fitq2) {
                std::string ls = "L" + std::to_string(spec.mixer_sublayer_idx);
                if (!load_fitq2_pieces(arc, w, qkvg_pieces, ls + ".in.attention.wq.signs",
                                       gdp_qkvg_l, D, blk.gdp.wqkv_gate, stream)) {
                    cleanup_staging(); return false;
                }
            } else {
                if (!load_linear_pieces(arc, w, qkvg_pieces, gdp_qkvg_l, D, rt.gdp_quant,
                                        blk.gdp.wqkv_gate, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            }
            if (is_fitq2 && (tp == 4 || (tp == 2 && af(AF_TP2_SEQ_TRUNK) != 0)) && D == 5632) {   // [AF:SEQ_TRUNK] [/AF]
                // Round 20 Bet 1: Load full rank-grouped w_decay_beta_full [160, 5632] BF16 (+54.1 MB net)
                // and view rank-sharded w_decay_beta [40, 5632] directly inside it (0-copy, decode bit-identical!).
                std::vector<LinearPiece> db_full_pieces;
                db_full_pieces.reserve(static_cast<size_t>(tp * 2));
                for (int r = 0; r < tp; ++r) {
                    db_full_pieces.push_back({mpfx + ".attention.w_decay.weight", "", r * gdp_h_loc, gdp_h_loc, 0, D});
                    db_full_pieces.push_back({mpfx + ".attention.w_beta.weight",  "",
                                              r * gdp_h_loc * cfg.gdp_num_householder,
                                              gdp_h_loc * cfg.gdp_num_householder, 0, D});
                }
                if (!load_linear_pieces(arc, w, db_full_pieces, tp * gdp_db_l, D, WeightQuantMode::BF16,
                                        blk.gdp.w_decay_beta_full, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
                blk.gdp.w_decay_beta       = blk.gdp.w_decay_beta_full;
                blk.gdp.w_decay_beta.N     = gdp_db_l;
                blk.gdp.w_decay_beta.data  = static_cast<__nv_bfloat16*>(blk.gdp.w_decay_beta_full.data) +
                                             static_cast<size_t>(rank) * static_cast<size_t>(gdp_db_l) * static_cast<size_t>(D);
            } else {
                std::vector<LinearPiece> db_pieces = {
                    {mpfx + ".attention.w_decay.weight", "", rank * gdp_h_loc, gdp_h_loc, 0, D},
                    {mpfx + ".attention.w_beta.weight",  "", rank * gdp_h_loc * cfg.gdp_num_householder,
                                                             gdp_h_loc * cfg.gdp_num_householder, 0, D},
                };
                if (!load_linear_pieces(arc, w, db_pieces, gdp_db_l, D, WeightQuantMode::BF16,
                                        blk.gdp.w_decay_beta, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            }
            std::vector<LinearPiece> wo_pieces = {
                {mpfx + ".attention.wo.weight", "", 0, D, rank * gdp_o_loc, gdp_o_loc},
            };
            if (is_fitq2) {
                std::string ls = "L" + std::to_string(spec.mixer_sublayer_idx);
                if (!load_fitq2_pieces(arc, w, wo_pieces, ls + ".in.attention.wo.signs",
                                       D, gdp_o_loc, blk.gdp.wo, stream)) {
                    cleanup_staging(); return false;
                }
                // Round 23 Bet 2 (FITQ2 TP=4, 12 pre-QP_SMQA GDP blocks): Load full wo_full [5632, 2560] FQ5
                // (+103.1 MiB packed, offset by subtracting exact packed bytes from sym_cap -> <= 0 B net RAM!).
                static const bool env_gdp_owner_wo_weights = []() {
                    const char* e = std::getenv("NC_FITQ2_GDP_OWNER_WO_WEIGHTS");
                    return e ? (std::atoi(e) != 0) : true;
                }();
                const bool is_pre_qp_smqa =
                    (spec.ffn == FfnType::NONE) && (bi + 1 < w.block_specs.size()) &&
                    (w.block_specs[bi + 1].mixer == MixerType::SPARSE_MQA) &&
                    (w.block_specs[bi + 1].ffn == FfnType::MOE);
                if (env_gdp_owner_wo_weights && is_pre_qp_smqa && tp == 4 && D == 5632) {
                    const int gdp_o_full = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim; // 2560
                    std::vector<LinearPiece> wo_full_pieces = {
                        {mpfx + ".attention.wo.weight", "", 0, D, 0, gdp_o_full},
                    };
                    if (!load_fitq2_pieces(arc, w, wo_full_pieces, ls + ".in.attention.wo.signs",
                                           D, gdp_o_full, blk.gdp.wo_full, stream)) {
                        cleanup_staging(); return false;
                    }
                }
                // [AF:AF_GDP_OWNER_WO] TP=2 peer half of gdp.wo [5632, 1280] FQ5 (+176 MiB/rank across 40 GDP blocks).
                // Inspired by PlusTen-AI/Mistral-5-Flash-TP2 v1.0.34 P4861 gdp_owo (Apache 2.0), keeping separate halves for 0-ULP parity.
                if (tp == 2 && D == 5632 && af(AF_GDP_OWNER_WO)) {
                    const int other_gdp_o = (1 - rank) * gdp_o_loc;
                    std::vector<LinearPiece> peer_wo_pieces = {
                        {mpfx + ".attention.wo.weight", "", 0, D, other_gdp_o, gdp_o_loc},
                    };
                    if (!load_fitq2_pieces(arc, w, peer_wo_pieces, ls + ".in.attention.wo.signs",
                                           D, gdp_o_loc, blk.gdp.peer_wo, stream)) {
                        cleanup_staging(); return false;
                    }
                }
                // [/AF]
            } else {
                if (!load_linear_pieces(arc, w, wo_pieces, D, gdp_o_loc, rt.gdp_quant,
                                        blk.gdp.wo, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            }

            // Stack sliced q_conv1d, k_conv1d, v_conv1d -> [gdp_conv_l, 4]
            blk.gdp.conv_weight = static_cast<__nv_bfloat16*>(
                alloc_gpu(w, static_cast<size_t>(gdp_conv_l) * 4 * sizeof(__nv_bfloat16)));
            const TensorView* qc = arc.find(mpfx + ".attention.q_conv1d.weight");
            const TensorView* kc = arc.find(mpfx + ".attention.k_conv1d.weight");
            const TensorView* vc = arc.find(mpfx + ".attention.v_conv1d.weight");
            if (!qc || !kc || !vc) { cleanup_staging(); return false; }
            // [AF:AF_TENSOR_PAGES] Stack three rank-local slices in one stream.
            AfPageUploads conv_pages(arc.pages, stream);
            for (const auto& piece : {std::make_pair(qc, gdp_q_loc), std::make_pair(kc, gdp_k_loc),
                                      std::make_pair(vc, gdp_v_loc)}) {
                const size_t bytes = static_cast<size_t>(piece.second) * 4 * sizeof(__nv_bfloat16);
                conv_pages.hold(arc.ptr(*piece.first) + rank * bytes, bytes);
            }
            // [/AF]
            NC_CUDA_CHECK(cudaMemcpyAsync(
                blk.gdp.conv_weight,
                arc.ptr(*qc) + static_cast<size_t>(rank) * gdp_q_loc * 4 * sizeof(__nv_bfloat16),
                static_cast<size_t>(gdp_q_loc) * 4 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(
                blk.gdp.conv_weight + static_cast<size_t>(gdp_q_loc) * 4,
                arc.ptr(*kc) + static_cast<size_t>(rank) * gdp_k_loc * 4 * sizeof(__nv_bfloat16),
                static_cast<size_t>(gdp_k_loc) * 4 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(
                blk.gdp.conv_weight + static_cast<size_t>(gdp_q_loc + gdp_k_loc) * 4,
                arc.ptr(*vc) + static_cast<size_t>(rank) * gdp_v_loc * 4 * sizeof(__nv_bfloat16),
                static_cast<size_t>(gdp_v_loc) * 4 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

            blk.gdp.A_log   = upload_tensor_slice<__nv_bfloat16>(arc, w, mpfx + ".attention.decay.A_log",
                                                                 static_cast<size_t>(rank) * gdp_h_loc, gdp_h_loc, stream);
            blk.gdp.dt_bias = upload_tensor_slice<__nv_bfloat16>(arc, w, mpfx + ".attention.decay.dt_bias",
                                                                 static_cast<size_t>(rank) * gdp_h_loc, gdp_h_loc, stream);
            blk.gdp.o_norm  = upload_tensor_slice<__nv_bfloat16>(arc, w, mpfx + ".attention.o_norm.weight",
                                                                 static_cast<size_t>(rank) * gdp_o_loc, gdp_o_loc, stream);
            if (!blk.gdp.A_log || !blk.gdp.dt_bias || !blk.gdp.o_norm) { cleanup_staging(); return false; }
        } else {
            if (is_fitq2) {
                if (!load_sparse_mqa_fitq2(arc, w, spec.mixer_sublayer_idx, mpfx, blk.smqa, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            } else {
                if (!load_sparse_mqa(arc, w, mpfx, rt.trunk_quant, blk.smqa, staging_bf16, staging_qscale, stream)) {
                    cleanup_staging(); return false;
                }
            }
        }

        if (spec.ffn != FfnType::NONE) {
            int ffn_lid = spec.ffn_sublayer_idx;
            std::string fpfx = "layers." + std::to_string(ffn_lid);
            if (!arc.find(fpfx + ".ffn_norm.weight")) {
                ffn_lid = spec.mixer_sublayer_idx;
                fpfx = "layers." + std::to_string(ffn_lid);
            }
            blk.ffn_norm                = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_norm.weight", stream);
            blk.ffn_res.read_logit      = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_connection.reader.read_logit", stream);
            blk.ffn_res.write_logit     = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_connection.writer.write_logit", stream);
            blk.ffn_res.retention_logit = upload_tensor<__nv_bfloat16>(arc, w, fpfx + ".ffn_connection.writer.discount.retention_logit", stream);

            if (spec.ffn == FfnType::DENSE) {
                if (is_fitq2) {
                    std::string ls = "L" + std::to_string(ffn_lid);
                    if (!load_fitq2_pieces(arc, w, {{fpfx + ".ffn.ffn.w1.weight", "", rank * dense_h_loc, dense_h_loc, 0, D}},
                                           ls + ".in.ffn.ffn.w1.signs", dense_h_loc, D, blk.dense_ffn.w1, stream) ||
                        !load_fitq2_pieces(arc, w, {{fpfx + ".ffn.ffn.w2.weight", "", 0, D, rank * dense_h_loc, dense_h_loc}},
                                           ls + ".in.ffn.ffn.w2.signs", D, dense_h_loc, blk.dense_ffn.w2, stream)) {
                        cleanup_staging(); return false;
                    }
                } else {
                    if (!load_linear_pieces(
                            arc, w,
                            {{fpfx + ".ffn.ffn.w1.weight", fpfx + ".ffn.ffn.w1.qscale_weight", rank * dense_h_loc, dense_h_loc, 0, D}},
                            dense_h_loc, D, rt.trunk_quant, blk.dense_ffn.w1, staging_bf16, staging_qscale, stream) ||
                        !load_linear_pieces(
                            arc, w,
                            {{fpfx + ".ffn.ffn.w2.weight", fpfx + ".ffn.ffn.w2.qscale_weight", 0, D, rank * dense_h_loc, dense_h_loc}},
                            D, dense_h_loc, rt.trunk_quant, blk.dense_ffn.w2, staging_bf16, staging_qscale, stream)) {
                        cleanup_staging(); return false;
                    }
                }
            } else {
                if (is_fitq2) {
                    if (!load_moe_layer_fitq2(arc, w, ffn_lid, fpfx, true, rt, blk.moe, stream)) {
                        cleanup_staging(); return false;
                    }
                } else {
                    if (!load_moe_layer(arc, w, fpfx, true, rt, blk.moe, staging_bf16, staging_qscale, stream)) {
                        cleanup_staging(); return false;
                    }
                }
            }
        }
        const size_t evict_stride = is_fitq2 ? 4 : 8;
        if ((bi + 1) % evict_stride == 0 || bi + 1 == w.block_specs.size()) {
            // Periodically drop OS page cache on DGX Spark unified memory so loading never OOMs!
            if (rt.evict_page_cache) {
                arc.evict_pages_now();
            }
            if ((bi + 1) % 8 == 0 || bi + 1 == w.block_specs.size()) {
                std::printf("[loader] Rank %d/%d loaded block %zu / %zu (%.2f GiB GPU allocated)\n",
                            rank, tp, bi + 1, w.block_specs.size(), w.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0));
                std::fflush(stdout);
            }
        }
    }

    // 4. Load 1-layer MTP Drafter (if enabled)
    w.mtp_mxfp4 = {}; // [AF:AF_MTP_MXFP4] [/AF]
    if (rt.mtp_steps > 0) {
        w.mtp.norm_e     = upload_tensor<__nv_bfloat16>(arc, w, "mtp_norm_e.weight", stream);
        w.mtp.norm_h     = upload_tensor<__nv_bfloat16>(arc, w, "mtp_norm_h.weight", stream);
        w.mtp.final_norm = upload_tensor<__nv_bfloat16>(arc, w, "mtp_norm.weight", stream);
        w.mtp.attn_norm  = upload_tensor<__nv_bfloat16>(arc, w, "mtp_layers.0.attention_norm.weight", stream);
        w.mtp.ffn_norm   = upload_tensor<__nv_bfloat16>(arc, w, "mtp_layers.0.ffn_norm.weight", stream);

        // [AF:AF_MTP_MXFP4] Keep full row ranges for eager drafting and
        // non-sharded configurations. Graph decode slices the local rows.
        const bool shadow = tp == 2 && cfg.is_flash() && af(AF_MTP_MXFP4);
        LinearWeight linear;
        MoeLayerWeights moe;
        if (shadow && (D % 32 || cfg.moe_latent_dim % 32 || cfg.local_moe_shared_hidden(tp) % 32)) {
            std::fprintf(stderr, "[loader] AF_MTP_MXFP4 requires K divisible by 32.\n");
            cleanup_staging(); return false;
        }
        // [/AF]
        if (!load_linear_stacked(
                arc, w, {"mtp_linear.weight"}, {"mtp_linear.qscale_weight"},
                D, 2 * D, rt.trunk_quant, w.mtp.mtp_linear, staging_bf16, staging_qscale, stream, shadow ? &linear : nullptr) ||
            !load_sparse_mqa(arc, w, "mtp_layers.0", rt.trunk_quant, w.mtp.smqa, staging_bf16, staging_qscale, stream) ||
            !load_moe_layer(arc, w, "mtp_layers.0", false, rt, w.mtp.moe, staging_bf16, staging_qscale, stream, shadow ? &moe : nullptr)) {
            cleanup_staging(); return false;
        }
        // [AF:AF_MTP_MXFP4] Publish only the complete draft view. Prefill
        // and post-verify cache repair continue to use w.mtp.
        if (shadow) {
            auto& d = w.mtp_mxfp4;
            d = w.mtp;
            d.mtp_linear = linear;
            d.moe.shared_w1 = moe.shared_w1;
            d.moe.shared_w2 = moe.shared_w2;
            d.moe.routed_down_proj = moe.routed_down_proj;
            d.moe.routed_up_proj = moe.routed_up_proj;
            size_t bytes = 0;
            for (const auto* m : {&linear, &moe.shared_w1, &moe.shared_w2, &moe.routed_down_proj, &moe.routed_up_proj})
                bytes += m->data_bytes() + m->scale_bytes();
            std::printf("[loader] AF_MTP_MXFP4: five draft projections, %zu bytes/rank.\n", bytes);
        }
        // [/AF]
    }

    // 5. Load Pixtral Vision Encoder weights (~3.15 GiB BF16).
    //    On TP=2/4, place Vision on rank 1 (spark2) to free ~3.15 GiB on rank 0 (spark1).
    static const bool env_tp2_vis_r1 = []() {
        const char* e = std::getenv("NC_FITQ2_TP2_VISION_RANK1");
        return e ? (std::atoi(e) != 0) : true;
    }();
    const bool load_vision_here = ((tp == 2 || tp == 4) && env_tp2_vis_r1) ? (rank == 1) : (rank == 0);
    if (load_vision_here && arc.find("vision_encoder.patch_conv.weight") != nullptr) {
        w.vision = new VisionWeights();
        auto& vw = *w.vision;
        vw.cfg.text_hidden_size = D;
        vw.layers.resize(vw.cfg.num_layers);

        bool vis_ok = load_linear_stacked(
            arc, w, {"vision_encoder.patch_conv.weight"}, {},
            2048, 588, WeightQuantMode::BF16, vw.patch_conv, staging_bf16, staging_qscale, stream);
        vw.ln_pre      = upload_tensor<__nv_bfloat16>(arc, w, "vision_encoder.ln_pre.weight", stream);
        vw.pre_mm_norm = upload_tensor<__nv_bfloat16>(arc, w, "pre_mm_projector_norm.weight", stream);
        vis_ok = vis_ok && vw.ln_pre && vw.pre_mm_norm;
        vis_ok = vis_ok && load_linear_stacked(
            arc, w, {"patch_merger.merging_layer.weight"}, {},
            2048, 8192, WeightQuantMode::BF16, vw.patch_merger, staging_bf16, staging_qscale, stream);
        vis_ok = vis_ok && load_linear_stacked(
            arc, w, {"vision_language_adapter.w_in.weight"}, {},
            D, 2048, WeightQuantMode::BF16, vw.adapter_w_in, staging_bf16, staging_qscale, stream);
        vis_ok = vis_ok && load_linear_stacked(
            arc, w, {"vision_language_adapter.w_out.weight"}, {},
            D, D, WeightQuantMode::BF16, vw.adapter_w_out, staging_bf16, staging_qscale, stream);

        const bool af_on_disk = vis_ok && vision_layers_on_disk(arc, vw); // [AF:AF_VISION_RESIDENCY] false upstream [/AF]
        for (int li = 0; li < vw.cfg.num_layers && vis_ok && !af_on_disk; ++li) {
            std::string lp = "vision_encoder.transformer.layers." + std::to_string(li);
            auto& vl = vw.layers[li];
            vl.attn_norm = upload_tensor<__nv_bfloat16>(arc, w, lp + ".attention_norm.weight", stream);
            vl.ffn_norm  = upload_tensor<__nv_bfloat16>(arc, w, lp + ".ffn_norm.weight", stream);
            vis_ok = vis_ok && vl.attn_norm && vl.ffn_norm;
            vis_ok = vis_ok && load_linear_stacked(
                arc, w,
                {lp + ".attention.wq.weight", lp + ".attention.wk.weight", lp + ".attention.wv.weight"},
                {}, 6144, 2048, WeightQuantMode::BF16, vl.wqkv, staging_bf16, staging_qscale, stream);
            vis_ok = vis_ok && load_linear_stacked(
                arc, w, {lp + ".attention.wo.weight"}, {},
                2048, 2048, WeightQuantMode::BF16, vl.wo, staging_bf16, staging_qscale, stream);
            vis_ok = vis_ok && load_linear_stacked(
                arc, w, {lp + ".feed_forward.w1.weight", lp + ".feed_forward.w3.weight"}, {},
                12288, 2048, WeightQuantMode::BF16, vl.w13, staging_bf16, staging_qscale, stream);
            vis_ok = vis_ok && load_linear_stacked(
                arc, w, {lp + ".feed_forward.w2.weight"}, {},
                2048, 6144, WeightQuantMode::BF16, vl.w2, staging_bf16, staging_qscale, stream);
        }
        vw.loaded = vis_ok;
        if (vis_ok) {
            std::printf("[loader] Loaded native Pixtral 30-layer Vision Encoder + PatchMerger + Adapter (text_dim=%d).\n", D);
        } else {
            std::fprintf(stderr, "[loader] Warning: failed to load Pixtral Vision Encoder weights.\n");
        }
    }

    // 6. Optional PCA Draft LM Head Sidecar:
    //    - Flash TP=4 (shard_lm_head=true): sharded unanimously across all 4 ranks (65,536 rows/rank, tile_rows=512 -> 19 MiB/rank!)
    //    - Nano TP=1 (shard_lm_head=false): rank 0 only (full 262,144 rows, tile_rows=1024, untouched!)
    if (!rt.pca_sidecar_path.empty()) {
        if (shard_lm_head) {
            const int vloc = cfg.vocab_size / tp;
            if (!load_pca_sidecar(rt.pca_sidecar_path, w, stream, rank * vloc, vloc, 512)) {
                std::fprintf(stderr,
                             "[loader] Fatal: rank %d/%d failed to load TP-sharded PCA sidecar '%s'. "
                             "All TP ranks must load the same --pca-sidecar (or omit it on all ranks) to prevent collective mismatch.\n",
                             rank, tp, rt.pca_sidecar_path.c_str());
                cleanup_staging();
                return false;
            }
        } else if (rank == 0) {
            if (!load_pca_sidecar(rt.pca_sidecar_path, w, stream, 0, cfg.vocab_size, 1024)) {
                std::fprintf(stderr,
                             "[loader] Warning: failed to load PCA sidecar '%s'; falling back to full LM head.\n",
                             rt.pca_sidecar_path.c_str());
            }
        }
    }
    if (!af_str(AF_MTP_ADAPTER).empty() && !load_mtp_adapter(af_str(AF_MTP_ADAPTER), w, stream)) return false; // [AF:MTP_ADAPTER] [/AF]

    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cleanup_staging();
    arc.pages.report(); // [AF:AF_TENSOR_PAGES] [/AF]
    arc.close_all(rt.evict_page_cache);
    malloc_trim(0);

    std::printf("[loader] Rank %d/%d checkpoint loaded cleanly: %.2f GiB GPU weights (page cache %s).\n",
                rank, tp, w.total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                rt.evict_page_cache ? "evicted" : "retained");
    std::fflush(stdout);
    return true;
}

} // namespace nc
