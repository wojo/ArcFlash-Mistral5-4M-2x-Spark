#pragma once
// Opt-in 3.2 MB rank-1 ablit sidecar (AF_ABLIT_SIDECAR / --ablit).
// Loads model-ablit-r1.safetensors (80 rank-1 corrections W' = W - c * q * z^T on blocks 18-49:
// attention.wo, feed_forward.routed_expert_up_proj, feed_forward.shared_experts.w2) and applies
// y[m, j] -= c * (z . x[m]) * q[j] on BF16 outputs right after each target projection.
// For row-parallel linears (wo, shared_w2), each TP rank holds its own slice of z and applies
// its half dot before the existing AllReduce (zero extra RDMA traffic).

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#else
struct __nv_bfloat16;
typedef struct CUstream_st* cudaStream_t;
#endif

namespace nc {
namespace afablit {

enum class Kind : int {
    WO = 0,
    ROUTED_UP = 1,
    SHARED_W2 = 2,
};

struct HostTerm {
    int layer = -1;
    Kind kind = Kind::WO;
    float c = 0.0f;
    std::vector<float> q; // [out_dim]
    std::vector<float> z; // [in_dim] (full; sliced per rank on GPU upload for row-parallel kinds)
};

// Minimal zero-dependency safetensors F32 reader for model-ablit-r1.safetensors.
inline bool parse_safetensors_f32(
    const std::string& file_path,
    std::unordered_map<std::string, std::vector<float>>& out_tensors,
    std::string& err)
{
    std::ifstream fh(file_path, std::ios::binary);
    if (!fh) {
        err = "cannot open " + file_path;
        return false;
    }
    uint64_t hdr_len = 0;
    fh.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
    if (!fh || hdr_len == 0 || hdr_len > (16ULL << 20)) {
        err = "invalid safetensors header length in " + file_path;
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    fh.read(&hdr[0], static_cast<std::streamsize>(hdr_len));
    if (!fh) {
        err = "truncated safetensors header in " + file_path;
        return false;
    }
    const uint64_t data_base = 8ULL + hdr_len;

    // Parse top-level entries: "<name>":{"dtype":"F32","shape":[...],"data_offsets":[a,b]}
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t' || hdr[pos] == '\n' || hdr[pos] == '\r')) ++pos;
    };
    auto read_str = [&](std::string& s) -> bool {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '"') return false;
        ++pos;
        s.clear();
        while (pos < hdr.size() && hdr[pos] != '"') {
            if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
            s.push_back(hdr[pos++]);
        }
        if (pos >= hdr.size()) return false;
        ++pos;
        return true;
    };
    auto skip_val = [&](auto& self) -> bool {
        skip_ws();
        if (pos >= hdr.size()) return false;
        char ch = hdr[pos];
        if (ch == '"') {
            std::string tmp;
            return read_str(tmp);
        }
        if (ch == '{') {
            ++pos;
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return true; }
            while (pos < hdr.size()) {
                std::string k;
                if (!read_str(k)) return false;
                skip_ws();
                if (pos >= hdr.size() || hdr[pos] != ':') return false;
                ++pos;
                if (!self(self)) return false;
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
                if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (ch == '[') {
            ++pos;
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return true; }
            while (pos < hdr.size()) {
                if (!self(self)) return false;
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
                if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' && hdr[pos] != ' ') ++pos;
        return true;
    };

    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '{') {
        err = "malformed safetensors JSON";
        return false;
    }
    ++pos;
    while (pos < hdr.size()) {
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == '}') break;
        std::string key;
        if (!read_str(key)) { err = "expected key in safetensors header"; return false; }
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != ':') { err = "expected ':'"; return false; }
        ++pos;
        if (key == "__metadata__") {
            if (!skip_val(skip_val)) { err = "failed skipping __metadata__"; return false; }
        } else {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '{') { err = "expected tensor object"; return false; }
            ++pos;
            std::string dtype;
            uint64_t off_a = 0, off_b = 0;
            bool got_off = false;
            while (pos < hdr.size()) {
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
                std::string f;
                if (!read_str(f)) { err = "expected field name"; return false; }
                skip_ws();
                if (pos >= hdr.size() || hdr[pos] != ':') { err = "expected ':'"; return false; }
                ++pos;
                if (f == "dtype") {
                    if (!read_str(dtype)) { err = "bad dtype"; return false; }
                } else if (f == "data_offsets") {
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != '[') { err = "bad data_offsets"; return false; }
                    ++pos;
                    char* e1 = nullptr;
                    off_a = std::strtoull(hdr.c_str() + pos, &e1, 10);
                    pos = static_cast<size_t>(e1 - hdr.c_str());
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != ',') { err = "bad data_offsets sep"; return false; }
                    ++pos;
                    char* e2 = nullptr;
                    off_b = std::strtoull(hdr.c_str() + pos, &e2, 10);
                    pos = static_cast<size_t>(e2 - hdr.c_str());
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != ']') { err = "bad data_offsets end"; return false; }
                    ++pos;
                    got_off = true;
                } else {
                    if (!skip_val(skip_val)) { err = "bad tensor field"; return false; }
                }
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ',') ++pos;
            }
            if (dtype == "F32" && got_off && off_b >= off_a && ((off_b - off_a) % 4ULL) == 0ULL) {
                const size_t n_f32 = static_cast<size_t>((off_b - off_a) / 4ULL);
                std::vector<float> buf(n_f32);
                fh.seekg(static_cast<std::streamoff>(data_base + off_a), std::ios::beg);
                fh.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(off_b - off_a));
                if (!fh) { err = "truncated tensor data for " + key; return false; }
                out_tensors.emplace(std::move(key), std::move(buf));
            }
        }
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == ',') ++pos;
    }
    return true;
}

inline bool load_host_terms(const std::string& path_or_dir, std::vector<HostTerm>& out, std::string& err) {
    std::string st_path = path_or_dir;
    if (st_path.size() < 12 || st_path.substr(st_path.size() - 12) != ".safetensors") {
        if (!st_path.empty() && st_path.back() != '/') st_path.push_back('/');
        st_path += "model-ablit-r1.safetensors";
    }
    std::unordered_map<std::string, std::vector<float>> raw;
    if (!parse_safetensors_f32(st_path, raw, err)) return false;

    out.clear();
    for (const auto& kv : raw) {
        const std::string& k = kv.first;
        const std::string suf = ".r1_c";
        if (k.size() <= suf.size() || k.compare(k.size() - suf.size(), suf.size(), suf) != 0) continue;
        const std::string prefix = k.substr(0, k.size() - suf.size());
        auto it_q = raw.find(prefix + ".r1_q");
        auto it_z = raw.find(prefix + ".r1_z");
        if (it_q == raw.end() || it_z == raw.end() || kv.second.size() != 1) {
            err = "incomplete rank-1 triple for " + prefix;
            return false;
        }
        // Expected prefix: layers.<bi>.attention.wo | layers.<bi>.feed_forward.routed_expert_up_proj | layers.<bi>.feed_forward.shared_experts.w2
        if (prefix.rfind("layers.", 0) != 0) continue;
        const size_t dot2 = prefix.find('.', 7);
        if (dot2 == std::string::npos) continue;
        const int bi = std::atoi(prefix.substr(7, dot2 - 7).c_str());
        const std::string tail = prefix.substr(dot2 + 1);
        Kind kind;
        if (tail == "attention.wo") kind = Kind::WO;
        else if (tail == "feed_forward.routed_expert_up_proj") kind = Kind::ROUTED_UP;
        else if (tail == "feed_forward.shared_experts.w2") kind = Kind::SHARED_W2;
        else continue;

        HostTerm t;
        t.layer = bi;
        t.kind  = kind;
        t.c     = kv.second[0];
        t.q     = it_q->second;
        t.z     = it_z->second;
        out.push_back(std::move(t));
    }
    if (out.empty()) {
        err = "no valid rank-1 ablit terms found in " + st_path;
        return false;
    }
    return true;
}

// Host reference math for unit tests: y[m, j] -= c * (z . x[m]) * q[j]
inline void apply_rank1_host(
    const float* x, int rows, int in_dim,
    const float* z, const float* q, float c,
    float* y, int out_dim)
{
    for (int m = 0; m < rows; ++m) {
        double dot = 0.0;
        const float* xr = x + static_cast<size_t>(m) * in_dim;
        for (int k = 0; k < in_dim; ++k) dot += static_cast<double>(xr[k]) * static_cast<double>(z[k]);
        const float scale = -c * static_cast<float>(dot);
        float* yr = y + static_cast<size_t>(m) * out_dim;
        for (int j = 0; j < out_dim; ++j) yr[j] += scale * q[j];
    }
}

struct DeviceTerm {
    float* d_q = nullptr; // [out_dim]
    float* d_z = nullptr; // [in_local]
    float  c   = 0.0f;
    int    out_dim  = 0;
    int    in_local = 0;
};

class Sidecar {
public:
    Sidecar() = default;
    ~Sidecar();
    Sidecar(const Sidecar&) = delete;
    Sidecar& operator=(const Sidecar&) = delete;

    bool load(const std::string& path_or_dir, int num_layers, int tp_rank, int tp_world);
    void free_gpu();

    bool active() const { return total_terms_ > 0; }
    int  count() const { return total_terms_; }
    bool has(int layer, Kind kind) const;

    void apply(int layer, Kind kind,
               const __nv_bfloat16* x, int ldx,
               __nv_bfloat16* y, int ldy,
               int rows, int out_offset, int out_cols,
               cudaStream_t stream) const;

private:
    int num_layers_  = 0;
    int total_terms_ = 0;
    std::vector<DeviceTerm> terms_; // [num_layers * 3]
};

} // namespace afablit
} // namespace nc
