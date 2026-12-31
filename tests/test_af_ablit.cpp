#include "af_ablit.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace nc::afablit;

static void write_test_safetensors(const std::string& path) {
    // Build a minimal valid F32 safetensors file with 2 rank-1 corrections:
    // layers.18.attention.wo (q[8], z[16], c[1]) and layers.18.feed_forward.shared_experts.w2 (q[8], z[16], c[1])
    std::vector<float> q1(8), z1(16), c1 = {2.5f};
    std::vector<float> q2(8), z2(16), c2 = {1.25f};
    for (int i = 0; i < 8; ++i) { q1[i] = 0.1f * (i + 1); q2[i] = -0.2f * (i + 1); }
    for (int i = 0; i < 16; ++i) { z1[i] = 0.05f * (i + 1); z2[i] = 0.02f * (16 - i); }

    std::string blobs;
    auto add = [&](const std::vector<float>& v, size_t& a, size_t& b) {
        a = blobs.size();
        blobs.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
        b = blobs.size();
    };
    size_t a1q, b1q, a1z, b1z, a1c, b1c, a2q, b2q, a2z, b2z, a2c, b2c;
    add(q1, a1q, b1q); add(z1, a1z, b1z); add(c1, a1c, b1c);
    add(q2, a2q, b2q); add(z2, a2z, b2z); add(c2, a2c, b2c);

    std::string hdr =
        "{\"__metadata__\":{\"form\":\"W' = W - c q z^T\"},"
        "\"layers.18.attention.wo.r1_q\":{\"dtype\":\"F32\",\"shape\":[8],\"data_offsets\":[" + std::to_string(a1q) + "," + std::to_string(b1q) + "]},"
        "\"layers.18.attention.wo.r1_z\":{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[" + std::to_string(a1z) + "," + std::to_string(b1z) + "]},"
        "\"layers.18.attention.wo.r1_c\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" + std::to_string(a1c) + "," + std::to_string(b1c) + "]},"
        "\"layers.18.feed_forward.shared_experts.w2.r1_q\":{\"dtype\":\"F32\",\"shape\":[8],\"data_offsets\":[" + std::to_string(a2q) + "," + std::to_string(b2q) + "]},"
        "\"layers.18.feed_forward.shared_experts.w2.r1_z\":{\"dtype\":\"F32\",\"shape\":[16],\"data_offsets\":[" + std::to_string(a2z) + "," + std::to_string(b2z) + "]},"
        "\"layers.18.feed_forward.shared_experts.w2.r1_c\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[" + std::to_string(a2c) + "," + std::to_string(b2c) + "]}}";
    while (hdr.size() % 8 != 0) hdr.push_back(' ');

    uint64_t hlen = hdr.size();
    std::ofstream fh(path, std::ios::binary);
    fh.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    fh.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    fh.write(blobs.data(), static_cast<std::streamsize>(blobs.size()));
}

int main() {
    const std::string path = "/tmp/test_af_ablit_r1.safetensors";
    write_test_safetensors(path);

    std::vector<HostTerm> terms;
    std::string err;
    assert(load_host_terms(path, terms, err));
    assert(terms.size() == 2);

    const HostTerm* wo = nullptr;
    for (const auto& t : terms) {
        if (t.layer == 18 && t.kind == Kind::WO) wo = &t;
    }
    assert(wo != nullptr);
    assert(wo->q.size() == 8 && wo->z.size() == 16 && std::fabs(wo->c - 2.5f) < 1e-6f);

    // Verify TP=2 row-parallel split invariance: y_full == (y0 - c*q*(z0.x0)) + (y1 - c*q*(z1.x1))
    std::vector<float> x(32);
    for (int i = 0; i < 32; ++i) x[i] = 0.3f * (i % 7) - 0.5f;
    std::vector<float> y_ref(16, 1.0f);
    apply_rank1_host(x.data(), 2, 16, wo->z.data(), wo->q.data(), wo->c, y_ref.data(), 8);

    std::vector<float> x_r0(16), x_r1(16);
    for (int m = 0; m < 2; ++m) {
        for (int k = 0; k < 8; ++k) {
            x_r0[m * 8 + k] = x[m * 16 + k];
            x_r1[m * 8 + k] = x[m * 16 + 8 + k];
        }
    }
    std::vector<float> y_r0(16, 0.4f), y_r1(16, 0.6f);
    apply_rank1_host(x_r0.data(), 2, 8, wo->z.data(), wo->q.data(), wo->c, y_r0.data(), 8);
    apply_rank1_host(x_r1.data(), 2, 8, wo->z.data() + 8, wo->q.data(), wo->c, y_r1.data(), 8);
    for (int i = 0; i < 16; ++i) {
        assert(std::fabs((y_r0[i] + y_r1[i]) - y_ref[i]) < 1e-5f);
    }

    std::remove(path.c_str());
    std::printf("test_af_ablit: PASS\n");
    return 0;
}
