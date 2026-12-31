// GPU rank-1 ablit sidecar kernel and loader (AF_ABLIT_SIDECAR / --ablit).
#include "af_ablit.h"

#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nc {
namespace afablit {

namespace {

// 1 CTA per row, 256 threads: FP32 dot(x[m], z) then y[m, j] = bf16(fmaf(-c * dot, q[out_offset + j], y[m, j])).
__global__ void __launch_bounds__(256) af_r1_apply_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, int ldx, int in_local,
    const float* __restrict__ z,
    const float* __restrict__ q,
    float c,
    __nv_bfloat16* __restrict__ y, int ldy, int out_cols)
{
    const int m = blockIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * ldx;
    float acc = 0.0f;
    if ((in_local & 7) == 0 && (ldx & 7) == 0) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        const float4* z4 = reinterpret_cast<const float4*>(z);
        const int k8 = in_local >> 3;
        for (int v = threadIdx.x; v < k8; v += blockDim.x) {
            const uint4 u = x4[v];
            const float4 a = z4[2 * v];
            const float4 b = z4[2 * v + 1];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            const float2 f0 = __bfloat1622float2(p[0]);
            const float2 f1 = __bfloat1622float2(p[1]);
            const float2 f2 = __bfloat1622float2(p[2]);
            const float2 f3 = __bfloat1622float2(p[3]);
            acc = fmaf(f0.x, a.x, acc);
            acc = fmaf(f0.y, a.y, acc);
            acc = fmaf(f1.x, a.z, acc);
            acc = fmaf(f1.y, a.w, acc);
            acc = fmaf(f2.x, b.x, acc);
            acc = fmaf(f2.y, b.y, acc);
            acc = fmaf(f3.x, b.z, acc);
            acc = fmaf(f3.y, b.w, acc);
        }
    } else {
        for (int k = threadIdx.x; k < in_local; k += blockDim.x) {
            acc = fmaf(__bfloat162float(xr[k]), z[k], acc);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float ws[8];
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = acc;
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) sum += ws[w];
    const float scale = -c * sum;

    __nv_bfloat16* yr = y + static_cast<size_t>(m) * ldy;
    if ((out_cols & 7) == 0 && (ldy & 7) == 0) {
        uint4* y4 = reinterpret_cast<uint4*>(yr);
        const float4* q4 = reinterpret_cast<const float4*>(q);
        const int n8 = out_cols >> 3;
        for (int v = threadIdx.x; v < n8; v += blockDim.x) {
            uint4 u = y4[v];
            const float4 a = q4[2 * v];
            const float4 b = q4[2 * v + 1];
            __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
            const float qa[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(p[i]);
                p[i] = __floats2bfloat162_rn(fmaf(scale, qa[2 * i], f.x), fmaf(scale, qa[2 * i + 1], f.y));
            }
            y4[v] = u;
        }
    } else {
        for (int j = threadIdx.x; j < out_cols; j += blockDim.x) {
            yr[j] = __float2bfloat16_rn(fmaf(scale, q[j], __bfloat162float(yr[j])));
        }
    }
}

} // namespace

Sidecar::~Sidecar() {
    free_gpu();
}

void Sidecar::free_gpu() {
    for (auto& t : terms_) {
        if (t.d_q) cudaFree(t.d_q);
        if (t.d_z) cudaFree(t.d_z);
        t = DeviceTerm{};
    }
    terms_.clear();
    num_layers_  = 0;
    total_terms_ = 0;
}

bool Sidecar::load(const std::string& path_or_dir, int num_layers, int tp_rank, int tp_world) {
    free_gpu();
    if (path_or_dir.empty()) return true;
    std::vector<HostTerm> host_terms;
    std::string err;
    if (!load_host_terms(path_or_dir, host_terms, err)) {
        std::fprintf(stderr, "[af-ablit] ERROR: %s\n", err.c_str());
        return false;
    }
    num_layers_ = num_layers;
    terms_.assign(static_cast<size_t>(num_layers) * 3ULL, DeviceTerm{});
    size_t total_bytes = 0;

    for (const auto& ht : host_terms) {
        if (ht.layer < 0 || ht.layer >= num_layers) continue;
        const bool row_parallel = (ht.kind == Kind::WO || ht.kind == Kind::SHARED_W2);
        const int in_full = static_cast<int>(ht.z.size());
        if (row_parallel && tp_world > 1 && (in_full % tp_world) != 0) {
            std::fprintf(stderr, "[af-ablit] ERROR: layer %d in_dim=%d not divisible by tp=%d\n",
                         ht.layer, in_full, tp_world);
            free_gpu();
            return false;
        }
        const int in_local = row_parallel ? (in_full / tp_world) : in_full;
        const int z_offset = row_parallel ? (tp_rank * in_local) : 0;
        const int out_dim  = static_cast<int>(ht.q.size());

        DeviceTerm& dt = terms_[static_cast<size_t>(ht.layer) * 3ULL + static_cast<size_t>(ht.kind)];
        if (cudaMalloc(&dt.d_q, static_cast<size_t>(out_dim) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&dt.d_z, static_cast<size_t>(in_local) * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "[af-ablit] ERROR: cudaMalloc failed\n");
            free_gpu();
            return false;
        }
        cudaMemcpy(dt.d_q, ht.q.data(), static_cast<size_t>(out_dim) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dt.d_z, ht.z.data() + z_offset, static_cast<size_t>(in_local) * sizeof(float), cudaMemcpyHostToDevice);
        dt.c        = ht.c;
        dt.out_dim  = out_dim;
        dt.in_local = in_local;
        total_bytes += (static_cast<size_t>(out_dim) + static_cast<size_t>(in_local)) * sizeof(float);
        ++total_terms_;
    }
    std::printf("[af-ablit] rank %d loaded %d rank-1 corrections (%.2f MiB GPU) from %s\n",
                tp_rank, total_terms_, static_cast<double>(total_bytes) / 1048576.0, path_or_dir.c_str());
    std::fflush(stdout);
    return total_terms_ > 0;
}

bool Sidecar::has(int layer, Kind kind) const {
    if (total_terms_ <= 0 || layer < 0 || layer >= num_layers_) return false;
    return terms_[static_cast<size_t>(layer) * 3ULL + static_cast<size_t>(kind)].d_q != nullptr;
}

void Sidecar::apply(
    int layer, Kind kind,
    const __nv_bfloat16* x, int ldx,
    __nv_bfloat16* y, int ldy,
    int rows, int out_offset, int out_cols,
    cudaStream_t stream) const
{
    if (rows <= 0 || !has(layer, kind)) return;
    const DeviceTerm& dt = terms_[static_cast<size_t>(layer) * 3ULL + static_cast<size_t>(kind)];
    if (out_offset < 0 || out_offset + out_cols > dt.out_dim) return;
    af_r1_apply_bf16_kernel<<<rows, 256, 0, stream>>>(
        x, ldx, dt.in_local, dt.d_z, dt.d_q + out_offset, dt.c, y, ldy, out_cols);
}

} // namespace afablit
} // namespace nc
