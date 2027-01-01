// Modified for ArcFlash (2026), see NOTICE.
#include "af_knobs.h"  // [AF:AF_A8_SUM16] [/AF]
#include "af_kv_split.h" // [AF:AF_KV_MTP_WRITES] [/AF]
#include "af_owner_ffn.h"
#include "af_rdma_order.h"
#include "af_seq_part.h"
#include "nc_rdma.h"
#include "nc_types.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace nc {

namespace {

static bool g_rdma_wide_vec4_opt = false;

static inline bool use_rdma_wide_vec4(int D) {
    return g_rdma_wide_vec4_opt && ((D & 7) == 0) && (D > 0) && (D <= 6144);
}

__device__ __forceinline__ void rdma_unpack_u4_bf16(const uint4& u, float f[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fl = __bfloat1622float2(p[i]);
        f[2 * i]     = fl.x;
        f[2 * i + 1] = fl.y;
    }
}

__device__ __forceinline__ uint4 rdma_pack_bf16_u4(const float f[8]) {
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    }
    return u;
}

// ============================================================================
// System-Scope Memory Primitives for GB10 HOST_NUMA RDMA Coherency
// ============================================================================

__device__ __forceinline__ uint64_t rdma_ld_acquire_sys(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void rdma_st_release_sys(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void rdma_st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t rdma_ld_acquire_gpu(const unsigned long long* p) {
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void rdma_st_release_gpu(unsigned long long* p, uint64_t v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

// Cache-volatile loads with "memory" clobber so compiler never hoists peer loads above arrival fences!
__device__ __forceinline__ uint4 rdma_ld_cv16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint16_t rdma_ld_cv16b(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t rdma_ld_cv32b(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t rdma_next_seq(const RdmaDevChannel& ch) {
    return rdma_ld_acquire_gpu(ch.seq) + 1ULL;
}

__device__ __forceinline__ int rdma_slot(uint64_t s) {
    return static_cast<int>(s % RDMA_SLOTS);
}

// Producer barrier: EVERY CTA fences its HOST_NUMA writes to system scope before counting in,
// and the last arriving CTA rings the CPU proxy doorbell with st.release.sys.
__device__ __forceinline__ void rdma_post_grid(
    const RdmaDevChannel& ch, uint64_t s, uint32_t nbytes, uint32_t op = RDMA_OP_ALLREDUCE,
    unsigned n_ctas = 0u)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        // System-scope fence on EVERY CTA guarantees all CTAs' HOST_NUMA writes are visible to the CX7 NIC!
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        const unsigned total = (n_ctas != 0u) ? n_ctas : gridDim.x;
        bool last = (total == 1);
        if (!last) {
            last = (atomicAdd(ch.arrive, 1u) == total - 1u);
            if (last) {
                atomicExch(ch.arrive, 0u);
            }
        }
        if (last) {
            RdmaFlag* f = ch.post[rdma_slot(s)];
            rdma_st_relaxed_sys_u32(&f->nbytes, nbytes);
            rdma_st_relaxed_sys_u32(&f->op, op);
            rdma_st_release_sys(&f->seq, s);
        }
    }
}

// Non-blocking early-exit L2 cache prefetch helpers (explicit address spaces -> 0 generic-ptr spills!)
__device__ __forceinline__ void rdma_prefetch_l2_slice_cta0(
    const void* ptr, uint32_t bytes, uint32_t worker_tid, uint32_t worker_stride,
    const volatile int& s_done)
{
    if (ptr == nullptr || bytes == 0u || worker_stride == 0u) return;
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    const uint32_t lines = bytes >> 7;
    uint32_t iter = 0u;
    for (uint32_t i = worker_tid; i < lines; i += worker_stride, ++iter) {
        if ((iter & 7u) == 0u && iter > 0u && s_done) break;
        const uint8_t* addr = p + (static_cast<size_t>(i) << 7);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
}

__device__ __forceinline__ void rdma_prefetch_l2_slice_other(
    const void* ptr, uint32_t bytes, uint32_t worker_tid, uint32_t worker_stride,
    const unsigned long long* ready_ptr, uint64_t s)
{
    if (ptr == nullptr || bytes == 0u || worker_stride == 0u) return;
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    const uint32_t lines = bytes >> 7;
    uint32_t iter = 0u;
    for (uint32_t i = worker_tid; i < lines; i += worker_stride, ++iter) {
        if ((iter & 7u) == 0u && iter > 0u && rdma_ld_acquire_gpu(ready_ptr) == s) break;
        const uint8_t* addr = p + (static_cast<size_t>(i) << 7);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
    }
}

// Consumer barrier (full-mesh) with early-exit overlapped L2 weight prefetching on idle warps!
__device__ __forceinline__ void rdma_wait_all(
    const RdmaDevChannel& ch, uint64_t s, bool dual_rail,
    const void* pf_ptr = nullptr, uint32_t pf_bytes = 0u)
{
    const int slot = rdma_slot(s);
    __shared__ volatile int s_rdma_done;
    if (pf_ptr != nullptr && pf_bytes != 0u && blockIdx.x == 0) {
        if (threadIdx.x == 0) s_rdma_done = 0;
        __syncthreads();
    }
    if (blockIdx.x == 0) {
        if (threadIdx.x < 32) {
            int lane = static_cast<int>(threadIdx.x);
            if (lane < ch.world) {
                if (lane == ch.rank) {
                    while (rdma_ld_acquire_sys(&ch.post[slot]->seq) != s) {}
                } else {
                    const RdmaFlag* f0 = ch.wait[slot][lane][0];
                    while (rdma_ld_acquire_sys(&f0->seq) != s) {}
                    if (dual_rail) {
                        const RdmaFlag* f1 = ch.wait[slot][lane][1];
                        while (rdma_ld_acquire_sys(&f1->seq) != s) {}
                    }
                }
            }
            __syncwarp();
            if (lane == 0) {
                if (pf_ptr != nullptr && pf_bytes != 0u) s_rdma_done = 1;
                if (gridDim.x > 1) {
                    rdma_st_release_gpu(ch.ready, s);
                }
            }
        } else if (pf_ptr != nullptr && pf_bytes != 0u) {
            const uint32_t w_per_blk = blockDim.x - 32u;
            rdma_prefetch_l2_slice_cta0(pf_ptr, pf_bytes,
                                        threadIdx.x - 32u,
                                        gridDim.x * w_per_blk,
                                        s_rdma_done);
        }
        __syncthreads();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    } else {
        if (threadIdx.x == 0) {
            while (rdma_ld_acquire_gpu(ch.ready) != s) {}
        } else if (threadIdx.x >= 32 && pf_ptr != nullptr && pf_bytes != 0u) {
            const uint32_t w_per_blk = blockDim.x - 32u;
            rdma_prefetch_l2_slice_other(pf_ptr, pf_bytes,
                                         blockIdx.x * w_per_blk + (threadIdx.x - 32u),
                                         gridDim.x * w_per_blk,
                                         ch.ready, s);
        }
        __syncthreads();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

// Worker broadcast consumer wait: waits ONLY for Rank 0's broadcast arrival flag(s).
__device__ __forceinline__ void rdma_wait_from_root(const RdmaDevChannel& ch, uint64_t s, bool dual_rail) {
    const int slot = rdma_slot(s);
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            const RdmaFlag* f0 = ch.wait[slot][0][0];
            while (rdma_ld_acquire_sys(&f0->seq) != s) {}
            if (dual_rail) {
                const RdmaFlag* f1 = ch.wait[slot][0][1];
                while (rdma_ld_acquire_sys(&f1->seq) != s) {}
            }
            if (gridDim.x > 1) {
                rdma_st_release_gpu(ch.ready, s);
            }
        }
        __syncthreads();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    } else {
        if (threadIdx.x == 0) {
            while (rdma_ld_acquire_gpu(ch.ready) != s) {}
        }
        __syncthreads();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

// Asymmetric Gather-to-Root consumer wait on Rank 0: waits ONLY for worker peers 1..world-1.
__device__ __forceinline__ void rdma_wait_workers_on_root(const RdmaDevChannel& ch, uint64_t s, bool dual_rail) {
    const int slot = rdma_slot(s);
    if (blockIdx.x == 0) {
        if (threadIdx.x < 32) {
            int lane = static_cast<int>(threadIdx.x);
            if (lane >= 1 && lane < ch.world) {
                const RdmaFlag* f0 = ch.wait[slot][lane][0];
                while (rdma_ld_acquire_sys(&f0->seq) != s) {}
                if (dual_rail) {
                    const RdmaFlag* f1 = ch.wait[slot][lane][1];
                    while (rdma_ld_acquire_sys(&f1->seq) != s) {}
                }
            }
            __syncwarp();
            if (lane == 0 && gridDim.x > 1) {
                rdma_st_release_gpu(ch.ready, s);
            }
        }
        __syncthreads();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    } else {
        if (threadIdx.x == 0) {
            while (rdma_ld_acquire_gpu(ch.ready) != s) {}
        }
        __syncthreads();
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
}

// Asymmetric Gather-to-Root ACK wait on Workers: waits for Rank 0's 8-byte completion ACK flag.
__device__ __forceinline__ void rdma_wait_root_ack(const RdmaDevChannel& ch, uint64_t s) {
    const int slot = rdma_slot(s);
    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            // Wait for our own post to complete AND Rank 0's completion ACK!
            while (rdma_ld_acquire_sys(&ch.post[slot]->seq) != s) {}
            const RdmaFlag* f0 = ch.wait[slot][0][0];
            while (rdma_ld_acquire_sys(&f0->seq) != s) {}
            if (gridDim.x > 1) {
                rdma_st_release_gpu(ch.ready, s);
            }
        }
        __syncthreads();
    } else {
        if (threadIdx.x == 0) {
            while (rdma_ld_acquire_gpu(ch.ready) != s) {}
        }
        __syncthreads();
    }
}

// Round 17: Band-interleaved multi-CTA L2 weight prefetch executed during RDMA waits (early-exits on peer ready).
__device__ __forceinline__ void rdma_prefetch_plan_cta(
    const RdmaPfPlan& pl, unsigned cta, const unsigned long long* ready_ptr, uint64_t s)
{
    uint32_t left = pl.max_lines;
    const uint32_t w      = cta * blockDim.x + threadIdx.x;
    const uint32_t stride = static_cast<uint32_t>(pl.ctas) * blockDim.x;
    uint32_t iter = 0u;
    #pragma unroll
    for (int k = 0; k < RdmaPfPlan::MAX_SEG; ++k) {
        if (k >= pl.n_seg || left == 0u) return;
        const uint8_t* p = pl.seg[k].ptr;
        const uint32_t bands = pl.seg[k].bands, bl = pl.seg[k].band_lines;
        const uint32_t n = min(bands * bl, left);
        for (uint32_t i = w; i < n; i += stride, ++iter) {
            if ((iter & 3u) == 3u && rdma_ld_acquire_gpu(ready_ptr) == s) return;
            const uint32_t band = i % bands, ln = i / bands;
            const uint8_t* addr = p + ((static_cast<size_t>(band) * bl + ln) << 7);
            asm volatile("prefetch.global.L2 [%0];" :: "l"(addr));
        }
        left -= n;
    }
}

// Completion barrier: last block fences GPU memory and advances ch.seq with st.release.gpu!
__device__ __forceinline__ void rdma_finish_grid(const RdmaDevChannel& ch, uint64_t s, unsigned n_ctas = 0u) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        const unsigned total = (n_ctas != 0u) ? n_ctas : gridDim.x;
        bool last = (total == 1);
        if (!last) {
            last = (atomicAdd(ch.depart, 1u) == total - 1u);
            if (last) {
                atomicExch(ch.depart, 0u);
            }
        }
        if (last) {
            rdma_st_release_gpu(ch.seq, s);
        }
    }
}

__device__ __forceinline__ void accumulate_8_bf16(uint4 v, float acc[8]) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b[j]);
        acc[2 * j]     += f.x;
        acc[2 * j + 1] += f.y;
    }
}

__device__ __forceinline__ uint4 reduce_8_bf16_at(const RdmaDevChannel& ch, int slot, size_t byte_off) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    // Deterministic rank 0..world-1 FP32 accumulation -> bit-identical across all 4 Sparks!
    #pragma unroll
    for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
        if (k < ch.world) {
            const void* ptr = ch.src[slot][k] + byte_off;
            uint4 v = (k == ch.rank) ? *reinterpret_cast<const uint4*>(ptr) : rdma_ld_cv16(ptr);
            accumulate_8_bf16(v, acc);
        }
    }
    uint32_t w[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
        w[j] = *reinterpret_cast<const uint32_t*>(&b);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// ============================================================================
// 1. Standalone Direct-RDMA BF16 AllReduce Kernel
//    Note: NO __restrict__ on in/out so in-place (in == out) is 100% UB-free!
//    Uses 1 CTA for decode sizes (<= 8192 elems = 16 KiB) to eliminate grid atomics!
// ============================================================================
__global__ void __launch_bounds__(256) rdma_allreduce_bf16_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    uint32_t count)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t nbytes = count * sizeof(__nv_bfloat16);
    uint8_t* sb = ch.src[slot][ch.rank];

    const bool aligned16 = (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    const uint32_t vec_n  = aligned16 ? (count >> 3) : 0u;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (vec_n > 0u) {
        const uint4* in_v = reinterpret_cast<const uint4*>(in);
        uint4* sb_v       = reinterpret_cast<uint4*>(sb);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            sb_v[i] = in_v[i];
        }
    }
    for (uint32_t i = vec_n * 8u + tid; i < count; i += stride) {
        reinterpret_cast<__nv_bfloat16*>(sb)[i] = in[i];
    }

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);

    if (vec_n > 0u) {
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            out_v[i] = reduce_8_bf16_at(ch, slot, static_cast<size_t>(i) * 16);
        }
    }
    for (uint32_t i = vec_n * 8u + tid; i < count; i += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
            if (k < ch.world) {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(ch.src[slot][k]) + i;
                uint16_t raw = (k == ch.rank) ? *p : rdma_ld_cv16b(p);
                __nv_bfloat16 b;
                *reinterpret_cast<uint16_t*>(&b) = raw;
                acc += __bfloat162float(b);
            }
        }
        out[i] = __float2bfloat16(acc);
    }

    rdma_finish_grid(ch, s);
}

// ============================================================================
// 1C. Non-Spinning 1-Warp-Gate Continuous Sliding-Window Pipelined RS+AG!
//     - All waits run in <<<1, 32>>> (1 warp on 1 SM -> 47.9/48 SMs stay FREE for MoE/Shared overlap!)
//     - All pack/reduce/unpack kernels are pure non-spinning <<<32, 256>>> bursts
//     - Continuous sliding window overlaps Pair(p+1) RS with Pair(p) AG (ZERO inter-pair drain bubbles!)
//     - Strict 4-slot reuse invariant:
//         * slot 0 reused by RS0(p+1) only after WAIT(AG0(p)) proves all ranks finished REDUCE(p,0)
//         * slot 1 reused by RS1(p+1) only after WAIT(AG1(p)) proves all ranks finished REDUCE(p,1)
//         * slot 2 reused by AG0(p+1) only after WAIT(RS0(p+1)) proves all ranks finished UNPACK(p,0)
//         * slot 3 reused by AG1(p+1) only after WAIT(RS1(p+1)) proves all ranks finished UNPACK(p,1)
//         * final pair delays POST_AG1 until UNPACK_AG0 completes (closes post-call race!)
// ============================================================================
__global__ void __launch_bounds__(32) rdma_pipe_wait_tx_1warp_kernel(
    RdmaDevChannel ch,
    uint32_t seq_off)
{
    if (threadIdx.x == 0) {
        const uint64_t s = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
        const int tx_bank = static_cast<int>(s & 1ULL);
        const uint64_t prev_s = s - 4ULL;
        while (rdma_ld_acquire_sys(ch.rs_tx_done[tx_bank]) < prev_s) {}
    }
}

__global__ void __launch_bounds__(32) rdma_pipe_wait_tx_delta_1warp_kernel(
    RdmaDevChannel ch,
    uint32_t seq_off,
    uint64_t prev_delta)
{
    if (threadIdx.x == 0) {
        const uint64_t s = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
        const int tx_bank = static_cast<int>(s & 1ULL);
        const uint64_t prev_s = (s > prev_delta) ? (s - prev_delta) : 0ULL;
        while (rdma_ld_acquire_sys(ch.rs_tx_done[tx_bank]) < prev_s) {}
    }
}

__global__ void __launch_bounds__(32) rdma_pipe_wait_all_1warp_kernel(
    RdmaDevChannel ch,
    uint32_t seq_off,
    int dual_rail)
{
    const uint64_t s = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int slot = rdma_slot(s);
    const int lane = static_cast<int>(threadIdx.x);
    if (lane < ch.world) {
        if (lane == ch.rank) {
            while (rdma_ld_acquire_sys(&ch.post[slot]->seq) != s) {}
        } else {
            const RdmaFlag* f0 = ch.wait[slot][lane][0];
            while (rdma_ld_acquire_sys(&f0->seq) != s) {}
            if (dual_rail) {
                const RdmaFlag* f1 = ch.wait[slot][lane][1];
                while (rdma_ld_acquire_sys(&f1->seq) != s) {}
            }
        }
    }
    __syncwarp();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__global__ void __launch_bounds__(256) rdma_pipe_pack_rs_nospin_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* in,
    uint32_t q_elems,
    uint32_t seq_off,
    int signal_tx)
{
    const uint64_t s       = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int tx_bank      = static_cast<int>(s & 1ULL);
    const uint32_t q_bytes = q_elems * sizeof(__nv_bfloat16);
    const uint32_t vec_n   = q_elems >> 3;
    const uint32_t tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride  = gridDim.x * blockDim.x;

    for (int off = 1; off < ch.world; ++off) {
        int peer = (ch.rank + off) % ch.world;
        const uint4* src_v = reinterpret_cast<const uint4*>(in + static_cast<size_t>(peer) * q_elems);
        uint4* dst_v       = reinterpret_cast<uint4*>(ch.rs_tx[tx_bank][peer]);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = src_v[i];
        }
    }

    rdma_post_grid(ch, s, q_bytes, RDMA_OP_RS | (signal_tx ? RDMA_FLAG_SIGNAL_TX : 0u));
}

__global__ void __launch_bounds__(256) rdma_pipe_reduce_post_ag_nospin_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    uint32_t q_elems,
    uint32_t rs_seq_off,
    uint32_t ag_seq_off,
    int post_ag_now)
{
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s_rs    = s_base + static_cast<uint64_t>(rs_seq_off);
    const uint64_t s_ag    = s_base + static_cast<uint64_t>(ag_seq_off);
    const int rs_slot      = rdma_slot(s_rs);
    const int ag_slot      = rdma_slot(s_ag);
    const uint32_t q_bytes = q_elems * sizeof(__nv_bfloat16);
    const uint32_t vec_n   = q_elems >> 3;
    const uint32_t tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride  = gridDim.x * blockDim.x;

    const uint4* own_in = reinterpret_cast<const uint4*>(in  + static_cast<size_t>(ch.rank) * q_elems);
    uint4* own_out      = reinterpret_cast<uint4*>(out + static_cast<size_t>(ch.rank) * q_elems);
    uint4* ag_stage     = reinterpret_cast<uint4*>(ch.src[ag_slot][ch.rank]);

    for (uint32_t i = tid; i < vec_n; i += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const size_t byte_off = static_cast<size_t>(i) * 16;
        #pragma unroll
        for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
            if (k < ch.world) {
                uint4 v = (k == ch.rank) ? own_in[i] : rdma_ld_cv16(ch.src[rs_slot][k] + byte_off);
                accumulate_8_bf16(v, acc);
            }
        }
        uint32_t w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
            w[j] = *reinterpret_cast<const uint32_t*>(&b);
        }
        uint4 res = make_uint4(w[0], w[1], w[2], w[3]);
        own_out[i]  = res;
        ag_stage[i] = res;
    }

    if (post_ag_now) {
        rdma_post_grid(ch, s_ag, q_bytes, RDMA_OP_ALLREDUCE);
    }
}

__global__ void __launch_bounds__(256) rdma_pipe_post_ag_only_kernel(
    RdmaDevChannel ch,
    uint32_t q_bytes,
    uint32_t ag_seq_off)
{
    const uint64_t s_ag = rdma_next_seq(ch) + static_cast<uint64_t>(ag_seq_off);
    rdma_post_grid(ch, s_ag, q_bytes, RDMA_OP_ALLREDUCE);
}

__global__ void __launch_bounds__(256) rdma_pipe_unpack_ag_nospin_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* out,
    uint32_t q_elems,
    uint32_t ag_seq_off,
    int finish_pair_seq_off)
{
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s_ag    = s_base + static_cast<uint64_t>(ag_seq_off);
    const int ag_slot      = rdma_slot(s_ag);
    const uint32_t vec_n   = q_elems >> 3;
    const uint32_t tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride  = gridDim.x * blockDim.x;

    for (int off = 1; off < ch.world; ++off) {
        int k = (ch.rank + off) % ch.world;
        const uint8_t* src_k = ch.src[ag_slot][k];
        uint4* dst_v = reinterpret_cast<uint4*>(out + static_cast<size_t>(k) * q_elems);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = rdma_ld_cv16(src_k + static_cast<size_t>(i) * 16);
        }
    }

    if (finish_pair_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_pair_seq_off));
    }
}

// ============================================================================
// 1D. Round 5 Bet 1 (P7A + P7B): Sequence-Parallel Fused RS-Reduce + Owner
//     WideResidual + AG(normed_a) AND Chunked Overlapped Shortcut AG!
// ============================================================================

// World size of the row split. A channel of world 1 is the loopback of the unit tests, which uses the split of four ranks.
__host__ __device__ __forceinline__ int rdma_seq_world(const RdmaDevChannel& ch) { return ch.world > 1 ? ch.world : 4; }   // [AF:SEQ_PART]

__device__ __forceinline__ int rdma_owned_to_global_row(   // [AF:SEQ_PART] any world size, see af_seq_part.h
    int oi, int rank, int world, int n_full_macros, int q_tail)
{
    return seq_owned_to_global_row(oi, rank, world, n_full_macros, q_tail);
}   // [/AF]

__global__ void __launch_bounds__(256) rdma_pipe_pack_rs_rows_nospin_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ in,
    int row_base,
    int q_rows,
    int T,
    int D,
    uint32_t seq_off,
    int signal_tx)
{
    const uint64_t s       = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int tx_bank      = static_cast<int>(s & 1ULL);
    const uint32_t q_elems = static_cast<uint32_t>(q_rows) * static_cast<uint32_t>(D);
    const uint32_t q_bytes = q_elems * static_cast<uint32_t>(sizeof(__nv_bfloat16));
    const uint32_t vec_n   = q_elems >> 3;
    const uint32_t row_v   = static_cast<uint32_t>(D >> 3);
    const uint32_t tid     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride  = gridDim.x * blockDim.x;

    for (int off = 1; off < ch.world; ++off) {
        int peer = (ch.rank + off) % ch.world;
        const int peer_row0 = row_base + peer * q_rows;
        uint4* dst_v = reinterpret_cast<uint4*>(ch.rs_tx[tx_bank][peer]);
        if (peer_row0 + q_rows <= T) {
            const uint4* src_v = reinterpret_cast<const uint4*>(in + static_cast<size_t>(peer_row0) * D);
            for (uint32_t i = tid; i < vec_n; i += stride) {
                dst_v[i] = src_v[i];
            }
        } else {
            const int valid_rows = (peer_row0 < T) ? (T - peer_row0) : 0;
            const uint32_t valid_v = static_cast<uint32_t>(valid_rows) * row_v;
            const uint4* src_v = (valid_rows > 0)
                ? reinterpret_cast<const uint4*>(in + static_cast<size_t>(peer_row0) * D)
                : nullptr;
            for (uint32_t i = tid; i < vec_n; i += stride) {
                dst_v[i] = (i < valid_v) ? src_v[i] : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    rdma_post_grid(ch, s, q_bytes, RDMA_OP_RS | (signal_tx ? RDMA_FLAG_SIGNAL_TX : 0u));
}

template <bool DO_READ2, bool OWNED_WIDE = false>
__global__ void __launch_bounds__(256) rdma_pipe_reduce_wide_post_ag_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_partial,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t rs_seq_off,
    uint32_t ag_seq_off,
    int post_ag_now,
    __nv_bfloat16* __restrict__ out1_owned = nullptr)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s_rs    = s_base + static_cast<uint64_t>(rs_seq_off);
    const uint64_t s_ag    = s_base + static_cast<uint64_t>(ag_seq_off);
    const int rs_slot      = rdma_slot(s_rs);
    const int ag_slot      = rdma_slot(s_ag);
    const uint32_t q_bytes = static_cast<uint32_t>(q_rows) * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
    const int d_vec        = D >> 3;
    const int global_t     = row_base + ch.rank * q_rows + r_local;
    const size_t row_bytes = static_cast<size_t>(r_local) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

    __shared__ uint8_t* s_ag_base;
    __shared__ const uint8_t* s_rs_ptr[RDMA_MAX_RANKS];
    if (tid == 0) {
        s_ag_base = ch.src[ag_slot][ch.rank];
    }
    if (tid < RDMA_MAX_RANKS) {
        s_rs_ptr[tid] = ch.src[rs_slot][tid];
    }
    __syncthreads();
    uint4* ag_stage_v = reinterpret_cast<uint4*>(s_ag_base + row_bytes);

    if (global_t < T) {
        __shared__ float smem[8];
        __shared__ float s_write[4];
        __shared__ float s_ret[4];
        __shared__ float s_r1[4];
        __shared__ float s_r2[4];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[6144];
        alignas(16) __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 8];

        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            float f1   = 1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])));
            s_r1[s]    = __bfloat162float(__float2bfloat16(f1));
            if constexpr (DO_READ2) {
                float f2 = 1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])));
                s_r2[s]  = __bfloat162float(__float2bfloat16(f2));
            }
        }
        __syncthreads();

        // Step 1: 128-bit coalesced rank-order 0..world-1 RS reduction directly into s_mix1 (zero extra SMEM, zero spills!)
        const uint4* own_in_v = reinterpret_cast<const uint4*>(in_partial + static_cast<size_t>(global_t) * D);
        uint4* s_upd_v = reinterpret_cast<uint4*>(s_mix1);
        for (int v = tid; v < d_vec; v += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            const size_t byte_off = row_bytes + static_cast<size_t>(v) * 16;
            #pragma unroll
            for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                if (k < ch.world) {
                    uint4 rv = (k == ch.rank) ? own_in_v[v] : rdma_ld_cv16(s_rs_ptr[k] + byte_off);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
                    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                    a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
            s_upd_v[v] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2),
                *reinterpret_cast<const uint32_t*>(&b3));
        }
        __syncthreads();

        // Step 2: Bit-exact WideResidual write + dual read + RMS sum-of-squares in d = tid + 256*j order!
        const int wide_t = OWNED_WIDE ? (owned_base + r_local) : global_t;
        __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(wide_t) * num_streams * D;
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float upd_val = __bfloat162float(s_mix1[d]);
            float m1 = 0.0f;
            float m2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < num_streams) {
                    __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                    float xv = __bfloat162float(*s_ptr);
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    xv = __bfloat162float(x_bf);
                    m1 = fmaf(s_r1[s], xv, m1);
                    if constexpr (DO_READ2) {
                        m2 = fmaf(s_r2[s], xv, m2);
                    }
                }
            }
            __nv_bfloat16 b1 = __float2bfloat16(m1);
            float x1 = __bfloat162float(b1);
            s_mix1[d] = b1;
            ss1 += x1 * x1;
            if constexpr (DO_READ2) {
                __nv_bfloat16 b2 = __float2bfloat16(m2);
                float x2 = __bfloat162float(b2);
                s_mix2[d] = b2;
                ss2 += x2 * x2;
            }
        }

        // Exact 256-thread block reduction matching wide_residual.cu::block_reduce_sum<256> (zero lambda frame!)
        float inv_rms1 = 0.0f;
        {
            float val = ss1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms1 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }
        float inv_rms2 = 0.0f;
        if constexpr (DO_READ2) {
            float val = ss2;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms2 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }

        for (int d = tid; d < D; d += 256) {
            float w1 = __bfloat162float(norm1_weight[d]);
            float x1 = __bfloat162float(s_mix1[d]);
            s_mix1[d] = __float2bfloat16(x1 * inv_rms1 * w1);
            if constexpr (DO_READ2) {
                float w2 = __bfloat162float(norm2_weight[d]);
                float x2 = __bfloat162float(s_mix2[d]);
                s_mix2[d] = __float2bfloat16(x2 * inv_rms2 * w2);
            }
        }
        __syncthreads();

        // Step 3: 128-bit coalesced stores to out1_normed[global_t], HOST_NUMA ag_stage, optional out1_owned & out2_owned
        uint4* out1_v = reinterpret_cast<uint4*>(out1_normed + static_cast<size_t>(global_t) * D);
        uint4* out1_own_v = out1_owned
            ? reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(owned_base + r_local) * D)
            : nullptr;
        const uint4* sm1_v = reinterpret_cast<const uint4*>(s_mix1);
        uint4* out2_v = nullptr;
        const uint4* sm2_v = nullptr;
        if constexpr (DO_READ2) {
            out2_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            sm2_v  = reinterpret_cast<const uint4*>(s_mix2);
        }
        for (int v = tid; v < d_vec; v += 256) {
            uint4 o1 = sm1_v[v];
            out1_v[v]     = o1;
            ag_stage_v[v] = o1;
            if (out1_own_v != nullptr) out1_own_v[v] = o1;
            if constexpr (DO_READ2) {
                out2_v[v] = sm2_v[v];
            }
        }
    } else {
        // Predicated dummy tail row (<= 3 rows total on rank 3): zero-fill AG staging, out1_owned & out2_owned!
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* out1_own_v = out1_owned
            ? reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(owned_base + r_local) * D)
            : nullptr;
        uint4* out2_v = DO_READ2
            ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D)
            : nullptr;
        for (int v = tid; v < d_vec; v += 256) {
            ag_stage_v[v] = z;
            if (out1_own_v != nullptr) out1_own_v[v] = z;
            if constexpr (DO_READ2) {
                out2_v[v] = z;
            }
        }
    }

    if (post_ag_now) {
        rdma_post_grid(ch, s_ag, q_bytes, RDMA_OP_ALLREDUCE);
    }
}

// Round 26 Prefill Bet 2 (FITQ2 TP=4): uint4 (8-BF16) register-resident fused RS-reduce + WideResidual + Dual-RMSNorm!
// Eliminates 24 KiB SMEM (s_mix1/s_mix2) + mid-kernel barrier + 8x scalar wide_streams/norm/output traffic.
template <bool DO_READ2, bool OWNED_WIDE = false>
__global__ void __launch_bounds__(256) rdma_pipe_reduce_wide_post_ag_vec4_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_partial,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t rs_seq_off,
    uint32_t ag_seq_off,
    int post_ag_now,
    __nv_bfloat16* __restrict__ out1_owned = nullptr)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s_rs    = s_base + static_cast<uint64_t>(rs_seq_off);
    const uint64_t s_ag    = s_base + static_cast<uint64_t>(ag_seq_off);
    const int rs_slot      = rdma_slot(s_rs);
    const int ag_slot      = rdma_slot(s_ag);
    const uint32_t q_bytes = static_cast<uint32_t>(q_rows) * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
    const int d_vec        = D >> 3;
    const int global_t     = row_base + ch.rank * q_rows + r_local;
    const size_t row_bytes = static_cast<size_t>(r_local) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

    __shared__ uint8_t* s_ag_base;
    __shared__ const uint8_t* s_rs_ptr[RDMA_MAX_RANKS];
    if (tid == 0) s_ag_base = ch.src[ag_slot][ch.rank];
    if (tid < RDMA_MAX_RANKS) s_rs_ptr[tid] = ch.src[rs_slot][tid];
    __syncthreads();
    uint4* ag_stage_v = reinterpret_cast<uint4*>(s_ag_base + row_bytes);

    if (global_t < T) {
        __shared__ float smem1[8];
        __shared__ float smem2[DO_READ2 ? 8 : 2];
        __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            s_r1[s]    = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])))));
            if constexpr (DO_READ2) {
                s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])))));
            }
        }
        __syncthreads();

        const uint4* own_in_v = reinterpret_cast<const uint4*>(in_partial + static_cast<size_t>(global_t) * D);
        const int wide_t      = OWNED_WIDE ? (owned_base + r_local) : global_t;
        uint4* ws_base        = reinterpret_cast<uint4*>(wide_streams + static_cast<int64_t>(wide_t) * num_streams * D);
        uint4 r_mix1[3];
        uint4 r_mix2[3];
        float ss1 = 0.0f, ss2 = 0.0f;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const size_t byte_off = row_bytes + static_cast<size_t>(v) * 16;
                #pragma unroll
                for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                    if (k < ch.world) {
                        uint4 rv = (k == ch.rank) ? own_in_v[v] : rdma_ld_cv16(s_rs_ptr[k] + byte_off);
                        float rf[8];
                        rdma_unpack_u4_bf16(rv, rf);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a[j] += rf[j];
                    }
                }
                uint4 u_upd = rdma_pack_bf16_u4(a);
                float upd[8];
                rdma_unpack_u4_bf16(u_upd, upd);

                float m1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < num_streams) {
                        uint4* sp = ws_base + static_cast<int64_t>(s) * d_vec + v;
                        float xv[8];
                        rdma_unpack_u4_bf16(*sp, xv);
                        const float sw = s_write[s], sr = s_ret[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) xv[j] = fmaf(upd[j], sw, xv[j] * sr);
                        uint4 us_out = rdma_pack_bf16_u4(xv);
                        *sp = us_out;
                        rdma_unpack_u4_bf16(us_out, xv);
                        const float r1 = s_r1[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) m1[j] = fmaf(r1, xv[j], m1[j]);
                        if constexpr (DO_READ2) {
                            const float r2 = s_r2[s];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) m2[j] = fmaf(r2, xv[j], m2[j]);
                        }
                    }
                }
                uint4 b1 = rdma_pack_bf16_u4(m1);
                r_mix1[it] = b1;
                float x1[8];
                rdma_unpack_u4_bf16(b1, x1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) ss1 = fmaf(x1[j], x1[j], ss1);
                if constexpr (DO_READ2) {
                    uint4 b2 = rdma_pack_bf16_u4(m2);
                    r_mix2[it] = b2;
                    float x2[8];
                    rdma_unpack_u4_bf16(b2, x2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss2 = fmaf(x2[j], x2[j], ss2);
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, offset);
            if constexpr (DO_READ2) ss2 += __shfl_xor_sync(0xffffffffu, ss2, offset);
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) {
            smem1[warp] = ss1;
            if constexpr (DO_READ2) smem2[warp] = ss2;
        }
        __syncthreads();
        if (warp == 0) {
            float t1 = (lane < 8) ? smem1[lane] : 0.0f;
            float t2 = 0.0f;
            if constexpr (DO_READ2) t2 = (lane < 8) ? smem2[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                t1 += __shfl_xor_sync(0xffffffffu, t1, offset);
                if constexpr (DO_READ2) t2 += __shfl_xor_sync(0xffffffffu, t2, offset);
            }
            if (lane == 0) {
                smem1[0] = rsqrtf(t1 / static_cast<float>(D) + eps);
                if constexpr (DO_READ2) smem2[0] = rsqrtf(t2 / static_cast<float>(D) + eps);
            }
        }
        __syncthreads();
        const float inv_rms1 = smem1[0];
        const float inv_rms2 = DO_READ2 ? smem2[0] : 0.0f;

        const uint4* nw1_v = reinterpret_cast<const uint4*>(norm1_weight);
        const uint4* nw2_v = DO_READ2 ? reinterpret_cast<const uint4*>(norm2_weight) : nullptr;
        uint4* out1_v      = reinterpret_cast<uint4*>(out1_normed + static_cast<size_t>(global_t) * D);
        uint4* out1_own_v  = out1_owned ? reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
        uint4* out2_v      = DO_READ2 ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float x1[8], w1[8];
                rdma_unpack_u4_bf16(r_mix1[it], x1);
                rdma_unpack_u4_bf16(nw1_v[v], w1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) x1[j] = x1[j] * inv_rms1 * w1[j];
                uint4 o1 = rdma_pack_bf16_u4(x1);
                out1_v[v]     = o1;
                ag_stage_v[v] = o1;
                if (out1_own_v != nullptr) out1_own_v[v] = o1;
                if constexpr (DO_READ2) {
                    float x2[8], w2[8];
                    rdma_unpack_u4_bf16(r_mix2[it], x2);
                    rdma_unpack_u4_bf16(nw2_v[v], w2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x2[j] = x2[j] * inv_rms2 * w2[j];
                    out2_v[v] = rdma_pack_bf16_u4(x2);
                }
            }
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* out1_own_v = out1_owned ? reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
        uint4* out2_v     = DO_READ2 ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
        for (int v = tid; v < d_vec; v += 256) {
            ag_stage_v[v] = z;
            if (out1_own_v != nullptr) out1_own_v[v] = z;
            if constexpr (DO_READ2) out2_v[v] = z;
        }
    }

    if (post_ag_now) {
        rdma_post_grid(ch, s_ag, q_bytes, RDMA_OP_ALLREDUCE);
    }
}

__global__ void __launch_bounds__(256) rdma_pipe_unpack_ag_rows_nospin_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ out1,
    int row_base,
    int q_rows,
    int T,
    int D,
    uint32_t ag_seq_off,
    int finish_pair_seq_off)
{
    const uint64_t s_base = rdma_next_seq(ch);
    const uint64_t s_ag   = s_base + static_cast<uint64_t>(ag_seq_off);
    const int ag_slot     = rdma_slot(s_ag);
    const uint32_t row_v  = static_cast<uint32_t>(D >> 3);
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (int off = 1; off < ch.world; ++off) {
        int k = (ch.rank + off) % ch.world;
        const int peer_row0 = row_base + k * q_rows;
        const int valid_rows = (peer_row0 < T) ? ((peer_row0 + q_rows <= T) ? q_rows : (T - peer_row0)) : 0;
        if (valid_rows > 0) {
            const uint32_t valid_v = static_cast<uint32_t>(valid_rows) * row_v;
            const uint8_t* src_k = ch.src[ag_slot][k];
            uint4* dst_v = reinterpret_cast<uint4*>(out1 + static_cast<size_t>(peer_row0) * D);
            for (uint32_t i = tid; i < valid_v; i += stride) {
                dst_v[i] = rdma_ld_cv16(src_k + static_cast<size_t>(i) * 16);
            }
        }
    }

    if (finish_pair_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_pair_seq_off));
    }
}

__global__ void __launch_bounds__(256) rdma_shortcut_ag_pack_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ latent_owned,
    const int32_t* __restrict__ topk_ids_owned,
    const float* __restrict__ topk_wt_owned,
    __nv_bfloat16* __restrict__ latent_full,
    int32_t* __restrict__ topk_ids_full,
    float* __restrict__ topk_wt_full,
    int chunk_base,
    int chunk_rows,
    int T, int L, int top_k,
    int n_full_macros, int q_tail,
    uint32_t seq_off)
{
    const uint64_t s       = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int ag_slot      = rdma_slot(s);
    const size_t lat_bytes = static_cast<size_t>(L) * sizeof(__nv_bfloat16);
    const size_t ids_bytes = static_cast<size_t>(top_k) * sizeof(int32_t);
    const size_t wt_bytes  = static_cast<size_t>(top_k) * sizeof(float);
    const size_t row_bytes = lat_bytes + ids_bytes + wt_bytes;
    const uint32_t nbytes  = static_cast<uint32_t>(static_cast<size_t>(chunk_rows) * row_bytes);
    const int lat_v        = L >> 3;
    const int tid          = static_cast<int>(threadIdx.x);

    for (int r_loc = static_cast<int>(blockIdx.x); r_loc < chunk_rows; r_loc += static_cast<int>(gridDim.x)) {
        const int oi = chunk_base + r_loc;
        const int global_t = rdma_owned_to_global_row(oi, ch.rank, rdma_seq_world(ch), n_full_macros, q_tail);
        uint8_t* stage_row = ch.src[ag_slot][ch.rank] + static_cast<size_t>(r_loc) * row_bytes;
        uint4* stage_lat_v = reinterpret_cast<uint4*>(stage_row);
        const uint4* src_lat_v = reinterpret_cast<const uint4*>(latent_owned + static_cast<size_t>(oi) * L);
        uint4* dst_lat_v = (global_t < T) ? reinterpret_cast<uint4*>(latent_full + static_cast<size_t>(global_t) * L) : nullptr;

        for (int v = tid; v < lat_v; v += 256) {
            uint4 val = src_lat_v[v];
            stage_lat_v[v] = val;
            if (dst_lat_v != nullptr) dst_lat_v[v] = val;
        }
        if (tid < top_k) {
            int32_t id = topk_ids_owned[static_cast<size_t>(oi) * top_k + tid];
            float   wt = topk_wt_owned[static_cast<size_t>(oi) * top_k + tid];
            reinterpret_cast<int32_t*>(stage_row + lat_bytes)[tid] = id;
            reinterpret_cast<float*>(stage_row + lat_bytes + ids_bytes)[tid] = wt;
            if (global_t < T) {
                topk_ids_full[static_cast<size_t>(global_t) * top_k + tid] = id;
                topk_wt_full[static_cast<size_t>(global_t) * top_k + tid]  = wt;
            }
        }
    }

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
}

__global__ void __launch_bounds__(256) rdma_shortcut_ag_unpack_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ latent_full,
    int32_t* __restrict__ topk_ids_full,
    float* __restrict__ topk_wt_full,
    int chunk_base,
    int chunk_rows,
    int T, int L, int top_k,
    int n_full_macros, int q_tail,
    uint32_t seq_off,
    int finish_seq_off)
{
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s       = s_base + static_cast<uint64_t>(seq_off);
    const int ag_slot      = rdma_slot(s);
    const size_t lat_bytes = static_cast<size_t>(L) * sizeof(__nv_bfloat16);
    const size_t ids_bytes = static_cast<size_t>(top_k) * sizeof(int32_t);
    const size_t row_bytes = lat_bytes + ids_bytes + static_cast<size_t>(top_k) * sizeof(float);
    const int lat_v        = L >> 3;
    const int tid          = static_cast<int>(threadIdx.x);

    for (int off = 1; off < ch.world; ++off) {
        const int k = (ch.rank + off) % ch.world;
        const uint8_t* src_k = ch.src[ag_slot][k];
        for (int r_loc = static_cast<int>(blockIdx.x); r_loc < chunk_rows; r_loc += static_cast<int>(gridDim.x)) {
            const int oi = chunk_base + r_loc;
            const int global_t = rdma_owned_to_global_row(oi, k, rdma_seq_world(ch), n_full_macros, q_tail);
            if (global_t < T) {
                const uint8_t* src_row = src_k + static_cast<size_t>(r_loc) * row_bytes;
                uint4* dst_lat_v = reinterpret_cast<uint4*>(latent_full + static_cast<size_t>(global_t) * L);
                for (int v = tid; v < lat_v; v += 256) {
                    dst_lat_v[v] = rdma_ld_cv16(src_row + static_cast<size_t>(v) * 16);
                }
                if (tid < top_k) {
                    const uint32_t* p_id = reinterpret_cast<const uint32_t*>(src_row + lat_bytes) + tid;
                    const uint32_t* p_wt = reinterpret_cast<const uint32_t*>(src_row + lat_bytes + ids_bytes) + tid;
                    topk_ids_full[static_cast<size_t>(global_t) * top_k + tid] = static_cast<int32_t>(rdma_ld_cv32b(p_id));
                    topk_wt_full[static_cast<size_t>(global_t) * top_k + tid]  = __uint_as_float(rdma_ld_cv32b(p_wt));
                }
            }
        }
    }

    if (finish_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_seq_off));
    }
}

// Round 7 Bet B: Packed uint16_t / int32_t Sequence-Parallel DSA Top-K AllGather Pack & Unpack Kernels
//   - uint16_t mode (start_pos + T <= 65535): exact 4,096 B/row -> 512 rows == 2,097,152 B == RDMA_SLOT_CAP (0 header bytes!)
//     Maps negative sentinel (-1) <-> 0xFFFFu bijectively (valid keys in [0, 65534]).
//   - int32_t mode (> 64K ctx): exact 8,192 B/row -> 256 rows == 2,097,152 B == RDMA_SLOT_CAP.
template <bool USE_U16>
__global__ void __launch_bounds__(256) rdma_dsa_topk_ag_pack_kernel(
    RdmaDevChannel ch,
    const int32_t* __restrict__ idx_topk_long,
    int my_row_off,
    int my_row_len,
    int xfer_rows,
    int topk,
    uint32_t seq_off)
{
    const uint64_t s       = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int ag_slot      = rdma_slot(s);
    const size_t elem_sz   = USE_U16 ? sizeof(uint16_t) : sizeof(int32_t);
    const size_t row_bytes = static_cast<size_t>(topk) * elem_sz;
    const uint32_t nbytes  = static_cast<uint32_t>(static_cast<size_t>(xfer_rows) * row_bytes);
    const int tid          = static_cast<int>(threadIdx.x);
    const int vecs4        = topk >> 2; // 2048 / 4 = 512

    for (int r_loc = static_cast<int>(blockIdx.x); r_loc < my_row_len; r_loc += static_cast<int>(gridDim.x)) {
        const int4* src_v = reinterpret_cast<const int4*>(
            idx_topk_long + static_cast<size_t>(my_row_off + r_loc) * topk);
        uint8_t* dst_row = ch.src[ag_slot][ch.rank] + static_cast<size_t>(r_loc) * row_bytes;
        if constexpr (USE_U16) {
            uint2* dst_v = reinterpret_cast<uint2*>(dst_row);
            for (int v = tid; v < vecs4; v += 256) {
                int4 q = src_v[v];
                uint32_t a0 = (q.x < 0) ? 0xFFFFu : static_cast<uint32_t>(q.x);
                uint32_t a1 = (q.y < 0) ? 0xFFFFu : static_cast<uint32_t>(q.y);
                uint32_t a2 = (q.z < 0) ? 0xFFFFu : static_cast<uint32_t>(q.z);
                uint32_t a3 = (q.w < 0) ? 0xFFFFu : static_cast<uint32_t>(q.w);
                dst_v[v] = make_uint2(a0 | (a1 << 16), a2 | (a3 << 16));
            }
        } else {
            int4* dst_v = reinterpret_cast<int4*>(dst_row);
            for (int v = tid; v < vecs4; v += 256) {
                dst_v[v] = src_v[v];
            }
        }
    }

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
}

template <bool USE_U16>
__global__ void __launch_bounds__(256) rdma_dsa_topk_ag_unpack_kernel(
    RdmaDevChannel ch,
    int32_t* __restrict__ idx_topk_long,
    DsaSpRound rd,
    int topk,
    uint32_t seq_off,
    int finish_seq_off)
{
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s       = s_base + static_cast<uint64_t>(seq_off);
    const int ag_slot      = rdma_slot(s);
    const size_t elem_sz   = USE_U16 ? sizeof(uint16_t) : sizeof(int32_t);
    const size_t row_bytes = static_cast<size_t>(topk) * elem_sz;
    const int tid          = static_cast<int>(threadIdx.x);
    const int vecs4        = topk >> 2;

    for (int off = 1; off < ch.world; ++off) {
        const int k = (ch.rank + off) % ch.world;
        const int peer_off = rd.row_off[k];
        const int peer_len = rd.row_len[k];
        if (peer_len <= 0) continue;
        const uint8_t* src_k = ch.src[ag_slot][k];
        for (int r_loc = static_cast<int>(blockIdx.x); r_loc < peer_len; r_loc += static_cast<int>(gridDim.x)) {
            const uint8_t* src_row = src_k + static_cast<size_t>(r_loc) * row_bytes;
            int4* dst_v = reinterpret_cast<int4*>(
                idx_topk_long + static_cast<size_t>(peer_off + r_loc) * topk);
            if constexpr (USE_U16) {
                // Vectorized 16B ld.global.cv reads 8 uint16_t = 2 int4 outputs per loop iteration!
                const int vecs8 = topk >> 3;
                for (int v = tid; v < vecs8; v += 256) {
                    uint4 u = rdma_ld_cv16(src_row + static_cast<size_t>(v) * 16);
                    auto dec = [](uint32_t h) -> int32_t {
                        return (h == 0xFFFFu) ? -1 : static_cast<int32_t>(h);
                    };
                    dst_v[2 * v + 0] = make_int4(
                        dec(u.x & 0xFFFFu), dec(u.x >> 16),
                        dec(u.y & 0xFFFFu), dec(u.y >> 16));
                    dst_v[2 * v + 1] = make_int4(
                        dec(u.z & 0xFFFFu), dec(u.z >> 16),
                        dec(u.w & 0xFFFFu), dec(u.w >> 16));
                }
            } else {
                for (int v = tid; v < vecs4; v += 256) {
                    uint4 u = rdma_ld_cv16(src_row + static_cast<size_t>(v) * 16);
                    dst_v[v] = make_int4(static_cast<int32_t>(u.x), static_cast<int32_t>(u.y),
                                         static_cast<int32_t>(u.z), static_cast<int32_t>(u.w));
                }
            }
        }
    }

    if (finish_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_seq_off));
    }
}

// ============================================================================
// 2. Standalone Direct-RDMA FP32 AllReduce Kernel (UB-free for in == out)
// ============================================================================
__global__ void __launch_bounds__(256) rdma_allreduce_f32_kernel(
    RdmaDevChannel ch,
    const float* in,
    float* out,
    uint32_t count)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t nbytes = count * sizeof(float);
    float* sb = reinterpret_cast<float*>(ch.src[slot][ch.rank]);

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < count; i += stride) sb[i] = in[i];

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);

    for (uint32_t i = tid; i < count; i += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
            if (k < ch.world) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(ch.src[slot][k]) + i;
                uint32_t raw = (k == ch.rank) ? *p : rdma_ld_cv32b(p);
                acc += __uint_as_float(raw);
            }
        }
        out[i] = acc;
    }

    rdma_finish_grid(ch, s);
}

// ============================================================================
// 2B. Asymmetric Gather-to-Root FP32 Row Gather (75% less wire traffic than AllGather!)
//     - Workers (rank != 0): copy in_local -> send_buf(s), post RDMA_OP_GATHER_ROOT (to rank 0 ONLY),
//       wait for Rank 0's 8-byte inline RDMA_OP_GATHER_ACK, then advance ch.seq!
//     - Rank 0: copy own in_local directly into out_full (zero HOST_NUMA round-trip!), wait for
//       workers 1..world-1, scatter workers' shards into out_full, then post RDMA_OP_GATHER_ACK!
// ============================================================================
__global__ void __launch_bounds__(256) rdma_gather_rows_f32_to_root_kernel(
    RdmaDevChannel ch,
    const float* in_local,
    float* out_full,
    int T,
    int cols_local)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const size_t local_elems = static_cast<size_t>(T) * static_cast<size_t>(cols_local);
    const uint32_t nbytes    = static_cast<uint32_t>(local_elems * sizeof(float));
    const bool dual_rail     = (ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);
    const uint32_t tid       = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride    = gridDim.x * blockDim.x;
    const bool vec_ok        = ((cols_local & 3) == 0) &&
                               (((reinterpret_cast<uintptr_t>(in_local) | reinterpret_cast<uintptr_t>(out_full)) & 15u) == 0u);

    if (ch.rank != 0) {
        // Worker: stage local shard -> send ONLY to Rank 0 -> wait for Rank 0 completion ACK!
        uint8_t* sb = ch.src[slot][ch.rank];
        if (vec_ok) {
            const uint32_t vec_n = static_cast<uint32_t>(local_elems >> 2);
            const uint4* in_v = reinterpret_cast<const uint4*>(in_local);
            uint4* sb_v       = reinterpret_cast<uint4*>(sb);
            for (uint32_t i = tid; i < vec_n; i += stride) sb_v[i] = in_v[i];
        } else {
            float* sb_f = reinterpret_cast<float*>(sb);
            for (size_t i = tid; i < local_elems; i += stride) sb_f[i] = in_local[i];
        }
        rdma_post_grid(ch, s, nbytes, RDMA_OP_GATHER_ROOT);
        rdma_wait_root_ack(ch, s);
        rdma_finish_grid(ch, s);
        return;
    }

    // Rank 0: overlap own local copy directly into out_full while workers' RDMA writes are in flight!
    if (out_full != nullptr) {
        if (vec_ok) {
            const size_t row_v_local = static_cast<size_t>(cols_local >> 2);
            const size_t row_v_full  = row_v_local * static_cast<size_t>(ch.world);
            const uint4* in_v = reinterpret_cast<const uint4*>(in_local);
            uint4* out_v      = reinterpret_cast<uint4*>(out_full);
            for (int t = 0; t < T; ++t) {
                const uint4* src_row = in_v + static_cast<size_t>(t) * row_v_local;
                uint4* dst_row       = out_v + static_cast<size_t>(t) * row_v_full;
                for (uint32_t i = tid; i < static_cast<uint32_t>(row_v_local); i += stride) {
                    dst_row[i] = src_row[i];
                }
            }
        } else {
            const size_t row_full = static_cast<size_t>(cols_local) * static_cast<size_t>(ch.world);
            for (int t = 0; t < T; ++t) {
                const float* src_row = in_local + static_cast<size_t>(t) * cols_local;
                float* dst_row       = out_full + static_cast<size_t>(t) * row_full;
                for (int i = static_cast<int>(tid); i < cols_local; i += static_cast<int>(stride)) {
                    dst_row[i] = src_row[i];
                }
            }
        }
    }

    // Wait for workers 1..world-1 shards to arrive at Rank 0
    rdma_wait_workers_on_root(ch, s, dual_rail);

    if (out_full != nullptr) {
        if (vec_ok) {
            const size_t row_v_local = static_cast<size_t>(cols_local >> 2);
            const size_t row_v_full  = row_v_local * static_cast<size_t>(ch.world);
            uint4* out_v = reinterpret_cast<uint4*>(out_full);
            for (int k = 1; k < ch.world; ++k) {
                const uint8_t* src_k = ch.src[slot][k];
                for (int t = 0; t < T; ++t) {
                    uint4* dst_row = out_v + static_cast<size_t>(t) * row_v_full + static_cast<size_t>(k) * row_v_local;
                    const uint8_t* src_row = src_k + static_cast<size_t>(t) * static_cast<size_t>(cols_local) * sizeof(float);
                    for (uint32_t i = tid; i < static_cast<uint32_t>(row_v_local); i += stride) {
                        dst_row[i] = rdma_ld_cv16(src_row + static_cast<size_t>(i) * 16);
                    }
                }
            }
        } else {
            const size_t row_full = static_cast<size_t>(cols_local) * static_cast<size_t>(ch.world);
            for (int k = 1; k < ch.world; ++k) {
                const uint32_t* src_k = reinterpret_cast<const uint32_t*>(ch.src[slot][k]);
                for (int t = 0; t < T; ++t) {
                    float* dst_row = out_full + static_cast<size_t>(t) * row_full + static_cast<size_t>(k) * cols_local;
                    const uint32_t* src_row = src_k + static_cast<size_t>(t) * cols_local;
                    for (int i = static_cast<int>(tid); i < cols_local; i += static_cast<int>(stride)) {
                        dst_row[i] = __uint_as_float(rdma_ld_cv32b(src_row + i));
                    }
                }
            }
        }
    }

    // All Rank 0 CTAs finished consuming ch.src[slot][1..world-1] -> send 8-byte ACK to release workers!
    rdma_post_grid(ch, s, 0u, RDMA_OP_GATHER_ACK);
    rdma_finish_grid(ch, s);
}

// ============================================================================
// 2B2. Coalesced 2-Buffer BF16 AllReduce (1 single RDMA hop for [a_io | b_io]!)
// ============================================================================
__global__ void __launch_bounds__(256) rdma_coalesced_allreduce_bf16_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* a_io,
    uint32_t count_a,
    __nv_bfloat16* b_io,
    uint32_t count_b)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t nbytes = (count_a + count_b) * sizeof(__nv_bfloat16);
    uint8_t* sb = ch.src[slot][ch.rank];
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t va = count_a >> 3;
    const uint32_t vb = count_b >> 3;

    uint4* sb_v = reinterpret_cast<uint4*>(sb);
    const uint4* a_v = reinterpret_cast<const uint4*>(a_io);
    const uint4* b_v = reinterpret_cast<const uint4*>(b_io);
    for (uint32_t i = tid; i < va; i += stride) sb_v[i] = a_v[i];
    for (uint32_t i = tid; i < vb; i += stride) sb_v[va + i] = b_v[i];

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);

    uint4* a_out = reinterpret_cast<uint4*>(a_io);
    uint4* b_out = reinterpret_cast<uint4*>(b_io);
    for (uint32_t i = tid; i < va; i += stride) {
        a_out[i] = reduce_8_bf16_at(ch, slot, static_cast<size_t>(i) * 16);
    }
    const size_t b_base = static_cast<size_t>(va) * 16;
    for (uint32_t i = tid; i < vb; i += stride) {
        b_out[i] = reduce_8_bf16_at(ch, slot, b_base + static_cast<size_t>(i) * 16);
    }

    rdma_finish_grid(ch, s);
}

// ============================================================================
// 2C. Direct ConnectX-7 Broadcast (Rank 0 -> Workers 1..world-1 + 8B Worker ACK)
// ============================================================================
__global__ void __launch_bounds__(256) rdma_broadcast_bytes_kernel(
    RdmaDevChannel ch,
    uint8_t* buf,
    uint32_t nbytes)
{
    const uint64_t s     = rdma_next_seq(ch);
    const int slot       = rdma_slot(s);
    const bool dual_rail = (ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);
    const uint32_t tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(buf) & 15u) == 0u);
    const uint32_t vec_n = aligned16 ? (nbytes >> 4) : 0u;

    if (ch.rank == 0) {
        uint8_t* sb = ch.src[slot][0];
        if (vec_n > 0u) {
            const uint4* in_v = reinterpret_cast<const uint4*>(buf);
            uint4* sb_v       = reinterpret_cast<uint4*>(sb);
            for (uint32_t i = tid; i < vec_n; i += stride) sb_v[i] = in_v[i];
        }
        for (uint32_t i = vec_n * 16u + tid; i < nbytes; i += stride) sb[i] = buf[i];

        rdma_post_grid(ch, s, nbytes, RDMA_OP_BCAST);
        rdma_wait_workers_on_root(ch, s, false);
        rdma_finish_grid(ch, s);
        return;
    }

    rdma_wait_from_root(ch, s, dual_rail);
    const uint8_t* src0 = ch.src[slot][0];
    if (vec_n > 0u) {
        uint4* out_v = reinterpret_cast<uint4*>(buf);
        for (uint32_t i = tid; i < vec_n; i += stride) {
            out_v[i] = rdma_ld_cv16(src0 + static_cast<size_t>(i) * 16);
        }
    }
    const uint32_t tail0 = vec_n * 16u;
    const bool aligned4  = ((reinterpret_cast<uintptr_t>(buf + tail0) & 3u) == 0u);
    const uint32_t n_u32 = aligned4 ? ((nbytes - tail0) >> 2) : 0u;
    if (n_u32 > 0u) {
        uint32_t* out32 = reinterpret_cast<uint32_t*>(buf + tail0);
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src0 + tail0);
        for (uint32_t i = tid; i < n_u32; i += stride) out32[i] = rdma_ld_cv32b(src32 + i);
    }
    const uint32_t byte_tail = tail0 + n_u32 * 4u;
    for (uint32_t i = byte_tail + tid; i < nbytes; i += stride) {
        uint16_t tmp;
        asm volatile("ld.global.cv.u8 %0, [%1];" : "=h"(tmp) : "l"(src0 + i) : "memory");
        buf[i] = static_cast<uint8_t>(tmp);
    }

    rdma_post_grid(ch, s, 0u, RDMA_OP_BCAST_ACK);
    rdma_finish_grid(ch, s);
}

// ============================================================================
// 2D. Distributed Sharded FP32 Argmax (8 bytes/row/worker inline RDMA vs 256 KiB/row!)
// ============================================================================
__device__ __forceinline__ void rdma_argmax_pair(float& bv, int32_t& bi, float v, int32_t id) {
    if (v > bv || (v == bv && id < bi)) {
        bv = v;
        bi = id;
    }
}

__global__ void __launch_bounds__(256) rdma_local_argmax_tile_kernel(
    const float* __restrict__ in_local,
    int T,
    int cols_local,
    int global_col_offset,
    int tile_stride,
    float* __restrict__ tile_val,
    int32_t* __restrict__ tile_idx)
{
    const int tile = blockIdx.x; // 0..31
    const int row  = blockIdx.y; // 0..T-1
    if (row >= T) return;

    const float* row_p = in_local + static_cast<size_t>(row) * static_cast<size_t>(cols_local);
    const int chunk = (cols_local + 31) >> 5;
    const int c0 = tile * chunk;
    const int c1 = (c0 + chunk < cols_local) ? (c0 + chunk) : cols_local;

    float bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;
    for (int c = c0 + static_cast<int>(threadIdx.x); c < c1; c += 256) {
        float v = row_p[c];
        rdma_argmax_pair(bv, bi, v, global_col_offset + c);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        rdma_argmax_pair(bv, bi, ov, oi);
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();

    if (warp == 0) {
        bv = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        bi = (lane < 8) ? s_i[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            rdma_argmax_pair(bv, bi, ov, oi);
        }
        if (lane == 0) {
            tile_val[row * tile_stride + tile] = bv;
            tile_idx[row * tile_stride + tile] = bi;
        }
    }
}

// Hop 1 Global Max Full-Mesh AR: reduces 32 local tiles -> 8*T byte AR -> global (gmax, gargmax) on ALL ranks!
__global__ void __launch_bounds__(256) rdma_dist_hop1_global_max_kernel(
    RdmaDevChannel ch,
    int T,
    int tile_stride,
    float* __restrict__ tile_val,
    int32_t* __restrict__ tile_idx)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t nbytes = static_cast<uint32_t>(T * sizeof(RdmaSparsePair));
    RdmaSparsePair* sb = reinterpret_cast<RdmaSparsePair*>(ch.src[slot][ch.rank]);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int row = warp; row < T; row += 8) {
        float bv   = tile_val[row * tile_stride + lane];
        int32_t bi = tile_idx[row * tile_stride + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            rdma_argmax_pair(bv, bi, ov, oi);
        }
        if (lane == 0) {
            sb[row] = RdmaSparsePair{bi, bv};
        }
    }

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE | RDMA_FLAG_FORCE_1RAIL);
    rdma_wait_all(ch, s, false);

    for (int row = static_cast<int>(threadIdx.x); row < T; row += 256) {
        int32_t bi = sb[row].id;
        float   bv = sb[row].val;
        #pragma unroll
        for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
            if (k < ch.world && k != ch.rank) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(ch.src[slot][k]) + row * 2;
                int32_t oi = static_cast<int32_t>(rdma_ld_cv32b(p));
                float   ov = __uint_as_float(rdma_ld_cv32b(p + 1));
                rdma_argmax_pair(bv, bi, ov, oi);
            }
        }
        tile_val[row * tile_stride + 0] = bv;
        tile_idx[row * tile_stride + 0] = bi;
    }

    rdma_finish_grid(ch, s);
}

// Hop 2 (Draft): Full-mesh AllGather of compacted sparse draft survivors -> identical SparseDraftArena on ALL ranks!
__global__ void __launch_bounds__(256) rdma_dist_draft_allgather_kernel(
    RdmaDevChannel ch,
    const RdmaSparsePair* __restrict__ local_pairs,
    const int32_t* __restrict__ local_cnts,
    const int32_t* __restrict__ row_prop_slots,
    int B_d, int max_local_k, int sparse_max_k,
    int32_t* __restrict__ arena_ids,
    double*  __restrict__ arena_probs,
    int32_t* __restrict__ arena_counts)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t hdr_bytes = static_cast<uint32_t>(((B_d * 4) + 15) & ~15);

    __shared__ uint32_t s_cnt[32];
    __shared__ uint32_t s_off[32];
    __shared__ uint32_t s_tot_pairs;

    if (threadIdx.x == 0) {
        uint32_t* hdr_out = reinterpret_cast<uint32_t*>(ch.src[slot][ch.rank]);
        uint32_t acc = 0u;
        for (int b = 0; b < B_d; ++b) {
            int32_t c = local_cnts[b];
            if (c < 0) c = 0;
            if (c > max_local_k) c = max_local_k;
            s_cnt[b]   = static_cast<uint32_t>(c);
            s_off[b]   = acc;
            hdr_out[b] = static_cast<uint32_t>(c);
            acc += static_cast<uint32_t>(c);
        }
        s_tot_pairs = acc;
    }
    __syncthreads();

    RdmaSparsePair* pair_out = reinterpret_cast<RdmaSparsePair*>(ch.src[slot][ch.rank] + hdr_bytes);
    for (int b = 0; b < B_d; ++b) {
        uint32_t c = s_cnt[b];
        uint32_t dst0 = s_off[b];
        const RdmaSparsePair* src_b = local_pairs + static_cast<size_t>(b) * max_local_k;
        for (uint32_t i = threadIdx.x; i < c; i += blockDim.x) {
            pair_out[dst0 + i] = src_b[i];
        }
    }

    const uint32_t nbytes = hdr_bytes + s_tot_pairs * static_cast<uint32_t>(sizeof(RdmaSparsePair));
    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE | RDMA_FLAG_FORCE_1RAIL);
    rdma_wait_all(ch, s, false);

    // Deterministic rank 0..world-1 merge into SparseDraftArena (100% identical on all 4 ranks!)
    __shared__ uint32_t s_rk_cnt[RDMA_MAX_RANKS][32];
    __shared__ uint32_t s_rk_off[RDMA_MAX_RANKS][32];
    if (threadIdx.x == 0) {
        for (int k = 0; k < ch.world; ++k) {
            const uint32_t* h_k = reinterpret_cast<const uint32_t*>(ch.src[slot][k]);
            uint32_t acc = 0u;
            for (int b = 0; b < B_d; ++b) {
                uint32_t c = (k == ch.rank) ? h_k[b] : rdma_ld_cv32b(h_k + b);
                s_rk_cnt[k][b] = c;
                s_rk_off[k][b] = acc;
                acc += c;
            }
        }
    }
    __syncthreads();

    for (int b = 0; b < B_d; ++b) {
        int32_t pslot = row_prop_slots[b];
        if (pslot < 0) continue;
        int32_t* dst_ids = arena_ids   + static_cast<size_t>(pslot) * sparse_max_k;
        double*  dst_lgt = arena_probs + static_cast<size_t>(pslot) * sparse_max_k;

        uint32_t base_out = 0u;
        for (int k = 0; k < ch.world; ++k) {
            uint32_t c = s_rk_cnt[k][b];
            uint32_t p0 = s_rk_off[k][b];
            const uint32_t* pk = reinterpret_cast<const uint32_t*>(ch.src[slot][k] + hdr_bytes);
            const bool is_self = (k == ch.rank);
            for (uint32_t i = threadIdx.x; i < c; i += blockDim.x) {
                uint32_t oidx = base_out + i;
                if (oidx < static_cast<uint32_t>(sparse_max_k)) {
                    const uint32_t* ep = pk + (p0 + i) * 2u;
                    int32_t id = static_cast<int32_t>(is_self ? ep[0] : rdma_ld_cv32b(ep));
                    float   lg = __uint_as_float(is_self ? ep[1] : rdma_ld_cv32b(ep + 1));
                    dst_ids[oidx] = id;
                    dst_lgt[oidx] = static_cast<double>(lg);
                }
            }
            base_out += c;
        }
        if (threadIdx.x == 0) {
            uint32_t clamped = (base_out < static_cast<uint32_t>(sparse_max_k)) ? base_out : static_cast<uint32_t>(sparse_max_k);
            arena_counts[pslot] = static_cast<int32_t>(clamped);
        }
    }

    rdma_finish_grid(ch, s);
}

// Hop 2 (Verify): Gather-to-Root of RdmaVerifySummary[R] + owned sparse target logits (< 60 KiB single-rail)!
__global__ void __launch_bounds__(256) rdma_dist_verify_gather_kernel(
    RdmaDevChannel ch,
    const RdmaVerifySummary* __restrict__ local_summaries,
    const RdmaSparsePair* __restrict__ local_pairs,
    const int32_t* __restrict__ local_pair_cnt,
    const int32_t* __restrict__ single_owner_per_row,
    int R, int tile_stride, int sparse_max_k,
    double* __restrict__ out_tile_z_in,
    double* __restrict__ out_tile_z_out,
    double* __restrict__ out_tile_best_key,
    int32_t* __restrict__ out_tile_best_id,
    float* __restrict__ out_single_lgt,
    float* __restrict__ out_target_lgt,
    int max_pairs) // [AF:AF_PAIR_CAP_FIX] was the constant 16384
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t sum_off  = 16u;
    const uint32_t pair_off = sum_off + static_cast<uint32_t>(R * sizeof(RdmaVerifySummary));
    const uint32_t max_p    = static_cast<uint32_t>(max_pairs);
    uint32_t my_cnt         = static_cast<uint32_t>(local_pair_cnt[0]);
    if (my_cnt > max_p) my_cnt = max_p;

    if (ch.rank != 0) {
        uint8_t* sb = ch.src[slot][ch.rank];
        if (threadIdx.x == 0) {
            reinterpret_cast<uint32_t*>(sb)[0] = my_cnt;
        }
        const uint32_t sum_u4 = static_cast<uint32_t>((static_cast<size_t>(R) * sizeof(RdmaVerifySummary)) >> 4);
        const uint4* sv_in = reinterpret_cast<const uint4*>(local_summaries);
        uint4* sv_out      = reinterpret_cast<uint4*>(sb + sum_off);
        for (uint32_t i = threadIdx.x; i < sum_u4; i += blockDim.x) sv_out[i] = sv_in[i];

        RdmaSparsePair* p_out = reinterpret_cast<RdmaSparsePair*>(sb + pair_off);
        for (uint32_t i = threadIdx.x; i < my_cnt; i += blockDim.x) p_out[i] = local_pairs[i];

        const uint32_t nbytes = pair_off + my_cnt * static_cast<uint32_t>(sizeof(RdmaSparsePair));
        rdma_post_grid(ch, s, nbytes, RDMA_OP_GATHER_ROOT | RDMA_FLAG_FORCE_1RAIL);
        rdma_wait_root_ack(ch, s);
        rdma_finish_grid(ch, s);
        return;
    }

    // Rank 0: overlap own local scatter while workers' tiny gathers are in flight!
    for (int r = static_cast<int>(threadIdx.x); r < R; r += blockDim.x) {
        const RdmaVerifySummary& sm = local_summaries[r];
        int idx = r * tile_stride + 0;
        out_tile_z_in[idx]     = sm.z_in;
        out_tile_z_out[idx]    = sm.z_out;
        out_tile_best_key[idx] = sm.best_key;
        out_tile_best_id[idx]  = sm.best_id;
        if (single_owner_per_row[r] == 0) {
            out_single_lgt[r] = sm.single_lgt;
        }
    }
    for (uint32_t i = threadIdx.x; i < my_cnt; i += blockDim.x) {
        RdmaSparsePair pr = local_pairs[i];
        int32_t pslot = pr.id >> 12;
        int32_t midx  = pr.id & 4095;
        out_target_lgt[static_cast<size_t>(pslot) * sparse_max_k + midx] = pr.val;
    }

    rdma_wait_workers_on_root(ch, s, false);

    for (int k = 1; k < ch.world; ++k) {
        const uint8_t* src_k = ch.src[slot][k];
        uint32_t cnt_k = rdma_ld_cv32b(reinterpret_cast<const uint32_t*>(src_k));
        if (cnt_k > max_p) cnt_k = max_p;

        for (int r = static_cast<int>(threadIdx.x); r < R; r += blockDim.x) {
            const uint8_t* rp = src_k + sum_off + static_cast<size_t>(r) * sizeof(RdmaVerifySummary);
            uint4 v0 = rdma_ld_cv16(rp);
            uint4 v1 = rdma_ld_cv16(rp + 16);
            RdmaVerifySummary sm;
            uint4* sm_v = reinterpret_cast<uint4*>(&sm);
            sm_v[0] = v0;
            sm_v[1] = v1;
            int idx = r * tile_stride + k;
            out_tile_z_in[idx]     = sm.z_in;
            out_tile_z_out[idx]    = sm.z_out;
            out_tile_best_key[idx] = sm.best_key;
            out_tile_best_id[idx]  = sm.best_id;
            if (single_owner_per_row[r] == k) {
                out_single_lgt[r] = sm.single_lgt;
            }
        }

        const uint32_t* pk = reinterpret_cast<const uint32_t*>(src_k + pair_off);
        for (uint32_t i = threadIdx.x; i < cnt_k; i += blockDim.x) {
            int32_t code = static_cast<int32_t>(rdma_ld_cv32b(pk + i * 2u));
            float   val  = __uint_as_float(rdma_ld_cv32b(pk + i * 2u + 1u));
            int32_t pslot = code >> 12;
            int32_t midx  = code & 4095;
            out_target_lgt[static_cast<size_t>(pslot) * sparse_max_k + midx] = val;
        }
    }

    rdma_post_grid(ch, s, 0u, RDMA_OP_GATHER_ACK);
    rdma_finish_grid(ch, s);
}

struct alignas(8) RdmaArgmaxPair {
    float val;
    int32_t id;
};

__global__ void __launch_bounds__(256) rdma_sharded_argmax_gather_kernel(
    RdmaDevChannel ch,
    const float* __restrict__ tile_val,
    const int32_t* __restrict__ tile_idx,
    int T,
    int32_t* __restrict__ out_argmax)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t nbytes = static_cast<uint32_t>(T * sizeof(RdmaArgmaxPair));
    RdmaArgmaxPair* sb = reinterpret_cast<RdmaArgmaxPair*>(ch.src[slot][ch.rank]);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int row = warp; row < T; row += 8) {
        float bv = tile_val[row * 32 + lane];
        int32_t bi = tile_idx[row * 32 + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            rdma_argmax_pair(bv, bi, ov, oi);
        }
        if (lane == 0) {
            sb[row] = RdmaArgmaxPair{bv, bi};
        }
    }

    if (ch.rank != 0) {
        rdma_post_grid(ch, s, nbytes, RDMA_OP_GATHER_ROOT | RDMA_FLAG_FORCE_1RAIL);
        rdma_wait_root_ack(ch, s);
        rdma_finish_grid(ch, s);
        return;
    }

    rdma_wait_workers_on_root(ch, s, false);

    if (out_argmax != nullptr) {
        for (int row = static_cast<int>(threadIdx.x); row < T; row += 256) {
            float bv   = sb[row].val;
            int32_t bi = sb[row].id;
            #pragma unroll
            for (int k = 1; k < RDMA_MAX_RANKS; ++k) {
                if (k < ch.world) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(ch.src[slot][k]) + row * 2;
                    float ov   = __uint_as_float(rdma_ld_cv32b(p));
                    int32_t oi = static_cast<int32_t>(rdma_ld_cv32b(p + 1));
                    rdma_argmax_pair(bv, bi, ov, oi);
                }
            }
            out_argmax[row] = bi;
        }
    }

    rdma_post_grid(ch, s, 0u, RDMA_OP_GATHER_ACK);
    rdma_finish_grid(ch, s);
}

// ============================================================================
// 3. Fused Direct-RDMA AllReduce (with optional Shortcut-MoE coalesced moe_latent_o)
//    + WideResidual Write + Dual Read RMSNorm!
// ============================================================================

__device__ __forceinline__ float sigmoidf_fast_rdma(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum_rdma(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
    return val;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_sum_rdma(float val, float* smem) {
    val = warp_reduce_sum_rdma(val);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    float total = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum_rdma(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

template <int BLOCK_THREADS, int EXTRA_MODE, bool HAS_MOE_COALESCE, bool DO_READ1, bool DO_READ2>
__global__ void __launch_bounds__(BLOCK_THREADS) rdma_fused_ar_wide_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ mixer_partial,
    const __nv_bfloat16* __restrict__ extra_update,
    __nv_bfloat16* __restrict__ moe_latent_io,
    int L,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int num_streams, float eps,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    constexpr bool HAS_EXTRA     = (EXTRA_MODE != 0);
    constexpr bool SHARDED_EXTRA = (EXTRA_MODE == 2);

    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const int D_local = SHARDED_EXTRA ? (D / ch.world) : 0;
    const size_t mixer_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t moe_elems   = HAS_MOE_COALESCE ? (static_cast<size_t>(T) * static_cast<size_t>(L)) : 0;
    const size_t extra_elems = SHARDED_EXTRA ? (static_cast<size_t>(T) * static_cast<size_t>(D_local)) : 0;
    const uint32_t total_nbytes = static_cast<uint32_t>((mixer_elems + moe_elems + extra_elems) * sizeof(__nv_bfloat16));

    uint8_t* sb = ch.src[slot][ch.rank];
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    const uint32_t mixer_v = static_cast<uint32_t>(mixer_elems >> 3);
    const uint4* mp_v = reinterpret_cast<const uint4*>(mixer_partial);
    uint4* sb_v       = reinterpret_cast<uint4*>(sb);
    for (uint32_t i = tid; i < mixer_v; i += stride) {
        sb_v[i] = mp_v[i];
    }
    if constexpr (HAS_MOE_COALESCE) {
        const uint32_t moe_v = static_cast<uint32_t>(moe_elems >> 3);
        const uint4* ml_v = reinterpret_cast<const uint4*>(moe_latent_io);
        uint4* sb_moe_v   = sb_v + mixer_v;
        for (uint32_t i = tid; i < moe_v; i += stride) {
            sb_moe_v[i] = ml_v[i];
        }
    }
    if constexpr (SHARDED_EXTRA) {
        const uint32_t ext_v = static_cast<uint32_t>(extra_elems >> 3);
        const uint4* ex_v = reinterpret_cast<const uint4*>(extra_update);
        uint4* sb_ex_v    = sb_v + mixer_v;
        for (uint32_t i = tid; i < ext_v; i += stride) {
            sb_ex_v[i] = ex_v[i];
        }
    }

    rdma_post_grid(ch, s, total_nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && total_nbytes >= ch.dual_rail_bytes, pf_ptr, pf_bytes);

    if constexpr (HAS_MOE_COALESCE) {
        const size_t moe_byte_base = mixer_elems * sizeof(__nv_bfloat16);
        const uint32_t moe_v = static_cast<uint32_t>(moe_elems >> 3);
        uint4* ml_out = reinterpret_cast<uint4*>(moe_latent_io);
        for (uint32_t i = tid; i < moe_v; i += stride) {
            ml_out[i] = reduce_8_bf16_at(ch, slot, moe_byte_base + static_cast<size_t>(i) * 16);
        }
    }

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];
    __shared__ __nv_bfloat16 s_mix1[DO_READ1 ? 6144 : 1];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 1];

    if (threadIdx.x < static_cast<unsigned>(num_streams)) {
        int st = static_cast<int>(threadIdx.x);
        s_write[st] = sigmoidf_fast_rdma(__bfloat162float(write_logit[st])) * 2.0f;
        s_ret[st]   = 1.0f - max_forget * sigmoidf_fast_rdma(-__bfloat162float(retention_logit[st]));
        if constexpr (DO_READ1) {
            float f1 = sigmoidf_fast_rdma(__bfloat162float(read1_logit[st]));
            s_r1[st] = __bfloat162float(__float2bfloat16(f1));
        }
        if constexpr (DO_READ2) {
            float f2 = sigmoidf_fast_rdma(__bfloat162float(read2_logit[st]));
            s_r2[st] = __bfloat162float(__float2bfloat16(f2));
        }
    }
    __syncthreads();

    const int d_vec = D >> 3;
    const int d_local_v = SHARDED_EXTRA ? (D_local >> 3) : 1;
    for (int t = static_cast<int>(blockIdx.x); t < T; t += static_cast<int>(gridDim.x)) {
        __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
        const __nv_bfloat16* row_ext = (HAS_EXTRA && !SHARDED_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;
        const size_t row_byte_base = static_cast<size_t>(t) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);
        const size_t ext_row_byte_base = SHARDED_EXTRA
            ? ((mixer_elems + static_cast<size_t>(t) * static_cast<size_t>(D_local)) * sizeof(__nv_bfloat16))
            : 0;

        float ss1 = 0.0f;
        float ss2 = 0.0f;

        for (int dv = static_cast<int>(threadIdx.x); dv < d_vec; dv += BLOCK_THREADS) {
            uint4 red_v = reduce_8_bf16_at(ch, slot, row_byte_base + static_cast<size_t>(dv) * 16);
            const __nv_bfloat16* red_b = reinterpret_cast<const __nv_bfloat16*>(&red_v);

            uint4 ext_v = {};
            const __nv_bfloat16* ext_b = reinterpret_cast<const __nv_bfloat16*>(&ext_v);
            if constexpr (SHARDED_EXTRA) {
                int owner = 0;
                int loc_dv = dv;
                #pragma unroll
                for (int r = 0; r < RDMA_MAX_RANKS - 1; ++r) {
                    if (loc_dv >= d_local_v) { loc_dv -= d_local_v; ++owner; }
                }
                const void* ep = ch.src[slot][owner] + ext_row_byte_base + static_cast<size_t>(loc_dv) * 16;
                ext_v = (owner == ch.rank) ? *reinterpret_cast<const uint4*>(ep) : rdma_ld_cv16(ep);
            } else if constexpr (HAS_EXTRA) {
                ext_v = reinterpret_cast<const uint4*>(row_ext)[dv];
            }

            uint4 s0_v = reinterpret_cast<const uint4*>(row_streams)[dv];
            uint4 s1_v = (num_streams > 1) ? reinterpret_cast<const uint4*>(row_streams + D)[dv] : uint4{};
            uint4 s2_v = (num_streams > 2) ? reinterpret_cast<const uint4*>(row_streams + 2 * D)[dv] : uint4{};

            __nv_bfloat16* s0_b = reinterpret_cast<__nv_bfloat16*>(&s0_v);
            __nv_bfloat16* s1_b = reinterpret_cast<__nv_bfloat16*>(&s1_v);
            __nv_bfloat16* s2_b = reinterpret_cast<__nv_bfloat16*>(&s2_v);

            const int d0 = dv * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float upd_val = __bfloat162float(red_b[j]);
                if constexpr (HAS_EXTRA) upd_val += __bfloat162float(ext_b[j]);

                float m1 = 0.0f;
                float m2 = 0.0f;

                {
                    float xv = fmaf(upd_val, s_write[0], __bfloat162float(s0_b[j]) * s_ret[0]);
                    __nv_bfloat16 xb = __float2bfloat16(xv);
                    s0_b[j] = xb;
                    xv = __bfloat162float(xb);
                    if constexpr (DO_READ1) m1 = fmaf(s_r1[0], xv, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[0], xv, m2);
                }
                if (num_streams > 1) {
                    float xv = fmaf(upd_val, s_write[1], __bfloat162float(s1_b[j]) * s_ret[1]);
                    __nv_bfloat16 xb = __float2bfloat16(xv);
                    s1_b[j] = xb;
                    xv = __bfloat162float(xb);
                    if constexpr (DO_READ1) m1 = fmaf(s_r1[1], xv, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[1], xv, m2);
                }
                if (num_streams > 2) {
                    float xv = fmaf(upd_val, s_write[2], __bfloat162float(s2_b[j]) * s_ret[2]);
                    __nv_bfloat16 xb = __float2bfloat16(xv);
                    s2_b[j] = xb;
                    xv = __bfloat162float(xb);
                    if constexpr (DO_READ1) m1 = fmaf(s_r1[2], xv, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[2], xv, m2);
                }

                if constexpr (DO_READ1) {
                    __nv_bfloat16 b1 = __float2bfloat16(m1);
                    float x1 = __bfloat162float(b1);
                    s_mix1[d0 + j] = b1;
                    ss1 += x1 * x1;
                }
                if constexpr (DO_READ2) {
                    __nv_bfloat16 b2 = __float2bfloat16(m2);
                    float x2 = __bfloat162float(b2);
                    s_mix2[d0 + j] = b2;
                    ss2 += x2 * x2;
                }
            }

            reinterpret_cast<uint4*>(row_streams)[dv] = s0_v;
            if (num_streams > 1) reinterpret_cast<uint4*>(row_streams + D)[dv] = s1_v;
            if (num_streams > 2) reinterpret_cast<uint4*>(row_streams + 2 * D)[dv] = s2_v;
        }

        float inv_rms1 = 0.0f;
        float inv_rms2 = 0.0f;
        if constexpr (DO_READ1) {
            float total1 = block_reduce_sum_rdma<BLOCK_THREADS>(ss1, smem);
            inv_rms1 = rsqrtf(total1 / static_cast<float>(D) + eps);
        }
        if constexpr (DO_READ2) {
            float total2 = block_reduce_sum_rdma<BLOCK_THREADS>(ss2, smem);
            inv_rms2 = rsqrtf(total2 / static_cast<float>(D) + eps);
        }

        __nv_bfloat16* out1_row = DO_READ1 ? (out1_normed + static_cast<int64_t>(t) * D) : nullptr;
        __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;

        for (int d = static_cast<int>(threadIdx.x); d < D; d += BLOCK_THREADS) {
            if constexpr (DO_READ1) {
                out1_row[d] = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * __bfloat162float(norm1_weight[d]));
            }
            if constexpr (DO_READ2) {
                out2_row[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * __bfloat162float(norm2_weight[d]));
            }
        }
        __syncthreads();
    }

    rdma_finish_grid(ch, s);
}

// Round 17: Bit-exact FITQ2 A8 helpers for fused AR#1 -> FFN epilogue (identical to fitq_kernels.cu)
__device__ __forceinline__ int32_t dp4a_s8_ones_rdma(uint32_t a_s8x4, int32_t acc) {
    int32_t out;
    asm("dp4a.s32.s32 %0, %1, 0x01010101, %2;" : "=r"(out) : "r"(a_s8x4), "r"(acc));
    return out;
}

__device__ __forceinline__ void wht128_warp_rdma(float& v0, float& v1, float& v2, float& v3) {
    constexpr float INV_SQRT_128_R = 0.08838834764831844296f;
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= INV_SQRT_128_R; v1 *= INV_SQRT_128_R;
    v2 *= INV_SQRT_128_R; v3 *= INV_SQRT_128_R;
}

__device__ __forceinline__ void apply_signs4_rdma(
    float& v0, float& v1, float& v2, float& v3, uint32_t sign_word, int bit0)
{
    uint32_t bits = (sign_word >> bit0) & 0xFu;
    if (bits & 1u) v0 = -v0;
    if (bits & 2u) v1 = -v1;
    if (bits & 4u) v2 = -v2;
    if (bits & 8u) v3 = -v3;
}

__device__ __forceinline__ uint32_t quant_block128_a8_warp_rdma(
    float v0, float v1, float v2, float v3, float& out_scale, int32_t& out_block_sum)
{
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    amax = fmaxf(amax, 1e-8f);
    float inv = 127.0f / amax;
    out_scale = amax * (1.0f / 127.0f);
    auto q8 = [&](float x) -> uint32_t {
        int qi = __float2int_rn(x * inv);
        qi = max(-127, min(127, qi));
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
    };
    uint32_t packed = q8(v0) | (q8(v1) << 8) | (q8(v2) << 16) | (q8(v3) << 24);
    int32_t s = dp4a_s8_ones_rdma(packed, 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    out_block_sum = s;
    return packed;
}

// ============================================================================
// Round 20 Bet 1 & Bet 2: A8 Row AG, Owner decay_beta AG, RS-Only & Local Wide+AG
// ============================================================================
__device__ __forceinline__ size_t fitq_a8_packed_row_bytes(int D) {
    return static_cast<size_t>(D) + static_cast<size_t>(D >> 7) * sizeof(float) + 16ULL;
}

__global__ void __launch_bounds__(32) rdma_pipe_wait_tx_and_finish_1warp_kernel(
    RdmaDevChannel ch,
    uint32_t last_seq_off,
    int drain_both_banks)
{
    if (threadIdx.x == 0) {
        const uint64_t s_base = rdma_next_seq(ch);
        const uint64_t s_last = s_base + static_cast<uint64_t>(last_seq_off);
        if (ch.rs_tx_done[0] != nullptr) {
            const int b_last = static_cast<int>(s_last & 1ULL);
            while (rdma_ld_acquire_sys(ch.rs_tx_done[b_last]) < s_last) {}
            if (drain_both_banks && last_seq_off >= 1u) {
                const uint64_t s_prev = s_last - 1ULL;
                const int b_prev = static_cast<int>(s_prev & 1ULL);
                while (rdma_ld_acquire_sys(ch.rs_tx_done[b_prev]) < s_prev) {}
            }
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        rdma_st_release_gpu(ch.seq, s_last);
    }
}

template <bool DO_READ2, bool OWNED_WIDE = false>
__global__ void __launch_bounds__(256) rdma_pipe_reduce_wide_post_ag_a8_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_partial,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    const uint32_t* __restrict__ sign_in_a8,
    uint32_t* __restrict__ out1_aq,
    float* __restrict__ out1_asc,
    float* __restrict__ out1_asum,
    __nv_bfloat16* __restrict__ out1_bf16_owned,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t rs_seq_off,
    uint32_t ag_seq_off,
    int post_ag_now)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s_rs    = s_base + static_cast<uint64_t>(rs_seq_off);
    const uint64_t s_ag    = s_base + static_cast<uint64_t>(ag_seq_off);
    const int rs_slot      = rdma_slot(s_rs);
    const int ag_slot      = rdma_slot(s_ag);
    const size_t a8_row_b  = fitq_a8_packed_row_bytes(D);
    const uint32_t ag_bytes = static_cast<uint32_t>(static_cast<size_t>(q_rows) * a8_row_b);
    const int d_vec        = D >> 3;
    const int n_blks       = D >> 7;
    const int global_t     = row_base + ch.rank * q_rows + r_local;
    const size_t rs_row_b  = static_cast<size_t>(r_local) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

    __shared__ uint8_t* s_ag_base;
    __shared__ const uint8_t* s_rs_ptr[RDMA_MAX_RANKS];
    if (tid == 0) s_ag_base = ch.src[ag_slot][ch.rank];
    if (tid < RDMA_MAX_RANKS) s_rs_ptr[tid] = ch.src[rs_slot][tid];
    __syncthreads();
    uint8_t* ag_row = s_ag_base + static_cast<size_t>(r_local) * a8_row_b;

    if (global_t < T) {
        __shared__ float smem[8];
        __shared__ float s_write[4];
        __shared__ float s_ret[4];
        __shared__ float s_r1[4];
        __shared__ float s_r2[4];
        __shared__ float s_blk_sc[64];
        __shared__ int32_t s_blk_bsum[64];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[6144];
        alignas(16) __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 8];

        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            float f1   = 1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])));
            s_r1[s]    = __bfloat162float(__float2bfloat16(f1));
            if constexpr (DO_READ2) {
                float f2 = 1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])));
                s_r2[s]  = __bfloat162float(__float2bfloat16(f2));
            }
        }
        __syncthreads();

        const uint4* own_in_v = reinterpret_cast<const uint4*>(in_partial + static_cast<size_t>(global_t) * D);
        uint4* s_upd_v = reinterpret_cast<uint4*>(s_mix1);
        for (int v = tid; v < d_vec; v += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            const size_t byte_off = rs_row_b + static_cast<size_t>(v) * 16;
            #pragma unroll
            for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                if (k < ch.world) {
                    uint4 rv = (k == ch.rank) ? own_in_v[v] : rdma_ld_cv16(s_rs_ptr[k] + byte_off);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
                    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                    a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
            s_upd_v[v] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2),
                *reinterpret_cast<const uint32_t*>(&b3));
        }
        __syncthreads();

        const int wide_t = OWNED_WIDE ? (owned_base + r_local) : global_t;
        __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(wide_t) * num_streams * D;
        float ss1 = 0.0f, ss2 = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float upd_val = __bfloat162float(s_mix1[d]);
            float m1 = 0.0f, m2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < num_streams) {
                    __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                    float xv = __bfloat162float(*s_ptr);
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    xv = __bfloat162float(x_bf);
                    m1 = fmaf(s_r1[s], xv, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[s], xv, m2);
                }
            }
            __nv_bfloat16 b1 = __float2bfloat16(m1);
            float x1 = __bfloat162float(b1);
            s_mix1[d] = b1;
            ss1 += x1 * x1;
            if constexpr (DO_READ2) {
                __nv_bfloat16 b2 = __float2bfloat16(m2);
                float x2 = __bfloat162float(b2);
                s_mix2[d] = b2;
                ss2 += x2 * x2;
            }
        }

        float inv_rms1 = 0.0f;
        {
            float val = ss1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms1 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }
        float inv_rms2 = 0.0f;
        if constexpr (DO_READ2) {
            float val = ss2;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms2 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }

        for (int d = tid; d < D; d += 256) {
            float w1 = __bfloat162float(norm1_weight[d]);
            s_mix1[d] = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * w1);
            if constexpr (DO_READ2) {
                float w2 = __bfloat162float(norm2_weight[d]);
                s_mix2[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * w2);
            }
        }
        __syncthreads();

        // Compact BF16 owner copies (for owner w_decay_beta_full and optional shortcut_moe)
        if (out1_bf16_owned != nullptr) {
            uint4* o1_own_v = reinterpret_cast<uint4*>(out1_bf16_owned + static_cast<size_t>(owned_base + r_local) * D);
            const uint4* sm1_v = reinterpret_cast<const uint4*>(s_mix1);
            for (int v = tid; v < d_vec; v += 256) o1_own_v[v] = sm1_v[v];
        }
        if constexpr (DO_READ2) {
            uint4* o2_own_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            const uint4* sm2_v = reinterpret_cast<const uint4*>(s_mix2);
            for (int v = tid; v < d_vec; v += 256) o2_own_v[v] = sm2_v[v];
        }

        // Fused bit-exact FITQ2 A8 rot-quant from SMEM s_mix1 -> local out1_a8 + RDMA AG staging
        const int warp = tid >> 5;
        const int lane = tid & 31;
        uint32_t* qm     = out1_aq  + static_cast<size_t>(global_t) * (D >> 2);
        float*    scm    = out1_asc + static_cast<size_t>(global_t) * n_blks;
        uint32_t* ag_qm  = reinterpret_cast<uint32_t*>(ag_row);
        float*    ag_scm = reinterpret_cast<float*>(ag_row + static_cast<size_t>(D));

        for (int blk = warp; blk < n_blks; blk += 8) {
            const int base = (blk << 7) + (lane << 2);
            uint2 raw = *reinterpret_cast<const uint2*>(&s_mix1[base]);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (sign_in_a8 != nullptr) {
                uint32_t sw = sign_in_a8[(blk << 2) + (lane >> 3)];
                apply_signs4_rdma(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            wht128_warp_rdma(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane]    = packed;
            ag_qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk]        = sc;
                ag_scm[blk]     = sc;
                s_blk_sc[blk]   = sc;
                s_blk_bsum[blk] = bsum;
            }
        }
        __syncthreads();
        if (tid == 0) {
            // Exact stride-16 reduction order matching fitq_rot_quant_a8_decode_kernel (512 thr = 16 warps)!
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                float ws = 0.0f;
                for (int b = w; b < n_blks; b += 16) {
                    ws = fmaf(s_blk_sc[b], static_cast<float>(s_blk_bsum[b]), ws);
                }
                tot += ws;
            }
            out1_asum[global_t] = tot;
            uint4* ag_tail = reinterpret_cast<uint4*>(ag_row + static_cast<size_t>(D) + static_cast<size_t>(n_blks) * sizeof(float));
            *ag_tail = make_uint4(__float_as_uint(tot), 0u, 0u, 0u);
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* ag_v = reinterpret_cast<uint4*>(ag_row);
        const int a8_u4 = static_cast<int>(a8_row_b >> 4);
        for (int v = tid; v < a8_u4; v += 256) ag_v[v] = z;
        if (out1_bf16_owned != nullptr) {
            uint4* o1_v = reinterpret_cast<uint4*>(out1_bf16_owned + static_cast<size_t>(owned_base + r_local) * D);
            for (int v = tid; v < d_vec; v += 256) o1_v[v] = z;
        }
        if constexpr (DO_READ2) {
            uint4* o2_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            for (int v = tid; v < d_vec; v += 256) o2_v[v] = z;
        }
    }

    if (post_ag_now) {
        rdma_post_grid(ch, s_ag, ag_bytes, RDMA_OP_ALLREDUCE);
    }
}

// Round 26 Prefill Bet 2 (FITQ2 TP=4): uint4 fused RS-reduce + WideResidual + Dual-RMSNorm + A8 rot-quant!
// Cuts SMEM in half (24.6 -> 12.4 KiB: drops s_mix2 completely) and fuses RS + wide + norm in uint4 registers.
template <bool DO_READ2, bool SUM16, bool OWNED_WIDE = false>  // [AF:AF_A8_SUM16] [/AF]
__global__ void __launch_bounds__(256) rdma_pipe_reduce_wide_post_ag_a8_vec4_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_partial,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    const uint32_t* __restrict__ sign_in_a8,
    uint32_t* __restrict__ out1_aq,
    float* __restrict__ out1_asc,
    float* __restrict__ out1_asum,
    __nv_bfloat16* __restrict__ out1_bf16_owned,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t rs_seq_off,
    uint32_t ag_seq_off,
    int post_ag_now)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s_rs    = s_base + static_cast<uint64_t>(rs_seq_off);
    const uint64_t s_ag    = s_base + static_cast<uint64_t>(ag_seq_off);
    const int rs_slot      = rdma_slot(s_rs);
    const int ag_slot      = rdma_slot(s_ag);
    const size_t a8_row_b  = fitq_a8_packed_row_bytes(D);
    const uint32_t ag_bytes = static_cast<uint32_t>(static_cast<size_t>(q_rows) * a8_row_b);
    const int d_vec        = D >> 3;
    const int n_blks       = D >> 7;
    const int global_t     = row_base + ch.rank * q_rows + r_local;
    const size_t rs_row_b  = static_cast<size_t>(r_local) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

    __shared__ uint8_t* s_ag_base;
    __shared__ const uint8_t* s_rs_ptr[RDMA_MAX_RANKS];
    if (tid == 0) s_ag_base = ch.src[ag_slot][ch.rank];
    if (tid < RDMA_MAX_RANKS) s_rs_ptr[tid] = ch.src[rs_slot][tid];
    __syncthreads();
    uint8_t* ag_row = s_ag_base + static_cast<size_t>(r_local) * a8_row_b;

    if (global_t < T) {
        __shared__ float smem1[8];
        __shared__ float smem2[DO_READ2 ? 8 : 2];
        __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
        __shared__ float s_blk_sc[64];
        __shared__ int32_t s_blk_bsum[64];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[6144];

        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            s_r1[s]    = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])))));
            if constexpr (DO_READ2) {
                s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])))));
            }
        }
        __syncthreads();

        const uint4* own_in_v = reinterpret_cast<const uint4*>(in_partial + static_cast<size_t>(global_t) * D);
        const int wide_t      = OWNED_WIDE ? (owned_base + r_local) : global_t;
        uint4* ws_base        = reinterpret_cast<uint4*>(wide_streams + static_cast<int64_t>(wide_t) * num_streams * D);
        uint4 r_mix1[3];
        uint4 r_mix2[3];
        float ss1 = 0.0f, ss2 = 0.0f;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const size_t byte_off = rs_row_b + static_cast<size_t>(v) * 16;
                // [AF:AF_A8_SUM16] Only on TP=2 with three streams. Keep the peer's cache-volatile load
                // and the original rank order of the adds. A second read needs the register space itself.
                constexpr bool LOAD5 = SUM16 && !DO_READ2;
                uint4 early_own, early_peer, early_wide[3];
                if constexpr (LOAD5) {
                    early_peer = rdma_ld_cv16(s_rs_ptr[1 - ch.rank] + byte_off);
                    early_own  = own_in_v[v];
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) early_wide[s] = ws_base[s * d_vec + v];
                }
                // [/AF]
                #pragma unroll
                for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                    if (k < ch.world) {
                        // [AF:AF_A8_SUM16]
                        uint4 rv;
                        if constexpr (LOAD5) rv = (k == ch.rank) ? early_own : early_peer;
                        else rv = (k == ch.rank) ? own_in_v[v] : rdma_ld_cv16(s_rs_ptr[k] + byte_off);
                        // [/AF]
                        float rf[8];
                        rdma_unpack_u4_bf16(rv, rf);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a[j] += rf[j];
                    }
                }
                uint4 u_upd = rdma_pack_bf16_u4(a);
                float upd[8];
                rdma_unpack_u4_bf16(u_upd, upd);

                float m1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < num_streams) {
                        uint4* sp = ws_base + static_cast<int64_t>(s) * d_vec + v;
                        float xv[8];
                        // [AF:AF_A8_SUM16]
                        if constexpr (LOAD5) rdma_unpack_u4_bf16(early_wide[s], xv);
                        else rdma_unpack_u4_bf16(*sp, xv);
                        // [/AF]
                        const float sw = s_write[s], sr = s_ret[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) xv[j] = fmaf(upd[j], sw, xv[j] * sr);
                        uint4 us_out = rdma_pack_bf16_u4(xv);
                        *sp = us_out;
                        rdma_unpack_u4_bf16(us_out, xv);
                        const float r1 = s_r1[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) m1[j] = fmaf(r1, xv[j], m1[j]);
                        if constexpr (DO_READ2) {
                            const float r2 = s_r2[s];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) m2[j] = fmaf(r2, xv[j], m2[j]);
                        }
                    }
                }
                uint4 b1 = rdma_pack_bf16_u4(m1);
                r_mix1[it] = b1;
                float x1[8];
                rdma_unpack_u4_bf16(b1, x1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) ss1 = fmaf(x1[j], x1[j], ss1);
                if constexpr (DO_READ2) {
                    uint4 b2 = rdma_pack_bf16_u4(m2);
                    r_mix2[it] = b2;
                    float x2[8];
                    rdma_unpack_u4_bf16(b2, x2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss2 = fmaf(x2[j], x2[j], ss2);
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, offset);
            if constexpr (DO_READ2) ss2 += __shfl_xor_sync(0xffffffffu, ss2, offset);
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) {
            smem1[warp] = ss1;
            if constexpr (DO_READ2) smem2[warp] = ss2;
        }
        __syncthreads();
        if (warp == 0) {
            float t1 = (lane < 8) ? smem1[lane] : 0.0f;
            float t2 = 0.0f;
            if constexpr (DO_READ2) t2 = (lane < 8) ? smem2[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                t1 += __shfl_xor_sync(0xffffffffu, t1, offset);
                if constexpr (DO_READ2) t2 += __shfl_xor_sync(0xffffffffu, t2, offset);
            }
            if (lane == 0) {
                smem1[0] = rsqrtf(t1 / static_cast<float>(D) + eps);
                if constexpr (DO_READ2) smem2[0] = rsqrtf(t2 / static_cast<float>(D) + eps);
            }
        }
        __syncthreads();
        const float inv_rms1 = smem1[0];
        const float inv_rms2 = DO_READ2 ? smem2[0] : 0.0f;

        const uint4* nw1_v = reinterpret_cast<const uint4*>(norm1_weight);
        const uint4* nw2_v = DO_READ2 ? reinterpret_cast<const uint4*>(norm2_weight) : nullptr;
        uint4* sm1_v       = reinterpret_cast<uint4*>(s_mix1);
        uint4* o1_own_v    = out1_bf16_owned ? reinterpret_cast<uint4*>(out1_bf16_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
        uint4* o2_own_v    = DO_READ2 ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float x1[8], w1[8];
                rdma_unpack_u4_bf16(r_mix1[it], x1);
                rdma_unpack_u4_bf16(nw1_v[v], w1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) x1[j] = x1[j] * inv_rms1 * w1[j];
                uint4 o1 = rdma_pack_bf16_u4(x1);
                sm1_v[v] = o1;
                if (o1_own_v != nullptr) o1_own_v[v] = o1;
                if constexpr (DO_READ2) {
                    float x2[8], w2[8];
                    rdma_unpack_u4_bf16(r_mix2[it], x2);
                    rdma_unpack_u4_bf16(nw2_v[v], w2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x2[j] = x2[j] * inv_rms2 * w2[j];
                    o2_own_v[v] = rdma_pack_bf16_u4(x2);
                }
            }
        }
        __syncthreads();

        uint32_t* qm     = out1_aq  + static_cast<size_t>(global_t) * (D >> 2);
        float*    scm    = out1_asc + static_cast<size_t>(global_t) * n_blks;
        uint32_t* ag_qm  = reinterpret_cast<uint32_t*>(ag_row);
        float*    ag_scm = reinterpret_cast<float*>(ag_row + static_cast<size_t>(D));

        for (int blk = warp; blk < n_blks; blk += 8) {
            const int base = (blk << 7) + (lane << 2);
            uint2 raw = *reinterpret_cast<const uint2*>(&s_mix1[base]);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (sign_in_a8 != nullptr) {
                uint32_t sw = sign_in_a8[(blk << 2) + (lane >> 3)];
                apply_signs4_rdma(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            wht128_warp_rdma(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane]    = packed;
            ag_qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk]        = sc;
                ag_scm[blk]     = sc;
                s_blk_sc[blk]   = sc;
                s_blk_bsum[blk] = bsum;
            }
        }
        __syncthreads();
        // [AF:AF_A8_SUM16] Lane w is the only consumer of scales w, w+16, ... .
        // After its last FMA it can reuse slot w. Publish the partials to lane 0 in this warp.
        if constexpr (SUM16) {
            if (warp == 0) {
                if (lane < 16) {
                    float ws = 0.0f;
                    for (int b = lane; b < n_blks; b += 16)
                        ws = fmaf(s_blk_sc[b], static_cast<float>(s_blk_bsum[b]), ws);
                    s_blk_sc[lane] = ws;
                }
                __syncwarp();
            }
        }
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                float ws = 0.0f;
                if constexpr (SUM16) ws = s_blk_sc[w];
                else {
                    for (int b = w; b < n_blks; b += 16) {
                        ws = fmaf(s_blk_sc[b], static_cast<float>(s_blk_bsum[b]), ws);
                    }
                }
                tot += ws;
            }
            // [/AF]
            out1_asum[global_t] = tot;
            uint4* ag_tail = reinterpret_cast<uint4*>(ag_row + static_cast<size_t>(D) + static_cast<size_t>(n_blks) * sizeof(float));
            *ag_tail = make_uint4(__float_as_uint(tot), 0u, 0u, 0u);
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* ag_v = reinterpret_cast<uint4*>(ag_row);
        const int a8_u4 = static_cast<int>(a8_row_b >> 4);
        for (int v = tid; v < a8_u4; v += 256) ag_v[v] = z;
        if (out1_bf16_owned != nullptr) {
            uint4* o1_v = reinterpret_cast<uint4*>(out1_bf16_owned + static_cast<size_t>(owned_base + r_local) * D);
            for (int v = tid; v < d_vec; v += 256) o1_v[v] = z;
        }
        if constexpr (DO_READ2) {
            uint4* o2_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            for (int v = tid; v < d_vec; v += 256) o2_v[v] = z;
        }
    }

    if (post_ag_now) {
        rdma_post_grid(ch, s_ag, ag_bytes, RDMA_OP_ALLREDUCE);
    }
}

__global__ void __launch_bounds__(256) rdma_pipe_unpack_ag_a8_rows_nospin_kernel(
    RdmaDevChannel ch,
    uint32_t* __restrict__ out1_aq,
    float* __restrict__ out1_asc,
    float* __restrict__ out1_asum,
    int row_base,
    int q_rows,
    int T,
    int D,
    uint32_t ag_seq_off,
    int finish_pair_seq_off)
{
    const uint64_t s_base = rdma_next_seq(ch);
    const uint64_t s_ag   = s_base + static_cast<uint64_t>(ag_seq_off);
    const int ag_slot     = rdma_slot(s_ag);
    const uint32_t q_u4   = static_cast<uint32_t>(D >> 4);
    const uint32_t sc_u4  = static_cast<uint32_t>((D >> 7) >> 2);
    const uint32_t row_u4 = q_u4 + sc_u4 + 1u;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    uint4* dst_aq_base  = reinterpret_cast<uint4*>(out1_aq);
    uint4* dst_asc_base = reinterpret_cast<uint4*>(out1_asc);

    for (int off = 1; off < ch.world; ++off) {
        int k = (ch.rank + off) % ch.world;
        const int peer_row0 = row_base + k * q_rows;
        const int valid_rows = (peer_row0 < T) ? ((peer_row0 + q_rows <= T) ? q_rows : (T - peer_row0)) : 0;
        if (valid_rows > 0) {
            const uint32_t total_u4 = static_cast<uint32_t>(valid_rows) * row_u4;
            const uint8_t* src_k = ch.src[ag_slot][k];
            for (uint32_t i = tid; i < total_u4; i += stride) {
                uint32_t r = i / row_u4;
                uint32_t u = i - r * row_u4;
                uint4 v = rdma_ld_cv16(src_k + static_cast<size_t>(i) * 16);
                const size_t gt = static_cast<size_t>(peer_row0 + static_cast<int>(r));
                if (u < q_u4) {
                    dst_aq_base[gt * q_u4 + u] = v;
                } else if (u < q_u4 + sc_u4) {
                    dst_asc_base[gt * sc_u4 + (u - q_u4)] = v;
                } else {
                    out1_asum[gt] = __uint_as_float(v.x);
                }
            }
        }
    }

    if (finish_pair_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_pair_seq_off));
    }
}

__global__ void __launch_bounds__(256) rdma_decay_beta_ag_pack_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ db_owned, // [N_owned_padded, world * db_local]
    __nv_bfloat16* __restrict__ db_out,         // [T, db_local]
    int chunk_base,
    int chunk_rows,
    int T, int db_local,
    int n_full_macros, int q_tail,
    uint32_t seq_off)
{
    const uint64_t s       = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int ag_slot      = rdma_slot(s);
    const int row_elems    = ch.world * db_local;
    const int row_u4       = row_elems >> 3;
    const int loc_u4       = db_local >> 3;
    const uint32_t nbytes  = static_cast<uint32_t>(static_cast<size_t>(chunk_rows) * static_cast<size_t>(row_elems) * sizeof(__nv_bfloat16));
    const int tid          = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride       = static_cast<int>(gridDim.x * blockDim.x);

    const uint4* src_v = reinterpret_cast<const uint4*>(db_owned + static_cast<size_t>(chunk_base) * row_elems);
    uint4* stage_v     = reinterpret_cast<uint4*>(ch.src[ag_slot][ch.rank]);
    const int total_u4 = chunk_rows * row_u4;
    for (int i = tid; i < total_u4; i += stride) {
        uint4 val = src_v[i];
        stage_v[i] = val;
        int r_loc = i / row_u4;
        int u     = i - r_loc * row_u4;
        int my_u0 = ch.rank * loc_u4;
        if (u >= my_u0 && u < my_u0 + loc_u4) {
            int gt = rdma_owned_to_global_row(chunk_base + r_loc, ch.rank, rdma_seq_world(ch), n_full_macros, q_tail);
            if (gt < T) {
                uint4* dst_v = reinterpret_cast<uint4*>(db_out + static_cast<size_t>(gt) * db_local);
                dst_v[u - my_u0] = val;
            }
        }
    }

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
}

__global__ void __launch_bounds__(256) rdma_decay_beta_ag_unpack_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ db_out,         // [T, db_local]
    int chunk_base,
    int chunk_rows,
    int T, int db_local,
    int n_full_macros, int q_tail,
    uint32_t seq_off,
    int finish_seq_off)
{
    const uint64_t s_base  = rdma_next_seq(ch);
    const uint64_t s       = s_base + static_cast<uint64_t>(seq_off);
    const int ag_slot      = rdma_slot(s);
    const int row_elems    = ch.world * db_local;
    const int row_u4       = row_elems >> 3;
    const int loc_u4       = db_local >> 3;
    const int my_u0        = ch.rank * loc_u4;
    const int tid          = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride       = static_cast<int>(gridDim.x * blockDim.x);
    const int total_u4     = chunk_rows * loc_u4;

    for (int off = 1; off < ch.world; ++off) {
        int k = (ch.rank + off) % ch.world;
        const uint8_t* src_k = ch.src[ag_slot][k];
        for (int i = tid; i < total_u4; i += stride) {
            int r_loc = i / loc_u4;
            int lu    = i - r_loc * loc_u4;
            int gt    = rdma_owned_to_global_row(chunk_base + r_loc, k, rdma_seq_world(ch), n_full_macros, q_tail);
            if (gt < T) {
                size_t byte_off = static_cast<size_t>(r_loc * row_u4 + my_u0 + lu) * 16;
                uint4* dst_v = reinterpret_cast<uint4*>(db_out + static_cast<size_t>(gt) * db_local);
                dst_v[lu] = rdma_ld_cv16(src_k + byte_off);
            }
        }
    }

    if (finish_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_seq_off));
    }
}

__global__ void __launch_bounds__(256) rdma_rs_rows_pack_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ in_full,  // [T, L]
    int chunk_base,
    int chunk_rows,
    int T, int L,
    int n_full_macros, int q_tail,
    uint32_t seq_off,
    int signal_tx)
{
    const uint64_t s       = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int tx_bank      = static_cast<int>(s & 1ULL);
    const int row_u4       = L >> 3;
    const uint32_t q_bytes = static_cast<uint32_t>(static_cast<size_t>(chunk_rows) * static_cast<size_t>(L) * sizeof(__nv_bfloat16));
    const int total_u4     = chunk_rows * row_u4;
    const int tid          = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride       = static_cast<int>(gridDim.x * blockDim.x);
    const uint4 z          = make_uint4(0u, 0u, 0u, 0u);

    for (int off = 1; off < ch.world; ++off) {
        int peer = (ch.rank + off) % ch.world;
        uint4* dst_v = reinterpret_cast<uint4*>(ch.rs_tx[tx_bank][peer]);
        for (int i = tid; i < total_u4; i += stride) {
            int r_loc = i / row_u4;
            int u     = i - r_loc * row_u4;
            int gt    = rdma_owned_to_global_row(chunk_base + r_loc, peer, rdma_seq_world(ch), n_full_macros, q_tail);
            if (gt < T) {
                const uint4* src_v = reinterpret_cast<const uint4*>(in_full + static_cast<size_t>(gt) * L);
                dst_v[i] = src_v[u];
            } else {
                dst_v[i] = z;
            }
        }
    }

    rdma_post_grid(ch, s, q_bytes, RDMA_OP_RS | (signal_tx ? RDMA_FLAG_SIGNAL_TX : 0u));
}

__global__ void __launch_bounds__(256) rdma_rs_rows_reduce_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ in_full,  // [T, L]
    __nv_bfloat16* __restrict__ out_owned,      // [N_owned_padded, L]
    int chunk_base,
    int chunk_rows,
    int T, int L,
    int n_full_macros, int q_tail,
    uint32_t rs_seq_off)
{
    const uint64_t s_rs = rdma_next_seq(ch) + static_cast<uint64_t>(rs_seq_off);
    const int rs_slot   = rdma_slot(s_rs);
    const int row_u4    = L >> 3;
    const int total_u4  = chunk_rows * row_u4;
    const int tid       = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride    = static_cast<int>(gridDim.x * blockDim.x);
    const uint4 z       = make_uint4(0u, 0u, 0u, 0u);

    uint4* dst_base = reinterpret_cast<uint4*>(out_owned + static_cast<size_t>(chunk_base) * L);
    for (int i = tid; i < total_u4; i += stride) {
        int r_loc = i / row_u4;
        int u     = i - r_loc * row_u4;
        int gt    = rdma_owned_to_global_row(chunk_base + r_loc, ch.rank, rdma_seq_world(ch), n_full_macros, q_tail);
        if (gt < T) {
            const uint4* own_v = reinterpret_cast<const uint4*>(in_full + static_cast<size_t>(gt) * L);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            const size_t byte_off = static_cast<size_t>(i) * 16;
            #pragma unroll
            for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                if (k < ch.world) {
                    uint4 rv = (k == ch.rank) ? own_v[u] : rdma_ld_cv16(ch.src[rs_slot][k] + byte_off);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
                    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                    a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
            dst_base[i] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2),
                *reinterpret_cast<const uint32_t*>(&b3));
        } else {
            dst_base[i] = z;
        }
    }
}

template <bool DO_READ1, bool DO_READ2, bool OWNED_WIDE = false>
__global__ void __launch_bounds__(256) rdma_rs_wide_owned_reduce_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_partial,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_owned,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t rs_seq_off)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const uint64_t s_rs = rdma_next_seq(ch) + static_cast<uint64_t>(rs_seq_off);
    const int rs_slot   = rdma_slot(s_rs);
    const int d_vec     = D >> 3;
    const int global_t  = row_base + ch.rank * q_rows + r_local;
    const size_t row_b  = static_cast<size_t>(r_local) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

    __shared__ const uint8_t* s_rs_ptr[RDMA_MAX_RANKS];
    if (tid < RDMA_MAX_RANKS) s_rs_ptr[tid] = ch.src[rs_slot][tid];
    __syncthreads();

    uint4* out1_own_v = DO_READ1
        ? reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(owned_base + r_local) * D)
        : nullptr;
    uint4* out2_own_v = DO_READ2
        ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D)
        : nullptr;
    if (global_t < T) {
        __shared__ float smem[8];
        __shared__ float s_write[4];
        __shared__ float s_ret[4];
        __shared__ float s_r1[4];
        __shared__ float s_r2[4];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[6144];
        alignas(16) __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 8];

        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            if constexpr (DO_READ1) {
                float f1 = 1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])));
                s_r1[s]  = __bfloat162float(__float2bfloat16(f1));
            }
            if constexpr (DO_READ2) {
                float f2 = 1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])));
                s_r2[s]  = __bfloat162float(__float2bfloat16(f2));
            }
        }
        __syncthreads();

        const uint4* own_in_v = reinterpret_cast<const uint4*>(in_partial + static_cast<size_t>(global_t) * D);
        uint4* s_upd_v = reinterpret_cast<uint4*>(s_mix1);
        for (int v = tid; v < d_vec; v += 256) {
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            const size_t byte_off = row_b + static_cast<size_t>(v) * 16;
            #pragma unroll
            for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                if (k < ch.world) {
                    uint4 rv = (k == ch.rank) ? own_in_v[v] : rdma_ld_cv16(s_rs_ptr[k] + byte_off);
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.z));
                    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.w));
                    a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                    a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
                }
            }
            __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
            s_upd_v[v] = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2),
                *reinterpret_cast<const uint32_t*>(&b3));
        }
        __syncthreads();

        const int wide_t = OWNED_WIDE ? (owned_base + r_local) : global_t;
        __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(wide_t) * num_streams * D;
        float ss1 = 0.0f, ss2 = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float upd_val = __bfloat162float(s_mix1[d]);
            float m1 = 0.0f, m2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < num_streams) {
                    __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                    float xv = __bfloat162float(*s_ptr);
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    float xvf = __bfloat162float(x_bf);
                    if constexpr (DO_READ1) m1 = fmaf(s_r1[s], xvf, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[s], xvf, m2);
                }
            }
            if constexpr (DO_READ1) {
                __nv_bfloat16 b1 = __float2bfloat16(m1);
                float x1 = __bfloat162float(b1);
                s_mix1[d] = b1;
                ss1 += x1 * x1;
            }
            if constexpr (DO_READ2) {
                __nv_bfloat16 b2 = __float2bfloat16(m2);
                float x2 = __bfloat162float(b2);
                s_mix2[d] = b2;
                ss2 += x2 * x2;
            }
        }
        if constexpr (!DO_READ1 && !DO_READ2) return;

        float inv_rms1 = 0.0f;
        if constexpr (DO_READ1) {
            float val = ss1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms1 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }
        float inv_rms2 = 0.0f;
        if constexpr (DO_READ2) {
            float val = ss2;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms2 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }

        for (int d = tid; d < D; d += 256) {
            if constexpr (DO_READ1) {
                float w1 = __bfloat162float(norm1_weight[d]);
                s_mix1[d] = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * w1);
            }
            if constexpr (DO_READ2) {
                float w2 = __bfloat162float(norm2_weight[d]);
                s_mix2[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * w2);
            }
        }
        __syncthreads();
        if constexpr (DO_READ1) {
            const uint4* sm1_v = reinterpret_cast<const uint4*>(s_mix1);
            for (int v = tid; v < d_vec; v += 256) out1_own_v[v] = sm1_v[v];
        }
        if constexpr (DO_READ2) {
            const uint4* sm2_v = reinterpret_cast<const uint4*>(s_mix2);
            for (int v = tid; v < d_vec; v += 256) out2_own_v[v] = sm2_v[v];
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int v = tid; v < d_vec; v += 256) {
            if constexpr (DO_READ1) out1_own_v[v] = z;
            if constexpr (DO_READ2) out2_own_v[v] = z;
        }
    }
}

// Round 26 Prefill Bet 2 (FITQ2 TP=4): uint4 register-resident RS-reduce + owned WideResidual (0 SMEM buffers!)
template <bool DO_READ1, bool DO_READ2, bool OWNED_WIDE = false>
__global__ void __launch_bounds__(256) rdma_rs_wide_owned_reduce_vec4_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_partial,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_owned,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t rs_seq_off)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const uint64_t s_rs = rdma_next_seq(ch) + static_cast<uint64_t>(rs_seq_off);
    const int rs_slot   = rdma_slot(s_rs);
    const int d_vec     = D >> 3;
    const int global_t  = row_base + ch.rank * q_rows + r_local;
    const size_t row_b  = static_cast<size_t>(r_local) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

    __shared__ const uint8_t* s_rs_ptr[RDMA_MAX_RANKS];
    if (tid < RDMA_MAX_RANKS) s_rs_ptr[tid] = ch.src[rs_slot][tid];
    __syncthreads();

    uint4* out1_own_v = DO_READ1
        ? reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(owned_base + r_local) * D)
        : nullptr;
    uint4* out2_own_v = DO_READ2
        ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D)
        : nullptr;
    if (global_t < T) {
        __shared__ float smem1[DO_READ1 ? 8 : 2];
        __shared__ float smem2[DO_READ2 ? 8 : 2];
        __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            if constexpr (DO_READ1) s_r1[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])))));
            if constexpr (DO_READ2) s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])))));
        }
        __syncthreads();

        const uint4* own_in_v = reinterpret_cast<const uint4*>(in_partial + static_cast<size_t>(global_t) * D);
        const int wide_t      = OWNED_WIDE ? (owned_base + r_local) : global_t;
        uint4* ws_base        = reinterpret_cast<uint4*>(wide_streams + static_cast<int64_t>(wide_t) * num_streams * D);
        uint4 r_mix1[3];
        uint4 r_mix2[3];
        float ss1 = 0.0f, ss2 = 0.0f;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const size_t byte_off = row_b + static_cast<size_t>(v) * 16;
                #pragma unroll
                for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                    if (k < ch.world) {
                        uint4 rv = (k == ch.rank) ? own_in_v[v] : rdma_ld_cv16(s_rs_ptr[k] + byte_off);
                        float rf[8];
                        rdma_unpack_u4_bf16(rv, rf);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a[j] += rf[j];
                    }
                }
                uint4 u_upd = rdma_pack_bf16_u4(a);
                float upd[8];
                rdma_unpack_u4_bf16(u_upd, upd);

                float m1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < num_streams) {
                        uint4* sp = ws_base + static_cast<int64_t>(s) * d_vec + v;
                        float xv[8];
                        rdma_unpack_u4_bf16(*sp, xv);
                        const float sw = s_write[s], sr = s_ret[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) xv[j] = fmaf(upd[j], sw, xv[j] * sr);
                        uint4 us_out = rdma_pack_bf16_u4(xv);
                        *sp = us_out;
                        if constexpr (DO_READ1 || DO_READ2) {
                            rdma_unpack_u4_bf16(us_out, xv);
                            if constexpr (DO_READ1) {
                                const float r1 = s_r1[s];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) m1[j] = fmaf(r1, xv[j], m1[j]);
                            }
                            if constexpr (DO_READ2) {
                                const float r2 = s_r2[s];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) m2[j] = fmaf(r2, xv[j], m2[j]);
                            }
                        }
                    }
                }
                if constexpr (DO_READ1) {
                    uint4 b1 = rdma_pack_bf16_u4(m1);
                    r_mix1[it] = b1;
                    float x1[8];
                    rdma_unpack_u4_bf16(b1, x1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss1 = fmaf(x1[j], x1[j], ss1);
                }
                if constexpr (DO_READ2) {
                    uint4 b2 = rdma_pack_bf16_u4(m2);
                    r_mix2[it] = b2;
                    float x2[8];
                    rdma_unpack_u4_bf16(b2, x2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss2 = fmaf(x2[j], x2[j], ss2);
                }
            }
        }
        if constexpr (DO_READ1 || DO_READ2) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                if constexpr (DO_READ1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, offset);
                if constexpr (DO_READ2) ss2 += __shfl_xor_sync(0xffffffffu, ss2, offset);
            }
            const int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) {
                if constexpr (DO_READ1) smem1[warp] = ss1;
                if constexpr (DO_READ2) smem2[warp] = ss2;
            }
            __syncthreads();
            if (warp == 0) {
                float t1 = 0.0f, t2 = 0.0f;
                if constexpr (DO_READ1) t1 = (lane < 8) ? smem1[lane] : 0.0f;
                if constexpr (DO_READ2) t2 = (lane < 8) ? smem2[lane] : 0.0f;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    if constexpr (DO_READ1) t1 += __shfl_xor_sync(0xffffffffu, t1, offset);
                    if constexpr (DO_READ2) t2 += __shfl_xor_sync(0xffffffffu, t2, offset);
                }
                if (lane == 0) {
                    if constexpr (DO_READ1) smem1[0] = rsqrtf(t1 / static_cast<float>(D) + eps);
                    if constexpr (DO_READ2) smem2[0] = rsqrtf(t2 / static_cast<float>(D) + eps);
                }
            }
            __syncthreads();
            const float inv_rms1 = DO_READ1 ? smem1[0] : 0.0f;
            const float inv_rms2 = DO_READ2 ? smem2[0] : 0.0f;
            const uint4* nw1_v   = DO_READ1 ? reinterpret_cast<const uint4*>(norm1_weight) : nullptr;
            const uint4* nw2_v   = DO_READ2 ? reinterpret_cast<const uint4*>(norm2_weight) : nullptr;

            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int v = tid + it * 256;
                if (v < d_vec) {
                    if constexpr (DO_READ1) {
                        float x1[8], w1[8];
                        rdma_unpack_u4_bf16(r_mix1[it], x1);
                        rdma_unpack_u4_bf16(nw1_v[v], w1);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) x1[j] = x1[j] * inv_rms1 * w1[j];
                        out1_own_v[v] = rdma_pack_bf16_u4(x1);
                    }
                    if constexpr (DO_READ2) {
                        float x2[8], w2[8];
                        rdma_unpack_u4_bf16(r_mix2[it], x2);
                        rdma_unpack_u4_bf16(nw2_v[v], w2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) x2[j] = x2[j] * inv_rms2 * w2[j];
                        out2_own_v[v] = rdma_pack_bf16_u4(x2);
                    }
                }
            }
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int v = tid; v < d_vec; v += 256) {
            if constexpr (DO_READ1) out1_own_v[v] = z;
            if constexpr (DO_READ2) out2_own_v[v] = z;
        }
    }
}

// Round 20 Bet 3: Packed FP8 KV (528 B) + idx_k (132 B + 12 B pad) AllGather (672 B/row = 42 uint4s!)
//   Byte-identical to sparse_mqa_write_fp8_kv_strided_kernel + dsa_indexer_cache_k_only_kernel!
constexpr size_t SMQA_KVIDX_PACK_BYTES = 672ULL; // 528 (KV) + 128 (idx_k) + 16 (idx_k_scale + pad)

__device__ __forceinline__ float ue8m0_scale_rdma(float amax, float floor_val) {
    amax = fmaxf(amax, floor_val);
    float sc = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(sc) + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint32_t rdma_phys_page(const uint32_t* pt, int lp) {
    return pt ? pt[lp] : static_cast<uint32_t>(lp);
}
__device__ __forceinline__ uint8_t* rdma_kv_row_ptr(uint8_t* base, const uint32_t* pt, int pos) {
    return base + static_cast<size_t>(rdma_phys_page(pt, pos >> 8)) * KV_PAGE_BYTES +
           static_cast<size_t>(pos & 255) * SPARSE_MQA_FP8_ROW_BYTES;
}
__device__ __forceinline__ uint8_t* rdma_idx_k_ptr(uint8_t* base, const uint32_t* pt, int pos) {
    return base + static_cast<size_t>(rdma_phys_page(pt, pos >> 8)) * INDEXER_PAGE_BYTES +
           static_cast<size_t>(pos & 255) * 128ULL;
}
__device__ __forceinline__ float* rdma_idx_scale_ptr(uint8_t* base, const uint32_t* pt, int pos) {
    return reinterpret_cast<float*>(
        base + static_cast<size_t>(rdma_phys_page(pt, pos >> 8)) * INDEXER_PAGE_BYTES + INDEXER_PAGE_K_BYTES) + (pos & 255);
}

template<bool OWNER_ONLY = false> // [AF:AF_KV_MTP_WRITES] [/AF]
__global__ void __launch_bounds__(160) rdma_smqa_kv_idx_ag_pack_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ qkv_owned,
    int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* __restrict__ idx_k_norm_owned,
    uint8_t* __restrict__ kv_cache,
    uint8_t* __restrict__ idx_cache,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ idx_page_table, // [AF:AF_QP_SMQA] [/AF]
    int chunk_base, int chunk_rows,
    int T, int start_pos,
    int n_full_macros, int q_tail,
    uint32_t seq_off)
{
    const uint64_t s      = rdma_next_seq(ch) + static_cast<uint64_t>(seq_off);
    const int ag_slot     = rdma_slot(s);
    const uint32_t nbytes = static_cast<uint32_t>(static_cast<size_t>(chunk_rows) * SMQA_KVIDX_PACK_BYTES);
    const int warp        = static_cast<int>(threadIdx.x >> 5); // 0..3: K0,K1,V0,V1; 4: idx_k
    const int lane        = static_cast<int>(threadIdx.x & 31);

    for (int r_loc = static_cast<int>(blockIdx.x); r_loc < chunk_rows; r_loc += static_cast<int>(gridDim.x)) {
        const int oi = chunk_base + r_loc;
        const int gt = rdma_owned_to_global_row(oi, ch.rank, rdma_seq_world(ch), n_full_macros, q_tail);
        uint8_t* st_row = ch.src[ag_slot][ch.rank] + static_cast<size_t>(r_loc) * SMQA_KVIDX_PACK_BYTES;

        if (gt < T) {
            const int pos = start_pos + gt;
            // [AF:AF_KV_MTP_WRITES] Row partition and page ownership differ.
            // Always stage all 672 bytes for the peer and post the same message.
            const bool store = !OWNER_ONLY || kvs_owner(pos) == ch.rank;
            // [/AF]
            if (warp < 4) {
                int part = warp >> 1, group = warp & 1;
                const __nv_bfloat16* src = qkv_owned + static_cast<int64_t>(oi) * qkv_stride + kv_col_offset + part * 256 + group * 128;
                float v0 = __bfloat162float(src[lane]);
                float v1 = __bfloat162float(src[lane + 32]);
                float v2 = __bfloat162float(src[lane + 64]);
                float v3 = __bfloat162float(src[lane + 96]);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                float sc = ue8m0_scale_rdma(amax, 0.0f);
                float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);

                uint8_t q0 = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
                uint8_t q1 = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
                uint8_t q2 = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
                uint8_t q3 = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

                uint8_t* kv_row = rdma_kv_row_ptr(kv_cache, page_table, pos);
                uint8_t* kd_own = kv_row + part * 256 + group * 128;
                uint8_t* kd_st  = st_row + part * 256 + group * 128;
                if (store) { // [AF:AF_KV_MTP_WRITES]
                    kd_own[lane] = q0; kd_own[lane + 32] = q1; kd_own[lane + 64] = q2; kd_own[lane + 96] = q3;
                } // [/AF]
                kd_st[lane]  = q0; kd_st[lane + 32]  = q1; kd_st[lane + 64]  = q2; kd_st[lane + 96]  = q3;
                if (lane == 0) {
                    if (store) reinterpret_cast<float*>(kv_row + 512)[warp] = sc; // [AF:AF_KV_MTP_WRITES] [/AF]
                    reinterpret_cast<float*>(st_row + 512)[warp] = sc;
                }
            } else {
                const __nv_bfloat16* k_src = idx_k_norm_owned + static_cast<int64_t>(oi) * 128;
                float v0 = __bfloat162float(k_src[lane]);
                float v1 = __bfloat162float(k_src[lane + 32]);
                float v2 = __bfloat162float(k_src[lane + 64]);
                float v3 = __bfloat162float(k_src[lane + 96]);
                float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                float k_sc = ue8m0_scale_rdma(amax, 1e-10f);
                float inv  = (k_sc == 0.0f) ? 0.0f : (1.0f / k_sc);

                uint8_t q0 = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
                uint8_t q1 = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
                uint8_t q2 = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
                uint8_t q3 = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;

                uint8_t* id_own = rdma_idx_k_ptr(idx_cache, idx_page_table, pos); // [AF:AF_QP_SMQA] [/AF]
                uint8_t* id_st  = st_row + 528;
                if (store) { // [AF:AF_KV_MTP_WRITES]
                    id_own[lane] = q0; id_own[lane + 32] = q1; id_own[lane + 64] = q2; id_own[lane + 96] = q3;
                } // [/AF]
                id_st[lane]  = q0; id_st[lane + 32]  = q1; id_st[lane + 64]  = q2; id_st[lane + 96]  = q3;
                if (lane == 0) {
                    if (store) *rdma_idx_scale_ptr(idx_cache, idx_page_table, pos) = k_sc; // [AF:AF_KV_MTP_WRITES] [/AF]
                    *reinterpret_cast<uint4*>(st_row + 656) = make_uint4(__float_as_uint(k_sc), 0u, 0u, 0u);
                }
            }
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            uint4* st_v = reinterpret_cast<uint4*>(st_row);
            for (int v = static_cast<int>(threadIdx.x); v < static_cast<int>(SMQA_KVIDX_PACK_BYTES >> 4); v += 160) {
                st_v[v] = z;
            }
        }
    }

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
}

template<bool OWNER_ONLY = false> // [AF:AF_KV_MTP_WRITES] [/AF]
__global__ void __launch_bounds__(256) rdma_smqa_kv_idx_ag_unpack_kernel(
    RdmaDevChannel ch,
    uint8_t* __restrict__ kv_cache,
    uint8_t* __restrict__ idx_cache,
    const uint32_t* __restrict__ page_table,
    const uint32_t* __restrict__ idx_page_table, // [AF:AF_QP_SMQA] [/AF]
    int chunk_base, int chunk_rows,
    int T, int start_pos,
    int n_full_macros, int q_tail,
    uint32_t seq_off,
    int finish_seq_off)
{
    const uint64_t s_base = rdma_next_seq(ch);
    const uint64_t s      = s_base + static_cast<uint64_t>(seq_off);
    const int ag_slot     = rdma_slot(s);
    constexpr int ROW_U4  = static_cast<int>(SMQA_KVIDX_PACK_BYTES >> 4); // 42 uint4s (33 KV + 8 idx_k + 1 scale)
    const int total_u4    = chunk_rows * ROW_U4;
    const int tid         = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride      = static_cast<int>(gridDim.x * blockDim.x);

    for (int off = 1; off < ch.world; ++off) {
        int k = (ch.rank + off) % ch.world;
        const uint8_t* src_k = ch.src[ag_slot][k];
        for (int i = tid; i < total_u4; i += stride) {
            int r_loc = i / ROW_U4;
            int u     = i - r_loc * ROW_U4;
            int gt    = rdma_owned_to_global_row(chunk_base + r_loc, k, rdma_seq_world(ch), n_full_macros, q_tail);
            if (gt < T) {
                int pos = start_pos + gt;
                if (OWNER_ONLY && kvs_owner(pos) != ch.rank) continue; // [AF:AF_KV_MTP_WRITES] [/AF]
                uint4 v = rdma_ld_cv16(src_k + static_cast<size_t>(i) * 16);
                if (u < 33) {
                    reinterpret_cast<uint4*>(rdma_kv_row_ptr(kv_cache, page_table, pos))[u] = v;
                } else if (u < 41) {
                    reinterpret_cast<uint4*>(rdma_idx_k_ptr(idx_cache, idx_page_table, pos))[u - 33] = v; // [AF:AF_QP_SMQA] [/AF]
                } else {
                    *rdma_idx_scale_ptr(idx_cache, idx_page_table, pos) = __uint_as_float(v.x); // [AF:AF_QP_SMQA] [/AF]
                }
            }
        }
    }

    if (finish_seq_off >= 0) {
        rdma_finish_grid(ch, s_base + static_cast<uint64_t>(finish_seq_off));
    }
}

template <bool DO_READ2>
__global__ void __launch_bounds__(256) wide_write_dual_read_owned_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_owned,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_owned,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int T, int D, int num_streams, float eps,
    int rank, int n_full_macros, int q_tail, int world)
{
    const int oi  = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int d_vec = D >> 3;
    const int global_t = rdma_owned_to_global_row(oi, rank, world, n_full_macros, q_tail);
    uint4* out1_own_v = reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(oi) * D);
    uint4* out2_own_v = DO_READ2
        ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(oi) * D)
        : nullptr;

    if (global_t < T) {
        __shared__ float smem[8];
        __shared__ float s_write[4];
        __shared__ float s_ret[4];
        __shared__ float s_r1[4];
        __shared__ float s_r2[4];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[6144];
        alignas(16) __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 8];

        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            float f1   = 1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])));
            s_r1[s]    = __bfloat162float(__float2bfloat16(f1));
            if constexpr (DO_READ2) {
                float f2 = 1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])));
                s_r2[s]  = __bfloat162float(__float2bfloat16(f2));
            }
        }
        __syncthreads();

        const __nv_bfloat16* in_row = in_owned + static_cast<size_t>(oi) * D;
        __nv_bfloat16* row_streams  = wide_streams + static_cast<int64_t>(global_t) * num_streams * D;
        float ss1 = 0.0f, ss2 = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float upd_val = __bfloat162float(in_row[d]);
            float m1 = 0.0f, m2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < num_streams) {
                    __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                    float xv = __bfloat162float(*s_ptr);
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    float xvf = __bfloat162float(x_bf);
                    m1 = fmaf(s_r1[s], xvf, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[s], xvf, m2);
                }
            }
            __nv_bfloat16 b1 = __float2bfloat16(m1);
            float x1 = __bfloat162float(b1);
            s_mix1[d] = b1;
            ss1 += x1 * x1;
            if constexpr (DO_READ2) {
                __nv_bfloat16 b2 = __float2bfloat16(m2);
                float x2 = __bfloat162float(b2);
                s_mix2[d] = b2;
                ss2 += x2 * x2;
            }
        }

        float inv_rms1 = 0.0f;
        {
            float val = ss1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms1 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }

        float inv_rms2 = 0.0f;
        if constexpr (DO_READ2) {
            float val = ss2;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms2 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }

        for (int d = tid; d < D; d += 256) {
            float w1 = __bfloat162float(norm1_weight[d]);
            s_mix1[d] = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * w1);
            if constexpr (DO_READ2) {
                float w2 = __bfloat162float(norm2_weight[d]);
                s_mix2[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * w2);
            }
        }
        __syncthreads();
        const uint4* sm1_v = reinterpret_cast<const uint4*>(s_mix1);
        for (int v = tid; v < d_vec; v += 256) out1_own_v[v] = sm1_v[v];
        if constexpr (DO_READ2) {
            const uint4* sm2_v = reinterpret_cast<const uint4*>(s_mix2);
            for (int v = tid; v < d_vec; v += 256) out2_own_v[v] = sm2_v[v];
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int v = tid; v < d_vec; v += 256) {
            out1_own_v[v] = z;
            if constexpr (DO_READ2) out2_own_v[v] = z;
        }
    }
}

// Round 23 Bet 5 + R24 Bet 5: Pure local owned wide write (zero SMEM, zero reads, zero RDMA; optional in_owned_b)
__global__ void __launch_bounds__(256) wide_write_only_owned_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_owned,
    const __nv_bfloat16* __restrict__ in_owned_b,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    int T, int D, int num_streams,
    int rank, int n_full_macros, int q_tail, int world)
{
    const int oi = static_cast<int>(blockIdx.x);
    const int global_t = rdma_owned_to_global_row(oi, rank, world, n_full_macros, q_tail);
    if (global_t >= T) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    if (tid < num_streams) {
        s_write[tid] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[tid])))) * 2.0f;
        s_ret[tid]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[tid]))));
    }
    __syncthreads();
    const __nv_bfloat16* in_row   = in_owned + static_cast<size_t>(oi) * D;
    const __nv_bfloat16* in_row_b = (in_owned_b != nullptr) ? (in_owned_b + static_cast<size_t>(oi) * D) : nullptr;
    __nv_bfloat16* row_streams    = wide_streams + static_cast<int64_t>(global_t) * num_streams * D;
    for (int d = tid; d < D; d += 256) {
        float upd_val = __bfloat162float(in_row[d]);
        if (in_row_b != nullptr) upd_val += __bfloat162float(in_row_b[d]);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                float xv = fmaf(upd_val, s_write[s], __bfloat162float(*s_ptr) * s_ret[s]);
                *s_ptr = __float2bfloat16(xv);
            }
        }
    }
}

// Round 26 Prefill Bet 2 (FITQ2 TP=4): uint4 register-resident wide_write_dual_read_owned (+15.3% cold, 128 B SMEM!)
template <bool DO_READ2>
__global__ void __launch_bounds__(256) wide_write_dual_read_owned_vec4_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_owned,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_owned,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int T, int D, int num_streams, float eps,
    int rank, int n_full_macros, int q_tail, int world)
{
    const int oi       = static_cast<int>(blockIdx.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int d_vec    = D >> 3;
    const int global_t = rdma_owned_to_global_row(oi, rank, world, n_full_macros, q_tail);
    uint4* out1_own_v  = reinterpret_cast<uint4*>(out1_owned + static_cast<size_t>(oi) * D);
    uint4* out2_own_v  = DO_READ2 ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(oi) * D) : nullptr;

    if (global_t < T) {
        __shared__ float smem1[8];
        __shared__ float smem2[DO_READ2 ? 8 : 2];
        __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
        if (tid < num_streams) {
            const int s = tid;
            s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            s_r1[s]    = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])))));
            if constexpr (DO_READ2) {
                s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])))));
            }
        }
        __syncthreads();

        const uint4* in_v  = reinterpret_cast<const uint4*>(in_owned + static_cast<size_t>(oi) * D);
        uint4* ws_base     = reinterpret_cast<uint4*>(wide_streams + static_cast<int64_t>(global_t) * num_streams * D);
        const uint4* nw1_v = reinterpret_cast<const uint4*>(norm1_weight);
        const uint4* nw2_v = DO_READ2 ? reinterpret_cast<const uint4*>(norm2_weight) : nullptr;

        uint4 r_mix1[3];
        uint4 r_mix2[3];
        float ss1 = 0.0f, ss2 = 0.0f;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float upd[8];
                rdma_unpack_u4_bf16(__ldcs(in_v + v), upd);
                float m1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < num_streams) {
                        uint4* sp = ws_base + static_cast<int64_t>(s) * d_vec + v;
                        float xv[8];
                        rdma_unpack_u4_bf16(__ldcs(sp), xv);
                        const float sw = s_write[s], sr = s_ret[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) xv[j] = fmaf(upd[j], sw, xv[j] * sr);
                        uint4 us_out = rdma_pack_bf16_u4(xv);
                        __stcs(sp, us_out);
                        rdma_unpack_u4_bf16(us_out, xv);
                        const float r1 = s_r1[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) m1[j] = fmaf(r1, xv[j], m1[j]);
                        if constexpr (DO_READ2) {
                            const float r2 = s_r2[s];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) m2[j] = fmaf(r2, xv[j], m2[j]);
                        }
                    }
                }
                uint4 b1 = rdma_pack_bf16_u4(m1);
                r_mix1[it] = b1;
                float x1[8];
                rdma_unpack_u4_bf16(b1, x1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) ss1 = fmaf(x1[j], x1[j], ss1);
                if constexpr (DO_READ2) {
                    uint4 b2 = rdma_pack_bf16_u4(m2);
                    r_mix2[it] = b2;
                    float x2[8];
                    rdma_unpack_u4_bf16(b2, x2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss2 = fmaf(x2[j], x2[j], ss2);
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, offset);
            if constexpr (DO_READ2) ss2 += __shfl_xor_sync(0xffffffffu, ss2, offset);
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) {
            smem1[warp] = ss1;
            if constexpr (DO_READ2) smem2[warp] = ss2;
        }
        __syncthreads();
        if (warp == 0) {
            float t1 = (lane < 8) ? smem1[lane] : 0.0f;
            float t2 = 0.0f;
            if constexpr (DO_READ2) t2 = (lane < 8) ? smem2[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                t1 += __shfl_xor_sync(0xffffffffu, t1, offset);
                if constexpr (DO_READ2) t2 += __shfl_xor_sync(0xffffffffu, t2, offset);
            }
            if (lane == 0) {
                smem1[0] = rsqrtf(t1 / static_cast<float>(D) + eps);
                if constexpr (DO_READ2) smem2[0] = rsqrtf(t2 / static_cast<float>(D) + eps);
            }
        }
        __syncthreads();
        const float inv_rms1 = smem1[0];
        const float inv_rms2 = DO_READ2 ? smem2[0] : 0.0f;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float x1[8], w1[8];
                rdma_unpack_u4_bf16(r_mix1[it], x1);
                rdma_unpack_u4_bf16(nw1_v[v], w1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) x1[j] = x1[j] * inv_rms1 * w1[j];
                __stcs(out1_own_v + v, rdma_pack_bf16_u4(x1));
                if constexpr (DO_READ2) {
                    float x2[8], w2[8];
                    rdma_unpack_u4_bf16(r_mix2[it], x2);
                    rdma_unpack_u4_bf16(nw2_v[v], w2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x2[j] = x2[j] * inv_rms2 * w2[j];
                    __stcs(out2_own_v + v, rdma_pack_bf16_u4(x2));
                }
            }
        }
    } else {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int v = tid; v < d_vec; v += 256) {
            out1_own_v[v] = z;
            if constexpr (DO_READ2) out2_own_v[v] = z;
        }
    }
}

__global__ void __launch_bounds__(256) wide_write_only_owned_vec4_kernel(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_owned,
    const __nv_bfloat16* __restrict__ in_owned_b,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    int T, int D, int num_streams,
    int rank, int n_full_macros, int q_tail, int world)
{
    const int oi = static_cast<int>(blockIdx.x);
    const int global_t = rdma_owned_to_global_row(oi, rank, world, n_full_macros, q_tail);
    if (global_t >= T) return;
    const int tid   = static_cast<int>(threadIdx.x);
    const int d_vec = D >> 3;
    __shared__ float s_write[4], s_ret[4];
    if (tid < num_streams) {
        s_write[tid] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[tid])))) * 2.0f;
        s_ret[tid]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[tid]))));
    }
    __syncthreads();
    const uint4* in_v   = reinterpret_cast<const uint4*>(in_owned + static_cast<size_t>(oi) * D);
    const uint4* in_b_v = (in_owned_b != nullptr) ? reinterpret_cast<const uint4*>(in_owned_b + static_cast<size_t>(oi) * D) : nullptr;
    uint4* ws_base      = reinterpret_cast<uint4*>(wide_streams + static_cast<int64_t>(global_t) * num_streams * D);
    for (int v = tid; v < d_vec; v += 256) {
        float upd[8];
        rdma_unpack_u4_bf16(__ldcs(in_v + v), upd);
        if (in_b_v != nullptr) {
            float ub[8];
            rdma_unpack_u4_bf16(__ldcs(in_b_v + v), ub);
            #pragma unroll
            for (int j = 0; j < 8; ++j) upd[j] += ub[j];
        }
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint4* sp = ws_base + static_cast<int64_t>(s) * d_vec + v;
                float xv[8];
                rdma_unpack_u4_bf16(__ldcs(sp), xv);
                const float sw = s_write[s], sr = s_ret[s];
                #pragma unroll
                for (int j = 0; j < 8; ++j) xv[j] = fmaf(upd[j], sw, xv[j] * sr);
                __stcs(sp, rdma_pack_bf16_u4(xv));
            }
        }
    }
}

// Round 23 Bet 2: Pre-QP_SMQA GDP Owner-wo Single-Shot RDMA_OP_RS All-to-All (K_loc=640 -> K_full=2560)
//   Pack layout per owned row (672 B = 42 x 16 B):
//     [0..639]   : 160 x uint32_t (640 int8 A8 WHT-128 quantized activations for this rank's 5 blocks)
//     [640..659] : 5 x float (A_scale for this rank's 5 blocks)
//     [660..663] : 1 x float (partial A_sum = sum_{b=0..4} sc[b] * bsum[b])
//     [664..671] : 8 B zero pad
static constexpr size_t GDP_OWNER_WO_PACK_BYTES = 672ULL;

__global__ void __launch_bounds__(160) rdma_gdp_owner_wo_a8_pack_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ X,         // [T, 640]
    const __nv_bfloat16* __restrict__ gate,      // [T, gate_stride]
    int gate_stride,
    const __nv_bfloat16* __restrict__ o_norm,    // [640]
    const uint32_t* __restrict__ sign_in_local,  // [20]
    int T, float eps,
    int n_full_macros, int q_tail)
{
    const uint64_t s = rdma_next_seq(ch);
    const int tx_bank = static_cast<int>(s & 1ULL);
    const int n_owned_padded = n_full_macros * 128 + q_tail;
    const uint32_t q_bytes = static_cast<uint32_t>(static_cast<size_t>(n_owned_padded) * GDP_OWNER_WO_PACK_BYTES);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..4 (exact 5 WHT-128 blocks = 640 K-cols)
    const int lane    = tid & 31;
    const int base    = (warp_id << 7) + (lane << 2);

    // Preload o_norm and sign_in_local once into registers (constant across all rows!)
    uint2 wr = *reinterpret_cast<const uint2*>(o_norm + base);
    float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
    float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
    const uint32_t sw = (sign_in_local != nullptr) ? sign_in_local[(warp_id << 2) + (lane >> 3)] : 0u;
    const bool has_sign = (sign_in_local != nullptr);
    const int sign_bit0 = (lane & 7) << 2;

    __shared__ float s_wsum[5];
    __shared__ uint8_t* s_tx_ptr[4];
    if (tid < 4) s_tx_ptr[tid] = ch.rs_tx[tx_bank][tid];
    __syncthreads();

    for (int oi = static_cast<int>(blockIdx.x); oi < n_owned_padded; oi += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(oi) * GDP_OWNER_WO_PACK_BYTES;
        #pragma unroll
        for (int dst_r = 0; dst_r < 4; ++dst_r) {
            const int gt = rdma_owned_to_global_row(oi, dst_r, rdma_seq_world(ch), n_full_macros, q_tail);
            uint8_t* dst_row = s_tx_ptr[dst_r] + row_off;
            if (gt < T) {
                const __nv_bfloat16* xm = X    + static_cast<int64_t>(gt) * 640;
                const __nv_bfloat16* gm = gate + static_cast<int64_t>(gt) * gate_stride;
                uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
                uint2 gr = *reinterpret_cast<const uint2*>(gm + base);
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
                float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
                float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));

                float z0 = x01.x * (g01.x / (1.0f + expf(-g01.x)));
                float z1 = x01.y * (g01.y / (1.0f + expf(-g01.y)));
                float z2 = x23.x * (g23.x / (1.0f + expf(-g23.x)));
                float z3 = x23.y * (g23.y / (1.0f + expf(-g23.y)));

                // Half-warp (16 lanes x 4 elems = 64 = head_dim) RMSNorm per head
                float ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                }
                float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + eps);

                // Exact BF16-rounded gdp_gated_rmsnorm output before WHT-128
                float v0 = __bfloat162float(__float2bfloat16(z0 * inv_rms * w01.x));
                float v1 = __bfloat162float(__float2bfloat16(z1 * inv_rms * w01.y));
                float v2 = __bfloat162float(__float2bfloat16(z2 * inv_rms * w23.x));
                float v3 = __bfloat162float(__float2bfloat16(z3 * inv_rms * w23.y));

                if (has_sign) apply_signs4_rdma(v0, v1, v2, v3, sw, sign_bit0);
                wht128_warp_rdma(v0, v1, v2, v3);
                float sc = 0.0f;
                int32_t bsum = 0;
                uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);

                reinterpret_cast<uint32_t*>(dst_row)[(warp_id << 5) + lane] = packed;
                if (lane == 0) {
                    reinterpret_cast<float*>(dst_row + 640)[warp_id] = sc;
                    s_wsum[warp_id] = sc * static_cast<float>(bsum);
                }
                __syncthreads();
                if (tid == 0) {
                    *reinterpret_cast<float*>(dst_row + 660) =
                        s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4];
                    *reinterpret_cast<uint64_t*>(dst_row + 664) = 0ULL;
                }
                __syncthreads();
            } else {
                uint4* dv = reinterpret_cast<uint4*>(dst_row);
                if (tid < 42) dv[tid] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    rdma_post_grid(ch, s, q_bytes, RDMA_OP_RS | RDMA_FLAG_SIGNAL_TX);
}

__global__ void __launch_bounds__(256) rdma_gdp_owner_wo_a8_unpack_kernel(
    RdmaDevChannel ch,
    uint32_t* __restrict__ out_aq_owned,    // [N_owned_padded, 640]
    float* __restrict__ out_asc_owned,      // [N_owned_padded, 20]
    float* __restrict__ out_asum_owned,     // [N_owned_padded]
    int n_owned_padded)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const int tx_bank = static_cast<int>(s & 1ULL);
    const int tid    = static_cast<int>(threadIdx.x);

    __shared__ const uint8_t* s_src[4];
    if (tid < 4) {
        // Proxy never RDMA-writes self shard; read own shard directly from rs_tx[tx_bank][rank]
        s_src[tid] = (tid == ch.rank) ? ch.rs_tx[tx_bank][ch.rank] : ch.src[slot][tid];
    }
    __syncthreads();

    for (int oi = static_cast<int>(blockIdx.x); oi < n_owned_padded; oi += static_cast<int>(gridDim.x)) {
        const size_t row_off = static_cast<size_t>(oi) * GDP_OWNER_WO_PACK_BYTES;
        if (tid < 160) {
            const int k = tid / 40;
            const int v = tid - k * 40;
            const uint8_t* p = s_src[k] + row_off + static_cast<size_t>(v) * 16ULL;
            uint4 val = (k == ch.rank) ? *reinterpret_cast<const uint4*>(p) : rdma_ld_cv16(p);
            reinterpret_cast<uint4*>(out_aq_owned + static_cast<size_t>(oi) * 640ULL)[tid] = val;
        } else if (tid < 180) {
            const int idx = tid - 160;
            const int k   = idx / 5;
            const int b   = idx - k * 5;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(s_src[k] + row_off + 640ULL) + b;
            uint32_t bits = (k == ch.rank) ? *p : rdma_ld_cv32b(p);
            out_asc_owned[static_cast<size_t>(oi) * 20ULL + idx] = __uint_as_float(bits);
        } else if (tid == 180) {
            // Fixed rank order 0..3 for 100% deterministic FP32 A_sum
            float tot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(s_src[k] + row_off + 660ULL);
                uint32_t bits = (k == ch.rank) ? *p : rdma_ld_cv32b(p);
                tot += __uint_as_float(bits);
            }
            out_asum_owned[oi] = tot;
        }
    }
}

// [AF:AF_QP_LOCAL_FFN] The local specialization accepts only a rank, never an RDMA channel.
struct QpLocalRows { int rank; };
// [/AF]
template <bool DO_READ2, bool DO_A8, bool ROUND_PAIR = false, bool OWNED_WIDE = false, class Rows = RdmaDevChannel> // [AF:AF_QP_LOCAL_FFN] [/AF]
__global__ void __launch_bounds__(256) rdma_wide_local_post_ag_kernel(
    Rows ch, // [AF:AF_QP_LOCAL_FFN] [/AF]
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_owned,
    const __nv_bfloat16* __restrict__ in_owned_b,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_bf16,      // [T, D] if !DO_A8; else compact [N_owned_padded, D] (nullable)
    const uint32_t* __restrict__ sign_in_a8,    // DO_A8 only
    uint32_t* __restrict__ out1_aq,             // DO_A8 only
    float* __restrict__ out1_asc,               // DO_A8 only
    float* __restrict__ out1_asum,              // DO_A8 only
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t ag_seq_off)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    // [AF:AF_QP_LOCAL_FFN] A local stripe has no channel or send buffer.
    constexpr bool local = std::is_same_v<Rows, QpLocalRows>;
    static_assert(!local || (ROUND_PAIR && (DO_A8 ? !DO_READ2 : true)));
    uint64_t s_ag = 0;
    if constexpr (!local) s_ag = rdma_next_seq(ch) + static_cast<uint64_t>(ag_seq_off);
    const int ag_slot   = rdma_slot(s_ag); // [/AF]
    const size_t row_b  = DO_A8 ? fitq_a8_packed_row_bytes(D) : (static_cast<size_t>(D) * sizeof(__nv_bfloat16));
    const uint32_t ag_bytes = static_cast<uint32_t>(static_cast<size_t>(q_rows) * row_b);
    const int d_vec     = D >> 3;
    const int n_blks    = D >> 7;
    // [AF:AF_QP_LOCAL_FFN] Wide is striped, the two WO halves and local FFN rows are compact.
    constexpr int macro_rows = SEQ_TRUNK_WORLD * SEQ_QUARTER_ROWS;
    const int global_t = local ? seq_owned_to_global_row(r_local, ch.rank, SEQ_TRUNK_WORLD, T / macro_rows, q_rows)
                               : row_base + ch.rank * q_rows + r_local;
    const int a8_t = local ? r_local : global_t;
    uint8_t* ag_row = nullptr;
    if constexpr (!local) {
        __shared__ uint8_t* s_ag_base;
        if (tid == 0) s_ag_base = ch.src[ag_slot][ch.rank];
        __syncthreads();
        ag_row = s_ag_base + static_cast<size_t>(r_local) * row_b;
    }
    // [/AF]

    if (global_t < T) {
        __shared__ float smem[8];
        __shared__ float s_write[4];
        __shared__ float s_ret[4];
        __shared__ float s_r1[4];
        __shared__ float s_r2[4];
        __shared__ float s_blk_sc[DO_A8 ? 64 : 2];
        __shared__ int32_t s_blk_bsum[DO_A8 ? 64 : 2];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[6144];
        alignas(16) __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 8];

        const bool do_write = (in_owned != nullptr);
        if (tid < num_streams) {
            const int s = tid;
            if (do_write) {
                s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
                s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            }
            float f1   = 1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])));
            s_r1[s]    = __bfloat162float(__float2bfloat16(f1));
            if constexpr (DO_READ2) {
                float f2 = 1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])));
                s_r2[s]  = __bfloat162float(__float2bfloat16(f2));
            }
        }
        __syncthreads();

        const __nv_bfloat16* in_row   = do_write ? (in_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
        const __nv_bfloat16* in_row_b = (do_write && in_owned_b != nullptr)
                                            ? (in_owned_b + static_cast<size_t>(owned_base + r_local) * D)
                                            : nullptr;
        const int wide_t            = OWNED_WIDE ? (owned_base + r_local) : global_t;
        __nv_bfloat16* row_streams  = wide_streams + static_cast<int64_t>(wide_t) * num_streams * D;
        float ss1 = 0.0f, ss2 = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float upd_val = 0.0f;
            if (do_write) {
                upd_val = __bfloat162float(in_row[d]);
                if (in_row_b != nullptr) upd_val += __bfloat162float(in_row_b[d]);
                if constexpr (ROUND_PAIR) upd_val = __bfloat162float(__float2bfloat16_rn(upd_val)); // [AF:AF_QP_SMQA] [/AF]
            }
            float m1 = 0.0f, m2 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < num_streams) {
                    __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                    float xv = __bfloat162float(*s_ptr);
                    if (do_write) {
                        xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                        __nv_bfloat16 x_bf = __float2bfloat16(xv);
                        *s_ptr = x_bf;
                        xv = __bfloat162float(x_bf);
                    }
                    m1 = fmaf(s_r1[s], xv, m1);
                    if constexpr (DO_READ2) m2 = fmaf(s_r2[s], xv, m2);
                }
            }
            __nv_bfloat16 b1 = __float2bfloat16(m1);
            float x1 = __bfloat162float(b1);
            s_mix1[d] = b1;
            ss1 += x1 * x1;
            if constexpr (DO_READ2) {
                __nv_bfloat16 b2 = __float2bfloat16(m2);
                float x2 = __bfloat162float(b2);
                s_mix2[d] = b2;
                ss2 += x2 * x2;
            }
        }

        float inv_rms1 = 0.0f;
        {
            float val = ss1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms1 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }
        float inv_rms2 = 0.0f;
        if constexpr (DO_READ2) {
            float val = ss2;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) val += __shfl_xor_sync(0xffffffffu, val, offset);
            int lane = tid & 31, warp = tid >> 5;
            if (lane == 0) smem[warp] = val;
            __syncthreads();
            float total = (tid < 8) ? smem[tid] : 0.0f;
            if (warp == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) total += __shfl_xor_sync(0xffffffffu, total, offset);
                if (lane == 0) smem[0] = total;
            }
            __syncthreads();
            inv_rms2 = rsqrtf(smem[0] / static_cast<float>(D) + eps);
            __syncthreads();
        }

        for (int d = tid; d < D; d += 256) {
            float w1 = __bfloat162float(norm1_weight[d]);
            s_mix1[d] = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * w1);
            if constexpr (DO_READ2) {
                float w2 = __bfloat162float(norm2_weight[d]);
                s_mix2[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * w2);
            }
        }
        __syncthreads();

        if constexpr (DO_READ2) {
            uint4* o2_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            const uint4* sm2_v = reinterpret_cast<const uint4*>(s_mix2);
            for (int v = tid; v < d_vec; v += 256) o2_v[v] = sm2_v[v];
        }

        if constexpr (DO_A8) {
            if (out1_bf16 != nullptr) {
                uint4* o1_own_v = reinterpret_cast<uint4*>(out1_bf16 + static_cast<size_t>(owned_base + r_local) * D);
                const uint4* sm1_v = reinterpret_cast<const uint4*>(s_mix1);
                for (int v = tid; v < d_vec; v += 256) o1_own_v[v] = sm1_v[v];
            }
            const int warp = tid >> 5;
            const int lane = tid & 31;
            // [AF:AF_QP_LOCAL_FFN]
            uint32_t* qm     = out1_aq  + static_cast<size_t>(a8_t) * (D >> 2);
            float*    scm    = out1_asc + static_cast<size_t>(a8_t) * n_blks;
            uint32_t* ag_qm  = reinterpret_cast<uint32_t*>(ag_row);
            float*    ag_scm = local ? nullptr : reinterpret_cast<float*>(ag_row + static_cast<size_t>(D));
            // [/AF]

            for (int blk = warp; blk < n_blks; blk += 8) {
                const int base = (blk << 7) + (lane << 2);
                uint2 raw = *reinterpret_cast<const uint2*>(&s_mix1[base]);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
                if (sign_in_a8 != nullptr) {
                    uint32_t sw = sign_in_a8[(blk << 2) + (lane >> 3)];
                    apply_signs4_rdma(v0, v1, v2, v3, sw, (lane & 7) << 2);
                }
                wht128_warp_rdma(v0, v1, v2, v3);
                float sc = 0.0f;
                int32_t bsum = 0;
                uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);
                qm[(blk << 5) + lane]    = packed;
                if constexpr (!local) ag_qm[(blk << 5) + lane] = packed; // [AF:AF_QP_LOCAL_FFN] [/AF]
                if (lane == 0) {
                    scm[blk]        = sc;
                    if constexpr (!local) ag_scm[blk] = sc; // [AF:AF_QP_LOCAL_FFN] [/AF]
                    s_blk_sc[blk]   = sc;
                    s_blk_bsum[blk] = bsum;
                }
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    float ws = 0.0f;
                    for (int b = w; b < n_blks; b += 16) {
                        ws = fmaf(s_blk_sc[b], static_cast<float>(s_blk_bsum[b]), ws);
                    }
                    tot += ws;
                }
                // [AF:AF_QP_LOCAL_FFN]
                out1_asum[a8_t] = tot;
                if constexpr (!local) {
                    uint4* ag_tail = reinterpret_cast<uint4*>(ag_row + static_cast<size_t>(D) + static_cast<size_t>(n_blks) * sizeof(float));
                    *ag_tail = make_uint4(__float_as_uint(tot), 0u, 0u, 0u);
                }
                // [/AF]
            }
        } else {
            uint4* out1_v     = reinterpret_cast<uint4*>(out1_bf16 + static_cast<size_t>(local ? (owned_base + r_local) : global_t) * D);
            uint4* ag_stage_v = reinterpret_cast<uint4*>(ag_row);
            const uint4* sm1_v = reinterpret_cast<const uint4*>(s_mix1);
            for (int v = tid; v < d_vec; v += 256) {
                uint4 o1 = sm1_v[v];
                out1_v[v] = o1;
                if constexpr (!local) ag_stage_v[v] = o1;
            }
        }
    } else if constexpr (!local) { // [AF:AF_QP_LOCAL_FFN] [/AF]
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* ag_v = reinterpret_cast<uint4*>(ag_row);
        const int row_u4 = static_cast<int>(row_b >> 4);
        for (int v = tid; v < row_u4; v += 256) ag_v[v] = z;
        if constexpr (DO_A8) {
            if (out1_bf16 != nullptr) {
                uint4* o1_v = reinterpret_cast<uint4*>(out1_bf16 + static_cast<size_t>(owned_base + r_local) * D);
                for (int v = tid; v < d_vec; v += 256) o1_v[v] = z;
            }
        }
        if constexpr (DO_READ2) {
            uint4* o2_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            for (int v = tid; v < d_vec; v += 256) o2_v[v] = z;
        }
    }

    if constexpr (!local) rdma_post_grid(ch, s_ag, ag_bytes, RDMA_OP_ALLREDUCE); // [AF:AF_QP_LOCAL_FFN] [/AF]
}

// Round 26 Prefill Bet 2 (FITQ2 TP=4): uint4 register-resident local wide + dual read + AG (BF16: 128 B SMEM, A8: 12.4 KiB SMEM!)
template <bool DO_READ2, bool DO_A8, bool ROUND_PAIR = false, bool OWNED_WIDE = false, class Rows = RdmaDevChannel> // [AF:AF_QP_LOCAL_FFN] [/AF]
__global__ void __launch_bounds__(256) rdma_wide_local_post_ag_vec4_kernel(
    Rows ch, // [AF:AF_QP_LOCAL_FFN] [/AF]
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ in_owned,
    const __nv_bfloat16* __restrict__ in_owned_b,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_bf16,
    const uint32_t* __restrict__ sign_in_a8,
    uint32_t* __restrict__ out1_aq,
    float* __restrict__ out1_asc,
    float* __restrict__ out1_asum,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_owned,
    int row_base,
    int owned_base,
    int q_rows,
    int T,
    int D,
    int num_streams,
    float eps,
    uint32_t ag_seq_off)
{
    const int r_local = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    // [AF:AF_QP_LOCAL_FFN] A local stripe has no channel or send buffer.
    constexpr bool local = std::is_same_v<Rows, QpLocalRows>;
    static_assert(!local || (ROUND_PAIR && (DO_A8 ? !DO_READ2 : true)));
    uint64_t s_ag = 0;
    if constexpr (!local) s_ag = rdma_next_seq(ch) + static_cast<uint64_t>(ag_seq_off);
    const int ag_slot   = rdma_slot(s_ag); // [/AF]
    const size_t row_b  = DO_A8 ? fitq_a8_packed_row_bytes(D) : (static_cast<size_t>(D) * sizeof(__nv_bfloat16));
    const uint32_t ag_bytes = static_cast<uint32_t>(static_cast<size_t>(q_rows) * row_b);
    const int d_vec     = D >> 3;
    const int n_blks    = D >> 7;
    // [AF:AF_QP_LOCAL_FFN] Wide is striped, the two WO halves and local FFN rows are compact.
    constexpr int macro_rows = SEQ_TRUNK_WORLD * SEQ_QUARTER_ROWS;
    const int global_t = local ? seq_owned_to_global_row(r_local, ch.rank, SEQ_TRUNK_WORLD, T / macro_rows, q_rows)
                               : row_base + ch.rank * q_rows + r_local;
    const int a8_t = local ? r_local : global_t;
    uint8_t* ag_row = nullptr;
    if constexpr (!local) {
        __shared__ uint8_t* s_ag_base;
        if (tid == 0) s_ag_base = ch.src[ag_slot][ch.rank];
        __syncthreads();
        ag_row = s_ag_base + static_cast<size_t>(r_local) * row_b;
    }
    // [/AF]

    if (global_t < T) {
        __shared__ float smem1[8];
        __shared__ float smem2[DO_READ2 ? 8 : 2];
        __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
        __shared__ float s_blk_sc[DO_A8 ? 64 : 2];
        __shared__ int32_t s_blk_bsum[DO_A8 ? 64 : 2];
        alignas(16) __shared__ __nv_bfloat16 s_mix1[DO_A8 ? 6144 : 8];

        const bool do_write = (in_owned != nullptr);
        if (tid < num_streams) {
            const int s = tid;
            if (do_write) {
                s_write[s] = (1.0f / (1.0f + expf(-__bfloat162float(write_logit[s])))) * 2.0f;
                s_ret[s]   = 1.0f - max_forget * (1.0f / (1.0f + expf(__bfloat162float(retention_logit[s]))));
            }
            s_r1[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read1_logit[s])))));
            if constexpr (DO_READ2) {
                s_r2[s] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(read2_logit[s])))));
            }
        }
        __syncthreads();

        const uint4* in_v   = do_write ? reinterpret_cast<const uint4*>(in_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
        const uint4* in_b_v = (do_write && in_owned_b != nullptr)
                                  ? reinterpret_cast<const uint4*>(in_owned_b + static_cast<size_t>(owned_base + r_local) * D)
                                  : nullptr;
        const int wide_t    = OWNED_WIDE ? (owned_base + r_local) : global_t;
        uint4* ws_base      = reinterpret_cast<uint4*>(wide_streams + static_cast<int64_t>(wide_t) * num_streams * D);

        uint4 r_mix1[3];
        uint4 r_mix2[3];
        float ss1 = 0.0f, ss2 = 0.0f;

        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int v = tid + it * 256;
            if (v < d_vec) {
                float upd[8];
                if (do_write) {
                    rdma_unpack_u4_bf16(__ldcs(in_v + v), upd);
                    if (in_b_v != nullptr) {
                        float ub[8];
                        rdma_unpack_u4_bf16(__ldcs(in_b_v + v), ub);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) upd[j] += ub[j];
                        // [AF:AF_QP_SMQA] Match the distributed reduction's rounding before the residual FMA.
                        if constexpr (ROUND_PAIR) rdma_unpack_u4_bf16(rdma_pack_bf16_u4(upd), upd);
                        // [/AF]
                    }
                }
                float m1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int s = 0; s < 3; ++s) {
                    if (s < num_streams) {
                        uint4* sp = ws_base + static_cast<int64_t>(s) * d_vec + v;
                        float xv[8];
                        rdma_unpack_u4_bf16(__ldcs(sp), xv);
                        if (do_write) {
                            const float sw = s_write[s], sr = s_ret[s];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) xv[j] = fmaf(upd[j], sw, xv[j] * sr);
                            uint4 us_out = rdma_pack_bf16_u4(xv);
                            __stcs(sp, us_out);
                            rdma_unpack_u4_bf16(us_out, xv);
                        }
                        const float r1 = s_r1[s];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) m1[j] = fmaf(r1, xv[j], m1[j]);
                        if constexpr (DO_READ2) {
                            const float r2 = s_r2[s];
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) m2[j] = fmaf(r2, xv[j], m2[j]);
                        }
                    }
                }
                uint4 b1 = rdma_pack_bf16_u4(m1);
                r_mix1[it] = b1;
                float x1[8];
                rdma_unpack_u4_bf16(b1, x1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) ss1 = fmaf(x1[j], x1[j], ss1);
                if constexpr (DO_READ2) {
                    uint4 b2 = rdma_pack_bf16_u4(m2);
                    r_mix2[it] = b2;
                    float x2[8];
                    rdma_unpack_u4_bf16(b2, x2);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) ss2 = fmaf(x2[j], x2[j], ss2);
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ss1 += __shfl_xor_sync(0xffffffffu, ss1, offset);
            if constexpr (DO_READ2) ss2 += __shfl_xor_sync(0xffffffffu, ss2, offset);
        }
        const int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) {
            smem1[warp] = ss1;
            if constexpr (DO_READ2) smem2[warp] = ss2;
        }
        __syncthreads();
        if (warp == 0) {
            float t1 = (lane < 8) ? smem1[lane] : 0.0f;
            float t2 = 0.0f;
            if constexpr (DO_READ2) t2 = (lane < 8) ? smem2[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                t1 += __shfl_xor_sync(0xffffffffu, t1, offset);
                if constexpr (DO_READ2) t2 += __shfl_xor_sync(0xffffffffu, t2, offset);
            }
            if (lane == 0) {
                smem1[0] = rsqrtf(t1 / static_cast<float>(D) + eps);
                if constexpr (DO_READ2) smem2[0] = rsqrtf(t2 / static_cast<float>(D) + eps);
            }
        }
        __syncthreads();
        const float inv_rms1 = smem1[0];
        const float inv_rms2 = DO_READ2 ? smem2[0] : 0.0f;

        const uint4* nw1_v = reinterpret_cast<const uint4*>(norm1_weight);
        const uint4* nw2_v = DO_READ2 ? reinterpret_cast<const uint4*>(norm2_weight) : nullptr;
        uint4* o2_v        = DO_READ2 ? reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D) : nullptr;

        if constexpr (DO_A8) {
            uint4* sm1_v    = reinterpret_cast<uint4*>(s_mix1);
            uint4* o1_own_v = (out1_bf16 != nullptr) ? reinterpret_cast<uint4*>(out1_bf16 + static_cast<size_t>(owned_base + r_local) * D) : nullptr;
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int v = tid + it * 256;
                if (v < d_vec) {
                    float x1[8], w1[8];
                    rdma_unpack_u4_bf16(r_mix1[it], x1);
                    rdma_unpack_u4_bf16(nw1_v[v], w1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x1[j] = x1[j] * inv_rms1 * w1[j];
                    uint4 o1 = rdma_pack_bf16_u4(x1);
                    sm1_v[v] = o1;
                    if (o1_own_v != nullptr) __stcs(o1_own_v + v, o1);
                    if constexpr (DO_READ2) {
                        float x2[8], w2[8];
                        rdma_unpack_u4_bf16(r_mix2[it], x2);
                        rdma_unpack_u4_bf16(nw2_v[v], w2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) x2[j] = x2[j] * inv_rms2 * w2[j];
                        __stcs(o2_v + v, rdma_pack_bf16_u4(x2));
                    }
                }
            }
            __syncthreads();

            // [AF:AF_QP_LOCAL_FFN]
            uint32_t* qm     = out1_aq  + static_cast<size_t>(a8_t) * (D >> 2);
            float*    scm    = out1_asc + static_cast<size_t>(a8_t) * n_blks;
            uint32_t* ag_qm  = reinterpret_cast<uint32_t*>(ag_row);
            float*    ag_scm = local ? nullptr : reinterpret_cast<float*>(ag_row + static_cast<size_t>(D));
            // [/AF]

            for (int blk = warp; blk < n_blks; blk += 8) {
                const int base = (blk << 7) + (lane << 2);
                uint2 raw = *reinterpret_cast<const uint2*>(&s_mix1[base]);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
                if (sign_in_a8 != nullptr) {
                    uint32_t sw = sign_in_a8[(blk << 2) + (lane >> 3)];
                    apply_signs4_rdma(v0, v1, v2, v3, sw, (lane & 7) << 2);
                }
                wht128_warp_rdma(v0, v1, v2, v3);
                float sc = 0.0f;
                int32_t bsum = 0;
                uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);
                qm[(blk << 5) + lane]    = packed;
                if constexpr (!local) ag_qm[(blk << 5) + lane] = packed; // [AF:AF_QP_LOCAL_FFN] [/AF]
                if (lane == 0) {
                    scm[blk]        = sc;
                    if constexpr (!local) ag_scm[blk] = sc; // [AF:AF_QP_LOCAL_FFN] [/AF]
                    s_blk_sc[blk]   = sc;
                    s_blk_bsum[blk] = bsum;
                }
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    float ws = 0.0f;
                    for (int b = w; b < n_blks; b += 16) {
                        ws = fmaf(s_blk_sc[b], static_cast<float>(s_blk_bsum[b]), ws);
                    }
                    tot += ws;
                }
                // [AF:AF_QP_LOCAL_FFN]
                out1_asum[a8_t] = tot;
                if constexpr (!local) {
                    uint4* ag_tail = reinterpret_cast<uint4*>(ag_row + static_cast<size_t>(D) + static_cast<size_t>(n_blks) * sizeof(float));
                    *ag_tail = make_uint4(__float_as_uint(tot), 0u, 0u, 0u);
                }
                // [/AF]
            }
        } else {
            uint4* out1_v     = reinterpret_cast<uint4*>(out1_bf16 + static_cast<size_t>(local ? (owned_base + r_local) : global_t) * D);
            uint4* ag_stage_v = reinterpret_cast<uint4*>(ag_row);
            #pragma unroll
            for (int it = 0; it < 3; ++it) {
                const int v = tid + it * 256;
                if (v < d_vec) {
                    float x1[8], w1[8];
                    rdma_unpack_u4_bf16(r_mix1[it], x1);
                    rdma_unpack_u4_bf16(nw1_v[v], w1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x1[j] = x1[j] * inv_rms1 * w1[j];
                    uint4 o1 = rdma_pack_bf16_u4(x1);
                    __stcs(out1_v + v, o1);
                    if constexpr (!local) ag_stage_v[v] = o1;
                    if constexpr (DO_READ2) {
                        float x2[8], w2[8];
                        rdma_unpack_u4_bf16(r_mix2[it], x2);
                        rdma_unpack_u4_bf16(nw2_v[v], w2);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) x2[j] = x2[j] * inv_rms2 * w2[j];
                        __stcs(o2_v + v, rdma_pack_bf16_u4(x2));
                    }
                }
            }
        }
    } else if constexpr (!local) { // [AF:AF_QP_LOCAL_FFN] [/AF]
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* ag_v = reinterpret_cast<uint4*>(ag_row);
        const int row_u4 = static_cast<int>(row_b >> 4);
        for (int v = tid; v < row_u4; v += 256) ag_v[v] = z;
        if constexpr (DO_A8) {
            if (out1_bf16 != nullptr) {
                uint4* o1_v = reinterpret_cast<uint4*>(out1_bf16 + static_cast<size_t>(owned_base + r_local) * D);
                for (int v = tid; v < d_vec; v += 256) o1_v[v] = z;
            }
        }
        if constexpr (DO_READ2) {
            uint4* o2_v = reinterpret_cast<uint4*>(out2_owned + static_cast<size_t>(owned_base + r_local) * D);
            for (int v = tid; v < d_vec; v += 256) o2_v[v] = z;
        }
    }

    if constexpr (!local) rdma_post_grid(ch, s_ag, ag_bytes, RDMA_OP_ALLREDUCE); // [AF:AF_QP_LOCAL_FFN] [/AF]
}

// Round 17 (FITQ2 TP=4 decode): Fused AllReduce + WideResidual + Dual RMSNorm (1 row/CTA, T <= 32).
// - Preloads wide_streams, norm weights, and logits into registers while NIC is in flight
// - Extra `pf_plan.ctas` CTAs execute band-interleaved L2 prefetching of next GEMMs during RDMA wait
// - Optional `moe_latent_f32_in` fuses 36x f32->bf16 directly into the RDMA pack loop (bit-exact)
// - Optional `DO_A8_OUT` fuses 40x FFN sign_in+WHT128+INT8 quant + zero_sum_out directly into the epilogue (bit-exact)
// [AF:AF_AR_A8_EXACT] Order and optional BF16 output adapted from hackenschere, NemoChonk-Engine #67.
template <int EXTRA_MODE, bool HAS_MOE_COALESCE, bool DO_READ1, bool DO_READ2, bool DO_A8_OUT, bool EXACT_A8 = false>
// [/AF]
__global__ void __launch_bounds__(256) rdma_fused_ar_wide_v2_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ mixer_partial,
    const __nv_bfloat16* __restrict__ extra_update,
    __nv_bfloat16* __restrict__ moe_latent_io,
    const float* __restrict__ moe_latent_f32_in,
    int L,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, float eps,
    RdmaPfPlan pf_plan,
    RdmaFitqA8Out fitq_a8)
{
    constexpr int  NS            = 3;
    constexpr int  NV            = 3;
    constexpr bool HAS_EXTRA     = (EXTRA_MODE != 0);
    constexpr bool SHARDED_EXTRA = (EXTRA_MODE == 2);
    // [AF:AF_AR_A8_EXACT] Thread 0 owns the last read of smem after the A8 sum barrier.
    // A second reduction here would need a new barrier before reusing the array.
    static_assert(!(DO_A8_OUT && DO_READ2));
    static_assert(!EXACT_A8 || DO_A8_OUT);
    // [/AF]

    const uint64_t s = rdma_next_seq(ch);
    const unsigned n_ar = static_cast<unsigned>(T);
    if (blockIdx.x >= n_ar) {
        rdma_prefetch_plan_cta(pf_plan, blockIdx.x - n_ar, ch.ready, s);
        return;
    }
    const int slot      = rdma_slot(s);
    const int t         = static_cast<int>(blockIdx.x);
    const int tx        = static_cast<int>(threadIdx.x);
    const int d_vec     = D >> 3;
    const int D_local   = SHARDED_EXTRA ? (D / ch.world) : 0;
    const int d_local_v = SHARDED_EXTRA ? (D_local >> 3) : 1;
    const int l_vec     = HAS_MOE_COALESCE ? (L >> 3) : 0;
    const size_t mixer_bytes = static_cast<size_t>(T) * D * sizeof(__nv_bfloat16);
    const size_t row_off     = static_cast<size_t>(t) * D * sizeof(__nv_bfloat16);
    const size_t moe_off     = mixer_bytes + static_cast<size_t>(t) * L * sizeof(__nv_bfloat16);
    const size_t ext_off     = mixer_bytes + static_cast<size_t>(t) * D_local * sizeof(__nv_bfloat16);
    const uint32_t total_nbytes = static_cast<uint32_t>(
        mixer_bytes + (HAS_MOE_COALESCE ? static_cast<size_t>(T) * L * sizeof(__nv_bfloat16) : 0) +
        static_cast<size_t>(T) * D_local * sizeof(__nv_bfloat16));

    // 1. Pack this row into the registered send buffer and ring the doorbell
    uint8_t* sb = ch.src[slot][ch.rank];
    {
        const uint4* mp_v = reinterpret_cast<const uint4*>(mixer_partial) + static_cast<size_t>(t) * d_vec;
        uint4* dst        = reinterpret_cast<uint4*>(sb + row_off);
        for (int dv = tx; dv < d_vec; dv += 256) dst[dv] = mp_v[dv];
        if constexpr (HAS_MOE_COALESCE) {
            if (tx < l_vec) {
                uint4 v;
                if (moe_latent_f32_in != nullptr) {
                    const float4* fp = reinterpret_cast<const float4*>(moe_latent_f32_in)
                        + static_cast<size_t>(t) * (L >> 2) + (tx << 1);
                    float4 f0 = fp[0];
                    float4 f1 = fp[1];
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                    __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                    v.x = *reinterpret_cast<const uint32_t*>(&b0);
                    v.y = *reinterpret_cast<const uint32_t*>(&b1);
                    v.z = *reinterpret_cast<const uint32_t*>(&b2);
                    v.w = *reinterpret_cast<const uint32_t*>(&b3);
                } else {
                    v = reinterpret_cast<const uint4*>(moe_latent_io)[static_cast<size_t>(t) * l_vec + tx];
                }
                reinterpret_cast<uint4*>(sb + moe_off)[tx] = v;
            }
        }
        if constexpr (SHARDED_EXTRA) {
            uint4* dst_e = reinterpret_cast<uint4*>(sb + ext_off);
            const uint4* src_e = reinterpret_cast<const uint4*>(extra_update) + static_cast<size_t>(t) * d_local_v;
            for (int dv = tx; dv < d_local_v; dv += 256) dst_e[dv] = src_e[dv];
        }
    }
    rdma_post_grid(ch, s, total_nbytes, RDMA_OP_ALLREDUCE, n_ar);

    // 2. Peer-independent loads, issued while the NIC works
    __shared__ float smem[EXACT_A8 ? 16 : 8]; // [AF:AF_AR_A8_EXACT] [/AF]
    __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
    __shared__ alignas(16) __nv_bfloat16 s_out1[DO_A8_OUT ? 6144 : 8];
    if (tx < NS) {
        s_write[tx] = sigmoidf_fast_rdma(__bfloat162float(write_logit[tx])) * 2.0f;
        s_ret[tx]   = 1.0f - max_forget * sigmoidf_fast_rdma(-__bfloat162float(retention_logit[tx]));
        if constexpr (DO_READ1) s_r1[tx] = __bfloat162float(__float2bfloat16(sigmoidf_fast_rdma(__bfloat162float(read1_logit[tx]))));
        if constexpr (DO_READ2) s_r2[tx] = __bfloat162float(__float2bfloat16(sigmoidf_fast_rdma(__bfloat162float(read2_logit[tx]))));
    }
    uint4* row_streams = reinterpret_cast<uint4*>(wide_streams) + static_cast<size_t>(t) * NS * d_vec;
    uint4 sv[NV][NS], nw1[NV], nw2[NV], ex[NV];
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        const int dv = tx + (v << 8);
        const bool on = dv < d_vec;
        #pragma unroll
        for (int k = 0; k < NS; ++k) sv[v][k] = on ? row_streams[k * d_vec + dv] : uint4{};
        if constexpr (DO_READ1) nw1[v] = on ? reinterpret_cast<const uint4*>(norm1_weight)[dv] : uint4{};
        if constexpr (DO_READ2) nw2[v] = on ? reinterpret_cast<const uint4*>(norm2_weight)[dv] : uint4{};
        if constexpr (HAS_EXTRA && !SHARDED_EXTRA)
            ex[v] = on ? reinterpret_cast<const uint4*>(extra_update)[static_cast<size_t>(t) * d_vec + dv] : uint4{};
    }

    rdma_wait_all(ch, s, ch.num_rails >= 2 && total_nbytes >= ch.dual_rail_bytes);

    // 3. Reduce peers' rows
    if constexpr (HAS_MOE_COALESCE) {
        if (tx < l_vec) reinterpret_cast<uint4*>(moe_latent_io)[static_cast<size_t>(t) * l_vec + tx] =
            reduce_8_bf16_at(ch, slot, moe_off + static_cast<size_t>(tx) * 16);
    }
    uint4 mix1[NV], mix2[NV];
    float ss1 = 0.0f, ss2 = 0.0f;
    #pragma unroll
    for (int v = 0; v < NV; ++v) {
        const int dv = tx + (v << 8);
        if (dv >= d_vec) break;
        uint4 red_v = reduce_8_bf16_at(ch, slot, row_off + static_cast<size_t>(dv) * 16);
        if constexpr (SHARDED_EXTRA) {
            const int owner  = dv / d_local_v;
            const int loc_dv = dv - owner * d_local_v;
            const void* ep = ch.src[slot][owner] + ext_off + static_cast<size_t>(loc_dv) * 16;
            ex[v] = (owner == ch.rank) ? *reinterpret_cast<const uint4*>(ep) : rdma_ld_cv16(ep);
        }
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t rw = (&red_v.x)[w];
            float2 u = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rw));
            if constexpr (HAS_EXTRA) {
                const uint32_t ew = (&ex[v].x)[w];
                float2 e = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ew));
                u.x += e.x; u.y += e.y;
            }
            float2 m1 = {0.0f, 0.0f}, m2 = {0.0f, 0.0f};
            #pragma unroll
            for (int k = 0; k < NS; ++k) {
                uint32_t& xw = (&sv[v][k].x)[w];
                float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw));
                __nv_bfloat162 xb = __floats2bfloat162_rn(fmaf(u.x, s_write[k], x.x * s_ret[k]),
                                                          fmaf(u.y, s_write[k], x.y * s_ret[k]));
                xw = *reinterpret_cast<const uint32_t*>(&xb);
                x = __bfloat1622float2(xb);
                if constexpr (DO_READ1) { m1.x = fmaf(s_r1[k], x.x, m1.x); m1.y = fmaf(s_r1[k], x.y, m1.y); }
                if constexpr (DO_READ2) { m2.x = fmaf(s_r2[k], x.x, m2.x); m2.y = fmaf(s_r2[k], x.y, m2.y); }
            }
            if constexpr (DO_READ1) {
                __nv_bfloat162 b = __floats2bfloat162_rn(m1.x, m1.y);
                (&mix1[v].x)[w] = *reinterpret_cast<const uint32_t*>(&b);
                float2 x = __bfloat1622float2(b);
                ss1 += x.x * x.x; ss1 += x.y * x.y;
            }
            if constexpr (DO_READ2) {
                __nv_bfloat162 b = __floats2bfloat162_rn(m2.x, m2.y);
                (&mix2[v].x)[w] = *reinterpret_cast<const uint32_t*>(&b);
                float2 x = __bfloat1622float2(b);
                ss2 += x.x * x.x; ss2 += x.y * x.y;
            }
        }
        #pragma unroll
        for (int k = 0; k < NS; ++k) row_streams[k * d_vec + dv] = sv[v][k];
    }

    // 4. RMSNorm epilogue (+ optional fused FITQ2 A8 rotation/quantization!)
    if constexpr (DO_READ1 && DO_A8_OUT) {
        const float inv_rms = rsqrtf(block_reduce_sum_rdma<256>(ss1, smem) / static_cast<float>(D) + eps);
        uint4* sv_out = reinterpret_cast<uint4*>(s_out1);
        #pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int dv = tx + (v << 8);
            if (dv >= d_vec) break;
            uint4 o;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t mw = (&mix1[v].x)[w], ww = (&nw1[v].x)[w];
                float2 m = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mw));
                float2 n = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww));
                __nv_bfloat162 b = __floats2bfloat162_rn(m.x * inv_rms * n.x, m.y * inv_rms * n.y);
                (&o.x)[w] = *reinterpret_cast<const uint32_t*>(&b);
            }
            sv_out[dv] = o;
            // [AF:AF_AR_A8_EXACT] The caller can request both representations.
            if constexpr (EXACT_A8) {
                if (out1_normed) reinterpret_cast<uint4*>(out1_normed)[static_cast<size_t>(t) * d_vec + dv] = o;
            }
            // [/AF]
        }
        __syncthreads();
        const int warp_id = tx >> 5;
        const int lane    = tx & 31;
        const int n_blks  = D >> 7;
        uint32_t* qm = fitq_a8.a8_q + static_cast<int64_t>(t) * (D >> 2);
        float* scm   = fitq_a8.a8_scale + static_cast<int64_t>(t) * n_blks;
        // [AF:AF_AR_A8_EXACT] Split the even and odd passes into two partials per warp.
        float w_sum = 0.0f, high = 0.0f;
        // [/AF]
        for (int blk = warp_id; blk < n_blks; blk += 8) {
            const int base = (blk << 7) + (lane << 2);
            uint2 raw = *reinterpret_cast<const uint2*>(s_out1 + base);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
            if (fitq_a8.sign_in != nullptr) {
                uint32_t sw = fitq_a8.sign_in[(blk << 2) + (lane >> 3)];
                apply_signs4_rdma(v0, v1, v2, v3, sw, (lane & 7) << 2);
            }
            wht128_warp_rdma(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk] = sc;
                // [AF:AF_AR_A8_EXACT] Each partial sees exactly the standalone sequence blk, blk+16, ...
                if (EXACT_A8 && (blk & 8)) high = fmaf(sc, static_cast<float>(bsum), high);
                else w_sum = fmaf(sc, static_cast<float>(bsum), w_sum);
            }
        }
        if (lane == 0) {
            smem[warp_id] = w_sum;
            if constexpr (EXACT_A8) smem[warp_id + 8] = high;
        }
        __syncthreads();
        if (tx == 0) {
            if (fitq_a8.a8_sum != nullptr) {
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < (EXACT_A8 ? 16 : 8); ++w) tot += smem[w];
                // [/AF]
                fitq_a8.a8_sum[t] = tot;
            }
            if (fitq_a8.zero_sum_out != nullptr) fitq_a8.zero_sum_out[t] = 0.0f;
        }
    }
    {
        auto emit = [&](const uint4 (&mix)[NV], const uint4 (&nw)[NV], float ss, __nv_bfloat16* out) {
            const float inv_rms = rsqrtf(block_reduce_sum_rdma<256>(ss, smem) / static_cast<float>(D) + eps);
            uint4* ov = reinterpret_cast<uint4*>(out) + static_cast<size_t>(t) * d_vec;
            #pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int dv = tx + (v << 8);
                if (dv >= d_vec) break;
                uint4 o;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t mw = (&mix[v].x)[w], ww = (&nw[v].x)[w];
                    float2 m = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mw));
                    float2 n = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ww));
                    __nv_bfloat162 b = __floats2bfloat162_rn(m.x * inv_rms * n.x, m.y * inv_rms * n.y);
                    (&o.x)[w] = *reinterpret_cast<const uint32_t*>(&b);
                }
                ov[dv] = o;
            }
        };
        if constexpr (DO_READ1 && !DO_A8_OUT) emit(mix1, nw1, ss1, out1_normed);
        if constexpr (DO_READ2) emit(mix2, nw2, ss2, out2_normed);
    }

    rdma_finish_grid(ch, s, n_ar);
}

// [AF:AF_SPLIT_AR1_FUSED] Single-kernel fused AR#1b for routed MoE latent output:
//   IN_MODE: 0 = BF16 [T, L], 1 = FP32 [T, L] (R<=16 skip_f32_to_bf16),
//            2 = planar og10 (R=17..32, fusing fitq_moe_reduce_og10_bf16_kernel).
//   Bit-exact to unfused [f32_to_bf16 | reduce_og10_bf16] -> rdma_allreduce_bf16 -> fitq_rmsnorm_a8_kernel!
__device__ __forceinline__ uint32_t rdma_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t rdma_ld_cs_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ void wht128_warp_unscaled_rdma(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
}

template <int IN_MODE>
__global__ void __launch_bounds__(256) rdma_fused_ar_latent_rmsnorm_a8_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ in_bf16,
    const float* __restrict__ in_f32,
    const uint8_t* __restrict__ og10_buf,
    const int32_t* __restrict__ tok_to_slot,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ w2_sign_out,
    const __nv_bfloat16* __restrict__ norm_weight,
    const uint32_t* __restrict__ sign_in,
    uint32_t* __restrict__ out_a8_q,
    float* __restrict__ out_a8_scale,
    float* __restrict__ out_a8_sum,
    int T, int L, float eps)
{
    const uint64_t s      = rdma_next_seq(ch);
    const int slot        = rdma_slot(s);
    const int t           = static_cast<int>(blockIdx.x);
    const int tx          = static_cast<int>(threadIdx.x);
    const int warp_id     = tx >> 5;
    const int lane        = tx & 31;
    const int n_blks      = L >> 7;
    const size_t row_off  = static_cast<size_t>(t) * static_cast<size_t>(L) * sizeof(__nv_bfloat16);
    const uint32_t nbytes = static_cast<uint32_t>(static_cast<size_t>(T) * static_cast<size_t>(L) * sizeof(__nv_bfloat16));
    uint8_t* sb_row       = ch.src[slot][ch.rank] + row_off;

    // 1. Ingest row t -> BF16 into registered send buffer
    if constexpr (IN_MODE == 0) {
        const int l_vec = L >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(in_bf16 + static_cast<size_t>(t) * L);
        uint4* dst_v       = reinterpret_cast<uint4*>(sb_row);
        for (int lv = tx; lv < l_vec; lv += 256) dst_v[lv] = src_v[lv];
    } else if constexpr (IN_MODE == 1) {
        const int l_vec = L >> 3;
        const float4* src_f = reinterpret_cast<const float4*>(in_f32 + static_cast<size_t>(t) * L);
        uint4* dst_v        = reinterpret_cast<uint4*>(sb_row);
        for (int lv = tx; lv < l_vec; lv += 256) {
            float4 f0 = src_f[lv << 1];
            float4 f1 = src_f[(lv << 1) | 1];
            __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&b0);
            v.y = *reinterpret_cast<const uint32_t*>(&b1);
            v.z = *reinterpret_cast<const uint32_t*>(&b2);
            v.w = *reinterpret_cast<const uint32_t*>(&b3);
            dst_v[lv] = v;
        }
    } else {
        __shared__ int32_t s_slot[10];
        __shared__ int32_t s_eid[10];
        if (tx < 10) {
            s_slot[tx] = tok_to_slot[static_cast<int64_t>(t) * 10 + tx];
            s_eid[tx]  = topk_ids[static_cast<int64_t>(t) * 10 + tx];
        }
        __syncthreads();

        const size_t slot_b   = (static_cast<size_t>(n_blks) * 164ULL + 31ULL) & ~31ULL;
        const int sign_stride = L >> 5;
        const int bit0        = (lane & 7) << 2;
        const size_t hi_plane = static_cast<size_t>(n_blks) << 7;
        const size_t sc_plane = hi_plane + (static_cast<size_t>(n_blks) << 5);
        __nv_bfloat16* sb_bf16 = reinterpret_cast<__nv_bfloat16*>(sb_row);

        for (int blk = warp_id; blk < n_blks; blk += 8) {
            const size_t lo_off = (static_cast<size_t>(blk) << 7) + (static_cast<size_t>(lane) << 2);
            const size_t hi_off = hi_plane + (static_cast<size_t>(blk) << 5) + static_cast<size_t>(lane);
            const size_t sc_off = sc_plane + (static_cast<size_t>(blk) << 2);
            const int sign_off  = (blk << 2) + (lane >> 3);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < 10; k += 2) {
                const uint8_t* sb0 = og10_buf + static_cast<int64_t>(s_slot[k])     * slot_b;
                const uint8_t* sb1 = og10_buf + static_cast<int64_t>(s_slot[k + 1]) * slot_b;

                uint32_t lo0 = rdma_ld_cs_u32(reinterpret_cast<const uint32_t*>(sb0 + lo_off));
                uint8_t  hi0 = rdma_ld_cs_u8(sb0 + hi_off);
                float    sc0 = __uint_as_float(rdma_ld_cs_u32(reinterpret_cast<const uint32_t*>(sb0 + sc_off)));
                uint32_t sw0 = w2_sign_out[static_cast<int64_t>(s_eid[k]) * sign_stride + sign_off];

                uint32_t lo1 = rdma_ld_cs_u32(reinterpret_cast<const uint32_t*>(sb1 + lo_off));
                uint8_t  hi1 = rdma_ld_cs_u8(sb1 + hi_off);
                float    sc1 = __uint_as_float(rdma_ld_cs_u32(reinterpret_cast<const uint32_t*>(sb1 + sc_off)));
                uint32_t sw1 = w2_sign_out[static_cast<int64_t>(s_eid[k + 1]) * sign_stride + sign_off];

                float v0 = __fsub_rn(__uint_as_float(0x4B000000u | (lo0 & 0x3FFu)), 8389120.0f);
                float v1 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 10) & 0x3FFu)), 8389120.0f);
                float v2 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 20) & 0x3FFu)), 8389120.0f);
                float v3 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo0 >> 30) | (static_cast<uint32_t>(hi0) << 2))), 8389120.0f);
                wht128_warp_unscaled_rdma(v0, v1, v2, v3);
                apply_signs4_rdma(v0, v1, v2, v3, sw0, bit0);
                s0 = fmaf(v0, sc0, s0);
                s1 = fmaf(v1, sc0, s1);
                s2 = fmaf(v2, sc0, s2);
                s3 = fmaf(v3, sc0, s3);

                v0 = __fsub_rn(__uint_as_float(0x4B000000u | (lo1 & 0x3FFu)), 8389120.0f);
                v1 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 10) & 0x3FFu)), 8389120.0f);
                v2 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 20) & 0x3FFu)), 8389120.0f);
                v3 = __fsub_rn(__uint_as_float(0x4B000000u | ((lo1 >> 30) | (static_cast<uint32_t>(hi1) << 2))), 8389120.0f);
                wht128_warp_unscaled_rdma(v0, v1, v2, v3);
                apply_signs4_rdma(v0, v1, v2, v3, sw1, bit0);
                s0 = fmaf(v0, sc1, s0);
                s1 = fmaf(v1, sc1, s1);
                s2 = fmaf(v2, sc1, s2);
                s3 = fmaf(v3, sc1, s3);
            }

            __nv_bfloat162 r01 = __floats2bfloat162_rn(s0, s1);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(s2, s3);
            uint2 u;
            u.x = *reinterpret_cast<const uint32_t*>(&r01);
            u.y = *reinterpret_cast<const uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(sb_bf16 + (blk << 7) + (lane << 2)) = u;
        }
    }

    // 2. Post RDMA doorbell, preload norm_weight & sign_in while NIC transfers, then wait
    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);

    __shared__ float s_red[16];
    if (tx < 16) s_red[tx] = 0.0f;
    uint2 nw[2];
    uint32_t sw_in[2] = {0u, 0u};
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int blk = warp_id + (p << 3);
        if (blk < n_blks) {
            const int base = (blk << 7) + (lane << 2);
            nw[p] = *reinterpret_cast<const uint2*>(norm_weight + base);
            if (sign_in != nullptr) sw_in[p] = sign_in[(blk << 2) + (lane >> 3)];
        }
    }

    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);

    // 3. Deterministic rank 0..world-1 FP32 sum -> BF16 round -> per-block RMSNorm sum-of-squares
    float x0[2], x1[2], x2[2], x3[2];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int blk = warp_id + (p << 3);
        if (blk < n_blks) {
            const size_t elem_off = static_cast<size_t>((blk << 7) + (lane << 2)) * sizeof(__nv_bfloat16);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < RDMA_MAX_RANKS; ++k) {
                if (k < ch.world) {
                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ch.src[slot][k] + row_off + elem_off);
                    uint32_t u0 = (k == ch.rank) ? p32[0] : rdma_ld_cv32b(p32);
                    uint32_t u1 = (k == ch.rank) ? p32[1] : rdma_ld_cv32b(p32 + 1);
                    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
                    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
                    a0 += f01.x; a1 += f01.y; a2 += f23.x; a3 += f23.y;
                }
            }
            __nv_bfloat162 r01 = __floats2bfloat162_rn(a0, a1);
            __nv_bfloat162 r23 = __floats2bfloat162_rn(a2, a3);
            float2 xf01 = __bfloat1622float2(r01);
            float2 xf23 = __bfloat1622float2(r23);
            x0[p] = xf01.x; x1[p] = xf01.y; x2[p] = xf23.x; x3[p] = xf23.y;
            float ss = x0[p] * x0[p] + x1[p] * x1[p] + x2[p] * x2[p] + x3[p] * x3[p];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            if (lane == 0) s_red[blk] = ss;
        }
    }
    __syncthreads();
    float tot_ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_ss += s_red[i];
    const float inv_rms = rsqrtf(tot_ss / static_cast<float>(L) + eps);
    __syncthreads();

    // 4. routed_norm (BF16 round) -> sign_in -> WHT-128 -> dynamic INT8 quant -> exact 12-block warp sum
    uint32_t* qm = out_a8_q + static_cast<int64_t>(t) * (L >> 2);
    float* scm   = out_a8_scale + static_cast<int64_t>(t) * n_blks;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int blk = warp_id + (p << 3);
        if (blk < n_blks) {
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[p].x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw[p].y));
            float v0 = __bfloat162float(__float2bfloat16(x0[p] * inv_rms * w01.x));
            float v1 = __bfloat162float(__float2bfloat16(x1[p] * inv_rms * w01.y));
            float v2 = __bfloat162float(__float2bfloat16(x2[p] * inv_rms * w23.x));
            float v3 = __bfloat162float(__float2bfloat16(x3[p] * inv_rms * w23.y));
            if (sign_in != nullptr) {
                apply_signs4_rdma(v0, v1, v2, v3, sw_in[p], (lane & 7) << 2);
            }
            wht128_warp_rdma(v0, v1, v2, v3);
            float sc = 0.0f;
            int32_t bsum = 0;
            uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);
            qm[(blk << 5) + lane] = packed;
            if (lane == 0) {
                scm[blk] = sc;
                s_red[blk] = sc * static_cast<float>(bsum);
            }
        }
    }
    __syncthreads();
    if (tx == 0 && out_a8_sum != nullptr) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) tot += s_red[i];
        out_a8_sum[t] = tot;
    }

    rdma_finish_grid(ch, s);
}
// [/AF]

// ============================================================================
// 4. Producer-First Split RDMA AllGather for Output-Sharded MoE Pre-AR
//    Packs [T, L_local BF16 | T, E_local FP32] on main_stream_ (1 CTA), then
//    1-CTA wait + unpack on moe_stream_ overlapped behind GDP/SMQA!
// ============================================================================
__global__ void __launch_bounds__(256) rdma_post_moe_proj_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ latent_local,
    const float* __restrict__ router_local,
    int T, int L_local, int E_local)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const uint32_t lat_v = static_cast<uint32_t>((static_cast<size_t>(T) * L_local) >> 3);
    const uint32_t rtr_v = static_cast<uint32_t>((static_cast<size_t>(T) * E_local) >> 2);
    const uint32_t nbytes = (lat_v + rtr_v) * 16u;

    uint4* sb_v = reinterpret_cast<uint4*>(ch.src[slot][ch.rank]);
    const uint4* lv = reinterpret_cast<const uint4*>(latent_local);
    const uint4* rv = reinterpret_cast<const uint4*>(router_local);
    for (uint32_t i = threadIdx.x; i < lat_v; i += blockDim.x) sb_v[i] = lv[i];
    for (uint32_t i = threadIdx.x; i < rtr_v; i += blockDim.x) sb_v[lat_v + i] = rv[i];

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
    // Intentionally do NOT call rdma_finish_grid: rdma_wait_unpack_moe_proj_kernel
    // reads the same s = rdma_next_seq(ch) and advances ch.seq once unpack completes!
}

__global__ void __launch_bounds__(256) rdma_wait_unpack_moe_proj_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ latent_full,
    float* __restrict__ router_full,
    int T, int L_local, int E_local)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const size_t lat_bytes = static_cast<size_t>(T) * static_cast<size_t>(L_local) * sizeof(__nv_bfloat16);
    const size_t rtr_bytes = static_cast<size_t>(T) * static_cast<size_t>(E_local) * sizeof(float);
    const uint32_t nbytes  = static_cast<uint32_t>(lat_bytes + rtr_bytes);

    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);

    const uint32_t row_lat_v = static_cast<uint32_t>(L_local >> 3);
    const uint32_t row_rtr_v = static_cast<uint32_t>(E_local >> 2);
    for (int k = 0; k < ch.world; ++k) {
        const uint8_t* src_k = ch.src[slot][k];
        const bool is_self   = (k == ch.rank);
        for (int t = 0; t < T; ++t) {
            uint4* dst_lat = reinterpret_cast<uint4*>(
                latent_full + (static_cast<size_t>(t) * ch.world + k) * static_cast<size_t>(L_local));
            const uint8_t* s_lat = src_k + static_cast<size_t>(t) * static_cast<size_t>(L_local) * sizeof(__nv_bfloat16);
            for (uint32_t i = threadIdx.x; i < row_lat_v; i += blockDim.x) {
                dst_lat[i] = is_self ? reinterpret_cast<const uint4*>(s_lat)[i]
                                     : rdma_ld_cv16(s_lat + static_cast<size_t>(i) * 16);
            }

            uint4* dst_rtr = reinterpret_cast<uint4*>(
                router_full + (static_cast<size_t>(t) * ch.world + k) * static_cast<size_t>(E_local));
            const uint8_t* s_rtr = src_k + lat_bytes + static_cast<size_t>(t) * static_cast<size_t>(E_local) * sizeof(float);
            for (uint32_t i = threadIdx.x; i < row_rtr_v; i += blockDim.x) {
                dst_rtr[i] = is_self ? reinterpret_cast<const uint4*>(s_rtr)[i]
                                     : rdma_ld_cv16(s_rtr + static_cast<size_t>(i) * 16);
            }
        }
    }

    rdma_finish_grid(ch, s);
}

// Round 23 Bet 1 (FITQ2 TP=4): 512-thread flat-indexed unpack across (t, k, i)
// Reduces 32/128 serial uncached rdma_ld_cv16 trips (T=4/16) -> 3/10 parallel trips,
// 1 CTA (zero grid barrier), ~16K regs/CTA co-scheduling alongside wqkv_gate.
__global__ void __launch_bounds__(512) rdma_wait_unpack_moe_proj_flat_kernel(
    RdmaDevChannel ch,
    __nv_bfloat16* __restrict__ latent_full,
    float* __restrict__ router_full,
    int T, int L_local, int E_local)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const size_t lat_bytes = static_cast<size_t>(T) * static_cast<size_t>(L_local) * sizeof(__nv_bfloat16);
    const size_t rtr_bytes = static_cast<size_t>(T) * static_cast<size_t>(E_local) * sizeof(float);
    const uint32_t nbytes  = static_cast<uint32_t>(lat_bytes + rtr_bytes);

    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes);

    const uint32_t row_lat_v = static_cast<uint32_t>(L_local >> 3);
    const uint32_t row_rtr_v = static_cast<uint32_t>(E_local >> 2);
    const uint32_t world_u   = static_cast<uint32_t>(ch.world);
    const uint32_t tot_lat   = world_u * static_cast<uint32_t>(T) * row_lat_v;
    const uint32_t tot_rtr   = world_u * static_cast<uint32_t>(T) * row_rtr_v;

    const uint8_t* p0 = ch.src[slot][0];
    const uint8_t* p1 = (ch.world > 1) ? ch.src[slot][1] : p0;
    const uint8_t* p2 = (ch.world > 2) ? ch.src[slot][2] : p0;
    const uint8_t* p3 = (ch.world > 3) ? ch.src[slot][3] : p0;
    auto peer_ptr = [&](uint32_t k) -> const uint8_t* {
        if (k == 0u) return p0;
        if (k == 1u) return p1;
        if (k == 2u) return p2;
        return p3;
    };

    uint4* dst_lat_v = reinterpret_cast<uint4*>(latent_full);
    for (uint32_t idx = threadIdx.x; idx < tot_lat; idx += blockDim.x) {
        const uint32_t row = idx / row_lat_v;
        const uint32_t i   = idx - row * row_lat_v;
        const uint32_t t   = row / world_u;
        const uint32_t k   = row - t * world_u;
        const uint8_t* s_lat = peer_ptr(k) + (static_cast<size_t>(t) * row_lat_v + i) * 16ULL;
        dst_lat_v[idx] = (static_cast<int>(k) == ch.rank)
            ? *reinterpret_cast<const uint4*>(s_lat)
            : rdma_ld_cv16(s_lat);
    }

    uint4* dst_rtr_v = reinterpret_cast<uint4*>(router_full);
    for (uint32_t idx = threadIdx.x; idx < tot_rtr; idx += blockDim.x) {
        const uint32_t row = idx / row_rtr_v;
        const uint32_t i   = idx - row * row_rtr_v;
        const uint32_t t   = row / world_u;
        const uint32_t k   = row - t * world_u;
        const uint8_t* s_rtr = peer_ptr(k) + lat_bytes + (static_cast<size_t>(t) * row_rtr_v + i) * 16ULL;
        dst_rtr_v[idx] = (static_cast<int>(k) == ch.rank)
            ? *reinterpret_cast<const uint4*>(s_rtr)
            : rdma_ld_cv16(s_rtr);
    }

    rdma_finish_grid(ch, s);
}

// ============================================================================
// 5. Fused MTP Post-AR: AR(shared_partial) + AG(routed_local) + add2_rmsnorm
//    Bitwise identical to separate AR + add2_rmsnorm(routed_out, shared_out, residual, weight, out)!
// ============================================================================
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) rdma_ar_ag_add2_rmsnorm_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ shared_partial,
    const __nv_bfloat16* __restrict__ routed_local,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const int D_local = D / ch.world;
    const size_t sh_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t rt_elems = static_cast<size_t>(T) * static_cast<size_t>(D_local);
    const uint32_t total_nbytes = static_cast<uint32_t>((sh_elems + rt_elems) * sizeof(__nv_bfloat16));

    uint4* sb_v = reinterpret_cast<uint4*>(ch.src[slot][ch.rank]);
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t sh_v   = static_cast<uint32_t>(sh_elems >> 3);
    const uint32_t rt_v   = static_cast<uint32_t>(rt_elems >> 3);
    const uint4* sp_v     = reinterpret_cast<const uint4*>(shared_partial);
    const uint4* rl_v     = reinterpret_cast<const uint4*>(routed_local);
    for (uint32_t i = tid; i < sh_v; i += stride) sb_v[i] = sp_v[i];
    for (uint32_t i = tid; i < rt_v; i += stride) sb_v[sh_v + i] = rl_v[i];

    rdma_post_grid(ch, s, total_nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && total_nbytes >= ch.dual_rail_bytes, pf_ptr, pf_bytes);

    __shared__ float smem[BLOCK_THREADS / 32];
    const int d_vec     = D >> 3;
    const int d_local_v = D_local >> 3;

    for (int t = static_cast<int>(blockIdx.x); t < T; t += static_cast<int>(gridDim.x)) {
        __nv_bfloat16* res_row = residual + static_cast<int64_t>(t) * D;
        __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;
        const size_t sh_row_bytes = static_cast<size_t>(t) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);
        const size_t rt_row_bytes = (sh_elems + static_cast<size_t>(t) * static_cast<size_t>(D_local)) * sizeof(__nv_bfloat16);

        float ss = 0.0f;
        for (int dv = static_cast<int>(threadIdx.x); dv < d_vec; dv += BLOCK_THREADS) {
            uint4 sh_red = reduce_8_bf16_at(ch, slot, sh_row_bytes + static_cast<size_t>(dv) * 16);
            const int owner  = dv / d_local_v;
            const int loc_dv = dv - owner * d_local_v;
            const void* rp   = ch.src[slot][owner] + rt_row_bytes + static_cast<size_t>(loc_dv) * 16;
            uint4 rt_ag      = (owner == ch.rank) ? *reinterpret_cast<const uint4*>(rp) : rdma_ld_cv16(rp);
            uint4 res_v      = reinterpret_cast<const uint4*>(res_row)[dv];

            const __nv_bfloat16* sh_b = reinterpret_cast<const __nv_bfloat16*>(&sh_red);
            const __nv_bfloat16* rt_b = reinterpret_cast<const __nv_bfloat16*>(&rt_ag);
            __nv_bfloat16* rs_b       = reinterpret_cast<__nv_bfloat16*>(&res_v);

            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                // Exact add2_rmsnorm(routed_out, shared_out, residual) rounding order!
                float v1 = __bfloat162float(rs_b[j]) + __bfloat162float(rt_b[j]);
                float v2 = __bfloat162float(__float2bfloat16(v1)) + __bfloat162float(sh_b[j]);
                __nv_bfloat16 vb = __float2bfloat16(v2);
                rs_b[j] = vb;
                float vf = __bfloat162float(vb);
                ss += vf * vf;
            }
            reinterpret_cast<uint4*>(res_row)[dv] = res_v;
        }
        float total   = block_reduce_sum_rdma<BLOCK_THREADS>(ss, smem);
        float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
        for (int d = static_cast<int>(threadIdx.x); d < D; d += BLOCK_THREADS) {
            out_row[d] = __float2bfloat16(__bfloat162float(res_row[d]) * inv_rms * __bfloat162float(weight[d]));
        }
        __syncthreads();
    }

    rdma_finish_grid(ch, s);
}

// ============================================================================
// 6. Fused Output-Sharded AllGather + RMSNorm (e.g. sharded mtp_linear [T, 1408] -> [T, 5632] + RMSNorm)
// ============================================================================
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) rdma_ag_rmsnorm_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ out_full,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_normed,
    int T, int D, float eps,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const int D_local = D / ch.world;
    const size_t loc_elems = static_cast<size_t>(T) * static_cast<size_t>(D_local);
    const uint32_t nbytes  = static_cast<uint32_t>(loc_elems * sizeof(__nv_bfloat16));

    uint4* sb_v       = reinterpret_cast<uint4*>(ch.src[slot][ch.rank]);
    const uint4* in_v = reinterpret_cast<const uint4*>(local_in);
    const uint32_t loc_v  = static_cast<uint32_t>(loc_elems >> 3);
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < loc_v; i += stride) sb_v[i] = in_v[i];

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes, pf_ptr, pf_bytes);

    __shared__ float smem[BLOCK_THREADS / 32];
    const int d_vec     = D >> 3;
    const int d_local_v = D_local >> 3;

    for (int t = static_cast<int>(blockIdx.x); t < T; t += static_cast<int>(gridDim.x)) {
        __nv_bfloat16* full_row = out_full   + static_cast<int64_t>(t) * D;
        __nv_bfloat16* norm_row = out_normed + static_cast<int64_t>(t) * D;
        const size_t row_bytes  = static_cast<size_t>(t) * static_cast<size_t>(D_local) * sizeof(__nv_bfloat16);

        float ss = 0.0f;
        for (int dv = static_cast<int>(threadIdx.x); dv < d_vec; dv += BLOCK_THREADS) {
            const int owner  = dv / d_local_v;
            const int loc_dv = dv - owner * d_local_v;
            const void* src_p = ch.src[slot][owner] + row_bytes + static_cast<size_t>(loc_dv) * 16;
            uint4 v = (owner == ch.rank) ? *reinterpret_cast<const uint4*>(src_p) : rdma_ld_cv16(src_p);
            reinterpret_cast<uint4*>(full_row)[dv] = v;
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float xf = __bfloat162float(vb[j]);
                ss += xf * xf;
            }
        }
        float total   = block_reduce_sum_rdma<BLOCK_THREADS>(ss, smem);
        float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
        for (int d = static_cast<int>(threadIdx.x); d < D; d += BLOCK_THREADS) {
            norm_row[d] = __float2bfloat16(__bfloat162float(full_row[d]) * inv_rms * __bfloat162float(weight[d]));
        }
        __syncthreads();
    }

    rdma_finish_grid(ch, s);
}

// ============================================================================
// 7. Round 6: Fused AR + (optional residual add) + RMSNorm + L2PF
//    Bitwise identical to AR + add_rmsnorm (DO_ADD_RES=true) or AR + rmsnorm (DO_ADD_RES=false)!
// ============================================================================
template <int BLOCK_THREADS, bool DO_ADD_RES>
__global__ void __launch_bounds__(BLOCK_THREADS) rdma_ar_rmsnorm_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ in_partial,
    __nv_bfloat16* __restrict__ residual_io,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_normed,
    int T, int D, float eps,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const size_t total_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    const uint32_t nbytes    = static_cast<uint32_t>(total_elems * sizeof(__nv_bfloat16));

    uint4* sb_v       = reinterpret_cast<uint4*>(ch.src[slot][ch.rank]);
    const uint4* in_v = reinterpret_cast<const uint4*>(in_partial);
    const uint32_t tot_v  = static_cast<uint32_t>(total_elems >> 3);
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < tot_v; i += stride) sb_v[i] = in_v[i];

    rdma_post_grid(ch, s, nbytes, RDMA_OP_ALLREDUCE);
    rdma_wait_all(ch, s, ch.num_rails >= 2 && nbytes >= ch.dual_rail_bytes, pf_ptr, pf_bytes);

    __shared__ float smem[BLOCK_THREADS / 32];
    alignas(16) __shared__ __nv_bfloat16 s_row[DO_ADD_RES ? 8 : 6144];
    const int d_vec = D >> 3;

    for (int t = static_cast<int>(blockIdx.x); t < T; t += static_cast<int>(gridDim.x)) {
        __nv_bfloat16* res_row  = DO_ADD_RES ? (residual_io + static_cast<int64_t>(t) * D) : nullptr;
        __nv_bfloat16* norm_row = out_normed + static_cast<int64_t>(t) * D;
        const size_t row_bytes  = static_cast<size_t>(t) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);

        float ss = 0.0f;
        for (int dv = static_cast<int>(threadIdx.x); dv < d_vec; dv += BLOCK_THREADS) {
            uint4 red_v = reduce_8_bf16_at(ch, slot, row_bytes + static_cast<size_t>(dv) * 16);
            if constexpr (DO_ADD_RES) {
                uint4 res_v = reinterpret_cast<const uint4*>(res_row)[dv];
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&red_v);
                __nv_bfloat16* xb       = reinterpret_cast<__nv_bfloat16*>(&res_v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    __nv_bfloat16 vb = __float2bfloat16(__bfloat162float(xb[j]) + __bfloat162float(rb[j]));
                    xb[j] = vb;
                    float vf = __bfloat162float(vb);
                    ss += vf * vf;
                }
                reinterpret_cast<uint4*>(res_row)[dv] = res_v;
            } else {
                reinterpret_cast<uint4*>(s_row)[dv] = red_v;
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&red_v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float vf = __bfloat162float(rb[j]);
                    ss += vf * vf;
                }
            }
        }
        float total   = block_reduce_sum_rdma<BLOCK_THREADS>(ss, smem);
        float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);
        const __nv_bfloat16* src_norm = DO_ADD_RES ? res_row : s_row;
        for (int d = static_cast<int>(threadIdx.x); d < D; d += BLOCK_THREADS) {
            norm_row[d] = __float2bfloat16(__bfloat162float(src_norm[d]) * inv_rms * __bfloat162float(weight[d]));
        }
        __syncthreads();
    }

    rdma_finish_grid(ch, s);
}

} // namespace

void launch_rdma_allreduce_bf16(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    size_t count,
    cudaStream_t stream)
{
    if (count == 0) return;
    RdmaUse use(ch, "allreduce_bf16", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t max_elems = static_cast<size_t>(ch.cap) / sizeof(__nv_bfloat16);
    size_t off = 0;
    while (off < count) {
        size_t chunk = (count - off > max_elems) ? max_elems : (count - off);
        // Single-CTA fast path for decode-sized payloads (<= 8192 elems = 16 KiB): ZERO arrive/depart grid atomics!
        int blocks = (chunk <= 8192) ? 1 : static_cast<int>((chunk + 2047) / 2048);
        if (blocks > 32) blocks = 32;
        rdma_allreduce_bf16_kernel<<<blocks, 256, 0, stream>>>(
            ch, in + off, out + off, static_cast<uint32_t>(chunk));
        off += chunk;
    }
}

void launch_rdma_allreduce_bf16_rs_ag(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    size_t count,
    cudaStream_t stream,
    size_t custom_q_elems,
    size_t split_after_pairs,
    cudaEvent_t split_event,
    size_t early_split_after_pairs,
    cudaEvent_t early_split_event,
    const size_t* train_after_pairs,
    const cudaEvent_t* train_evs,
    int n_train)
{
    RdmaUse use(ch, "allreduce_bf16_rs_ag", stream); // [AF:RDMA_ORDER] [/AF]
    // [AF:AR_TRAIN] The destructor records whatever the pair loop did not reach, so no return path leaves a waiter behind.
    struct Train {
        const size_t* after; const cudaEvent_t* ev; int n; cudaStream_t stream; int next = 0;
        void pairs_done(size_t p) { while (next < n && after[next] <= p) cudaEventRecord(ev[next++], stream); }
        ~Train() { while (next < n) cudaEventRecord(ev[next++], stream); }
    } train{train_after_pairs, train_evs, (train_after_pairs && train_evs) ? n_train : 0, stream};
    // [/AF]
    bool recorded_early = (early_split_event == nullptr);
    auto record_early = [&]() {
        if (!recorded_early) { cudaEventRecord(early_split_event, stream); recorded_early = true; }
    };
    if (count == 0) {
        record_early();
        if (split_event != nullptr) cudaEventRecord(split_event, stream);
        return;
    }
    const bool aligned16 = (((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u);
    if (!aligned16 || ch.world <= 1 || count < 262144) {
        launch_rdma_allreduce_bf16(ch, in, out, count, stream);
        record_early();
        if (split_event != nullptr) cudaEventRecord(split_event, stream);
        return;
    }

    static const bool env_pipe_rsag = []() {
        const char* e = std::getenv("NC_RDMA_PIPE_RSAG");
        return e ? (std::atoi(e) != 0) : true;
    }();
    static const bool env_pipe_cont = []() {
        const char* e = std::getenv("NC_RDMA_PIPE_CONT");
        return e ? (std::atoi(e) != 0) : true;
    }();

    const size_t world_u     = static_cast<size_t>(ch.world);
    const size_t align_macro = world_u * 8ULL;
    const size_t max_q_elems = (static_cast<size_t>(ch.cap) / sizeof(__nv_bfloat16)) & ~size_t(7);
    size_t off = 0;

    // Non-spinning 1-warp-gate continuous sliding-window RS+AG!
    // Default quarter = 720896 elems (1.375 MiB = 128*5632 -> 14.3-14.7 GB/s algbw) for large prefill ARs,
    // falling back to 524288 elems (1 MiB) for smaller tensors; P2 passes exact 128*5632 row-aligned quarters.
    const size_t want_q       = (custom_q_elems > 0)
        ? (custom_q_elems & ~size_t(7))
        : ((count >= 2ULL * 720896ULL * world_u) ? 720896ULL : 524288ULL);
    const size_t pipe_q_elems = std::min<size_t>(want_q, max_q_elems);
    const size_t pipe_macro   = pipe_q_elems * world_u;
    bool recorded_split       = false;
    if (env_pipe_rsag && ch.rs_tx_done[0] != nullptr && (count >= 2ULL * pipe_macro)) {
        const size_t num_pairs = count / (2ULL * pipe_macro);
        const uint32_t q_el    = static_cast<uint32_t>(pipe_q_elems);
        const uint32_t q_bytes = q_el * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const int dual_rail    = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;

        if (env_pipe_cont) {
            // Continuous sliding-window pipeline across all num_pairs (base seq advances once at the end!)
            rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in + off, q_el, 0u, 1);
            rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in + off + pipe_macro, q_el, 1u, 1);

            for (size_t p = 0; p < num_pairs; ++p) {
                const uint32_t boff = static_cast<uint32_t>(p * 4ULL);
                const bool is_last  = (p + 1 == num_pairs);
                const size_t p_off  = off + p * 2ULL * pipe_macro;
                const __nv_bfloat16* in0  = in  + p_off;
                __nv_bfloat16*       out0 = out + p_off;
                const __nv_bfloat16* in1  = in  + p_off + pipe_macro;
                __nv_bfloat16*       out1 = out + p_off + pipe_macro;

                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 0u, dual_rail);
                rdma_pipe_reduce_post_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, in0, out0, q_el, boff + 0u, boff + 2u, 1);
                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 1u, dual_rail);
                rdma_pipe_reduce_post_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, in1, out1, q_el, boff + 1u, boff + 3u, is_last ? 0 : 1);

                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 2u, dual_rail);
                rdma_pipe_unpack_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, out0, q_el, boff + 2u, -1);
                if (!is_last) {
                    // Slot 0 is provably free (all ranks finished REDUCE(p,0) before AG0 arrived) -> start next pair RS0!
                    const size_t nxt_off = p_off + 2ULL * pipe_macro;
                    rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 4u);
                    rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in + nxt_off, q_el, boff + 4u, 1);
                } else {
                    // Final-pair epilogue barrier: post final AG1 only after UNPACK_AG0 completes!
                    rdma_pipe_post_ag_only_kernel<<<1, 32, 0, stream>>>(ch, q_bytes, boff + 3u);
                }

                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 3u, dual_rail);
                rdma_pipe_unpack_ag_nospin_kernel<<<32, 256, 0, stream>>>(
                    ch, out1, q_el, boff + 3u, is_last ? static_cast<int>(boff + 3u) : -1);
                train.pairs_done(p + 1); // [AF:AR_TRAIN]
                if (early_split_after_pairs > 0 && (p + 1 == early_split_after_pairs)) record_early();
                if (split_event != nullptr && split_after_pairs > 0 && (p + 1 == split_after_pairs)) {
                    record_early();
                    cudaEventRecord(split_event, stream);
                    recorded_split = true;
                }
                if (!is_last) {
                    // Slot 1 is provably free (all ranks finished REDUCE(p,1) before AG1 arrived) -> start next pair RS1!
                    const size_t nxt_off = p_off + 2ULL * pipe_macro;
                    rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 5u);
                    rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in + nxt_off + pipe_macro, q_el, boff + 5u, 1);
                }
            }
            off += num_pairs * 2ULL * pipe_macro;
        } else {
            for (size_t p = 0; p < num_pairs; ++p) {
                const __nv_bfloat16* in0  = in  + off;
                __nv_bfloat16*       out0 = out + off;
                const __nv_bfloat16* in1  = in  + off + pipe_macro;
                __nv_bfloat16*       out1 = out + off + pipe_macro;
                const bool is_last   = (p + 1 == num_pairs);

                if (p > 0) rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u);
                rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in0, q_el, 0u, 1);
                if (p > 0) rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u);
                rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in1, q_el, 1u, 1);
                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual_rail);
                rdma_pipe_reduce_post_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, in0, out0, q_el, 0u, 2u, 1);
                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u, dual_rail);
                rdma_pipe_reduce_post_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, in1, out1, q_el, 1u, 3u, is_last ? 0 : 1);
                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 2u, dual_rail);
                rdma_pipe_unpack_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, out0, q_el, 2u, -1);
                if (is_last) {
                    rdma_pipe_post_ag_only_kernel<<<1, 32, 0, stream>>>(ch, q_bytes, 3u);
                }
                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 3u, dual_rail);
                rdma_pipe_unpack_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, out1, q_el, 3u, 3);
                train.pairs_done(p + 1); // [AF:AR_TRAIN]
                if (split_event != nullptr && split_after_pairs > 0 && (p + 1 == split_after_pairs)) {
                    cudaEventRecord(split_event, stream);
                    recorded_split = true;
                }
                off += 2ULL * pipe_macro;
            }
        }
    }

    // Non-spinning 1-warp-gate tail macro-chunks (e.g. 4 MiB remainder of 12 MiB moe_latent_o!)
    bool prev_pipe_used = (off > 0);
    while (count - off >= 262144) {
        size_t rem = count - off;
        size_t max_macro = max_q_elems * world_u;
        size_t macro = (rem > max_macro) ? max_macro : ((rem / align_macro) * align_macro);
        if (macro == 0) break;
        uint32_t q_elems = static_cast<uint32_t>(macro / world_u);
        uint32_t q_bytes = q_elems * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        int dual_rail = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        if (prev_pipe_used && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u);
            prev_pipe_used = false;
        }
        rdma_pipe_pack_rs_nospin_kernel<<<32, 256, 0, stream>>>(ch, in + off, q_elems, 0u, 0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual_rail);
        rdma_pipe_reduce_post_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, in + off, out + off, q_elems, 0u, 1u, 1);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u, dual_rail);
        rdma_pipe_unpack_ag_nospin_kernel<<<32, 256, 0, stream>>>(ch, out + off, q_elems, 1u, 1);
        off += macro;
    }
    if (off < count) {
        launch_rdma_allreduce_bf16(ch, in + off, out + off, count - off, stream);
    }
    if (split_event != nullptr && !recorded_split) {
        cudaEventRecord(split_event, stream);
    }
    record_early(); // paths without a pair loop: everything is already ordered before this point
}

void launch_rdma_allreduce_bf16_rs_ag_wide(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_partial,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_pairs,
    cudaEvent_t split_event,
    __nv_bfloat16* out1_owned,
    int train_pairs, cudaEvent_t* train_evs, int n_train,
    bool owned_wide)
{
    RdmaUse use(ch, "allreduce_bf16_rs_ag_wide", stream); // [AF:RDMA_ORDER] [/AF]
    if (T <= 0) {
        if (split_event != nullptr) cudaEventRecord(split_event, stream);
        for (int i = 0; train_evs != nullptr && i < n_train; ++i) cudaEventRecord(train_evs[i], stream);   // [AF:SEQ_PART]
        return;
    }
    const bool do_read2 = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    const SeqPart sp(T, rdma_seq_world(ch));              // [AF:SEQ_PART]
    const int macro         = sp.macro;         // rows per macro, 128 owned rows per rank
    const int n_full_macros = sp.n_full;
    const int n_pairs       = n_full_macros / 2;
    const bool has_odd      = (n_full_macros & 1) != 0;
    const int q_tail        = sp.q_tail;
    // Train event i fires as soon as rows [0, min(T, (i + 1) * train_pairs * 2 * macro)) of every output are complete.
    int train_idx = 0;
    auto mark_train = [&](int rows_done, bool all) {
        if (train_evs == nullptr || train_pairs <= 0) return;
        while (train_idx < n_train && (all || (train_idx + 1) * train_pairs * 2 * macro <= rows_done)) {
            cudaEventRecord(train_evs[train_idx++], stream);
        }
    };                                          // [/AF]

    const bool vec4_wide = use_rdma_wide_vec4(D);
    auto launch_reduce_wide = [&](int row_base, int owned_base, int q_rows,
                                  uint32_t rs_off, uint32_t ag_off, int post_ag_now) {
        auto dispatch = [&](auto own_tag) {
            constexpr bool OW = decltype(own_tag)::value;
            if (vec4_wide) {
                if (do_read2) {
                    rdma_pipe_reduce_wide_post_ag_vec4_kernel<true, OW><<<q_rows, 256, 0, stream>>>(
                        ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_normed,
                        read2_logit, norm2_weight, out2_owned,
                        row_base, owned_base, q_rows, T, D, num_streams, eps,
                        rs_off, ag_off, post_ag_now, out1_owned);
                } else {
                    rdma_pipe_reduce_wide_post_ag_vec4_kernel<false, OW><<<q_rows, 256, 0, stream>>>(
                        ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_normed,
                        nullptr, nullptr, nullptr,
                        row_base, owned_base, q_rows, T, D, num_streams, eps,
                        rs_off, ag_off, post_ag_now, out1_owned);
                }
                return;
            }
            if (do_read2) {
                rdma_pipe_reduce_wide_post_ag_kernel<true, OW><<<q_rows, 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_normed,
                    read2_logit, norm2_weight, out2_owned,
                    row_base, owned_base, q_rows, T, D, num_streams, eps,
                    rs_off, ag_off, post_ag_now, out1_owned);
            } else {
                rdma_pipe_reduce_wide_post_ag_kernel<false, OW><<<q_rows, 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_normed,
                    nullptr, nullptr, nullptr,
                    row_base, owned_base, q_rows, T, D, num_streams, eps,
                    rs_off, ag_off, post_ag_now, out1_owned);
            }
        };
        if (owned_wide) dispatch(std::true_type{});
        else            dispatch(std::false_type{});
    };

    bool recorded_split = false;
    int row_off   = 0;
    int owned_off = 0;

    // Phase 1: Continuous sliding-window 2-in-flight pairs of 512-row macros (128 owned rows/macro)
    if (n_pairs > 0) {
        const uint32_t q_bytes = 128u * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const int dual_rail    = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;

        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, 0,   128, T, D, 0u, 1);
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, macro, 128, T, D, 1u, 1);

        for (int p = 0; p < n_pairs; ++p) {
            const uint32_t boff = static_cast<uint32_t>(p * 4);
            const bool is_last  = (p + 1 == n_pairs);
            const int r0 = p * 2 * macro;
            const int r1 = r0 + macro;
            const int o0 = p * 256;
            const int o1 = o0 + 128;

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 0u, dual_rail);
            launch_reduce_wide(r0, o0, 128, boff + 0u, boff + 2u, 1);

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 1u, dual_rail);
            launch_reduce_wide(r1, o1, 128, boff + 1u, boff + 3u, is_last ? 0 : 1);

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 2u, dual_rail);
            rdma_pipe_unpack_ag_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, out1_normed, r0, 128, T, D, boff + 2u, -1);

            if (!is_last) {
                const int nxt_r0 = r0 + 2 * macro;
                rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 4u);
                rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, nxt_r0, 128, T, D, boff + 4u, 1);
            } else {
                // Final-pair epilogue barrier: post final AG1 only after UNPACK_AG0 completes!
                rdma_pipe_post_ag_only_kernel<<<1, 32, 0, stream>>>(ch, q_bytes, boff + 3u);
            }

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 3u, dual_rail);
            rdma_pipe_unpack_ag_rows_nospin_kernel<<<32, 256, 0, stream>>>(
                ch, out1_normed, r1, 128, T, D, boff + 3u, is_last ? static_cast<int>(boff + 3u) : -1);

            if (split_event != nullptr && split_after_pairs > 0 && (static_cast<size_t>(p + 1) == split_after_pairs)) {
                cudaEventRecord(split_event, stream);
                recorded_split = true;
            }
            mark_train(r1 + macro, false);   // [AF:SEQ_PART]
            if (!is_last) {
                const int nxt_r1 = r0 + 3 * macro;
                rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 5u);
                rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, nxt_r1, 128, T, D, boff + 5u, 1);
            }
        }
        row_off   = n_pairs * 2 * macro;
        owned_off = n_pairs * 256;
    }

    // Phase 2: Optional single odd 512-row macro (128 owned rows)
    uint64_t prev_tx_delta = (n_pairs > 0) ? 4ULL : 0ULL;
    if (has_odd) {
        const uint32_t q_bytes = 128u * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const int dual_rail    = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        if (prev_tx_delta > 0ULL && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_delta_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, prev_tx_delta);
        }
        const int sig_tx = (q_tail > 0) ? 1 : 0;
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, row_off, 128, T, D, 0u, sig_tx);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual_rail);
        launch_reduce_wide(row_off, owned_off, 128, 0u, 1u, 1);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u, dual_rail);
        rdma_pipe_unpack_ag_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, out1_normed, row_off, 128, T, D, 1u, 1);
        row_off   += macro;
        owned_off += 128;
        mark_train(row_off, false);   // [AF:SEQ_PART]
        prev_tx_delta = (q_tail > 0) ? 2ULL : 0ULL;
    }

    // Phase 3: Optional variable-quarter tail macro (q_tail = ceil((T % 512) / 4) <= 128 rows, max 3 dummy rows)
    if (q_tail > 0) {
        const uint32_t q_bytes = static_cast<uint32_t>(q_tail) * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const int dual_rail    = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        if (prev_tx_delta > 0ULL && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_delta_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, prev_tx_delta);
        }
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, row_off, q_tail, T, D, 0u, 0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual_rail);
        launch_reduce_wide(row_off, owned_off, q_tail, 0u, 1u, 1);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u, dual_rail);
        rdma_pipe_unpack_ag_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, out1_normed, row_off, q_tail, T, D, 1u, 1);
    }

    if (split_event != nullptr && !recorded_split) {
        cudaEventRecord(split_event, stream);
    }
    mark_train(T, true);   // [AF:SEQ_PART]
}

void launch_rdma_allreduce_bf16_rs_ag_wide_a8(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_partial,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    const uint32_t* sign_in_a8,
    uint32_t* out1_aq,
    float* out1_asc,
    float* out1_asum,
    __nv_bfloat16* out1_bf16_owned,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_pairs,
    cudaEvent_t split_event,
    int train_pairs, cudaEvent_t* train_evs, int n_train,
    bool owned_wide)
{
    RdmaUse use(ch, "allreduce_bf16_rs_ag_wide_a8", stream); // [AF:RDMA_ORDER] [/AF]
    if (T <= 0) {
        if (split_event != nullptr) cudaEventRecord(split_event, stream);
        for (int i = 0; train_evs != nullptr && i < n_train; ++i) cudaEventRecord(train_evs[i], stream);   // [AF:SEQ_PART]
        return;
    }
    const bool do_read2     = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    const SeqPart sp(T, rdma_seq_world(ch));              // [AF:SEQ_PART]
    const int macro         = sp.macro;         // rows per macro, 128 owned rows per rank
    const int n_full_macros = sp.n_full;
    const int n_pairs       = n_full_macros / 2;
    const bool has_odd      = (n_full_macros & 1) != 0;
    const int q_tail        = sp.q_tail;
    // Train event i fires as soon as rows [0, min(T, (i + 1) * train_pairs * 2 * macro)) of every output are complete.
    int train_idx = 0;
    auto mark_train = [&](int rows_done, bool all) {
        if (train_evs == nullptr || train_pairs <= 0) return;
        while (train_idx < n_train && (all || (train_idx + 1) * train_pairs * 2 * macro <= rows_done)) {
            cudaEventRecord(train_evs[train_idx++], stream);
        }
    };                                          // [/AF]
    const size_t a8_row_b   = static_cast<size_t>(D) + static_cast<size_t>(D >> 7) * sizeof(float) + 16ULL;

    const bool vec4_wide = use_rdma_wide_vec4(D);
    const bool sum16 = vec4_wide && ch.world == 2 && num_streams == 3 && af(AF_A8_SUM16); // [AF:AF_A8_SUM16] [/AF]
    auto launch_reduce_wide_a8 = [&](int row_base, int owned_base, int q_rows,
                                     uint32_t rs_off, uint32_t ag_off, int post_ag_now) {
        auto dispatch = [&](auto own_tag) {
            constexpr bool OW = decltype(own_tag)::value;
            if (vec4_wide) {
                // [AF:AF_A8_SUM16] One dispatch for paired macros, an odd macro and the final partial macro.
                auto launch = [&](auto read_tag, auto sum_tag) {
                    constexpr bool two = decltype(read_tag)::value, fast = decltype(sum_tag)::value;
                    rdma_pipe_reduce_wide_post_ag_a8_vec4_kernel<two, fast, OW><<<q_rows, 256, 0, stream>>>(
                        ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, sign_in_a8, out1_aq, out1_asc, out1_asum, out1_bf16_owned,
                        two ? read2_logit : nullptr, two ? norm2_weight : nullptr, two ? out2_owned : nullptr,
                        row_base, owned_base, q_rows, T, D, num_streams, eps,
                        rs_off, ag_off, post_ag_now);
                };
                if (do_read2) {
                    if (sum16) launch(std::true_type{}, std::true_type{});
                    else       launch(std::true_type{}, std::false_type{});
                } else {
                    if (sum16) launch(std::false_type{}, std::true_type{});
                    else       launch(std::false_type{}, std::false_type{});
                }
                // [/AF]
                return;
            }
            if (do_read2) {
                rdma_pipe_reduce_wide_post_ag_a8_kernel<true, OW><<<q_rows, 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, sign_in_a8, out1_aq, out1_asc, out1_asum, out1_bf16_owned,
                    read2_logit, norm2_weight, out2_owned,
                    row_base, owned_base, q_rows, T, D, num_streams, eps,
                    rs_off, ag_off, post_ag_now);
            } else {
                rdma_pipe_reduce_wide_post_ag_a8_kernel<false, OW><<<q_rows, 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, sign_in_a8, out1_aq, out1_asc, out1_asum, out1_bf16_owned,
                    nullptr, nullptr, nullptr,
                    row_base, owned_base, q_rows, T, D, num_streams, eps,
                    rs_off, ag_off, post_ag_now);
            }
        };
        if (owned_wide) dispatch(std::true_type{});
        else            dispatch(std::false_type{});
    };

    bool recorded_split = false;
    int row_off = 0, owned_off = 0;

    if (n_pairs > 0) {
        const uint32_t rs_bytes = 128u * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const uint32_t ag_bytes = static_cast<uint32_t>(128ULL * a8_row_b);
        const int dual_rail_rs  = (ch.num_rails >= 2 && rs_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        const int dual_rail_ag  = (ch.num_rails >= 2 && ag_bytes >= ch.dual_rail_bytes) ? 1 : 0;

        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, 0,   128, T, D, 0u, 1);
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, macro, 128, T, D, 1u, 1);

        for (int p = 0; p < n_pairs; ++p) {
            const uint32_t boff = static_cast<uint32_t>(p * 4);
            const bool is_last  = (p + 1 == n_pairs);
            const int r0 = p * 2 * macro, r1 = r0 + macro;
            const int o0 = p * 256,  o1 = o0 + 128;

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 0u, dual_rail_rs);
            launch_reduce_wide_a8(r0, o0, 128, boff + 0u, boff + 2u, 1);

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 1u, dual_rail_rs);
            launch_reduce_wide_a8(r1, o1, 128, boff + 1u, boff + 3u, is_last ? 0 : 1);

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 2u, dual_rail_ag);
            rdma_pipe_unpack_ag_a8_rows_nospin_kernel<<<32, 256, 0, stream>>>(
                ch, out1_aq, out1_asc, out1_asum, r0, 128, T, D, boff + 2u, -1);

            if (!is_last) {
                rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 4u);
                rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, r0 + 2 * macro, 128, T, D, boff + 4u, 1);
            } else {
                rdma_pipe_post_ag_only_kernel<<<1, 32, 0, stream>>>(ch, ag_bytes, boff + 3u);
            }

            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 3u, dual_rail_ag);
            rdma_pipe_unpack_ag_a8_rows_nospin_kernel<<<32, 256, 0, stream>>>(
                ch, out1_aq, out1_asc, out1_asum, r1, 128, T, D, boff + 3u, is_last ? static_cast<int>(boff + 3u) : -1);

            if (split_event != nullptr && split_after_pairs > 0 && (static_cast<size_t>(p + 1) == split_after_pairs)) {
                cudaEventRecord(split_event, stream);
                recorded_split = true;
            }
            mark_train(r1 + macro, false);   // [AF:SEQ_PART]
            if (!is_last) {
                rdma_pipe_wait_tx_1warp_kernel<<<1, 32, 0, stream>>>(ch, boff + 5u);
                rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, r0 + 3 * macro, 128, T, D, boff + 5u, 1);
            }
        }
        row_off   = n_pairs * 2 * macro;
        owned_off = n_pairs * 256;
    }

    uint64_t prev_tx_delta = (n_pairs > 0) ? 4ULL : 0ULL;
    if (has_odd) {
        const uint32_t rs_bytes = 128u * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const uint32_t ag_bytes = static_cast<uint32_t>(128ULL * a8_row_b);
        const int dual_rail_rs  = (ch.num_rails >= 2 && rs_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        const int dual_rail_ag  = (ch.num_rails >= 2 && ag_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        if (prev_tx_delta > 0ULL && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_delta_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, prev_tx_delta);
        }
        const int sig_tx = (q_tail > 0) ? 1 : 0;
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, row_off, 128, T, D, 0u, sig_tx);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual_rail_rs);
        launch_reduce_wide_a8(row_off, owned_off, 128, 0u, 1u, 1);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u, dual_rail_ag);
        rdma_pipe_unpack_ag_a8_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, out1_aq, out1_asc, out1_asum, row_off, 128, T, D, 1u, 1);
        row_off   += macro;
        owned_off += 128;
        mark_train(row_off, false);   // [AF:SEQ_PART]
        prev_tx_delta = (q_tail > 0) ? 2ULL : 0ULL;
    }

    // Separate dual_rail_rs and dual_rail_ag fixes Landmine #1 (deadlock for T % 512 in [9..20])!
    if (q_tail > 0) {
        const uint32_t rs_bytes = static_cast<uint32_t>(q_tail) * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        const uint32_t ag_bytes = static_cast<uint32_t>(static_cast<size_t>(q_tail) * a8_row_b);
        const int dual_rail_rs  = (ch.num_rails >= 2 && rs_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        const int dual_rail_ag  = (ch.num_rails >= 2 && ag_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        if (prev_tx_delta > 0ULL && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_delta_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, prev_tx_delta);
        }
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, in_partial, row_off, q_tail, T, D, 0u, 0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual_rail_rs);
        launch_reduce_wide_a8(row_off, owned_off, q_tail, 0u, 1u, 1);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 1u, dual_rail_ag);
        rdma_pipe_unpack_ag_a8_rows_nospin_kernel<<<32, 256, 0, stream>>>(ch, out1_aq, out1_asc, out1_asum, row_off, q_tail, T, D, 1u, 1);
    }

    if (split_event != nullptr && !recorded_split) {
        cudaEventRecord(split_event, stream);
    }
    mark_train(T, true);   // [AF:SEQ_PART]
}

// [AF:AF_OWNER_FFN] One macro of the A8 reduction above for callers that place the owned rows themselves. `own` holds this
// rank's partial with its first owned row in front. The A8 rows go to row a8_row of the output set, everything else as above.
namespace {
template <class P> P* rows_before(P* p, int64_t rows, int64_t per_row) {   // the kernel adds the global row, which may lie past `rows`
    return p == nullptr ? nullptr : reinterpret_cast<P*>(reinterpret_cast<uintptr_t>(p) - static_cast<uintptr_t>(rows * per_row * static_cast<int64_t>(sizeof(P))));
}

struct ReduceWideA8 {
    __nv_bfloat16* wide; const __nv_bfloat16 *write, *retention; float max_forget;
    const __nv_bfloat16 *read1, *norm1; const uint32_t* sign_in; uint32_t* aq; float *asc, *asum; __nv_bfloat16* out1;
    const __nv_bfloat16 *read2, *norm2; __nv_bfloat16* out2;
    int T, D, S; float eps; cudaStream_t stream;
    bool owned_wide = false;

    void operator()(const RdmaDevChannel& ch, const __nv_bfloat16* own, int a8_row, int row_base, int own_base, int q_rows, uint32_t off, int post) const {
        const int first = row_base + ch.rank * q_rows;   // global row of the first owned row
        const __nv_bfloat16* in = rows_before(own, first, D);
        uint32_t* q  = rows_before(aq, first - a8_row, D >> 2);
        float*    sc = rows_before(asc, first - a8_row, D >> 7);
        float*    su = rows_before(asum, first - a8_row, 1);
        const bool vec4 = use_rdma_wide_vec4(D), sum16 = vec4 && ch.world == 2 && S == 3 && af(AF_A8_SUM16);
        auto launch = [&](auto read_tag, auto vec_tag, auto sum_tag, auto own_tag) {
            constexpr bool two = decltype(read_tag)::value, OW = decltype(own_tag)::value;
            const __nv_bfloat16 *r2 = two ? read2 : nullptr, *n2 = two ? norm2 : nullptr;
            __nv_bfloat16* o2 = two ? out2 : nullptr;
            if constexpr (decltype(vec_tag)::value) {
                rdma_pipe_reduce_wide_post_ag_a8_vec4_kernel<two, decltype(sum_tag)::value, OW><<<q_rows, 256, 0, stream>>>(
                    ch, wide, in, write, retention, max_forget, read1, norm1, sign_in, q, sc, su, out1, r2, n2, o2,
                    row_base, own_base, q_rows, T, D, S, eps, off, off, post);
            } else {
                rdma_pipe_reduce_wide_post_ag_a8_kernel<two, OW><<<q_rows, 256, 0, stream>>>(
                    ch, wide, in, write, retention, max_forget, read1, norm1, sign_in, q, sc, su, out1, r2, n2, o2,
                    row_base, own_base, q_rows, T, D, S, eps, off, off, post);
            }
        };
        auto pick_own = [&](auto read_tag, auto vec_tag, auto sum_tag) {
            if (owned_wide) launch(read_tag, vec_tag, sum_tag, std::true_type{});
            else            launch(read_tag, vec_tag, sum_tag, std::false_type{});
        };
        auto pick = [&](auto read_tag) {
            if (!vec4)      pick_own(read_tag, std::false_type{}, std::false_type{});
            else if (sum16) pick_own(read_tag, std::true_type{}, std::true_type{});
            else            pick_own(read_tag, std::true_type{}, std::false_type{});
        };
        if (read2 != nullptr && norm2 != nullptr && out2 != nullptr) pick(std::true_type{});
        else                                                        pick(std::false_type{});
    }
};
} // namespace
// [/AF]

void launch_rdma_allgather_decay_beta(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* db_owned,
    __nv_bfloat16* db_out,
    int T, int db_local,
    cudaStream_t stream)
{
    if (T <= 0 || db_local <= 0) return;
    RdmaUse use(ch, "allgather_decay_beta", stream); // [AF:RDMA_ORDER] [/AF]
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_full_macros  = sp.n_full;
    const int q_tail         = sp.q_tail;
    const int n_owned_padded = sp.n_owned;   // [/AF]
    if (n_owned_padded <= 0) return;

    const size_t row_bytes = static_cast<size_t>(ch.world) * static_cast<size_t>(db_local) * sizeof(__nv_bfloat16);
    int max_chunk_rows = static_cast<int>(static_cast<size_t>(ch.cap) / row_bytes);
    if (max_chunk_rows < 1) max_chunk_rows = 1;

    const SeqChunks ck(n_owned_padded, max_chunk_rows);   // [AF:SEQ_PART] no fixed-size chunk table
    const int n_chunks = ck.count();
    auto c_dual = [&](int c) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(ck.rows(c)) * row_bytes);
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };   // [/AF]

    auto do_pack = [&](int c) {
        int grid = std::min(32, std::max(1, (ck.rows(c) + 15) / 16));
        rdma_decay_beta_ag_pack_kernel<<<grid, 256, 0, stream>>>(
            ch, db_owned, db_out, ck.base(c), ck.rows(c), T, db_local, n_full_macros, q_tail, static_cast<uint32_t>(c));
    };
    auto do_unpack = [&](int c, int fin) {
        int grid = std::min(32, std::max(1, (ck.rows(c) + 15) / 16));
        rdma_decay_beta_ag_unpack_kernel<<<grid, 256, 0, stream>>>(
            ch, db_out, ck.base(c), ck.rows(c), T, db_local, n_full_macros, q_tail, static_cast<uint32_t>(c), fin);
    };

    if (n_chunks == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, c_dual(0));
        do_unpack(0, 0);
    } else {
        int pre_end = std::min(2, n_chunks - 1);
        for (int c = 0; c < pre_end; ++c) do_pack(c);
        for (int c = 0; c < n_chunks; ++c) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), c_dual(c));
            do_unpack(c, (c == n_chunks - 1) ? c : -1);
            if (c + 2 < n_chunks - 1) {
                do_pack(c + 2);
            } else if (c == n_chunks - 2) {
                do_pack(n_chunks - 1);
            }
        }
    }
}

void launch_rdma_reducescatter_bf16_rows(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in_full,
    __nv_bfloat16* out_owned,
    int T, int L,
    cudaStream_t stream)
{
    if (T <= 0 || L <= 0) return;
    RdmaUse use(ch, "reducescatter_bf16_rows", stream); // [AF:RDMA_ORDER] [/AF]
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_full_macros  = sp.n_full;
    const int q_tail         = sp.q_tail;
    const int n_owned_padded = sp.n_owned;   // [/AF]
    if (n_owned_padded <= 0) return;

    const size_t row_bytes = static_cast<size_t>(L) * sizeof(__nv_bfloat16);
    int max_chunk_rows = static_cast<int>(static_cast<size_t>(ch.cap) / row_bytes);
    if (max_chunk_rows > 512) max_chunk_rows = 512;

    const SeqChunks ck(n_owned_padded, max_chunk_rows);   // [AF:SEQ_PART] no fixed-size chunk table
    const int n_chunks = ck.count();
    auto c_dual = [&](int c) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(ck.rows(c)) * row_bytes);
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };   // [/AF]

    auto do_pack = [&](int c) {
        if (c >= 2 && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_delta_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), 2ULL);
        }
        rdma_rs_rows_pack_kernel<<<32, 256, 0, stream>>>(
            ch, in_full, ck.base(c), ck.rows(c), T, L, n_full_macros, q_tail, static_cast<uint32_t>(c), 1);
    };
    auto do_reduce = [&](int c) {
        rdma_rs_rows_reduce_kernel<<<32, 256, 0, stream>>>(
            ch, in_full, out_owned, ck.base(c), ck.rows(c), T, L, n_full_macros, q_tail, static_cast<uint32_t>(c));
    };

    if (n_chunks == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, c_dual(0));
        do_reduce(0);
        rdma_pipe_wait_tx_and_finish_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, 0);
    } else {
        // Provably race-free 2-in-flight RS-only sliding window + pre-final-chunk barrier + TX bank drain!
        int pre_end = std::min(2, n_chunks - 1);
        for (int c = 0; c < pre_end; ++c) do_pack(c);
        for (int c = 0; c < n_chunks; ++c) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), c_dual(c));
            do_reduce(c);
            if (c + 2 < n_chunks - 1) {
                do_pack(c + 2);
            } else if (c == n_chunks - 2) {
                do_pack(n_chunks - 1);
            }
        }
        rdma_pipe_wait_tx_and_finish_1warp_kernel<<<1, 32, 0, stream>>>(
            ch, static_cast<uint32_t>(n_chunks - 1), (n_chunks >= 2) ? 1 : 0);
    }
}

void launch_rdma_reducescatter_bf16_wide_owned(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_partial,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_owned,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int stripe_step_macros, cudaEvent_t* stripe_events, int max_stripe_events, // [AF:AF_QP_SMQA] [/AF]
    const RdmaA8Owned* a8, // [AF:AF_OWNER_FFN] [/AF]
    bool owned_wide) // [AF:AF_ARENA_SEQ_SLIM] [/AF]
{
    if (T <= 0) return;
    RdmaUse use(ch, "reducescatter_bf16_wide_owned", stream); // [AF:RDMA_ORDER] [/AF]
    const bool do_read1     = (read1_logit != nullptr && norm1_weight != nullptr && out1_owned != nullptr);
    const bool do_read2     = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_macros      = sp.n_macros();   // [/AF]
    if (n_macros <= 0) return;

    auto m_row_base = [&](int m) { return sp.row_base(m); };
    auto m_own_base = [&](int m) { return sp.own_base(m); };
    auto m_q_rows   = [&](int m) { return sp.q_rows(m); };
    auto m_dual     = [&](int m) {
        uint32_t nb = static_cast<uint32_t>(m_q_rows(m)) * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };

    auto do_pack = [&](int m) {
        if (m >= 2 && ch.rs_tx_done[0] != nullptr) {
            rdma_pipe_wait_tx_delta_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(m), 2ULL);
        }
        rdma_pipe_pack_rs_rows_nospin_kernel<<<32, 256, 0, stream>>>(
            ch, in_partial, m_row_base(m), m_q_rows(m), T, D, static_cast<uint32_t>(m), 1);
    };
    const bool vec4_wide = use_rdma_wide_vec4(D);
    // [AF:AF_OWNER_FFN] The reduction that also prepares an A8 all-gather, without the all-gather. It still fills this rank's send
    // buffer of the slot. Nobody reads that: the peer's message m arrived, so the peer is done with everything sent before.
    auto reduce_a8 = [&](int m) {
        const ReduceWideA8 reduce{wide_streams, write_logit, retention_logit, max_forget, read1_logit, norm1_weight, a8->sign_in, a8->aq, a8->asc, a8->asum,
                                  out1_owned, read2_logit, norm2_weight, out2_owned, T, D, num_streams, eps, stream, owned_wide};
        const int first = m_row_base(m) + ch.rank * m_q_rows(m);
        reduce(ch, in_partial + static_cast<size_t>(first) * D, OwnerFfn::a8_row(m, a8->unit_rows, a8->n_units),
               m_row_base(m), m_own_base(m), m_q_rows(m), static_cast<uint32_t>(m), 0);
    };   // [/AF]
    auto do_reduce = [&](int m) {
        if (a8 != nullptr) return reduce_a8(m);   // [AF:AF_OWNER_FFN] [/AF]
        auto dispatch = [&](auto own_tag) {
            constexpr bool OW = decltype(own_tag)::value;
            if (vec4_wide) {
                if (do_read1 && do_read2) {
                    rdma_rs_wide_owned_reduce_vec4_kernel<true, true, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_owned, read2_logit, norm2_weight, out2_owned,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                } else if (do_read1) {
                    rdma_rs_wide_owned_reduce_vec4_kernel<true, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_owned, nullptr, nullptr, nullptr,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                } else {
                    rdma_rs_wide_owned_reduce_vec4_kernel<false, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                }
                return;
            }
            if (do_read1 && do_read2) {
                rdma_rs_wide_owned_reduce_kernel<true, true, OW><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_owned, read2_logit, norm2_weight, out2_owned,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            } else if (do_read1) {
                rdma_rs_wide_owned_reduce_kernel<true, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_owned, nullptr, nullptr, nullptr,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            } else {
                rdma_rs_wide_owned_reduce_kernel<false, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            }
        };
        if (owned_wide) dispatch(std::true_type{});
        else            dispatch(std::false_type{});
    };

    if (n_macros == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, m_dual(0));
        do_reduce(0);
        rdma_pipe_wait_tx_and_finish_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, 0);
    } else {
        int pre_end = std::min(2, n_macros - 1);
        for (int m = 0; m < pre_end; ++m) do_pack(m);
        for (int m = 0; m < n_macros; ++m) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(m), m_dual(m));
            do_reduce(m);
            // [AF:AF_QP_SMQA] An owner projection can start here. The caller records the last
            // stripe separately after the collective has closed, including any folded tail.
            if (stripe_events && stripe_step_macros > 0 && (m + 1) % stripe_step_macros == 0) {
                const int i = (m + 1) / stripe_step_macros - 1;
                if (i < max_stripe_events) cudaEventRecord(stripe_events[i], stream);
            }
            // [/AF]
            if (m + 2 < n_macros - 1) {
                do_pack(m + 2);
            } else if (m == n_macros - 2) {
                do_pack(n_macros - 1);
            }
        }
        rdma_pipe_wait_tx_and_finish_1warp_kernel<<<1, 32, 0, stream>>>(
            ch, static_cast<uint32_t>(n_macros - 1), 1);
    }
}

void launch_rdma_smqa_kv_idx_allgather(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* qkv_owned,
    int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* idx_k_norm_owned,
    uint8_t* kv_cache,
    uint8_t* idx_cache,
    const uint32_t* page_table,
    int T, int start_pos,
    cudaStream_t stream)
{
    // [AF:AF_QP_SMQA] Keep the original shared page table interface.
    launch_rdma_smqa_kv_idx_allgather(ch, qkv_owned, qkv_stride, kv_col_offset, idx_k_norm_owned,
                                     kv_cache, idx_cache, page_table, page_table, T, start_pos, stream);
}

void launch_rdma_smqa_kv_idx_allgather(
    const RdmaDevChannel& ch, const __nv_bfloat16* qkv_owned, int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* idx_k_norm_owned, uint8_t* kv_cache, uint8_t* idx_cache,
    const uint32_t* page_table, const uint32_t* idx_page_table, int T, int start_pos, cudaStream_t stream)
{
    // [/AF]
    if (T <= 0) return;
    RdmaUse use(ch, "smqa_kv_idx_allgather", stream); // [AF:RDMA_ORDER] [/AF]
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_full_macros  = sp.n_full;
    const int q_tail         = sp.q_tail;
    const int n_owned_padded = sp.n_owned;   // [/AF]
    if (n_owned_padded <= 0) return;

    int max_chunk_rows = static_cast<int>(static_cast<size_t>(ch.cap) / SMQA_KVIDX_PACK_BYTES);
    if (max_chunk_rows < 1) max_chunk_rows = 1;

    const SeqChunks ck(n_owned_padded, max_chunk_rows);   // [AF:SEQ_PART] no fixed-size chunk table
    const int n_chunks = ck.count();
    auto c_dual = [&](int c) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(ck.rows(c)) * SMQA_KVIDX_PACK_BYTES);
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };   // [/AF]

    auto do_pack = [&](int c) {
        int grid = std::min(ck.rows(c), 128);
        rdma_smqa_kv_idx_ag_pack_kernel<<<grid, 160, 0, stream>>>(
            ch, qkv_owned, qkv_stride, kv_col_offset, idx_k_norm_owned,
            kv_cache, idx_cache, page_table, idx_page_table, // [AF:AF_QP_SMQA] [/AF]
            ck.base(c), ck.rows(c), T, start_pos, n_full_macros, q_tail, static_cast<uint32_t>(c));
    };
    auto do_unpack = [&](int c, int fin) {
        int grid = std::min(64, std::max(1, (ck.rows(c) + 7) / 8));
        rdma_smqa_kv_idx_ag_unpack_kernel<<<grid, 256, 0, stream>>>(
            ch, kv_cache, idx_cache, page_table, idx_page_table, // [AF:AF_QP_SMQA] [/AF]
            ck.base(c), ck.rows(c), T, start_pos, n_full_macros, q_tail, static_cast<uint32_t>(c), fin);
    };

    if (n_chunks == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, c_dual(0));
        do_unpack(0, 0);
    } else {
        int pre_end = std::min(2, n_chunks - 1);
        for (int c = 0; c < pre_end; ++c) do_pack(c);
        for (int c = 0; c < n_chunks; ++c) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), c_dual(c));
            do_unpack(c, (c == n_chunks - 1) ? c : -1);
            if (c + 2 < n_chunks - 1) {
                do_pack(c + 2);
            } else if (c == n_chunks - 2) {
                do_pack(n_chunks - 1);
            }
        }
    }
}

void launch_rdma_smqa_kv_idx_allgather_contiguous(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* qkv_owned,
    int qkv_stride, int kv_col_offset,
    const __nv_bfloat16* idx_k_norm_owned,
    uint8_t* kv_cache,
    uint8_t* idx_cache,
    const uint32_t* page_table,
    int q_slice_rows, int q_tail,
    int T_eff, int start_pos_eff,
    cudaStream_t stream, bool owner_only) // [AF:AF_KV_MTP_WRITES] [/AF]
{
    if (q_slice_rows <= 0 || T_eff <= 0) return;
    RdmaUse use(ch, "smqa_kv_idx_allgather_contiguous", stream); // [AF:RDMA_ORDER] [/AF]
    const int n_full_macros = 0;

    int max_chunk_rows = static_cast<int>(static_cast<size_t>(ch.cap) / SMQA_KVIDX_PACK_BYTES);
    if (max_chunk_rows < 1) max_chunk_rows = 1;

    const SeqChunks ck(q_slice_rows, max_chunk_rows);   // [AF:SEQ_PART] no fixed-size chunk table
    const int n_chunks = ck.count();
    auto c_dual = [&](int c) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(ck.rows(c)) * SMQA_KVIDX_PACK_BYTES);
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };   // [/AF]

    auto do_pack = [&](int c) {
        int grid = std::min(ck.rows(c), 128);
        auto launch = [&](auto own) { // [AF:AF_KV_MTP_WRITES]
            rdma_smqa_kv_idx_ag_pack_kernel<decltype(own)::value><<<grid, 160, 0, stream>>>(
                ch, qkv_owned, qkv_stride, kv_col_offset, idx_k_norm_owned,
                kv_cache, idx_cache, page_table, page_table, // [AF:AF_QP_SMQA] [/AF]
                ck.base(c), ck.rows(c), T_eff, start_pos_eff, n_full_macros, q_tail, static_cast<uint32_t>(c));
        };
        if (owner_only) launch(std::true_type{});
        else launch(std::false_type{});
        // [/AF]
    };
    auto do_unpack = [&](int c, int fin) {
        int grid = std::min(64, std::max(1, (ck.rows(c) + 7) / 8));
        auto launch = [&](auto own) { // [AF:AF_KV_MTP_WRITES]
            rdma_smqa_kv_idx_ag_unpack_kernel<decltype(own)::value><<<grid, 256, 0, stream>>>(
                ch, kv_cache, idx_cache, page_table, page_table, // [AF:AF_QP_SMQA] [/AF]
                ck.base(c), ck.rows(c), T_eff, start_pos_eff, n_full_macros, q_tail, static_cast<uint32_t>(c), fin);
        };
        if (owner_only) launch(std::true_type{});
        else launch(std::false_type{});
        // [/AF]
    };

    if (n_chunks == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, c_dual(0));
        do_unpack(0, 0);
    } else {
        int pre_end = std::min(2, n_chunks - 1);
        for (int c = 0; c < pre_end; ++c) do_pack(c);
        for (int c = 0; c < n_chunks; ++c) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), c_dual(c));
            do_unpack(c, (c == n_chunks - 1) ? c : -1);
            if (c + 2 < n_chunks - 1) {
                do_pack(c + 2);
            } else if (c == n_chunks - 2) {
                do_pack(n_chunks - 1);
            }
        }
    }
}

void set_rdma_wide_vec4_opt(bool enable) {
    g_rdma_wide_vec4_opt = enable;
}

void launch_wide_write_read1_owned(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_owned,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_owned,
    int T, int D, int num_streams, float eps,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    int world)
{
    const int n_owned_padded = n_full_macros * 128 + q_tail;
    if (T <= 0 || n_owned_padded <= 0) return;
    if (use_rdma_wide_vec4(D)) {
        wide_write_dual_read_owned_vec4_kernel<false><<<n_owned_padded, 256, 0, stream>>>(
            wide_streams, in_owned, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_owned, nullptr, nullptr, nullptr,
            T, D, num_streams, eps, rank, n_full_macros, q_tail, world);
        return;
    }
    wide_write_dual_read_owned_kernel<false><<<n_owned_padded, 256, 0, stream>>>(
        wide_streams, in_owned, write_logit, retention_logit, max_forget,
        read1_logit, norm1_weight, out1_owned, nullptr, nullptr, nullptr,
        T, D, num_streams, eps, rank, n_full_macros, q_tail, world);
}

void launch_wide_write_dual_read_owned(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_owned,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_owned,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int T, int D, int num_streams, float eps,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    int world)
{
    const int n_owned_padded = n_full_macros * 128 + q_tail;
    if (T <= 0 || n_owned_padded <= 0) return;
    const bool do_read2 = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    if (use_rdma_wide_vec4(D)) {
        if (do_read2) {
            wide_write_dual_read_owned_vec4_kernel<true><<<n_owned_padded, 256, 0, stream>>>(
                wide_streams, in_owned, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_owned, read2_logit, norm2_weight, out2_owned,
                T, D, num_streams, eps, rank, n_full_macros, q_tail, world);
        } else {
            wide_write_dual_read_owned_vec4_kernel<false><<<n_owned_padded, 256, 0, stream>>>(
                wide_streams, in_owned, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_owned, nullptr, nullptr, nullptr,
                T, D, num_streams, eps, rank, n_full_macros, q_tail, world);
        }
        return;
    }
    if (do_read2) {
        wide_write_dual_read_owned_kernel<true><<<n_owned_padded, 256, 0, stream>>>(
            wide_streams, in_owned, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_owned, read2_logit, norm2_weight, out2_owned,
            T, D, num_streams, eps, rank, n_full_macros, q_tail, world);
    } else {
        wide_write_dual_read_owned_kernel<false><<<n_owned_padded, 256, 0, stream>>>(
            wide_streams, in_owned, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_owned, nullptr, nullptr, nullptr,
            T, D, num_streams, eps, rank, n_full_macros, q_tail, world);
    }
}

void launch_wide_write_only_owned(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_owned,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    int T, int D, int num_streams,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    const __nv_bfloat16* in_owned_b,
    int world)
{
    const int n_owned_padded = n_full_macros * 128 + q_tail;
    if (T <= 0 || n_owned_padded <= 0) return;
    if (use_rdma_wide_vec4(D)) {
        wide_write_only_owned_vec4_kernel<<<n_owned_padded, 256, 0, stream>>>(
            wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
            T, D, num_streams, rank, n_full_macros, q_tail, world);
        return;
    }
    wide_write_only_owned_kernel<<<n_owned_padded, 256, 0, stream>>>(
        wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
        T, D, num_streams, rank, n_full_macros, q_tail, world);
}

void launch_rdma_gdp_owner_wo_a8_rs(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* gdp_attn_out,
    const __nv_bfloat16* gdp_gate,
    int gate_stride,
    const __nv_bfloat16* o_norm,
    const uint32_t* sign_in_local,
    uint32_t* out_aq_owned,
    float* out_asc_owned,
    float* out_asum_owned,
    int T, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    RdmaUse use(ch, "gdp_owner_wo_a8_rs", stream); // [AF:RDMA_ORDER] [/AF]
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_full_macros  = sp.n_full;
    const int q_tail         = sp.q_tail;
    const int n_owned_padded = sp.n_owned;   // [/AF]
    if (n_owned_padded <= 0) return;

    const size_t q_bytes_sz = static_cast<size_t>(n_owned_padded) * GDP_OWNER_WO_PACK_BYTES;
    if (ch.world != 4 || q_bytes_sz > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: gdp_owner_wo_a8_rs invalid (world=%d T=%d bytes=%zu cap=%u)\n",
                     ch.world, T, q_bytes_sz, ch.cap);
        std::abort();
    }
    const uint32_t q_bytes = static_cast<uint32_t>(q_bytes_sz);
    const int dual = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;
    const int grid = std::min(128, n_owned_padded);

    rdma_gdp_owner_wo_a8_pack_kernel<<<grid, 160, 0, stream>>>(
        ch, gdp_attn_out, gdp_gate, gate_stride, o_norm, sign_in_local,
        T, eps, n_full_macros, q_tail);
    rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual);
    rdma_gdp_owner_wo_a8_unpack_kernel<<<grid, 256, 0, stream>>>(
        ch, out_aq_owned, out_asc_owned, out_asum_owned, n_owned_padded);
    rdma_pipe_wait_tx_and_finish_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, 0);
}

// [AF:AF_GDP_OWNER_WO] TP=2 chunked RDMA_OP_RS for GDP owner-wo (K_loc=1280, 10 WHT-128 blocks, 1328 B/row).
// Inspired by PlusTen-AI/Mistral-5-Flash-TP2 v1.0.34 P4861 gdp_owo (Apache 2.0), keeping separate halves for 0-ULP parity.
static constexpr size_t GDP_OWNER_WO_TP2_PACK_BYTES = 1328ULL; // 1280B int8 + 40B scales + 4B sum + 4B pad (83 x 16B)

__global__ void __launch_bounds__(320) rdma_gdp_owner_wo_a8_pack_tp2_kernel(
    RdmaDevChannel ch,
    const __nv_bfloat16* __restrict__ X,         // [T, 1280]
    const __nv_bfloat16* __restrict__ gate,      // [T, gate_stride]
    int gate_stride,
    const __nv_bfloat16* __restrict__ o_norm,    // [1280]
    const uint32_t* __restrict__ sign_in_local,  // [40]
    uint32_t* __restrict__ out_aq_self,          // [N_owned, 320]
    float* __restrict__ out_asc_self,            // [N_owned, 10]
    float* __restrict__ out_asum_self,           // [N_owned]
    int T, float eps,
    int n_full_macros, int q_tail,
    int own_begin, int chunk_rows)
{
    const uint64_t s = rdma_next_seq(ch);
    const int tx_bank = static_cast<int>(s & 1ULL);
    const uint32_t q_bytes = static_cast<uint32_t>(static_cast<size_t>(chunk_rows) * GDP_OWNER_WO_TP2_PACK_BYTES);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..9 (10 WHT-128 blocks = 1280 K-cols)
    const int lane    = tid & 31;
    const int base    = (warp_id << 7) + (lane << 2);
    const int self_r  = ch.rank;
    const int peer_r  = 1 - self_r;

    uint2 wr = *reinterpret_cast<const uint2*>(o_norm + base);
    float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
    float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
    const uint32_t sw = (sign_in_local != nullptr) ? sign_in_local[(warp_id << 2) + (lane >> 3)] : 0u;
    const bool has_sign = (sign_in_local != nullptr);
    const int sign_bit0 = (lane & 7) << 2;

    __shared__ float s_wsum[10];
    __shared__ uint8_t* s_tx_peer;
    if (tid == 0) s_tx_peer = ch.rs_tx[tx_bank][peer_r];
    __syncthreads();

    for (int ci = static_cast<int>(blockIdx.x); ci < chunk_rows; ci += static_cast<int>(gridDim.x)) {
        const int oi = own_begin + ci;
        #pragma unroll
        for (int dst_r = 0; dst_r < 2; ++dst_r) {
            const int gt = rdma_owned_to_global_row(oi, dst_r, 2, n_full_macros, q_tail);
            const bool to_self = (dst_r == self_r);
            uint8_t* dst_row = to_self ? nullptr : (s_tx_peer + static_cast<size_t>(ci) * GDP_OWNER_WO_TP2_PACK_BYTES);
            if (gt < T) {
                const __nv_bfloat16* xm = X    + static_cast<int64_t>(gt) * 1280;
                const __nv_bfloat16* gm = gate + static_cast<int64_t>(gt) * gate_stride;
                uint2 xr = *reinterpret_cast<const uint2*>(xm + base);
                uint2 gr = *reinterpret_cast<const uint2*>(gm + base);
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr.y));
                float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.x));
                float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr.y));

                float z0 = x01.x * (g01.x / (1.0f + expf(-g01.x)));
                float z1 = x01.y * (g01.y / (1.0f + expf(-g01.y)));
                float z2 = x23.x * (g23.x / (1.0f + expf(-g23.x)));
                float z3 = x23.y * (g23.y / (1.0f + expf(-g23.y)));

                float ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                }
                float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + eps);

                float v0 = __bfloat162float(__float2bfloat16(z0 * inv_rms * w01.x));
                float v1 = __bfloat162float(__float2bfloat16(z1 * inv_rms * w01.y));
                float v2 = __bfloat162float(__float2bfloat16(z2 * inv_rms * w23.x));
                float v3 = __bfloat162float(__float2bfloat16(z3 * inv_rms * w23.y));

                if (has_sign) apply_signs4_rdma(v0, v1, v2, v3, sw, sign_bit0);
                wht128_warp_rdma(v0, v1, v2, v3);
                float sc = 0.0f;
                int32_t bsum = 0;
                uint32_t packed = quant_block128_a8_warp_rdma(v0, v1, v2, v3, sc, bsum);

                if (to_self) {
                    out_aq_self[static_cast<size_t>(oi) * 320ULL + (warp_id << 5) + lane] = packed;
                    if (lane == 0) {
                        out_asc_self[static_cast<size_t>(oi) * 10ULL + warp_id] = sc;
                        s_wsum[warp_id] = sc * static_cast<float>(bsum);
                    }
                    __syncthreads();
                    if (tid == 0) {
                        float tot = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 10; ++b) tot += s_wsum[b];
                        out_asum_self[oi] = tot;
                    }
                    __syncthreads();
                } else {
                    reinterpret_cast<uint32_t*>(dst_row)[(warp_id << 5) + lane] = packed;
                    if (lane == 0) {
                        reinterpret_cast<float*>(dst_row + 1280)[warp_id] = sc;
                        s_wsum[warp_id] = sc * static_cast<float>(bsum);
                    }
                    __syncthreads();
                    if (tid == 0) {
                        float tot = 0.0f;
                        #pragma unroll
                        for (int b = 0; b < 10; ++b) tot += s_wsum[b];
                        *reinterpret_cast<float*>(dst_row + 1320) = tot;
                        *reinterpret_cast<uint32_t*>(dst_row + 1324) = 0u;
                    }
                    __syncthreads();
                }
            } else {
                if (to_self) {
                    out_aq_self[static_cast<size_t>(oi) * 320ULL + tid] = 0u;
                    if (tid < 10) out_asc_self[static_cast<size_t>(oi) * 10ULL + tid] = 0.0f;
                    if (tid == 0) out_asum_self[oi] = 0.0f;
                } else {
                    uint4* dv = reinterpret_cast<uint4*>(dst_row);
                    if (tid < 83) dv[tid] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }

    rdma_post_grid(ch, s, q_bytes, RDMA_OP_RS | RDMA_FLAG_SIGNAL_TX);
}

__global__ void __launch_bounds__(128) rdma_gdp_owner_wo_a8_unpack_tp2_kernel(
    RdmaDevChannel ch,
    uint32_t* __restrict__ out_aq_peer,          // [N_owned, 320]
    float* __restrict__ out_asc_peer,            // [N_owned, 10]
    float* __restrict__ out_asum_peer,           // [N_owned]
    int own_begin, int chunk_rows)
{
    const uint64_t s = rdma_next_seq(ch);
    const int slot   = rdma_slot(s);
    const int peer_r = 1 - ch.rank;
    const int tid    = static_cast<int>(threadIdx.x);

    __shared__ const uint8_t* s_src_peer;
    if (tid == 0) s_src_peer = ch.src[slot][peer_r];
    __syncthreads();

    for (int ci = static_cast<int>(blockIdx.x); ci < chunk_rows; ci += static_cast<int>(gridDim.x)) {
        const int oi = own_begin + ci;
        const uint8_t* src_row = s_src_peer + static_cast<size_t>(ci) * GDP_OWNER_WO_TP2_PACK_BYTES;
        if (tid < 80) {
            uint4 val = rdma_ld_cv16(src_row + static_cast<size_t>(tid) * 16ULL);
            reinterpret_cast<uint4*>(out_aq_peer + static_cast<size_t>(oi) * 320ULL)[tid] = val;
        } else if (tid < 90) {
            const int b = tid - 80;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(src_row + 1280ULL) + b;
            out_asc_peer[static_cast<size_t>(oi) * 10ULL + b] = __uint_as_float(rdma_ld_cv32b(p));
        } else if (tid == 90) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(src_row + 1320ULL);
            out_asum_peer[oi] = __uint_as_float(rdma_ld_cv32b(p));
        }
    }
}

void launch_rdma_gdp_owner_wo_a8_rs_tp2(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* gdp_attn_out,
    const __nv_bfloat16* gdp_gate,
    int gate_stride,
    const __nv_bfloat16* o_norm,
    const uint32_t* sign_in_local,
    uint32_t* out_aq0,
    float* out_asc0,
    float* out_asum0,
    uint32_t* out_aq1,
    float* out_asc1,
    float* out_asum1,
    int T, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    RdmaUse use(ch, "gdp_owner_wo_a8_rs_tp2", stream); // [AF:RDMA_ORDER] [/AF]
    const SeqPart sp(T, SEQ_TRUNK_WORLD);
    const int n_owned = sp.n_owned;
    if (n_owned <= 0) return;
    if (ch.world != 2 || ch.cap < GDP_OWNER_WO_TP2_PACK_BYTES) {
        std::fprintf(stderr, "[rdma] Fatal: gdp_owner_wo_a8_rs_tp2 invalid (world=%d T=%d cap=%u)\n",
                     ch.world, T, ch.cap);
        std::abort();
    }
    int max_chunk_rows = static_cast<int>(static_cast<size_t>(ch.cap) / GDP_OWNER_WO_TP2_PACK_BYTES);
    if (max_chunk_rows > 1024) max_chunk_rows = 1024; // 1024 * 1328B = 1.297 MiB <= 2 MiB RDMA_SLOT_CAP
    uint32_t* out_aq_self   = (ch.rank == 0) ? out_aq0   : out_aq1;
    float*    out_asc_self  = (ch.rank == 0) ? out_asc0  : out_asc1;
    float*    out_asum_self = (ch.rank == 0) ? out_asum0 : out_asum1;
    uint32_t* out_aq_peer   = (ch.rank == 0) ? out_aq1   : out_aq0;
    float*    out_asc_peer  = (ch.rank == 0) ? out_asc1  : out_asc0;
    float*    out_asum_peer = (ch.rank == 0) ? out_asum1 : out_asum0;

    for (int own_begin = 0; own_begin < n_owned; own_begin += max_chunk_rows) {
        const int chunk_rows = std::min(max_chunk_rows, n_owned - own_begin);
        const uint32_t q_bytes = static_cast<uint32_t>(static_cast<size_t>(chunk_rows) * GDP_OWNER_WO_TP2_PACK_BYTES);
        const int dual = (ch.num_rails >= 2 && q_bytes >= ch.dual_rail_bytes) ? 1 : 0;
        const int grid = std::min(128, chunk_rows);
        rdma_gdp_owner_wo_a8_pack_tp2_kernel<<<grid, 320, 0, stream>>>(
            ch, gdp_attn_out, gdp_gate, gate_stride, o_norm, sign_in_local,
            out_aq_self, out_asc_self, out_asum_self,
            T, eps, sp.n_full, sp.q_tail, own_begin, chunk_rows);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual);
        rdma_gdp_owner_wo_a8_unpack_tp2_kernel<<<grid, 128, 0, stream>>>(
            ch, out_aq_peer, out_asc_peer, out_asum_peer, own_begin, chunk_rows);
        rdma_pipe_wait_tx_and_finish_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, 0);
    }
}

void launch_qp_local_next_smqa_stripe(
    int rank, __nv_bfloat16* wide, const __nv_bfloat16* p0, const __nv_bfloat16* p1,
    const __nv_bfloat16* write, const __nv_bfloat16* retention, float forget,
    const __nv_bfloat16* read1, const __nv_bfloat16* norm1, __nv_bfloat16* out1_owned,
    const __nv_bfloat16* read2, const __nv_bfloat16* norm2, __nv_bfloat16* out2_owned,
    int rows, int D, int streams, float eps, cudaStream_t stream, bool owned_wide)
{
    const SeqPart part(rows, SEQ_TRUNK_WORLD);
    const int owned = part.n_valid(rank);
    if (!owned) return;
    const QpLocalRows local{rank};
    const bool do_r2 = (read2 != nullptr && norm2 != nullptr && out2_owned != nullptr);
    auto dispatch = [&](auto r2_tag, auto own_tag) {
        constexpr bool R2 = decltype(r2_tag)::value;
        constexpr bool OW = decltype(own_tag)::value;
        if (use_rdma_wide_vec4(D)) {
            rdma_wide_local_post_ag_vec4_kernel<R2, false, true, OW><<<owned, 256, 0, stream>>>(
                local, wide, p0, p1, write, retention, forget, read1, norm1, out1_owned, nullptr, nullptr, nullptr, nullptr,
                read2, norm2, out2_owned, 0, 0, part.q_tail, rows, D, streams, eps, 0u);
        } else {
            rdma_wide_local_post_ag_kernel<R2, false, true, OW><<<owned, 256, 0, stream>>>(
                local, wide, p0, p1, write, retention, forget, read1, norm1, out1_owned, nullptr, nullptr, nullptr, nullptr,
                read2, norm2, out2_owned, 0, 0, part.q_tail, rows, D, streams, eps, 0u);
        }
    };
    if (do_r2) {
        if (owned_wide) dispatch(std::true_type{}, std::true_type{});
        else            dispatch(std::true_type{}, std::false_type{});
    } else {
        if (owned_wide) dispatch(std::false_type{}, std::true_type{});
        else            dispatch(std::false_type{}, std::false_type{});
    }
}
// [/AF]

// [AF:AF_QP_LOCAL_FFN] One grid per stripe, including a possible short, uneven final macro.
// The inputs are in logical WO rank order, so retain ROUND_PAIR even on rank 1.
void launch_qp_local_ffn_stripe(
    int rank, __nv_bfloat16* wide, const __nv_bfloat16* p0, const __nv_bfloat16* p1,
    const __nv_bfloat16* write, const __nv_bfloat16* retention, float forget,
    const __nv_bfloat16* read, const __nv_bfloat16* norm, const uint32_t* signs,
    uint32_t* codes, float* scales, float* sums, int rows, int D, int streams, float eps, cudaStream_t stream,
    bool owned_wide)
{
    const SeqPart part(rows, SEQ_TRUNK_WORLD);
    const int owned = part.n_valid(rank);
    if (!owned) return;
    const QpLocalRows local{rank};
    auto dispatch = [&](auto own_tag) {
        constexpr bool OW = decltype(own_tag)::value;
        if (use_rdma_wide_vec4(D)) {
            rdma_wide_local_post_ag_vec4_kernel<false, true, true, OW><<<owned, 256, 0, stream>>>(
                local, wide, p0, p1, write, retention, forget, read, norm, nullptr, signs, codes, scales, sums,
                nullptr, nullptr, nullptr, 0, 0, part.q_tail, rows, D, streams, eps, 0u);
        } else {
            rdma_wide_local_post_ag_kernel<false, true, true, OW><<<owned, 256, 0, stream>>>(
                local, wide, p0, p1, write, retention, forget, read, norm, nullptr, signs, codes, scales, sums,
                nullptr, nullptr, nullptr, 0, 0, part.q_tail, rows, D, streams, eps, 0u);
        }
    };
    if (owned_wide) dispatch(std::true_type{});
    else            dispatch(std::false_type{});
}
// [/AF]

void launch_rdma_wide_local_ag_a8(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_owned,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    const uint32_t* sign_in_a8,
    uint32_t* out1_aq,
    float* out1_asc,
    float* out1_asum,
    __nv_bfloat16* out1_bf16_owned,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_macros,
    cudaEvent_t split_event,
    int stripe_step_macros,
    cudaEvent_t* stripe_events,
    int max_stripe_events,
    cudaEvent_t last_pack_event,
    const __nv_bfloat16* in_owned_b,
    bool round_pair, // [AF:AF_QP_SMQA] [/AF]
    bool pair_as_reduce, // [AF:AF_OWNER_FFN] [/AF]
    bool owned_wide) // [AF:AF_ARENA_SEQ_SLIM] [/AF]
{
    RdmaUse use(ch, "wide_local_ag_a8", stream); // [AF:RDMA_ORDER] [/AF]
    if (T <= 0) {
        if (split_event != nullptr) cudaEventRecord(split_event, stream);
        if (last_pack_event != nullptr) cudaEventRecord(last_pack_event, stream);
        return;
    }
    const bool do_read2     = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_macros      = sp.n_macros();   // [/AF]
    const size_t a8_row_b   = static_cast<size_t>(D) + static_cast<size_t>(D >> 7) * sizeof(float) + 16ULL;

    auto m_row_base = [&](int m) { return sp.row_base(m); };
    auto m_own_base = [&](int m) { return sp.own_base(m); };
    auto m_q_rows   = [&](int m) { return sp.q_rows(m); };
    auto m_dual     = [&](int m) {
        uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(m_q_rows(m)) * a8_row_b);
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };

    const bool vec4_wide = use_rdma_wide_vec4(D);
    // [AF:AF_OWNER_FFN] The reduction finds the other partial where a message would have arrived: in every slot of this copy.
    const bool as_reduce = pair_as_reduce && ch.world == 2 && in_owned_b != nullptr;
    auto reduce_pair = [&](int m) {
        const size_t o = static_cast<size_t>(m_own_base(m)) * static_cast<size_t>(D);
        const __nv_bfloat16* part[2] = {in_owned + o, in_owned_b + o};
        RdmaDevChannel local = ch;
        for (int s = 0; s < RDMA_SLOTS; ++s) local.src[s][1 - ch.rank] = reinterpret_cast<uint8_t*>(const_cast<__nv_bfloat16*>(part[1 - ch.rank]));
        const ReduceWideA8 reduce{wide_streams, write_logit, retention_logit, max_forget, read1_logit, norm1_weight, sign_in_a8, out1_aq, out1_asc, out1_asum,
                                  out1_bf16_owned, read2_logit, norm2_weight, out2_owned, T, D, num_streams, eps, stream, owned_wide};
        reduce(local, part[ch.rank], m_row_base(m) + ch.rank * m_q_rows(m), m_row_base(m), m_own_base(m), m_q_rows(m), static_cast<uint32_t>(m), 1);
    };   // [/AF]
    auto do_pack = [&](int m) {
        auto dispatch = [&](auto own_tag) {
            constexpr bool OW = decltype(own_tag)::value;
            // [AF:AF_QP_SMQA] Two WO partials in logical rank order. Only the FFN read is needed.
            if (round_pair && !do_read2 && in_owned_b) {
                if (vec4_wide) {
                    rdma_wide_local_post_ag_vec4_kernel<false, true, true, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_bf16_owned, sign_in_a8, out1_aq, out1_asc, out1_asum,
                        nullptr, nullptr, nullptr,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                } else {
                    rdma_wide_local_post_ag_kernel<false, true, true, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_bf16_owned, sign_in_a8, out1_aq, out1_asc, out1_asum,
                        nullptr, nullptr, nullptr,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                }
            } else if (vec4_wide) { // [/AF]
                if (do_read2) {
                    rdma_wide_local_post_ag_vec4_kernel<true, true, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_bf16_owned, sign_in_a8, out1_aq, out1_asc, out1_asum,
                        read2_logit, norm2_weight, out2_owned,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                } else {
                    rdma_wide_local_post_ag_vec4_kernel<false, true, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                        ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                        read1_logit, norm1_weight, out1_bf16_owned, sign_in_a8, out1_aq, out1_asc, out1_asum,
                        nullptr, nullptr, nullptr,
                        m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
                }
            } else if (do_read2) {
                rdma_wide_local_post_ag_kernel<true, true, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_bf16_owned, sign_in_a8, out1_aq, out1_asc, out1_asum,
                    read2_logit, norm2_weight, out2_owned,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            } else {
                rdma_wide_local_post_ag_kernel<false, true, false, OW><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_bf16_owned, sign_in_a8, out1_aq, out1_asc, out1_asum,
                    nullptr, nullptr, nullptr,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            }
        };
        if (as_reduce) reduce_pair(m);   // [AF:AF_OWNER_FFN] [/AF]
        else if (owned_wide) dispatch(std::true_type{});
        else                 dispatch(std::false_type{});
        if (last_pack_event != nullptr && m == n_macros - 1) {
            cudaEventRecord(last_pack_event, stream);
        }
    };
    auto do_unpack = [&](int m, int fin) {
        rdma_pipe_unpack_ag_a8_rows_nospin_kernel<<<32, 256, 0, stream>>>(
            ch, out1_aq, out1_asc, out1_asum, m_row_base(m), m_q_rows(m), T, D, static_cast<uint32_t>(m), fin);
    };

    bool recorded_split = false;
    int stripe_idx = 0;
    auto maybe_record_stripe = [&](int m) {
        if (stripe_step_macros > 0 && stripe_events != nullptr && stripe_idx < max_stripe_events) {
            if (((m + 1) % stripe_step_macros == 0) || (m == n_macros - 1)) {
                cudaEventRecord(stripe_events[stripe_idx++], stream);
            }
        }
    };
    if (n_macros == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, m_dual(0));
        do_unpack(0, 0);
        maybe_record_stripe(0);
    } else {
        int pre_end = std::min(2, n_macros - 1);
        for (int m = 0; m < pre_end; ++m) do_pack(m);
        for (int m = 0; m < n_macros; ++m) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(m), m_dual(m));
            do_unpack(m, (m == n_macros - 1) ? m : -1);
            maybe_record_stripe(m);
            if (split_event != nullptr && split_after_macros > 0 && static_cast<size_t>(m + 1) == split_after_macros) {
                cudaEventRecord(split_event, stream);
                recorded_split = true;
            }
            if (m + 2 < n_macros - 1) {
                do_pack(m + 2);
            } else if (m == n_macros - 2) {
                do_pack(n_macros - 1);
            }
        }
    }
    if (split_event != nullptr && !recorded_split) {
        cudaEventRecord(split_event, stream);
    }
}

void launch_rdma_wide_local_ag_bf16(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_owned,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    size_t split_after_macros,
    cudaEvent_t split_event,
    const __nv_bfloat16* in_owned_b)
{
    RdmaUse use(ch, "wide_local_ag_bf16", stream); // [AF:RDMA_ORDER] [/AF]
    if (T <= 0) {
        if (split_event != nullptr) cudaEventRecord(split_event, stream);
        return;
    }
    const bool do_read2     = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_macros      = sp.n_macros();   // [/AF]

    auto m_row_base = [&](int m) { return sp.row_base(m); };
    auto m_own_base = [&](int m) { return sp.own_base(m); };
    auto m_q_rows   = [&](int m) { return sp.q_rows(m); };
    auto m_dual     = [&](int m) {
        uint32_t nb = static_cast<uint32_t>(m_q_rows(m)) * static_cast<uint32_t>(D) * static_cast<uint32_t>(sizeof(__nv_bfloat16));
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };

    const bool vec4_wide = use_rdma_wide_vec4(D);
    auto do_pack = [&](int m) {
        if (vec4_wide) {
            if (do_read2) {
                rdma_wide_local_post_ag_vec4_kernel<true, false><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, nullptr,
                    read2_logit, norm2_weight, out2_owned,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            } else {
                rdma_wide_local_post_ag_vec4_kernel<false, false><<<m_q_rows(m), 256, 0, stream>>>(
                    ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, nullptr,
                    nullptr, nullptr, nullptr,
                    m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
            }
            return;
        }
        if (do_read2) {
            rdma_wide_local_post_ag_kernel<true, false><<<m_q_rows(m), 256, 0, stream>>>(
                ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, nullptr,
                read2_logit, norm2_weight, out2_owned,
                m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
        } else {
            rdma_wide_local_post_ag_kernel<false, false><<<m_q_rows(m), 256, 0, stream>>>(
                ch, wide_streams, in_owned, in_owned_b, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr,
                m_row_base(m), m_own_base(m), m_q_rows(m), T, D, num_streams, eps, static_cast<uint32_t>(m));
        }
    };
    auto do_unpack = [&](int m, int fin) {
        rdma_pipe_unpack_ag_rows_nospin_kernel<<<32, 256, 0, stream>>>(
            ch, out1_normed, m_row_base(m), m_q_rows(m), T, D, static_cast<uint32_t>(m), fin);
    };

    bool recorded_split = false;
    if (n_macros == 1) {
        do_pack(0);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, m_dual(0));
        do_unpack(0, 0);
    } else {
        int pre_end = std::min(2, n_macros - 1);
        for (int m = 0; m < pre_end; ++m) do_pack(m);
        for (int m = 0; m < n_macros; ++m) {
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(m), m_dual(m));
            do_unpack(m, (m == n_macros - 1) ? m : -1);
            if (split_event != nullptr && split_after_macros > 0 && static_cast<size_t>(m + 1) == split_after_macros) {
                cudaEventRecord(split_event, stream);
                recorded_split = true;
            }
            if (m + 2 < n_macros - 1) {
                do_pack(m + 2);
            } else if (m == n_macros - 2) {
                do_pack(n_macros - 1);
            }
        }
    }
    if (split_event != nullptr && !recorded_split) {
        cudaEventRecord(split_event, stream);
    }
}

void launch_rdma_shortcut_allgather(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* latent_owned,
    const int32_t* topk_ids_owned,
    const float* topk_wt_owned,
    __nv_bfloat16* latent_full,
    int32_t* topk_ids_full,
    float* topk_wt_full,
    int T, int L, int top_k,
    cudaStream_t stream)
{
    if (T <= 0) return;
    RdmaUse use(ch, "shortcut_allgather", stream); // [AF:RDMA_ORDER] [/AF]
    const SeqPart sp(T, rdma_seq_world(ch));   // [AF:SEQ_PART]
    const int n_full_macros  = sp.n_full;
    const int q_tail         = sp.q_tail;
    const int n_owned_padded = sp.n_owned;   // [/AF]
    if (n_owned_padded <= 0) return;

    const size_t row_bytes = static_cast<size_t>(L) * sizeof(__nv_bfloat16) +
                             static_cast<size_t>(top_k) * (sizeof(int32_t) + sizeof(float));
    int max_chunk_rows = static_cast<int>(static_cast<size_t>(ch.cap) / row_bytes);
    if (max_chunk_rows > 512) max_chunk_rows = 512; // 512 * 3152B = 1.539 MiB <= 2 MiB RDMA_SLOT_CAP

    // Compute chunk list (<= 4 chunks for T <= 8192)
    const SeqChunks ck(n_owned_padded, max_chunk_rows);   // [AF:SEQ_PART] no fixed-size chunk table
    const int n_chunks = ck.count();
    auto c_dual = [&](int c) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(ck.rows(c)) * row_bytes);
        return (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
    };   // [/AF]

    // Pipelined 2-in-flight AG across distinct RDMA slots (<= 4 chunks), with strict pre-final-chunk barrier:
    // Every chunk 0..n_chunks-2 is waited & unpacked BEFORE posting the final chunk n_chunks-1!
    // That provably drains all slots 0..n_chunks-2 across all ranks before the call completes (zero slot races).
    if (n_chunks == 1) {
        int grid = std::min(ck.rows(0), 64);
        rdma_shortcut_ag_pack_kernel<<<grid, 256, 0, stream>>>(
            ch, latent_owned, topk_ids_owned, topk_wt_owned,
            latent_full, topk_ids_full, topk_wt_full,
            ck.base(0), ck.rows(0), T, L, top_k, n_full_macros, q_tail, 0u);
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, c_dual(0));
        rdma_shortcut_ag_unpack_kernel<<<grid, 256, 0, stream>>>(
            ch, latent_full, topk_ids_full, topk_wt_full,
            ck.base(0), ck.rows(0), T, L, top_k, n_full_macros, q_tail, 0u, 0);
    } else {
        // Pre-post up to 2 leading chunks (0 .. min(1, n_chunks-2))
        int next_post = 0;
        int pre_end = std::min(2, n_chunks - 1);
        for (; next_post < pre_end; ++next_post) {
            int grid = std::min(ck.rows(next_post), 64);
            rdma_shortcut_ag_pack_kernel<<<grid, 256, 0, stream>>>(
                ch, latent_owned, topk_ids_owned, topk_wt_owned,
                latent_full, topk_ids_full, topk_wt_full,
                ck.base(next_post), ck.rows(next_post), T, L, top_k, n_full_macros, q_tail,
                static_cast<uint32_t>(next_post));
        }
        // Drain chunks 0 .. n_chunks-2, keeping 2 in flight where possible
        for (int c = 0; c < n_chunks - 1; ++c) {
            int grid = std::min(ck.rows(c), 64);
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), c_dual(c));
            rdma_shortcut_ag_unpack_kernel<<<grid, 256, 0, stream>>>(
                ch, latent_full, topk_ids_full, topk_wt_full,
                ck.base(c), ck.rows(c), T, L, top_k, n_full_macros, q_tail,
                static_cast<uint32_t>(c), -1);
            if (next_post < n_chunks - 1) {
                int pgrid = std::min(ck.rows(next_post), 64);
                rdma_shortcut_ag_pack_kernel<<<pgrid, 256, 0, stream>>>(
                    ch, latent_owned, topk_ids_owned, topk_wt_owned,
                    latent_full, topk_ids_full, topk_wt_full,
                    ck.base(next_post), ck.rows(next_post), T, L, top_k, n_full_macros, q_tail,
                    static_cast<uint32_t>(next_post));
                next_post++;
            }
        }
        // Final chunk posted ONLY after all earlier chunks 0..n_chunks-2 finished unpack!
        int last = n_chunks - 1;
        int lgrid = std::min(ck.rows(last), 64);
        rdma_shortcut_ag_pack_kernel<<<lgrid, 256, 0, stream>>>(
            ch, latent_owned, topk_ids_owned, topk_wt_owned,
            latent_full, topk_ids_full, topk_wt_full,
            ck.base(last), ck.rows(last), T, L, top_k, n_full_macros, q_tail,
            static_cast<uint32_t>(last));
        rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(last), c_dual(last));
        rdma_shortcut_ag_unpack_kernel<<<lgrid, 256, 0, stream>>>(
            ch, latent_full, topk_ids_full, topk_wt_full,
            ck.base(last), ck.rows(last), T, L, top_k, n_full_macros, q_tail,
            static_cast<uint32_t>(last), last);
    }
}

void launch_rdma_dsa_topk_allgather(
    const RdmaDevChannel& ch,
    int32_t* idx_topk_long,
    int topk,
    const DsaSpRound* rounds,
    int n_rounds,
    bool use_u16,
    cudaStream_t stream)
{
    if (n_rounds <= 0 || rounds == nullptr || topk <= 0) return;
    RdmaUse use(ch, "dsa_topk_allgather", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t elem_sz   = use_u16 ? sizeof(uint16_t) : sizeof(int32_t);
    const size_t row_bytes = static_cast<size_t>(topk) * elem_sz;

    auto launch_pack = [&](const DsaSpRound& rd, uint32_t seq_off) {
        int grid = std::max(1, std::min(rd.xfer_rows, 64));
        if (use_u16) {
            rdma_dsa_topk_ag_pack_kernel<true><<<grid, 256, 0, stream>>>(
                ch, idx_topk_long, rd.row_off[ch.rank], rd.row_len[ch.rank], rd.xfer_rows, topk, seq_off);
        } else {
            rdma_dsa_topk_ag_pack_kernel<false><<<grid, 256, 0, stream>>>(
                ch, idx_topk_long, rd.row_off[ch.rank], rd.row_len[ch.rank], rd.xfer_rows, topk, seq_off);
        }
    };
    auto launch_unpack = [&](const DsaSpRound& rd, uint32_t seq_off, int finish_seq_off) {
        int grid = std::max(1, std::min(rd.xfer_rows, 64));
        if (use_u16) {
            rdma_dsa_topk_ag_unpack_kernel<true><<<grid, 256, 0, stream>>>(
                ch, idx_topk_long, rd, topk, seq_off, finish_seq_off);
        } else {
            rdma_dsa_topk_ag_unpack_kernel<false><<<grid, 256, 0, stream>>>(
                ch, idx_topk_long, rd, topk, seq_off, finish_seq_off);
        }
    };

    // Execute in waves of <= RDMA_SLOTS (4) rounds so slots 0..3 NEVER wrap in-flight,
    // with 2-in-flight pipelining + strict pre-final-chunk slot-drain barrier per wave!
    for (int w0 = 0; w0 < n_rounds; w0 += RDMA_SLOTS) {
        const int wc = std::min(RDMA_SLOTS, n_rounds - w0);
        int dual[RDMA_SLOTS];
        for (int c = 0; c < wc; ++c) {
            uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(rounds[w0 + c].xfer_rows) * row_bytes);
            dual[c] = (ch.num_rails >= 2 && nb >= ch.dual_rail_bytes) ? 1 : 0;
        }
        if (wc == 1) {
            launch_pack(rounds[w0], 0u);
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, 0u, dual[0]);
            launch_unpack(rounds[w0], 0u, 0);
        } else {
            int next_post = 0;
            int pre_end   = std::min(2, wc - 1);
            for (; next_post < pre_end; ++next_post) {
                launch_pack(rounds[w0 + next_post], static_cast<uint32_t>(next_post));
            }
            for (int c = 0; c < wc - 1; ++c) {
                rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(c), dual[c]);
                launch_unpack(rounds[w0 + c], static_cast<uint32_t>(c), -1);
                if (next_post < wc - 1) {
                    launch_pack(rounds[w0 + next_post], static_cast<uint32_t>(next_post));
                    next_post++;
                }
            }
            // Final round posted ONLY after rounds 0..wc-2 finished unpack across this rank!
            int last = wc - 1;
            launch_pack(rounds[w0 + last], static_cast<uint32_t>(last));
            rdma_pipe_wait_all_1warp_kernel<<<1, 32, 0, stream>>>(ch, static_cast<uint32_t>(last), dual[last]);
            launch_unpack(rounds[w0 + last], static_cast<uint32_t>(last), last);
        }
    }
}

void launch_test_rdma_pipe_reduce_wide(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* in_partial,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_owned,
    int row_base, int owned_base, int q_rows, int T, int D, int num_streams, float eps,
    uint32_t rs_seq_off, uint32_t ag_seq_off, int post_ag_now,
    cudaStream_t stream)
{
    const bool do_read2 = (read2_logit != nullptr && norm2_weight != nullptr && out2_owned != nullptr);
    if (use_rdma_wide_vec4(D)) {
        if (do_read2) {
            rdma_pipe_reduce_wide_post_ag_vec4_kernel<true><<<q_rows, 256, 0, stream>>>(
                ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed,
                read2_logit, norm2_weight, out2_owned,
                row_base, owned_base, q_rows, T, D, num_streams, eps,
                rs_seq_off, ag_seq_off, post_ag_now);
        } else {
            rdma_pipe_reduce_wide_post_ag_vec4_kernel<false><<<q_rows, 256, 0, stream>>>(
                ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed,
                nullptr, nullptr, nullptr,
                row_base, owned_base, q_rows, T, D, num_streams, eps,
                rs_seq_off, ag_seq_off, post_ag_now);
        }
        return;
    }
    if (do_read2) {
        rdma_pipe_reduce_wide_post_ag_kernel<true><<<q_rows, 256, 0, stream>>>(
            ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed,
            read2_logit, norm2_weight, out2_owned,
            row_base, owned_base, q_rows, T, D, num_streams, eps,
            rs_seq_off, ag_seq_off, post_ag_now);
    } else {
        rdma_pipe_reduce_wide_post_ag_kernel<false><<<q_rows, 256, 0, stream>>>(
            ch, wide_streams, in_partial, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed,
            nullptr, nullptr, nullptr,
            row_base, owned_base, q_rows, T, D, num_streams, eps,
            rs_seq_off, ag_seq_off, post_ag_now);
    }
}

void launch_rdma_allreduce_f32(
    const RdmaDevChannel& ch,
    const float* in,
    float* out,
    size_t count,
    cudaStream_t stream)
{
    if (count == 0) return;
    RdmaUse use(ch, "allreduce_f32", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t max_elems = static_cast<size_t>(ch.cap) / sizeof(float);
    size_t off = 0;
    while (off < count) {
        size_t chunk = (count - off > max_elems) ? max_elems : (count - off);
        int blocks = (chunk <= 4096) ? 1 : static_cast<int>((chunk + 1023) / 1024);
        if (blocks > 32) blocks = 32;
        rdma_allreduce_f32_kernel<<<blocks, 256, 0, stream>>>(
            ch, in + off, out + off, static_cast<uint32_t>(chunk));
        off += chunk;
    }
}

void launch_rdma_gather_rows_f32_to_root(
    const RdmaDevChannel& ch,
    const float* in_local,
    float* out_full,
    int T,
    int cols_local,
    cudaStream_t stream)
{
    if (T <= 0 || cols_local <= 0) return;
    RdmaUse use(ch, "gather_rows_f32_to_root", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t row_bytes = static_cast<size_t>(cols_local) * sizeof(float);
    if (row_bytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: gather_rows_f32 row_bytes (%zu) > slot cap (%u)\n", row_bytes, ch.cap);
        std::abort();
    }
    int max_rows_chunk = static_cast<int>(static_cast<size_t>(ch.cap) / row_bytes);
    int t0 = 0;
    while (t0 < T) {
        int tb = (T - t0 > max_rows_chunk) ? max_rows_chunk : (T - t0);
        rdma_gather_rows_f32_to_root_kernel<<<32, 256, 0, stream>>>(
            ch,
            in_local + static_cast<size_t>(t0) * static_cast<size_t>(cols_local),
            out_full ? (out_full + static_cast<size_t>(t0) * static_cast<size_t>(cols_local) * ch.world) : nullptr,
            tb, cols_local);
        t0 += tb;
    }
}

void launch_rdma_coalesced_allreduce_bf16(
    const RdmaDevChannel& ch,
    __nv_bfloat16* a_io,
    size_t count_a,
    __nv_bfloat16* b_io,
    size_t count_b,
    cudaStream_t stream)
{
    if (count_a == 0 && count_b == 0) return;
    RdmaUse use(ch, "coalesced_allreduce_bf16", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t total_bytes = (count_a + count_b) * sizeof(__nv_bfloat16);
    if ((count_a & 7) != 0 || (count_b & 7) != 0 || total_bytes > static_cast<size_t>(ch.cap)) {
        launch_rdma_allreduce_bf16(ch, a_io, a_io, count_a, stream);
        launch_rdma_allreduce_bf16(ch, b_io, b_io, count_b, stream);
        return;
    }
    int blocks = ((count_a + count_b) <= 8192) ? 1 : static_cast<int>(((count_a + count_b) + 2047) / 2048);
    if (blocks > 32) blocks = 32;
    rdma_coalesced_allreduce_bf16_kernel<<<blocks, 256, 0, stream>>>(
        ch, a_io, static_cast<uint32_t>(count_a), b_io, static_cast<uint32_t>(count_b));
}

void launch_rdma_broadcast_bytes(
    const RdmaDevChannel& ch,
    void* buf,
    size_t nbytes,
    cudaStream_t stream)
{
    if (nbytes == 0) return;
    RdmaUse use(ch, "broadcast_bytes", stream); // [AF:RDMA_ORDER] [/AF]
    uint8_t* p = static_cast<uint8_t*>(buf);
    const size_t max_chunk = static_cast<size_t>(ch.cap);
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = (nbytes - off > max_chunk) ? max_chunk : (nbytes - off);
        int blocks = (chunk <= 16384) ? 1 : static_cast<int>((chunk + 4095) / 4096);
        if (blocks > 32) blocks = 32;
        rdma_broadcast_bytes_kernel<<<blocks, 256, 0, stream>>>(
            ch, p + off, static_cast<uint32_t>(chunk));
        off += chunk;
    }
}

void launch_rdma_sharded_argmax_f32(
    const RdmaDevChannel& ch,
    const float* in_local,
    int T,
    int cols_local,
    float* tile_val_scratch,
    int32_t* tile_idx_scratch,
    int32_t* out_argmax,
    cudaStream_t stream)
{
    if (T <= 0 || cols_local <= 0) return;
    RdmaUse use(ch, "sharded_argmax_f32", stream); // [AF:RDMA_ORDER] [/AF]
    const int global_col_offset = ch.rank * cols_local;
    dim3 g(32, T);
    rdma_local_argmax_tile_kernel<<<g, 256, 0, stream>>>(
        in_local, T, cols_local, global_col_offset, 32, tile_val_scratch, tile_idx_scratch);
    rdma_sharded_argmax_gather_kernel<<<1, 256, 0, stream>>>(
        ch, tile_val_scratch, tile_idx_scratch, T, out_argmax);
}

void launch_rdma_dist_global_max_f32(
    const RdmaDevChannel& ch,
    const float* in_local,
    int T, int cols_local,
    float* tile_max,
    int32_t* tile_argmax,
    int tile_stride,
    cudaStream_t stream)
{
    if (T <= 0 || cols_local <= 0) return;
    RdmaUse use(ch, "dist_global_max_f32", stream); // [AF:RDMA_ORDER] [/AF]
    const int global_col_offset = ch.rank * cols_local;
    dim3 g(32, T);
    rdma_local_argmax_tile_kernel<<<g, 256, 0, stream>>>(
        in_local, T, cols_local, global_col_offset, tile_stride, tile_max, tile_argmax);
    rdma_dist_hop1_global_max_kernel<<<1, 256, 0, stream>>>(
        ch, T, tile_stride, tile_max, tile_argmax);
}

void launch_rdma_dist_draft_allgather(
    const RdmaDevChannel& ch,
    const RdmaSparsePair* local_pairs,
    const int32_t* local_cnts,
    const int32_t* row_prop_slots,
    int B_d, int max_local_k, int sparse_max_k,
    int32_t* arena_ids,
    double* arena_probs,
    int32_t* arena_counts,
    cudaStream_t stream)
{
    if (B_d <= 0) return;
    RdmaUse use(ch, "dist_draft_allgather", stream); // [AF:RDMA_ORDER] [/AF]
    rdma_dist_draft_allgather_kernel<<<1, 256, 0, stream>>>(
        ch, local_pairs, local_cnts, row_prop_slots,
        B_d, max_local_k, sparse_max_k, arena_ids, arena_probs, arena_counts);
}

void launch_rdma_dist_verify_gather(
    const RdmaDevChannel& ch,
    const RdmaVerifySummary* local_summaries,
    const RdmaSparsePair* local_pairs,
    const int32_t* local_pair_cnt,
    const int32_t* single_owner_per_row,
    int R, int tile_stride, int sparse_max_k,
    double* out_tile_z_in,
    double* out_tile_z_out,
    double* out_tile_best_key,
    int32_t* out_tile_best_id,
    float* out_single_lgt,
    float* out_target_lgt,
    cudaStream_t stream,
    int max_pairs)
{
    if (R <= 0) return;
    RdmaUse use(ch, "dist_verify_gather", stream); // [AF:RDMA_ORDER] [/AF]
    rdma_dist_verify_gather_kernel<<<1, 256, 0, stream>>>(
        ch, local_summaries, local_pairs, local_pair_cnt, single_owner_per_row,
        R, tile_stride, sparse_max_k,
        out_tile_z_in, out_tile_z_out, out_tile_best_key, out_tile_best_id,
        out_single_lgt, out_target_lgt, max_pairs);
}

void launch_rdma_fused_allreduce_wide_residual(
    const RdmaDevChannel& ch,
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* mixer_partial,
    const __nv_bfloat16* extra_update,
    __nv_bfloat16* moe_latent_io,
    int L,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    const void* pf_ptr,
    uint32_t pf_bytes,
    bool extra_sharded,
    const RdmaPfPlan* pf_plan,
    const float* moe_latent_f32_in,
    const RdmaFitqA8Out* fitq_a8_out)
{
    if (T <= 0) return;
    RdmaUse use(ch, "fused_allreduce_wide_residual", stream); // [AF:RDMA_ORDER] [/AF]
    const bool has_extra = (extra_update != nullptr);
    const bool has_moe   = (moe_latent_io != nullptr && L > 0);
    const bool do_a8     = (fitq_a8_out != nullptr && fitq_a8_out->a8_q != nullptr);
    const bool do_r1     = (read1_logit != nullptr && (out1_normed != nullptr || do_a8));
    const bool do_r2     = (read2_logit != nullptr && out2_normed != nullptr);
    const bool sh_extra  = has_extra && extra_sharded;

    const size_t extra_d = sh_extra ? static_cast<size_t>(D / ch.world) : 0;
    const size_t total_bytes = (static_cast<size_t>(T) * (static_cast<size_t>(D) + (has_moe ? static_cast<size_t>(L) : 0) + extra_d)) * sizeof(__nv_bfloat16);
    if ((D & 7) != 0 || D > 6144 || num_streams < 1 || num_streams > 3 ||
        (has_moe && (L & 7) != 0) || (sh_extra && (has_moe || (D % (ch.world * 8)) != 0)) ||
        total_bytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: fused_ar_wide geometry/cap invalid (T=%d D=%d L=%d streams=%d sh_ex=%d bytes=%zu cap=%u)\n",
                     T, D, L, num_streams, sh_extra ? 1 : 0, total_bytes, ch.cap);
        std::abort();
    }

    // Round 17: Fast register-epilogue + peer-preload + multi-CTA L2 prefetch + optional f32->bf16 & FITQ2 A8 fusion!
    if (pf_plan != nullptr && num_streams == 3 && T <= 32 && do_r1 && (!has_moe || (L >> 3) <= 256)) {
        const RdmaFitqA8Out a8_arg = do_a8 ? *fitq_a8_out : RdmaFitqA8Out{};
        const int grid = T + pf_plan->ctas;
        if (do_a8 && !has_extra && !do_r2 && ((D & 127) == 0)) {
            // [AF:AF_AR_A8_EXACT] Select once per graph capture. Keep the original kernels when off.
            const auto launch = [&](auto moe, auto exact) {
                rdma_fused_ar_wide_v2_kernel<0, decltype(moe)::value, true, false, true, decltype(exact)::value><<<grid, 256, 0, stream>>>(
                    ch, wide_streams, mixer_partial, extra_update, moe_latent_io, moe_latent_f32_in, L,
                    write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, out1_normed,
                    read2_logit, norm2_weight, out2_normed, T, D, eps, *pf_plan, a8_arg);
            };
            if (af(AF_AR_A8_EXACT)) {
                if (has_moe) launch(std::true_type{}, std::true_type{});
                else launch(std::false_type{}, std::true_type{});
            } else {
                if (has_moe) launch(std::true_type{}, std::false_type{});
                else launch(std::false_type{}, std::false_type{});
            }
            // [/AF]
            return;
        }
        #define DISPATCH_AR_WIDE_V2(EXM, MC, R2) \
            rdma_fused_ar_wide_v2_kernel<EXM, MC, true, R2, false><<<grid, 256, 0, stream>>>( \
                ch, wide_streams, mixer_partial, extra_update, moe_latent_io, moe_latent_f32_in, L, \
                write_logit, retention_logit, max_forget, \
                read1_logit, norm1_weight, out1_normed, \
                read2_logit, norm2_weight, out2_normed, T, D, eps, *pf_plan, a8_arg)
        const int exm = sh_extra ? 2 : (has_extra ? 1 : 0);
        switch (exm * 4 + (has_moe ? 2 : 0) + (do_r2 ? 1 : 0)) {
            case 0:  DISPATCH_AR_WIDE_V2(0, false, false); break;
            case 1:  DISPATCH_AR_WIDE_V2(0, false, true);  break;
            case 2:  DISPATCH_AR_WIDE_V2(0, true,  false); break;
            case 3:  DISPATCH_AR_WIDE_V2(0, true,  true);  break;
            case 4:  DISPATCH_AR_WIDE_V2(1, false, false); break;
            case 5:  DISPATCH_AR_WIDE_V2(1, false, true);  break;
            case 6:  DISPATCH_AR_WIDE_V2(1, true,  false); break;
            case 7:  DISPATCH_AR_WIDE_V2(1, true,  true);  break;
            case 8:  DISPATCH_AR_WIDE_V2(2, false, false); break;
            default: DISPATCH_AR_WIDE_V2(2, false, true);  break;
        }
        #undef DISPATCH_AR_WIDE_V2
        return;
    }

    const int blocks = (T < 32) ? T : 32;

    #define DISPATCH_FUSED_AR_WIDE(EXM, MC, R1, R2) \
        rdma_fused_ar_wide_kernel<256, EXM, MC, R1, R2><<<blocks, 256, 0, stream>>>( \
            ch, wide_streams, mixer_partial, extra_update, moe_latent_io, L, \
            write_logit, retention_logit, max_forget, \
            read1_logit, norm1_weight, out1_normed, \
            read2_logit, norm2_weight, out2_normed, \
            T, D, num_streams, eps, pf_ptr, pf_bytes)

    int rmask = (do_r1 ? 2 : 0) | (do_r2 ? 1 : 0);
    if (sh_extra) {
        switch (rmask) {
            case 0: DISPATCH_FUSED_AR_WIDE(2, false, false, false); break;
            case 1: DISPATCH_FUSED_AR_WIDE(2, false, false, true ); break;
            case 2: DISPATCH_FUSED_AR_WIDE(2, false, true,  false); break;
            case 3: DISPATCH_FUSED_AR_WIDE(2, false, true,  true ); break;
        }
    } else {
        int mask = (has_extra ? 8 : 0) | (has_moe ? 4 : 0) | rmask;
        switch (mask) {
            case 0:  DISPATCH_FUSED_AR_WIDE(0, false, false, false); break;
            case 1:  DISPATCH_FUSED_AR_WIDE(0, false, false, true ); break;
            case 2:  DISPATCH_FUSED_AR_WIDE(0, false, true,  false); break;
            case 3:  DISPATCH_FUSED_AR_WIDE(0, false, true,  true ); break;
            case 4:  DISPATCH_FUSED_AR_WIDE(0, true,  false, false); break;
            case 5:  DISPATCH_FUSED_AR_WIDE(0, true,  false, true ); break;
            case 6:  DISPATCH_FUSED_AR_WIDE(0, true,  true,  false); break;
            case 7:  DISPATCH_FUSED_AR_WIDE(0, true,  true,  true ); break;
            case 8:  DISPATCH_FUSED_AR_WIDE(1, false, false, false); break;
            case 9:  DISPATCH_FUSED_AR_WIDE(1, false, false, true ); break;
            case 10: DISPATCH_FUSED_AR_WIDE(1, false, true,  false); break;
            case 11: DISPATCH_FUSED_AR_WIDE(1, false, true,  true ); break;
            case 12: DISPATCH_FUSED_AR_WIDE(1, true,  false, false); break;
            case 13: DISPATCH_FUSED_AR_WIDE(1, true,  false, true ); break;
            case 14: DISPATCH_FUSED_AR_WIDE(1, true,  true,  false); break;
            case 15: DISPATCH_FUSED_AR_WIDE(1, true,  true,  true ); break;
        }
    }
    #undef DISPATCH_FUSED_AR_WIDE
}

void launch_rdma_post_moe_proj(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* latent_local,
    const float* router_local,
    int T, int L_local, int E_local,
    cudaStream_t stream)
{
    if (T <= 0) return;
    RdmaUse use(ch, "post_moe_proj", stream, RdmaOrder::POST); // [AF:RDMA_ORDER] [/AF]
    const size_t nbytes = static_cast<size_t>(T) * (static_cast<size_t>(L_local) * sizeof(__nv_bfloat16) +
                                                    static_cast<size_t>(E_local) * sizeof(float));
    if ((L_local & 7) != 0 || (E_local & 3) != 0 || nbytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: post_moe_proj invalid (T=%d L_loc=%d E_loc=%d bytes=%zu cap=%u)\n",
                     T, L_local, E_local, nbytes, ch.cap);
        std::abort();
    }
    rdma_post_moe_proj_kernel<<<1, 256, 0, stream>>>(ch, latent_local, router_local, T, L_local, E_local);
}

void launch_rdma_wait_unpack_moe_proj(
    const RdmaDevChannel& ch,
    __nv_bfloat16* latent_full,
    float* router_full,
    int T, int L_local, int E_local,
    cudaStream_t stream,
    bool use_flat)
{
    if (T <= 0) return;
    RdmaUse use(ch, "wait_unpack_moe_proj", stream, RdmaOrder::RECEIVE); // [AF:RDMA_ORDER] [/AF]
    if (use_flat && ch.world <= 4) {
        rdma_wait_unpack_moe_proj_flat_kernel<<<1, 512, 0, stream>>>(ch, latent_full, router_full, T, L_local, E_local);
    } else {
        rdma_wait_unpack_moe_proj_kernel<<<1, 256, 0, stream>>>(ch, latent_full, router_full, T, L_local, E_local);
    }
}

void launch_rdma_ar_ag_add2_rmsnorm(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* shared_partial,
    const __nv_bfloat16* routed_local,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    if (T <= 0) return;
    RdmaUse use(ch, "ar_ag_add2_rmsnorm", stream); // [AF:RDMA_ORDER] [/AF]
    const int D_local = D / ch.world;
    const size_t total_bytes = static_cast<size_t>(T) * static_cast<size_t>(D + D_local) * sizeof(__nv_bfloat16);
    if ((D % (ch.world * 8)) != 0 || total_bytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: ar_ag_add2_rmsnorm invalid (T=%d D=%d bytes=%zu cap=%u)\n",
                     T, D, total_bytes, ch.cap);
        std::abort();
    }
    const int blocks = (T < 32) ? T : 32;
    rdma_ar_ag_add2_rmsnorm_kernel<256><<<blocks, 256, 0, stream>>>(
        ch, shared_partial, routed_local, residual, weight, out, T, D, eps, pf_ptr, pf_bytes);
}

void launch_rdma_ag_rmsnorm(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out_full,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out_normed,
    int T, int D, float eps,
    cudaStream_t stream,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    if (T <= 0) return;
    RdmaUse use(ch, "ag_rmsnorm", stream); // [AF:RDMA_ORDER] [/AF]
    const int D_local = D / ch.world;
    const size_t nbytes = static_cast<size_t>(T) * static_cast<size_t>(D_local) * sizeof(__nv_bfloat16);
    if ((D % (ch.world * 8)) != 0 || nbytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: ag_rmsnorm invalid (T=%d D=%d bytes=%zu cap=%u)\n",
                     T, D, nbytes, ch.cap);
        std::abort();
    }
    const int blocks = (T < 32) ? T : 32;
    rdma_ag_rmsnorm_kernel<256><<<blocks, 256, 0, stream>>>(
        ch, local_in, out_full, weight, out_normed, T, D, eps, pf_ptr, pf_bytes);
}

void launch_rdma_ar_rmsnorm(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in_partial,
    __nv_bfloat16* residual_io,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out_normed,
    int T, int D, float eps,
    cudaStream_t stream,
    const void* pf_ptr,
    uint32_t pf_bytes)
{
    if (T <= 0) return;
    RdmaUse use(ch, "ar_rmsnorm", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t nbytes = static_cast<size_t>(T) * static_cast<size_t>(D) * sizeof(__nv_bfloat16);
    if ((D & 7) != 0 || D > 6144 || nbytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: ar_rmsnorm invalid (T=%d D=%d bytes=%zu cap=%u)\n",
                     T, D, nbytes, ch.cap);
        std::abort();
    }
    const int blocks = (T < 32) ? T : 32;
    if (residual_io != nullptr) {
        rdma_ar_rmsnorm_kernel<256, true><<<blocks, 256, 0, stream>>>(
            ch, in_partial, residual_io, weight, out_normed, T, D, eps, pf_ptr, pf_bytes);
    } else {
        rdma_ar_rmsnorm_kernel<256, false><<<blocks, 256, 0, stream>>>(
            ch, in_partial, nullptr, weight, out_normed, T, D, eps, pf_ptr, pf_bytes);
    }
}

// [AF:AF_SPLIT_AR1_FUSED]
void launch_rdma_fused_ar_latent_rmsnorm_a8(
    const RdmaDevChannel& ch,
    const __nv_bfloat16* in_bf16,
    const float* in_f32,
    const uint8_t* og10_buf,
    const int32_t* tok_to_slot,
    const int32_t* topk_ids,
    const uint32_t* w2_sign_out,
    const __nv_bfloat16* norm_weight,
    const uint32_t* sign_in,
    uint32_t* out_a8_q,
    float* out_a8_scale,
    float* out_a8_sum,
    int T, int L, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    RdmaUse use(ch, "fused_ar_latent_rmsnorm_a8", stream); // [AF:RDMA_ORDER] [/AF]
    const size_t total_bytes = static_cast<size_t>(T) * static_cast<size_t>(L) * sizeof(__nv_bfloat16);
    if ((L & 127) != 0 || L <= 0 || L > 2048 || total_bytes > static_cast<size_t>(ch.cap)) {
        std::fprintf(stderr, "[rdma] Fatal: fused_ar_latent_rmsnorm_a8 invalid geometry/cap (T=%d L=%d bytes=%zu cap=%u)\n",
                     T, L, total_bytes, ch.cap);
        std::abort();
    }
    if (og10_buf != nullptr) {
        rdma_fused_ar_latent_rmsnorm_a8_kernel<2><<<T, 256, 0, stream>>>(
            ch, nullptr, nullptr, og10_buf, tok_to_slot, topk_ids, w2_sign_out,
            norm_weight, sign_in, out_a8_q, out_a8_scale, out_a8_sum, T, L, eps);
    } else if (in_f32 != nullptr) {
        rdma_fused_ar_latent_rmsnorm_a8_kernel<1><<<T, 256, 0, stream>>>(
            ch, nullptr, in_f32, nullptr, nullptr, nullptr, nullptr,
            norm_weight, sign_in, out_a8_q, out_a8_scale, out_a8_sum, T, L, eps);
    } else {
        rdma_fused_ar_latent_rmsnorm_a8_kernel<0><<<T, 256, 0, stream>>>(
            ch, in_bf16, nullptr, nullptr, nullptr, nullptr, nullptr,
            norm_weight, sign_in, out_a8_q, out_a8_scale, out_a8_sum, T, L, eps);
    }
}
// [/AF]

} // namespace nc
