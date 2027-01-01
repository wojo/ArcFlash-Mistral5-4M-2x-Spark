#pragma once
// Memory plan of one rank and shared helpers of the ArcFlash memory code. Host only, no CUDA calls.
// The formulas are those of tools/memplan.py, tests/test_af_memplan.py compares both. They describe Flash FITQ2 at TP=2.

#include "af_knobs.h"
#include "nc_config.h"

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace nc {

// Value of an integer knob that another part of ArcFlash owns, or `absent` when this build does not have it.
inline int64_t af_opt(const char* name, int64_t absent) {
    const int i = af_find(name);
    return i < 0 ? absent : af_get(static_cast<AfKnob>(i));
}

// On/off switch of upstream, read the way upstream reads it.
inline bool nc_env_on(const char* name, bool def) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) != 0 : def;
}

// MemAvailable of /proc/meminfo in bytes, 0 when it cannot be read.
uint64_t af_mem_available();

// A decode copy owns its packed tiles and one scale per row. Signs are shared.
uint64_t af_fq3p5_bytes(int n, int k);

// A peer adjustment made earlier in startup is not an allocation. Keep only
// the local debt for the next sample. A failed memory probe (zero) leaves
// both ranks with no room for optional matrices. -1 keeps the original path.
struct AfOptcBudget {
    uint64_t debt = 0;
    int64_t  shared = -1;

    template<class Exchange>
    bool refresh(uint64_t available, Exchange exchange) {
        const uint64_t free = available > debt ? available - debt : 0;
        const int64_t mine = free <= INT64_MAX ? static_cast<int64_t>(free) : 0;
        int64_t peer = 0;
        if (!exchange(mine, peer) || peer < 0) return false;
        shared = mine < peer ? mine : peer;
        return true;
    }
};

using AfMemItems = std::vector<std::pair<std::string, uint64_t>>;  // item id of memplan.py -> bytes, in memplan's order
uint64_t af_mem_sum(const AfMemItems& items);

struct AfMemSetup {
    ModelConfig cfg;
    int      rank = 0;
    int      max_batch = 16384, slots = 4, max_seq_len = 1048576, prefix_entries = 16, mtp_steps = 3;
    int64_t  pool_pages = 8192;       // NC_KV_POOL_PAGES: 256 token pages of both ranks together
    int64_t  kv_split = 0, union_tokens = 0;
    bool     kv_attic = false, kv_own = true;
    bool     pca = true;              // PCA draft head file present
    int      arena = 0;               // AF_SCRATCH_ARENA
    bool     arena_slim = false;      // AF_ARENA_QB_SLIM: 4096-row moe_inter wave + d_inter_scale + gdp_norm_out + seq half moe_latent_n
    bool     arena_seq_slim = false;  // AF_ARENA_SEQ_SLIM: A8 normed_a, owned wide_streams/router, 2-unit shared_out ring, split own_a/b and QB/QD/QM
    bool     moe_wave_accum = false;  // AF_MOE_WAVE_ACCUM: FP32 wave accum into moe_accum_f32, decode-only moe_o_grouped
    bool     canary = false, moe_early = false, seq_trunk = false, prefill_yield = false;
    bool     qp_smqa = false;
    bool     owner_ffn = false;       // AF_OWNER_FFN: the other half of every shared expert of the trunk
    bool     gdp_owner_wo = false;    // AF_GDP_OWNER_WO: peer half of gdp.wo across 40 GDP layers (+172.8 MiB/rank)
    bool     mtp_mxfp4 = false;      // permanent draft-only copies, charged before optional shadow admission
    bool     pf_cursor = false;       // AF_PF_CURSOR_TP2: 4096 cursor rows instead of 2048
    bool     ffn_full = false;        // AF_FFN_ROWS_FIX away from the pipelined prefill path: normed_ffn and ffn_inter hold a whole chunk
    bool     ws_lazy = false, win3_pipe = false;  // AF_FITQ_WS_LAZY, AF_WIN3_PIPE
    bool     vision = true;           // the checkpoint has a vision tower
    int      vision_rank = 1;
    bool     vis_compact = false, vis_alias = false, vis_streamed = false;
    int64_t  debt_mib = 0;            // AF_MEM_DEBT_MIB
    int64_t  session_mib = 0;         // AF_SESSION_STAGING_MIB with AF_SESSION_DISK=1

    bool vision_here() const { return vision && rank == vision_rank; }
};
// The setting that leaves the pipelined TP=2 prefill path (AF_ASWITCH in af_arena.def), or an empty string.
std::string af_slow_prefill_switch();
// Everything except model paths and `pca`, from the knobs and the environment.
AfMemSetup af_mem_setup(const RuntimeConfig& rt, const ModelConfig& cfg);

// Everything allocated before the optional shadows are chosen, except weights and vision tower. Empty with `err` set on a bad arena.
AfMemItems af_mem_early(const AfMemSetup& s, std::string& err);
// Allocated after that: what AF_MEM_DEBT=1 keeps free on top of the reserve. The last item is AF_MEM_DEBT_MIB.
AfMemItems af_mem_late(const AfMemSetup& s);

// Resident bytes of one checkpoint tensor on this rank, before anything is loaded. Added up over all tensors, the result is within
// 0.02 % of the exact sum of memplan.py. `rows` is the first dimension of the tensor's shape.
uint64_t af_mem_tensor_bytes(const AfMemSetup& s, const std::string& name, uint64_t bytes, int64_t rows);
uint64_t af_mem_draft_head_bytes(const AfMemSetup& s);  // not in the checkpoint: the PCA draft head, or an MXFP4 copy of the LM head

// Order of the optional shadows from AF_SHADOW_ORDER: 0 = BF16, 1 = u8 rerank, 2 = INT8 matrices. False when a name is wrong or missing.
bool af_shadow_order(const std::string& text, int order[3]);

// One tensor of the checkpoint headers. The loader calls g_af_admit, when set, before it allocates anything, and stops on false.
struct AfTensorSize {
    std::string name;
    uint64_t    bytes = 0;
    int64_t     rows  = 0;
};
extern std::function<bool(const ModelConfig&, const std::vector<AfTensorSize>&)> g_af_admit;

uint64_t af_fitq_workspace_bytes(int max_batch, bool inter_slim = false);  // one stream workspace of src/kernels/fitq_kernels.cu
int      fitq_workspace_sets();                   // sets allocated now (fitq_kernels.cu)

std::string af_mem_text(const AfMemItems& items);  // "kv 17.93, scratch 6.14 GiB", items above 0.05 GiB

} // namespace nc
