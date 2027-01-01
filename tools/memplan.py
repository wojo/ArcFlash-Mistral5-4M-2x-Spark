#!/usr/bin/env python3
"""memplan: does this configuration fit into the memory of two DGX Sparks? Computes the bytes of both ranks before anything is loaded.

Every number is arithmetic from the checkpoint headers and from the allocation code of the engine, except the rows marked "est".
Reads safetensors HEADERS only (or a saved table), needs no GPU and no packages, contacts nothing. Run it with python3 -I.

  memplan.py                                        upstream settings, built-in header table of the Flash FITQ2 checkpoint
  memplan.py --set AF_POOL_TOKENS=4194304 --set AF_KV_SPLIT=2 --set AF_SLOTS=8 --set AF_RESERVE_GIB=4
  memplan.py --presets arcflash/presets --preset turbo --set AF_CHUNK=32768 --idle-gib 118.8,118.9 --json
  memplan.py --presets arcflash/presets --matrix    one line per preset
  memplan.py --layout --preset ... --set ...        offsets of the scratch arena
  memplan.py --compare engine.log --preset ...      plan against the [af-mem] line of a running engine (AF_MEM_REPORT=1)

Exit code: 0 fits, 1 input or self-check error, 3 refused (reasons are printed and in "errors" of the JSON output).
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import sys

MiB = 1 << 20
GiB = 1 << 30
HERE = os.path.dirname(os.path.abspath(__file__))

# Flash model
D, V, L, E, TOPK_MOE = 5632, 262144, 1536, 512, 10
KV_PAGE, IDX_PAGE, PAGE_TOKENS, KV_LAYERS = 256 * 528, 256 * 132, 256, 13

# Estimates. They are replaced by measured values through --residual-gib, --calib and --idle-gib.
RESIDUAL_GIB = 4.3      # CUDA context, page tables, 2 MiB rounding, NCCL, graphs, host memory of the engine, containers
IDLE_GIB = 118.9        # MemAvailable of an idle DGX Spark
HTTP_WORKER_MIB = 280   # one HTTP worker process
IMAGE_RING_MIB = 81.4   # shared memory for incoming images

# --------------------------------------------------------------------------------------------------------------------------------
# configuration. Names are those of the launcher and of include/af_knobs.def, defaults are upstream's
# --------------------------------------------------------------------------------------------------------------------------------
# Settings of the engine that leave the pipelined prefill path when they are 0: AF_ASWITCH in include/af_arena.def
SWITCHES = ("NC_FITQ2_TP2_SCRATCH_OPT NC_FITQ2_WIDE_FFN NC_GDP_WY_FUSE_CONV NC_PREFILL_RDMA_OVERLAP NC_PREFILL_RDMA_WIN2 "
            "NC_PREFILL_P2B_PIPE NC_FITQ2_MOE_OG10 NC_FITQ2_MOE_M64 NC_FITQ2_MOE_K128 NC_FITQ2_MOE_OGROUPED NC_MTP_CACHE_ONLY").split()
DEFAULTS = {
    "AF_POOL_TOKENS": 1638400, "AF_KV_SPLIT": 0, "AF_KV_ATTIC": 0, "AF_SLOTS": 4, "AF_CTX": 1048576, "AF_CHUNK": 16384, "AF_PREFIX_ENTRIES": 16,
    "AF_RESERVE_GIB": 5.0, "AF_MEMGUARD_GIB": 2.0, "AF_MTP": 3, "AF_MTP_MXFP4": 0, "AF_DECODE_FQ3P5_SHADOW": 0, "AF_FQ3P5_MIN": 0, "AF_FQ3P5_MAX": 0, "AF_HTTP_WORKERS": 2,
    "AF_SCRATCH_ARENA": 0, "AF_ARENA_QB_SLIM": 0, "AF_ARENA_SEQ_SLIM": 0, "AF_MOE_WAVE_ACCUM": 0, "AF_SCRATCH_CANARY": 0, "AF_MEM_DEBT": 0, "AF_MEM_DEBT_MIB": 0, "AF_SHADOW_ORDER": "bf16,u8,optc",
    "AF_SHADOW_SYMMETRIC": 0, "AF_SHADOW_RECHECK": 0, "AF_FITQ_WS_LAZY": 0, "AF_VISION_COMPACT": 0, "AF_VISION_ARENA_ALIAS": 0, "AF_VISION_STATUS": 1,
    "AF_VISION_RESIDENCY": "resident", "AF_IMG_EMBED_WINDOW": 0,
    "AF_MOE_EARLY": 0, "AF_TP2_SEQ_TRUNK": 0, "AF_QP_SMQA": 0, "AF_OWNER_FFN": 0, "AF_QP_LOCAL_FFN": 0, "AF_GDP_OWNER_WO": 0, "AF_LAZY_NCCL": 0, "AF_PREFILL_YIELD": 0, "AF_PF_CURSOR_TP2": 0, "AF_FFN_ROWS_FIX": 1, "AF_WIN3_PIPE": 0,
    "AF_KV_SPLIT_SCRATCH": "own", "AF_KV_SPLIT_UNION_TOKENS": 0, "AF_SESSION_DISK": 0, "AF_SESSION_STAGING_MIB": 128,
    "NC_PREFILL_BF16_SHADOW": 2, "NC_FITQ2_PCA_U8_SHADOW": 1, "NC_FITQ2_OPTC_SHADOW": 1, "NC_FITQ2_TP2_VISION_RANK1": 1,
    # not settings of the engine, only of the plan
    "PLAN_PCA": 1, "PLAN_VISION": 1, "PLAN_IMAGES": 8, "PLAN_IMAGE_SIDE": 1540, "PLAN_SESSIONS_MIB": 0, "PLAN_MTP_LATENT": "bf16",
    "PLAN_FFN_FULL": 0,      # set by settle()
    "NC_DENSE_PREFILL_MX8": 0, **dict.fromkeys(SWITCHES, 1),
}
ALIASES = {
    "NC_SPARK_MEM_RESERVE_GIB": "AF_RESERVE_GIB", "NC_PREFIX_GLOBAL_LRU": "AF_PREFIX_ENTRIES",
    "pool_tokens": "AF_POOL_TOKENS", "kv_split": "AF_KV_SPLIT", "slots": "AF_SLOTS", "max_seq_len": "AF_CTX", "chunk": "AF_CHUNK",
    "prefix_entries": "AF_PREFIX_ENTRIES", "reserve_gib": "AF_RESERVE_GIB", "floor_gib": "AF_MEMGUARD_GIB", "mtp_steps": "AF_MTP",
    "http_workers": "AF_HTTP_WORKERS", "arena": "AF_SCRATCH_ARENA", "arena_slim": "AF_ARENA_QB_SLIM", "arena_seq_slim": "AF_ARENA_SEQ_SLIM", "moe_wave_accum": "AF_MOE_WAVE_ACCUM", "lazy_ws": "AF_FITQ_WS_LAZY", "img_window": "AF_IMG_EMBED_WINDOW",
    "vision_arena_alias": "AF_VISION_ARENA_ALIAS", "vision_mode": "AF_VISION_RESIDENCY", "moe_early": "AF_MOE_EARLY",
    "seq_trunk": "AF_TP2_SEQ_TRUNK", "qp_smqa": "AF_QP_SMQA", "owner_ffn": "AF_OWNER_FFN", "qp_local_ffn": "AF_QP_LOCAL_FFN", "gdp_owner_wo": "AF_GDP_OWNER_WO", "lazy_nccl": "AF_LAZY_NCCL", "sessions_mib": "PLAN_SESSIONS_MIB",
}


class PlanError(Exception):
    pass


def set_key(cfg, key, value, notes, where):
    """Applies one KEY=VALUE. Settings without an effect on memory are noted, unknown words are errors."""
    value = str(value).strip()
    if key == "NC_KV_POOL_PAGES":
        key, value = "AF_POOL_TOKENS", str(_int(key, value) * PAGE_TOKENS)
    key = ALIASES.get(key, key)
    if key not in cfg:
        if not re.fullmatch(r"(AF|NC|NCCL|CUDA)_\w+", key):
            raise PlanError(f"{where}: unknown setting {key}")
        if where == "--set":
            notes.append(f"{key} has no effect on this plan")
        return
    kind = type(DEFAULTS[key])
    if kind is str:
        cfg[key] = value
    elif kind is float:
        try:
            cfg[key] = float(value)
        except ValueError:
            raise PlanError(f"{where}: {key}={value} is not a number") from None
        if not math.isfinite(cfg[key]):
            raise PlanError(f"{where}: {key}={value} is not a number")
    else:
        cfg[key] = _int(key, {"off": "0", "on": "1", "auto": "2"}.get(value, value))


def _int(key, value):
    try:
        return int(value)
    except ValueError:
        raise PlanError(f"{key}={value} is not an integer") from None


def read_preset(folder, name, _seen=()):
    """KEY=VALUE pairs of a launcher preset. Understands @include, a leading ? and comments, ignores the other @ directives."""
    if not re.fullmatch(r"[\w.-]+", name):
        raise PlanError(f"bad preset name {name!r}")
    if name in _seen:
        raise PlanError(f"preset {name} includes itself")
    path = os.path.join(folder, name + ".conf")
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise PlanError(f"cannot read preset {name}: {e.strerror}") from None
    out = []
    for no, line in enumerate(lines, 1):
        line = line.split("#", 1)[0].strip()
        if line.startswith("@include "):
            out += read_preset(folder, line.split(None, 1)[1].strip(), _seen + (name,))
        elif line and not line.startswith("@"):
            k, eq, v = line.lstrip("?").partition("=")
            if not eq:
                raise PlanError(f"preset {name} line {no}: expected NAME=value")
            out.append((k.strip(), v.strip()))
    return out


def make_config(pairs, notes, where="--set"):
    cfg = dict(DEFAULTS)
    for k, v in pairs:
        set_key(cfg, k, v, notes, where)
    return cfg


def settle(cfg, notes):
    """What the engine makes of settings that exclude each other: away from the pipelined prefill path there is no arena, and
    AF_FFN_ROWS_FIX gives the FFN scratch all rows of a chunk. Same rule as af_mem_setup()."""
    slow = [f"{n}=0" for n in SWITCHES if not cfg[n]] + ["NC_DENSE_PREFILL_MX8"] * bool(cfg["NC_DENSE_PREFILL_MX8"] & 15)
    if not slow:
        return cfg
    cfg = dict(cfg, AF_SCRATCH_ARENA=0, AF_ARENA_QB_SLIM=0, AF_ARENA_SEQ_SLIM=0, AF_MOE_WAVE_ACCUM=0, AF_SCRATCH_CANARY=0, AF_VISION_ARENA_ALIAS=0, PLAN_FFN_FULL=int(bool(cfg["AF_FFN_ROWS_FIX"])))
    notes.append(f"{slow[0]} changes the prefill path: no scratch arena" + ", FFN scratch for a whole chunk" * cfg["PLAN_FFN_FULL"])
    return cfg


# --------------------------------------------------------------------------------------------------------------------------------
# checkpoint headers: name -> (dtype, shape, bytes)
# --------------------------------------------------------------------------------------------------------------------------------
def headers_from_model(model_dir):
    out = {}
    files = sorted(glob.glob(os.path.join(glob.escape(model_dir), "*.safetensors")))
    if not files:
        raise PlanError(f"no .safetensors files in {model_dir}")
    for p in files:
        size = os.path.getsize(p)
        with open(p, "rb") as f:
            head = f.read(8)
            n = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
            if n <= 0 or n > 256 * MiB or 8 + n > size:
                raise PlanError(f"bad safetensors header in {p}")
            try:
                hdr = json.loads(f.read(n))
            except ValueError:
                raise PlanError(f"bad safetensors header in {p}") from None
        for k, m in hdr.items():
            if k == "__metadata__":
                continue
            a, b = m["data_offsets"]
            if not 0 <= a <= b or 8 + n + b > size:
                raise PlanError(f"tensor {k} runs past the end of {p}")
            out[k] = (m["dtype"], tuple(m["shape"]), b - a)
    return out


NUM = re.compile(r"(?<=layers\.)\d+|^L\d+")


def used(name):
    """Tensors the plan looks at. All experts of a layer have equal shapes, so expert 0 is enough."""
    return "__fitq_" not in name and not re.search(r"\.experts\.[1-9]", name)


def compact_table(T):
    rows = {}
    for name, (dt, shape, nb) in T.items():
        if not used(name):
            continue
        m = NUM.search(name)
        pat = name if not m else name[:m.start()] + ("L{}" if m[0].startswith("L") else "{}") + name[m.end():]
        rows.setdefault((pat, dt, tuple(shape), nb), []).append(int(m[0].lstrip("L")) if m else -1)
    return [[p, dt, list(sh), nb, sorted(ids)] for (p, dt, sh, nb), ids in sorted(rows.items())]


def expand_table(rows):
    T = {}
    for pat, dt, sh, nb, ids in rows:
        for i in ids:
            T[pat if i < 0 else pat.replace("{}", str(i), 1)] = (dt, tuple(sh), int(nb))
    return T


def load_tensors(model_dir=None, table=None):
    if model_dir:
        return headers_from_model(model_dir), model_dir
    path = table
    if path is None:
        path = find_file("memplan_flash_fitq2.json", ("", "../tools", "../../tools"))
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if "rows" in data:
            return expand_table(data["rows"]), path
        return {k: (v[0], tuple(v[1]), int(v[2])) for k, v in data.items()}, path
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        raise PlanError(f"cannot read the header table {path}: {e}") from None


def find_file(name, places):
    for p in places:
        q = os.path.normpath(os.path.join(HERE, p, name))
        if os.path.isfile(q):
            return q
    raise PlanError(f"{name} not found next to memplan.py")


# --------------------------------------------------------------------------------------------------------------------------------
# weights: replays load_nemochonk_weights() of src/weight_loader.cpp for the FITQ2 checkpoint
# --------------------------------------------------------------------------------------------------------------------------------
class Sum:
    def __init__(self):
        self.items = []

    def add(self, part, nbytes, n=1):
        self.items.append((part, int(nbytes) * n))

    def total(self):
        return sum(b for _, b in self.items)

    def by(self):
        d = {}
        for c, b in self.items:
            d[c] = d.get(c, 0) + b
        return d


def weights(T, rank, cfg):
    """Returns (weights, optional shadows in the order the engine asks for them)."""
    tp = 2
    a = Sum()

    def size(name):
        try:
            return T[name][2]
        except KeyError:
            raise PlanError(f"tensor {name} is missing, this is not the Flash FITQ2 checkpoint") from None

    def raw(part, name):
        a.add(part, size(name))

    def fitq(part, name, N, K, sign):
        size(sign)
        size(name + ".streams")
        words = T[name + ".streams"][1][2]
        a.add(part, (N // 16) * (K // 16) * words * 4)
        a.add(part, N * 4)
        a.add(part, K // 32 * 4)
        if name + ".out_signs" in T:
            a.add(part, N // 32 * 4)

    def mxfp8(part, N, K):
        a.add(part, N * K)
        a.add(part, N * (K // 32))

    pca, mtp = cfg["PLAN_PCA"], cfg["AF_MTP"] > 0
    raw("tok_embeddings", "tok_embeddings.weight")
    raw("norms", "wide_residual_readout.read_logit")
    raw("norms", "norm.weight")
    vl = V // tp
    fitq("lm_head_fq6", "output.weight", vl, D, "HEAD.in.lm_head.signs")
    if not pca and mtp:
        a.add("mxfp4_draft_head", vl * (D // 2) + vl * (D // 32))
    optc = {g: [] for g in ("shared_w1", "dense", "gdp_wo", "smqa", "routed_down", "shared_w2", "routed_up")}
    count = dict(gdp=0, smqa=0, moe=0, dense=0)
    for i in sorted({int(k.split(".")[1]) for k in T if k.startswith("layers.")}):
        p = f"layers.{i}"
        if p + ".attention_norm.weight" in T:
            for s in ("attention_norm.weight", "attention_connection.reader.read_logit", "attention_connection.writer.write_logit",
                      "attention_connection.writer.discount.retention_logit"):
                raw("norms", f"{p}.{s}")
            if p + ".attention.w_decay.weight" in T:
                count["gdp"] += 1
                o = 2560 // tp
                fitq("gdp_wqkv_gate", p + ".attention.wq.weight", 30720 // tp, D, f"L{i}.in.attention.wq.signs")
                a.add("gdp_decay_beta", 160 // (1 if cfg["AF_TP2_SEQ_TRUNK"] else tp) * D * 2)
                fitq("gdp_wo", p + ".attention.wo.weight", D, o, f"L{i}.in.attention.wo.signs")
                if cfg["AF_GDP_OWNER_WO"]:
                    fitq("gdp_owner_wo_peer", p + ".attention.wo.weight", D, o, f"L{i}.in.attention.wo.signs")
                a.add("gdp_misc", 28160 // tp * 4 * 2 + 40 // tp * 2 * 2 + o * 2)
                optc["gdp_wo"].append(D * o)
            else:
                count["smqa"] += 1
                q = 8192 // tp
                fitq("smqa_wqkv", p + ".attention.wq.weight", q + 512, D, f"L{i}.in.attention.wq.signs")
                fitq("smqa_wo", p + ".attention.wo.weight", D, q, f"L{i}.in.attention.wo.signs")
                if cfg["AF_QP_SMQA"]:
                    fitq("qp_smqa_wq", p + ".attention.wq.weight", q, D, f"L{i}.in.attention.wq.signs")
                    fitq("qp_smqa_wo", p + ".attention.wo.weight", D, q, f"L{i}.in.attention.wo.signs")
                for s in ("q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias"):
                    raw("smqa_indexer", f"{p}.attention.indexer.{s}")
                fitq("smqa_indexer", p + ".attention.indexer.wq_b.weight", 1024, D, f"L{i}.in.attention.indexer.wq_b.signs")
                a.add("smqa_indexer", 136 * D * 2)
                optc["smqa"] += [(q + 512) * D, D * q]
        if p + ".ffn_norm.weight" not in T:
            continue
        for s in ("ffn_norm.weight", "ffn_connection.reader.read_logit", "ffn_connection.writer.write_logit",
                  "ffn_connection.writer.discount.retention_logit"):
            raw("norms", f"{p}.{s}")
        if p + ".ffn.ffn.w1.weight.streams" in T:
            count["dense"] += 1
            h = 22528 // tp
            fitq("dense_ffn", p + ".ffn.ffn.w1.weight", h, D, f"L{i}.in.ffn.ffn.w1.signs")
            fitq("dense_ffn", p + ".ffn.ffn.w2.weight", D, h, f"L{i}.in.ffn.ffn.w2.signs")
            optc["dense"] += [h * D, h * D]
            continue
        count["moe"] += 1
        raw("norms", p + ".shortcut_moe_reader.read_logit")
        if p + ".shortcut_moe_pre_norm.weight" in T:
            raw("norms", p + ".shortcut_moe_pre_norm.weight")
        raw("moe_gate", p + ".gate.weight")
        raw("moe_gate", p + ".router_biases")
        raw("norms", p + ".routed_expert_norm.weight")
        fitq("moe_latent_proj", p + ".routed_expert_down_proj.weight", L, D, f"L{i}.in.routed_expert_down_proj.signs")
        fitq("moe_latent_proj", p + ".routed_expert_up_proj.weight", D, L, f"L{i}.in.routed_expert_up_proj.signs")
        sh = 7168 // tp
        fitq("shared_experts", p + ".shared_experts.w1.weight", sh, D, f"L{i}.in.shared_experts.w1.signs")
        fitq("shared_experts", p + ".shared_experts.w2.weight", D, sh, f"L{i}.in.shared_experts.w2.signs")
        if cfg["AF_OWNER_FFN"]:  # the other rank's halves, with their own row scales and signs
            fitq("owner_ffn_peer", p + ".shared_experts.w1.weight", sh, D, f"L{i}.in.shared_experts.w1.signs")
            fitq("owner_ffn_peer", p + ".shared_experts.w2.weight", D, sh, f"L{i}.in.shared_experts.w2.signs")
        optc["shared_w1"].append(sh * D)
        optc["shared_w2"].append(sh * D)
        optc["routed_down"].append(L * D)
        optc["routed_up"].append(L * D)
        size(p + ".experts.0.gate_up.streams")
        st = T[p + ".experts.0.gate_up.streams"][1]
        if st[0] != L // 16 or st[2] != 28:
            raise PlanError(f"{p}: unexpected expert shape {st}")
        blocks = st[1] * 16 // 128                                  # 128-wide expert blocks, rank 0 takes an odd one
        hl = (blocks // tp + (1 if rank < blocks % tp else 0)) * 128
        words = (hl // 16) * (L // 16) * 28
        a.add("experts_streams", E * words * 4, 2)
        a.add("experts_scales", E * hl * 4 + L // 32 * 4 + E * (hl // 32) * 4 + E * L * 4 + E * (hl // 32) * 4 + E * (L // 32) * 4)
    if count != dict(gdp=40, smqa=12, moe=36, dense=4):
        raise PlanError(f"unexpected block counts {count}")
    if mtp:
        mp = "mtp_layers.0"
        for s in ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", mp + ".attention_norm.weight", mp + ".ffn_norm.weight"):
            raw("norms", s)
        q = 8192 // tp
        mxfp8("mtp_dense_mxfp8", D, 2 * D)
        mxfp8("mtp_dense_mxfp8", q + 512, D)
        mxfp8("mtp_dense_mxfp8", D, q)
        mxfp8("mtp_dense_mxfp8", 1024, D)
        for s in ("q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias"):
            raw("smqa_indexer", f"{mp}.attention.indexer.{s}")
        a.add("smqa_indexer", 136 * D * 2)
        raw("moe_gate", mp + ".gate.weight")
        raw("moe_gate", mp + ".router_biases")
        raw("norms", mp + ".routed_expert_norm.weight")
        for N, K in ((L, D), (D, L)):
            if cfg["PLAN_MTP_LATENT"] == "bf16":
                a.add("mtp_latent_proj", N * K * 2)
            else:
                mxfp8("mtp_latent_proj", N, K)
        sh = 7168 // tp
        if mp + ".shared_experts.w1.weight" in T:
            mxfp8("mtp_shared", sh, D)
            mxfp8("mtp_shared", D, sh)
        if cfg["AF_MTP_MXFP4"]:
            # Keep all rows for eager drafts. Only the shared matrices are TP slices at load.
            for n, k in ((D, 2 * D), (sh, D), (D, sh), (L, D), (D, L)):
                a.add("mtp_draft_mxfp4", n * (k // 2 + k // 32))
        a.add("mtp_experts_mxfp4", E * sh * (L // 2) + E * sh * (L // 32) + E * (sh // 32) * (L // 256) * 4352)
    if has_vision(cfg, rank):
        for k, (_, _, nb) in T.items():
            if k.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")):
                a.add("vision", nb)
    if pca:
        a.add("pca_draft_head", 256 * D * 2 + vl * 256 + vl * 4)
    # optional copies (engine.cu, sections 2, 2B and 2C of warmup)
    sh = {"bf16": [], "u8": [], "optc": []}
    if cfg["NC_PREFILL_BF16_SHADOW"] and mtp:
        sh["bf16"] = [D * 2 * D * 2, (8192 // tp + 512) * D * 2]
    if pca and cfg["NC_FITQ2_PCA_U8_SHADOW"]:
        sh["u8"] = [vl * D]
    if cfg["NC_FITQ2_OPTC_SHADOW"]:
        sh["optc"] = [b for g in optc.values() for b in g]
    mode = cfg["AF_DECODE_FQ3P5_SHADOW"]
    if mode:
        # Both matrices in each pair are admitted together. FITQ signs are
        # shared. The latent copies own all rows even when decode slices them.
        def pair(n, k):
            return (n + k) * D * 7 // 16 + (n + D) * 4

        sh["fq3p5"] = ([pair(30720 // tp, 2560 // tp)] * count["gdp"] +
                       [pair(7168 // tp, 7168 // tp)] * count["moe"] +
                       [pair(22528 // tp, 22528 // tp)] * count["dense"])
        if mode == 1 and cfg["AF_FQ3P5_MAX"] > 0:
            sh["fq3p5"] = sh["fq3p5"][:cfg["AF_FQ3P5_MAX"] // 2]
        if mode == 2:
            full = sum(sh["fq3p5"]) + count["smqa"] * pair(8192 // tp + 512, 8192 // tp) + count["moe"] * pair(L, L)
            sh["fq3p5"] = [full]  # all or nothing
    return a, sh


def vision_rank(cfg):
    return 1 if cfg["NC_FITQ2_TP2_VISION_RANK1"] else 0


def has_vision(cfg, rank):
    return bool(cfg["PLAN_VISION"]) and rank == vision_rank(cfg)


# --------------------------------------------------------------------------------------------------------------------------------
# vision: ensure_vision_arena() of src/kernels/vision_kernels.cu, include/af_vision_plan.h
# --------------------------------------------------------------------------------------------------------------------------------
VD, VFF, VPATCH = 2048, 6144, 3 * 14 * 14
VISION_LAYERS = 30
VISION_LAYER_BYTES = (6144 + 2048 + 12288 + 6144) * 2048 * 2 + 2 * 2048 * 2      # wqkv, wo, w13, w2, two norms
VISION_SLOTS, VISION_STAGING = 2, 4 * 8 * MiB


def al(x, a):
    return (x + a - 1) // a * a


def vision_mlp_rows(n_p):
    """Rows of one MLP step. Above 6000 patches the encoder runs the MLP in two halves."""
    if n_p <= 6000:
        return n_p
    return max(6000, n_p - ((n_p // 2) & ~31))


def vision_work(cfg, height, width):
    """Work buffers of one image. Same formula as af_vision_layout()."""
    n_p, n_m = (height // 14) * (width // 14), (height // 28) * (width // 28)
    a = lambda b: al(b, 256)
    first = a(3 * height * width * 4) + a(n_p * VPATCH * 2)
    last = a(n_m * VD * 4 * 2) + a(n_m * VD * 2) + a(n_m * D * 2)
    keep = 4 * a(n_p * VD * 2)                                       # x, norm, attention output, r
    qkv = a(n_p * 3 * VD * 2)
    if cfg["AF_VISION_COMPACT"]:
        rows = vision_mlp_rows(n_p)
        return keep + a(rows * VFF * 2) + max(first, last, qkv, a(rows * 2 * VFF * 2))
    return keep + first + last + qkv + a(n_p * 2 * VFF * 2) + a(n_p * VFF * 2)


def vision_upstream(cfg, height, width):
    """The separate allocations of upstream, without rounding."""
    n_p, n_m = (height // 14) * (width // 14), (height // 28) * (width // 28)
    return 3 * height * width * 4 + n_p * 2 * (VPATCH + 4 * VD + 3 * VD + 3 * VFF) + n_m * 2 * (5 * VD + D)


def streamed(cfg):
    return cfg["AF_VISION_RESIDENCY"] != "resident"


def vision_slot_bytes(cfg):
    return VISION_SLOTS * al(VISION_LAYER_BYTES, 4096) if streamed(cfg) else 0


# --------------------------------------------------------------------------------------------------------------------------------
# scratch: allocate_scratchpads() of src/engine.cu, TP=2 FITQ2
# --------------------------------------------------------------------------------------------------------------------------------
def scratch_separate(B, cfg, rank):
    """Buffers that never move into the arena."""
    slots = max(1, cfg["AF_SLOTS"])
    win, props = max(32, slots * 8), max(5, slots * 4)
    cursor = min(4096 if cfg["AF_PF_CURSOR_TP2"] else 2048, B)
    s = {"d_tokens": B * 4, "w_dequant": 128 * MiB, "mtp_hidden": min(B, 2048) * D * 2, "mtp_prev_h": max(win, 2048) * D * 2,
         "logits_f32": 32 * V * 4, "logits_local_f32": 32 * (V // 2) * 4, "mtp_draft_probs": 4 * V * 4,
         "cursor_wide_streams": cursor * 3 * D * 2}
    small = D * 2 + 16 * 256 * 4 + V * 4 + 2 * 16 * 4096 * 4 + win * 4 * (4 + 6)
    small += props * (4096 * 4 + 4096 * 8 + 4 + 8 + 8192 * 4) + 32 * 64 * (4 + 4 + 8 * 3 + 4)
    small += max(32 * 2048, 16384) * 8 + props * 4096 * 4 + slots * D * 2 * 2 + cursor * 4
    s["small_buffers"] = small
    if cfg["PLAN_VISION"]:
        if has_vision(cfg, rank):
            s["vision_embed_slab"] = 55 * 55 * D * 2
        s["vision_img_idx"] = 16384 * 4
    return s


def scratch_upstream(B, cfg):
    """The buffers the arena replaces, in upstream's layout with its alias pool."""
    mib = lambda x: al(x, MiB)
    ro, sao = B * D * 2, B * 8192
    off_fh = 16 * MiB + mib(ro)
    off_iqf = max(2 * MiB + mib(sao), off_fh) + mib(ro) + mib(B * 8192) + mib(B * 2048)
    og10 = ((L >> 7) * 164 + 31) & ~31
    ffn = lambda rows: B if cfg["PLAN_FFN_FULL"] else min(B, rows)
    return {"wide_streams": B * 3 * D * 2, "normed_a": ro, "normed_b": ro, "normed_ffn": ffn(1024) * D * 2, "mixer_out": ro,
            "shared_out": ro, "gdp_qkv_gate": B * 15360 * 2, "gdp_qkv_conv": min(B, 2048) * 14080 * 2, "gdp_dec_beta": B * 160,
            "gdp_attn_out": B * 2560, "gdp_norm_out": B * 2560, "idx_weights": B * 32, "idx_scores": 32 * cfg["AF_CTX"] * 4,
            "moe_router_logits": B * E * 4, "moe_topk": B * TOPK_MOE * 8, "moe_latent_in": B * L * 2,
            "moe_inter_pool": max(B * TOPK_MOE * 3584, 32 * TOPK_MOE * 3584 * 2, off_fh + ro, off_iqf + B * 1024),
            "moe_accum_f32": min(B, 2048) * L * 4, "moe_latent_o": B * L * 2, "moe_latent_n": B * L * 2,
            "moe_x_grouped": max(B * TOPK_MOE * 4, 32 * TOPK_MOE * L * 2),
            "moe_o_grouped": max(B * TOPK_MOE * og10, 32 * TOPK_MOE * L * 2), "moe_gather": B * TOPK_MOE * 8,
            "ffn_inter": ffn(1024) * 22528, "mtp_embed": min(B, 2048) * D * 2, "mtp_concat": min(B, 2048) * 4 * D,
            "mtp_res": min(B, 2048) * D * 2}


def attic_savings(cfg):
    """Conditional on two imported 2044 MiB loans. Round the local KV tail to whole slices."""
    if not cfg["AF_KV_ATTIC"]:
        return 0
    split = cfg["AF_KV_SPLIT"] == 2
    pages = cfg["AF_POOL_TOKENS"] // PAGE_TOKENS
    kv = KV_LAYERS * (pages // 2 + 1 if split else pages) * KV_PAGE
    if kv <= 2044 * MiB:
        return 0
    if split and (not cfg["AF_SCRATCH_ARENA"] or cfg["AF_KV_ATTIC"]) and cfg["AF_KV_SPLIT_SCRATCH"] == "own":
        kv += ((cfg["AF_KV_SPLIT_UNION_TOKENS"] or cfg["AF_CTX"]) + 511) // 512 * KV_PAGE
    return 2044 * MiB - (al(kv, 2 * MiB) - kv)


def hist_bytes(tokens):
    """Gather scratch of the split KV cache. Same as af_hist_bytes() and kvs_scratch_bytes()."""
    return ((tokens + 511) // 512 + 1) * (KV_PAGE + IDX_PAGE)


def fitq_workspace(B, inter_slim=False):
    """One stream workspace of src/kernels/fitq_kernels.cu."""
    r = (max(4096, B) + 4095) // 4096
    r_inter = 1 if inter_slim else r
    return (r * 4096 * 2048 + r * 4096 * 2048 // 128 * 4 + r * 4096 * 4 + 16 * 5632 * 4 + 64 + 2 * 512 * 22528 * 2
            + 512 * 4 * 3 + 513 * 4 + 8 + 2 * 8192 * 16 + r_inter * 40960 * 32 * 4)


# --------------------------------------------------------------------------------------------------------------------------------
# scratch arena: the planner of src/af/af_scratch_arena.cpp, reading the same table (include/af_arena.def)
# --------------------------------------------------------------------------------------------------------------------------------
FEATURES = {"BASE": 0, "KVS": 1, "EARLY": 2, "SEQ": 4, "VIS": 8, "PAUSE": 16, "SLIM": 32, "SEQSLIM": 64, "WACC": 128}
SMALL_ROWS, PAUSE_ROWS, SLIM_ROWS, SHARED_ROWS, WACC_OG_ROWS, ARENA_ITERS, ARENA_GUARD = 1024, 2048, 4096, 9216, 32, 3000, 64 * 1024
SLIM_SEQ_DROP = frozenset(("normed_ffn", "ffn_inter", "moe_accum_f32"))
SLIM_WACC_SEQ_DROP = frozenset(("normed_ffn", "ffn_inter", "moe_o_grouped"))
SEQSLIM_REPLACED = frozenset(("QB", "QBS", "QD"))


def a8_row_bytes(dim):
    return dim + (dim >> 7) * 4 + 4


def read_arena_def(path=None):
    path = path or find_file("af_arena.def", ("", "../include", "../../include"))
    bufs, phases = [], []
    feat = lambda s: sum(FEATURES[x] for x in s.split("|"))
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("AF_ABUF("):
                m = re.match(r'AF_ABUF\((\w+),\s*(\d+),\s*(\d+),\s*(\d+),\s*([\w|]+),\s*([\w|]+),\s*"', line)
                bufs.append((m[1], int(m[2]), int(m[3]), int(m[4]), feat(m[5]), set(m[6].split("|"))))
            elif line.startswith("AF_APHASE("):
                m = re.match(r'AF_APHASE\((\w+),\s*([\w|]+),\s*"([^"]*)",\s*"([^"]*)",', line)
                phases.append((m[1], feat(m[2]), m[3].split(), [u.split(":") for u in m[4].split()]))
    if not bufs or not phases:
        raise PlanError(f"{path} has no arena table")
    return bufs, phases


class Arena:
    """Offsets of all buffers for one chunk size and feature set. Deterministic, equal to the engine's."""

    def __init__(self, table, B, features, ext, guard=0):
        bufs, phases = table
        rows_small = PAUSE_ROWS if features & FEATURES["PAUSE"] else SMALL_ROWS
        seq_slim = (features & (FEATURES["SEQ"] | FEATURES["SEQSLIM"])) == (FEATURES["SEQ"] | FEATURES["SEQSLIM"])
        self.full, self.small, self.flags = {}, {}, {}
        for n, row, rows, fixed, feature, flags in bufs:
            if feature & ~features:
                continue
            if "EXT" in flags:
                full = small = ext[n]
            elif seq_slim and n == "normed_a":
                full = max(a8_row_bytes(row // 2) * B, row * min(B, SLIM_ROWS))
                small = row * min(B, rows_small)
            else:
                if "WACC32" in flags and features & FEATURES["WACC"]:
                    cap = min(WACC_OG_ROWS, B)
                elif "WACCFULL" in flags and features & FEATURES["WACC"]:
                    cap = B
                elif seq_slim and n == "wide_streams":
                    cap = max(B // 2, min(B, 2048))
                elif seq_slim and n in ("normed_b", "routed_out", "moe_router_logits"):
                    cap = max(B // 2, min(B, SLIM_ROWS))
                elif seq_slim and n == "shared_out":
                    cap = min(B, SHARED_ROWS)
                elif "SLIM4K" in flags and features & FEATURES["SLIM"]:
                    cap = min(SLIM_ROWS, B)
                elif "SEQFULL" in flags and features & FEATURES["SEQ"]:
                    cap = max(B // 2, min(rows, B)) if features & FEATURES["SLIM"] else B
                else:
                    cap = B if rows == 0 else min(rows, B)
                full, small = max(row * cap, fixed), max(row * min(cap, rows_small), fixed)
            if "PAUSED" in flags and features & FEATURES["PAUSE"]:
                flags = flags | {"PERSIST"}
            self.full[n], self.small[n], self.flags[n] = full + guard, small + guard, flags
        self.names = list(self.full)
        act = {}
        for p in phases:
            if p[1] & ~features or (seq_slim and p[0] in SEQSLIM_REPLACED):
                continue
            pn, pf, nx, us = p[0], p[1], list(p[2]), [list(u) for u in p[3]]
            if seq_slim:
                if pn == "QE":
                    nx = ["QM0"]
                    us = [["w", "wide_streams"], ["w", "final_hidden"]]
                elif pn in ("QR", "QN", "QNH"):
                    us = us + [["w", "routed_out"]]
                elif pn in ("QSA", "QSH"):
                    us = us + [["r", "routed_out"]]
                elif pn == "QM":
                    us = [u for u in us if u[1] not in ("normed_a", "gdp_qkv_conv")]
                elif pn == "QMH":
                    us = [u for u in us if u[1] != "gdp_qkv_conv"]
            act[pn] = (pn, pf, nx, us)
        self._live(act, bool(features & FEATURES["SLIM"]), bool(features & FEATURES["WACC"]))
        self._solve()
        self.verify()

    def _live(self, act, slim=False, wacc=False):
        drop = SLIM_WACC_SEQ_DROP if wacc else SLIM_SEQ_DROP
        def keep(pfeat, n):
            return n in self.full and not (slim and (pfeat & FEATURES["SEQ"]) and n in drop)
        use = {p: {k: {n for m, n in u if m in k and keep(pf, n)} for k in ("rt", "w", "s")} for p, (_, pf, _, u) in act.items()}
        succ = {p: [q for q in e[2] if q in act] for p, e in act.items()}
        live = {p: set() for p in act}
        changed = True
        while changed:
            changed = False
            for p in reversed(list(act)):
                out = set().union(*(live[q] for q in succ[p]))
                if out & use[p]["s"]:
                    raise PlanError(f"arena table: phase {p} leaves undefined content that is read later")
                new = use[p]["rt"] | (out - use[p]["w"] - use[p]["s"])
                if new != live[p]:
                    live[p], changed = new, True
        self.use, self.succ = use, succ
        self.occupied = {p: live[p] | set().union(*use[p].values()) | set().union(*(live[q] for q in succ[p])) for p in act}
        for p in ("IDLE", "YIELD", "HOLD"):
            if p in act and any("PERSIST" not in self.flags[n] for n in live[p]):
                raise PlanError(f"arena table: content read at {p} is never written")
        sums = {p: sum(self.full[n] for n in o) for p, o in self.occupied.items()}
        self.floor_phase = max(sums, key=sums.get)
        self.floor = sums[self.floor_phase]

    def _pair(self, a, b, together):
        if together:
            return self.full[a], self.full[b]
        fa, fb = self.flags[a], self.flags[b]
        if "EXCL" in fa or "EXCL" in fb:
            return 0, 0
        return (self.full if "PERSIST" in fa else self.small)[a], (self.full if "PERSIST" in fb else self.small)[b]

    def _solve(self):
        names, n = self.names, len(self.names)
        occ = [frozenset(o) for o in self.occupied.values()]
        P = [[self._pair(a, b, any(a in o and b in o for o in occ)) for b in names] for a in names]
        full = [self.full[x] for x in names]

        def place(order, limit):
            off, top = [0] * n, 0
            for k, x in enumerate(order):
                rel = [(off[m], P[m][x][0], P[m][x][1]) for m in order[:k]]
                rel = [r for r in rel if r[1] and r[2]]
                for c in sorted({0} | {al(p + la, MiB) for p, la, _ in rel}):
                    if all(c >= p + la or p >= c + lb for p, la, lb in rel):
                        off[x] = c
                        break
                top = max(top, off[x] + full[x])
                if limit and top >= limit:
                    return None, 0
            return off, top

        cur = sorted(range(n), key=lambda i: (-full[i], i))
        best, top = place(cur, 0)
        goal, s = al(self.floor, MiB), 12345
        for _ in range(ARENA_ITERS):
            if top <= goal:
                break
            s = (s * 1103515245 + 12345) & 0x7FFFFFFF
            i = (s >> 8) % n
            s = (s * 1103515245 + 12345) & 0x7FFFFFFF
            j = (s >> 8) % n
            if i == j:
                continue
            cur[i], cur[j] = cur[j], cur[i]
            off, t = place(cur, top + 1)
            if off is not None:
                best, top = off, t
            else:
                cur[i], cur[j] = cur[j], cur[i]
        self.off = dict(zip(names, best))
        self.total = al(top, MiB)

    def verify(self):
        """Sweeps sorted address ranges per phase. Does not use the pair table of the placement."""
        def sweep(where, items):
            end, last = 0, ""
            for a, b, n in sorted(items):
                if a < end:
                    raise PlanError(f"arena overlap ({where}): {last} and {n}")
                if b > end:
                    end, last = b, n
        for p, o in self.occupied.items():
            sweep("phase " + p, [(self.off[n], self.off[n] + self.full[n], n) for n in o])
        rest = [n for n in self.names if "EXCL" not in self.flags[n]]
        sweep("decode window", [(self.off[n], self.off[n] + (self.full if "PERSIST" in self.flags[n] else self.small)[n], n) for n in rest])
        if max(self.off[n] + self.full[n] for n in self.names) > self.total:
            raise PlanError("arena too small")


_arenas = {}


def arena_for(cfg, rank, table):
    f = FEATURES["KVS"] if (cfg["AF_KV_SPLIT"] == 2 and not cfg["AF_KV_ATTIC"]) else 0
    if cfg["AF_MOE_EARLY"] or cfg["AF_SCRATCH_ARENA"] == 2:
        f |= FEATURES["EARLY"]
    if cfg["AF_TP2_SEQ_TRUNK"]:
        f |= FEATURES["SEQ"]
    if cfg["AF_PREFILL_YIELD"] or cfg["AF_SCRATCH_ARENA"] == 2:
        f |= FEATURES["PAUSE"]
    if cfg["AF_VISION_ARENA_ALIAS"] and has_vision(cfg, rank):
        f |= FEATURES["VIS"]
    if cfg["AF_ARENA_QB_SLIM"]:
        f |= FEATURES["SLIM"]
        if cfg["AF_MOE_WAVE_ACCUM"]:
            f |= FEATURES["WACC"]
    if cfg["AF_ARENA_SEQ_SLIM"] and cfg["AF_TP2_SEQ_TRUNK"] and cfg["AF_QP_SMQA"]:
        f |= FEATURES["SEQSLIM"]
    side = cfg["PLAN_IMAGE_SIDE"] // 28 * 28
    ext = {"idx_scores": 32 * cfg["AF_CTX"] * 4, "kvs_hist": hist_bytes(cfg["AF_KV_SPLIT_UNION_TOKENS"] or cfg["AF_CTX"]),
           "vision_work": vision_work(cfg, side, side) + vision_slot_bytes(cfg)}
    guard = ARENA_GUARD if cfg["AF_SCRATCH_CANARY"] else 0
    key = (id(table), cfg["AF_CHUNK"], f, tuple(sorted(ext.items())), guard)
    if key not in _arenas:
        _arenas[key] = Arena(table, cfg["AF_CHUNK"], f, ext, guard)
    return _arenas[key]


# --------------------------------------------------------------------------------------------------------------------------------
# budget of one rank
# --------------------------------------------------------------------------------------------------------------------------------
LABELS = {
    "weights": "weights (text, MTP, heads)", "vision": "vision tower", "kv": "KV pool", "kv_tables": "page tables",
    "kv_split_aux": "split KV: gather scratch", "kv_split_exchange": "split KV: decode exchange (est)", "slots": "slots",
    "prefix": "prefix entries", "scratch": "scratch", "fitq_ws": "FITQ stream workspaces", "cublas": "cuBLAS workspaces (est)",
    "dsa": "DSA work buffers", "wy": "GDP and cohort work buffers", "rdma": "RDMA slab", "http": "HTTP workers, image ring (est)",
    "vision_arena": "vision work buffers", "vision_stream": "vision layer slots and staging", "sessions": "session staging",
    "residual": "residual (est)", "shadow_bf16": "shadow: MTP BF16", "shadow_u8": "shadow: PCA rerank u8",
    "shadow_optc": "shadow: INT8 matrices", "shadow_fq3p5": "shadow: FQ3P5 decode",
}
# Items the plan knows exactly and AF_MEM_REPORT reports, compared by --compare.
EXACT = ("weights", "vision", "kv", "kv_tables", "kv_split_aux", "slots", "prefix", "scratch", "fitq_ws", "rdma")


def slot_parts():
    conv, ssm = 40 * 14080 * 3 * 2, 40 * 20 * 64 * 128 * 4
    return 8 * conv + ssm + 2 * 6 * 40 * (20 + 20 * 576) * 4 + D * 2, conv + ssm + D * 2


def early_items(T, cfg, rank, table):
    """Allocated before the engine decides about the optional shadows. Also returns the wanted shadows and the arena."""
    B, it = cfg["AF_CHUNK"], {}
    w, shadows = weights(T, rank, cfg)
    vis = w.by().get("vision", 0)
    it["weights"] = w.total() - vis
    if vis:
        it["vision"] = vis - (VISION_LAYERS * VISION_LAYER_BYTES if streamed(cfg) else 0)
    pages = cfg["AF_POOL_TOKENS"] // PAGE_TOKENS
    split = cfg["AF_KV_SPLIT"] == 2
    local = pages // 2 + 1 if split else pages                       # one dump page per layer
    it["kv"] = KV_LAYERS * local * (KV_PAGE + IDX_PAGE) - attic_savings(cfg)
    it["kv_tables"] = cfg["AF_SLOTS"] * (2 if split else 1) * al(cfg["AF_CTX"], 512 if split else 256) // PAGE_TOKENS * 4
    if split and (not cfg["AF_SCRATCH_ARENA"] or cfg["AF_KV_ATTIC"]) and cfg["AF_KV_SPLIT_SCRATCH"] == "own":
        it["kv_split_aux"] = hist_bytes(cfg["AF_KV_SPLIT_UNION_TOKENS"] or cfg["AF_CTX"])
    slot, prefix = slot_parts()
    it["slots"] = cfg["AF_SLOTS"] * slot
    it["prefix"] = min(64, max(1, cfg["AF_PREFIX_ENTRIES"])) * prefix
    sep = sum(scratch_separate(B, cfg, rank).values())
    arena = arena_for(cfg, rank, table) if cfg["AF_SCRATCH_ARENA"] else None
    it["scratch"] = sep + (arena.total if arena else sum(scratch_upstream(B, cfg).values()))
    it["rdma"] = 48 * MiB
    it["fitq_ws"] = (2 if cfg["AF_FITQ_WS_LAZY"] else 4) * fitq_workspace(B, bool(cfg["AF_SCRATCH_ARENA"] and cfg["AF_ARENA_QB_SLIM"]))
    it["dsa"] = 70 * MiB
    it["wy"] = int(16.3 * MiB)
    return it, shadows, arena


def late_items(cfg, rank):
    """Allocated after that decision: upstream's reserve does not know about them, AF_MEM_DEBT=1 charges them first."""
    it = {"cublas": (96 + (64 if cfg["AF_WIN3_PIPE"] else 0)) * MiB}     # 32 MiB per stream, two helper streams in src/af/win3_pipe.cu
    if cfg["AF_KV_SPLIT"] == 2:
        it["kv_split_exchange"] = 7 * MiB
    if rank == 0 and cfg["AF_HTTP_WORKERS"] > 0:
        it["http"] = int((HTTP_WORKER_MIB * cfg["AF_HTTP_WORKERS"] + IMAGE_RING_MIB) * MiB)
    if session_staging(cfg) or cfg["PLAN_SESSIONS_MIB"]:
        it["sessions"] = session_staging(cfg) + cfg["PLAN_SESSIONS_MIB"] * MiB
    return it


def session_staging(cfg):
    """Pinned buffers of the NVMe session tier: SessionTier::start(), two lanes with buffers of 8 MiB."""
    return min(1024, max(32, cfg["AF_SESSION_STAGING_MIB"])) // 16 * 16 * MiB if cfg["AF_SESSION_DISK"] else 0


def image_items(cfg, rank):
    """Allocated by the first large image. Upstream never frees the work buffers."""
    side = cfg["PLAN_IMAGE_SIDE"] // 28 * 28
    if has_vision(cfg, rank):
        it = {}
        if not cfg["AF_VISION_ARENA_ALIAS"]:
            it["vision_arena"] = vision_work(cfg, side, side) if cfg["AF_VISION_COMPACT"] else vision_upstream(cfg, side, side)
        if streamed(cfg):
            it["vision_stream"] = VISION_STAGING + (0 if cfg["AF_VISION_ARENA_ALIAS"] else vision_slot_bytes(cfg))
        return it
    return {}


def image_embeddings(cfg):
    """Rank 0: rows of the image tokens of one request. Unlimited upstream, PLAN_IMAGES images are assumed."""
    per = (cfg["PLAN_IMAGE_SIDE"] // 28) ** 2
    rows = cfg["PLAN_IMAGES"] * per
    if cfg["AF_IMG_EMBED_WINDOW"]:
        rows = min(rows, cfg["AF_CHUNK"] + 3 * per)                  # AfImgWindow::capacity()
    return rows * D * 2


def admit(avail, shadows, cfg, counts=None):
    """Original shadows in AF_SHADOW_ORDER, then the decode copies."""
    got = {}
    reserve = int(cfg["AF_RESERVE_GIB"] * GiB)
    order = cfg["AF_SHADOW_ORDER"].split(",")
    if "fq3p5" in shadows:
        order.append("fq3p5")
    for kind in order:
        budget = max(0, avail - reserve)
        if kind == "optc":
            budget = min(budget, 1200 * MiB)
        for need in shadows[kind]:
            if need < budget if kind == "u8" else need <= budget:
                budget -= need
                avail -= need
                got[kind] = got.get(kind, 0) + need
                if counts is not None:
                    counts[kind] = counts.get(kind, 0) + 1
    return got


def plan_rank(T, cfg, rank, table, idle_gib, residual_gib, avail_cap=None):
    early, shadows, arena = early_items(T, cfg, rank, table)
    late, image = late_items(cfg, rank), image_items(cfg, rank)
    rows = dict(early, residual=int(residual_gib * GiB), **late)
    idle = int(idle_gib * GiB)
    at_admission = idle - sum(early.values()) - rows["residual"]
    debt = 0
    if cfg["AF_MEM_DEBT"] or cfg["AF_DECODE_FQ3P5_SHADOW"]:          # af_mem_late(): the engine knows neither HTTP workers nor PLAN_SESSIONS_MIB
        known = dict(late, http=int((HTTP_WORKER_MIB * 2 + IMAGE_RING_MIB) * MiB) if rank == 0 else 0, sessions=session_staging(cfg))
        debt = sum(known.values()) + sum(image.values()) + cfg["AF_MEM_DEBT_MIB"] * MiB
    budget = at_admission - debt if avail_cap is None else min(at_admission - debt, avail_cap)
    counts = {}
    got = admit(budget, shadows, cfg, counts)
    base = sum(rows.values())
    for k, b in got.items():
        rows["shadow_" + k] = b
    steady = idle - sum(rows.values())
    peak = sum(image.values())
    if cfg["PLAN_VISION"] and rank == 0:
        peak += image_embeddings(cfg)
    fq3p5_mats = counts.get("fq3p5", 0) * 2 if cfg["AF_DECODE_FQ3P5_SHADOW"] == 1 else (160 if counts.get("fq3p5", 0) else 0)
    return {"rank": rank, "items": rows, "rows": {LABELS[k]: b for k, b in rows.items()}, "idle": idle, "steady": steady,
            "vision_peak": peak, "transient": steady - peak, "need": base + peak, "admission_budget": budget, "debt": debt,
            "shadows": got, "shadows_wanted": sum(map(sum, shadows.values())), "fq3p5_matrices": fq3p5_mats,
            "arena": None if arena is None else {"total": arena.total, "floor": arena.floor, "floor_phase": arena.floor_phase,
                                                 "offsets": arena.off}}


def plan(T, cfg, table, idle, residual):
    ranks = [plan_rank(T, cfg, r, table, idle[r], residual[r]) for r in (0, 1)]
    if cfg["AF_SHADOW_SYMMETRIC"] or cfg["AF_DECODE_FQ3P5_SHADOW"]:
        # With the same static free memory and candidate list, a second
        # exchange at Option C has the same result. Live memory can move.
        low = min(p["admission_budget"] for p in ranks)
        ranks = [plan_rank(T, cfg, r, table, idle[r], residual[r], low) for r in (0, 1)]
    return ranks


# --------------------------------------------------------------------------------------------------------------------------------
# verdict
# --------------------------------------------------------------------------------------------------------------------------------
def static_errors(cfg):
    e, c = [], cfg
    split = c["AF_KV_SPLIT"]
    if split not in (0, 2):
        e.append("AF_KV_SPLIT must be 0 (both ranks store every row) or 2 (each rank stores half)" +
                 (", 1 is not supported" if split == 1 else ""))
    page = 512 if split == 2 else 256
    if c["AF_POOL_TOKENS"] <= 0 or c["AF_POOL_TOKENS"] % page:
        e.append(f"AF_POOL_TOKENS={c['AF_POOL_TOKENS']} is not a multiple of {page}")
    if split == 0 and c["AF_POOL_TOKENS"] > 2097152:
        e.append("more than 2,097,152 pooled tokens need AF_KV_SPLIT=2")
    if c["AF_POOL_TOKENS"] < c["AF_CTX"]:
        e.append(f"the pool ({c['AF_POOL_TOKENS']} tokens) is smaller than one full context (AF_CTX={c['AF_CTX']})")
    if not 0 < c["AF_CTX"] <= 1048576:
        e.append("AF_CTX must be 1 to 1,048,576, the model has no larger context")
    if c["AF_CHUNK"] % 256 or not 2048 <= c["AF_CHUNK"] <= 32768:
        e.append("AF_CHUNK must be a multiple of 256 from 2,048 to 32,768")
    if not 1 <= c["AF_SLOTS"] <= 32:
        e.append("AF_SLOTS must be 1 to 32")
    if c["AF_PREFIX_ENTRIES"] < 0:
        e.append("AF_PREFIX_ENTRIES must not be negative")
    if c["AF_SCRATCH_ARENA"] not in (0, 1, 2):
        e.append("AF_SCRATCH_ARENA must be 0, 1 or 2")
    if c["AF_ARENA_QB_SLIM"] not in (0, 1):
        e.append("AF_ARENA_QB_SLIM must be 0 or 1")
    elif c["AF_ARENA_QB_SLIM"] and not c["AF_SCRATCH_ARENA"]:
        e.append("AF_ARENA_QB_SLIM=1 needs AF_SCRATCH_ARENA=1")
    if c["AF_ARENA_SEQ_SLIM"] not in (0, 1):
        e.append("AF_ARENA_SEQ_SLIM must be 0 or 1")
    elif c["AF_ARENA_SEQ_SLIM"]:
        if not c["AF_SCRATCH_ARENA"]:
            e.append("AF_ARENA_SEQ_SLIM=1 needs AF_SCRATCH_ARENA=1")
        if c["AF_TP2_SEQ_TRUNK"] != 1:
            e.append("AF_ARENA_SEQ_SLIM=1 needs AF_TP2_SEQ_TRUNK=1")
        if c["AF_QP_SMQA"] != 1:
            e.append("AF_ARENA_SEQ_SLIM=1 needs AF_QP_SMQA=1")
    if c["AF_MOE_WAVE_ACCUM"] not in (0, 1):
        e.append("AF_MOE_WAVE_ACCUM must be 0 or 1")
    elif c["AF_MOE_WAVE_ACCUM"] and not c["AF_ARENA_QB_SLIM"]:
        e.append("AF_MOE_WAVE_ACCUM=1 needs AF_ARENA_QB_SLIM=1")
    if c["AF_KV_ATTIC"] not in (0, 1):
        e.append("AF_KV_ATTIC must be 0 or 1")
    elif c["AF_KV_ATTIC"] and not attic_savings(c):
        e.append("AF_KV_ATTIC requires more than 2044 MiB of KV pages before scratch")
    if c["AF_DECODE_FQ3P5_SHADOW"] not in (0, 1, 2):
        e.append("AF_DECODE_FQ3P5_SHADOW must be 0, 1 or 2")
    if not 0 <= c["AF_FQ3P5_MIN"] <= 160:
        e.append("AF_FQ3P5_MIN must be 0 to 160")
    elif c["AF_FQ3P5_MIN"] and not c["AF_DECODE_FQ3P5_SHADOW"]:
        e.append("AF_FQ3P5_MIN needs AF_DECODE_FQ3P5_SHADOW!=0")
    if not 0 <= c["AF_FQ3P5_MAX"] <= 160:
        e.append("AF_FQ3P5_MAX must be 0 to 160")
    elif c["AF_FQ3P5_MAX"] and not c["AF_DECODE_FQ3P5_SHADOW"]:
        e.append("AF_FQ3P5_MAX needs AF_DECODE_FQ3P5_SHADOW!=0")
    if c["AF_FQ3P5_MAX"] and c["AF_FQ3P5_MIN"] > c["AF_FQ3P5_MAX"]:
        e.append("AF_FQ3P5_MIN exceeds AF_FQ3P5_MAX")
    if c["AF_MTP_MXFP4"] not in (0, 1):
        e.append("AF_MTP_MXFP4 must be 0 or 1")
    if c["AF_QP_SMQA"] not in (0, 1):
        e.append("AF_QP_SMQA must be 0 or 1")
    elif c["AF_QP_SMQA"] and c["AF_TP2_SEQ_TRUNK"] != 1:
        e.append("AF_QP_SMQA=1 needs AF_TP2_SEQ_TRUNK=1")
    if c["AF_GDP_OWNER_WO"] not in (0, 1):
        e.append("AF_GDP_OWNER_WO must be 0 or 1")
    elif c["AF_GDP_OWNER_WO"] and (c["AF_TP2_SEQ_TRUNK"] != 1 or c["AF_QP_SMQA"] != 1):
        e.append("AF_GDP_OWNER_WO=1 needs AF_TP2_SEQ_TRUNK=1 and AF_QP_SMQA=1")
    if c["AF_QP_LOCAL_FFN"] not in (0, 1):
        e.append("AF_QP_LOCAL_FFN must be 0 or 1")
    elif c["AF_QP_LOCAL_FFN"] and (c["AF_OWNER_FFN"] != 1 or c["AF_QP_SMQA"] != 1):
        e.append("AF_QP_LOCAL_FFN=1 needs AF_OWNER_FFN=1 and AF_QP_SMQA=1")
    if c["AF_LAZY_NCCL"] not in (0, 1):
        e.append("AF_LAZY_NCCL must be 0 or 1")
    if c["AF_OWNER_FFN"] not in (0, 1):
        e.append("AF_OWNER_FFN must be 0 or 1")
    elif c["AF_OWNER_FFN"] and c["AF_TP2_SEQ_TRUNK"] != 1:
        e.append("AF_OWNER_FFN=1 needs AF_TP2_SEQ_TRUNK=1")
    if c["AF_SHADOW_RECHECK"] and not c["AF_SHADOW_SYMMETRIC"]:
        e.append("AF_SHADOW_RECHECK=1 needs AF_SHADOW_SYMMETRIC=1")
    if sorted(c["AF_SHADOW_ORDER"].split(",")) != ["bf16", "optc", "u8"]:
        e.append("AF_SHADOW_ORDER must list bf16, u8 and optc once each")
    if c["AF_VISION_RESIDENCY"] not in ("resident", "cached", "stream"):
        e.append("AF_VISION_RESIDENCY must be resident, cached or stream")
    elif streamed(c) and not c["AF_VISION_STATUS"]:
        e.append(f"AF_VISION_RESIDENCY={c['AF_VISION_RESIDENCY']} needs AF_VISION_STATUS=1, a read error must reach the client")
    if c["AF_VISION_ARENA_ALIAS"] and not c["AF_SCRATCH_ARENA"]:
        e.append("AF_VISION_ARENA_ALIAS=1 needs AF_SCRATCH_ARENA=1")
    if c["AF_VISION_ARENA_ALIAS"] and vision_rank(c) == 0:
        e.append("AF_VISION_ARENA_ALIAS=1 needs the vision tower on rank 1 (NC_FITQ2_TP2_VISION_RANK1=1)")
    if c["AF_SCRATCH_ARENA"] and split == 2 and c["AF_KV_SPLIT_SCRATCH"] == "moe":
        e.append("AF_KV_SPLIT_SCRATCH=moe uses a buffer that AF_SCRATCH_ARENA shares with others, use own")
    if not 2.0 <= c["AF_RESERVE_GIB"] <= 64.0:
        e.append("AF_RESERVE_GIB must be 2 to 64, the engine ignores other values")
    return e


def memory_errors(p, cfg, notes):
    """Refuses when the reserve cannot be kept even without the optional shadows, or when an image would go below the hard floor."""
    e, g, reserve = [], GiB, cfg["AF_RESERVE_GIB"]
    if cfg["AF_DECODE_FQ3P5_SHADOW"] == 2 and not p["shadows"].get("fq3p5"):
        e.append(f"rank {p['rank']}: AF_DECODE_FQ3P5_SHADOW=2 requires room for all decode copies")
    if cfg["AF_FQ3P5_MIN"] > 0 and p.get("fq3p5_matrices", 0) < cfg["AF_FQ3P5_MIN"]:
        e.append(f"rank {p['rank']}: AF_FQ3P5_MIN={cfg['AF_FQ3P5_MIN']} requires more room; only {p.get('fq3p5_matrices', 0)} matrices fit")
    without = p["steady"] + sum(p["shadows"].values())
    if without < reserve * g:
        e.append(f"rank {p['rank']}: {without / g:.2f} GiB stay free without any optional shadow, AF_RESERVE_GIB is {reserve:g}")
    elif p["steady"] < reserve * g:
        notes.append(f"rank {p['rank']}: {p['steady'] / g:.2f} GiB stay free, less than AF_RESERVE_GIB={reserve:g}. The optional shadows are "
                     "admitted before later allocations are known, AF_MEM_DEBT=1 charges those first")
    if p["transient"] < cfg["AF_MEMGUARD_GIB"] * g:
        e.append(f"rank {p['rank']}: {p['transient'] / g:.2f} GiB stay free during a {cfg['PLAN_IMAGE_SIDE']} px image, "
                 f"the floor is {cfg['AF_MEMGUARD_GIB']:g}")
    return e


# --------------------------------------------------------------------------------------------------------------------------------
# checks and comparison
# --------------------------------------------------------------------------------------------------------------------------------
def self_check(T, table):
    """Upstream published the resident size of an older setup (scripts/prompt_flash_fitq_tp2.md: 2,048 pages, 4 slots, MAX_BATCH 4096,
    vision on rank 0): 97.14 and 93.62 GiB. Its scratch layout is rebuilt from code comments, so the sums are a consistency check.
    The difference of the ranks has no free choice."""
    cfg = dict(DEFAULTS, AF_CHUNK=4096, NC_FITQ2_TP2_VISION_RANK1=0)
    B, out = 4096, []
    slot, prefix = slot_parts()
    for r in (0, 1):
        w, sh = weights(T, r, cfg)
        s = dict(scratch_upstream(B, cfg), **scratch_separate(B, cfg, r))
        s.update(moe_inter_pool=B * 35840, unaliased=B * (3 * D * 2 + 9216 + 8192 + 2048 + 272 + 256 + 1024 + 8192),
                 ffn_inter=B * 22528, normed_ffn=B * D * 2, mtp_embed=B * D * 2, moe_o_grouped=B * 10 * L * 2, gdp_qkv_conv=B * 28160)
        optc, budget = 0, 1200 * MiB
        for need in sh["optc"]:
            if need <= budget:
                budget -= need
                optc += need
        out.append((w.total() + sum(sh["bf16"]) + sum(sh["u8"]) + optc + 2048 * KV_LAYERS * (KV_PAGE + IDX_PAGE) + 4 * slot + 16 * prefix
                    + sum(s.values())) / GiB)
    ok = abs(out[0] - 97.14) < 0.05 and abs(out[1] - 93.62) < 0.05
    print(f"rank 0 {out[0]:.2f} (published 97.14)  rank 1 {out[1]:.2f} (published 93.62)  difference {out[0] - out[1]:.2f} (published 3.52)")
    n = 0
    side = vision_work(DEFAULTS, 1540, 1540)
    for B in (16384, 24576, 32768):
        for f in (0, 1, 9, 27, 31):                                  # Arena verifies itself and raises on any overlap
            Arena(table, B, f, {"idx_scores": 32 * 1048576 * 4, "kvs_hist": hist_bytes(1048576), "vision_work": side})
            n += 1
    print(f"{n} arena layouts without overlap")
    print("self-check", "OK" if ok else "FAILED")
    return 0 if ok else 1


def compare(path, plans, save):
    """Plan against the [af-mem] lines of one or two engine logs. Returns the items that differ by more than 64 MiB."""
    seen, bad, residual = {}, [], [None, None]
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            i = line.find("[af-mem] {")
            if i < 0:
                continue
            try:
                d = json.loads(line[i + 9:])
                seen[int(d["rank"])] = d                             # the last one wins, it includes lazy allocations
            except (ValueError, KeyError, TypeError):
                raise PlanError(f"{path}: damaged [af-mem] line") from None
    if not seen:
        raise PlanError(f"{path}: no [af-mem] line, start the engine with AF_MEM_REPORT=1")
    for r, d in sorted(seen.items()):
        if r not in (0, 1):
            raise PlanError(f"{path}: rank {r} in the [af-mem] line")
        want, have = plans[r]["items"], {k: int(v) for k, v in d["items"].items()}
        print(f"rank {r}{'MiB planned':>34s} {'actual':>10s} {'difference':>11s}")
        for k in dict.fromkeys(list(want) + list(have)):
            if k in ("residual", "http", "sessions"):
                continue
            a, b = want.get(k, 0), have.get(k, 0)
            flag = ""
            if k in EXACT and abs(a - b) > 64 * MiB:
                flag = "  <- plan and code have drifted"
                bad.append(f"rank {r}: {k}")
            print(f"  {LABELS.get(k, k):36s} {a / MiB:10.1f} {b / MiB:10.1f} {(b - a) / MiB:+11.1f}{flag}")
        av = d.get("avail") or {}
        if "start" in av and av:
            last = list(av.values())[-1]
            http = 0 if list(av)[-1] == "ready" else want.get("http", 0)  # the server starts its workers after the engine
            residual[r] = (int(av["start"]) - int(last) - sum(have.values()) - http) / GiB
            print(f"  not counted by the engine since its start: {residual[r]:.2f} GiB (planned residual {want['residual'] / GiB:.2f})")
    if save:
        if None in residual:
            raise PlanError("--save-calib needs the [af-mem] lines of both ranks in one file")
        with open(save, "w", encoding="utf-8") as f:
            json.dump({"residual_gib": [round(x, 3) for x in residual]}, f)
            f.write("\n")
    return bad


def pair_of(text, name):
    try:
        x = [float(v) for v in text.split(",")]
    except ValueError:
        x = []
    if len(x) not in (1, 2) or not all(math.isfinite(v) for v in x):
        raise PlanError(f"{name} takes one number or two separated by a comma")
    return x * 2 if len(x) == 1 else x


def print_plan(cfg, ranks, errors, notes):
    keys = [k for k in LABELS if any(k in p["items"] for p in ranks)]
    print(f"{'GiB per rank':44s} {'rank 0':>9s} {'rank 1':>9s}")
    for k in keys:
        print(f"{LABELS[k]:44s} " + " ".join(f"{p['items'].get(k, 0) / GiB:9.3f}" for p in ranks))
    for k, t in (("idle", "free before the start"), ("steady", "free when all shadows are loaded"), ("vision_peak", "extra during a large image"),
                 ("transient", "free during a large image")):
        print(f"{t:44s} " + " ".join(f"{p[k] / GiB:9.3f}" for p in ranks))
    for n in notes:
        print("note:", n)
    print("RESULT:", "REFUSED" if errors else "FITS")
    for m in errors:
        print("  -", m)


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--model-dir", help="folder with the checkpoint, only the headers are read")
    src.add_argument("--tensors", help="saved header table (JSON)")
    ap.add_argument("--arena-def", help="arena table, default include/af_arena.def")
    ap.add_argument("--presets", metavar="DIR", help="folder with launcher presets (NAME.conf)")
    ap.add_argument("--preset", metavar="NAME", help="preset from --presets, or a path to a .conf file")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="setting, wins over the preset")
    ap.add_argument("--env", action="store_true", help="also take AF_ and NC_ settings from the environment (below --set)")
    ap.add_argument("--idle-gib", default=str(IDLE_GIB), metavar="R0[,R1]", help="MemAvailable before the start")
    ap.add_argument("--residual-gib", metavar="R0[,R1]")
    ap.add_argument("--calib", metavar="FILE", help="residual from a real boot (--save-calib), 0.3 GiB are added")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--inventory", action="store_true", help="bytes of every weight group and scratch buffer")
    ap.add_argument("--layout", action="store_true", help="offsets of the scratch arena")
    ap.add_argument("--matrix", action="store_true", help="one line per preset of --presets")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--compare", metavar="LOG")
    ap.add_argument("--save-calib", metavar="FILE", help="with --compare: write the measured residual")
    ap.add_argument("--export-table", metavar="FILE", help="write the header table of --model-dir or --tensors")
    A = ap.parse_args(argv)

    T, origin = load_tensors(A.model_dir, A.tensors)
    if A.export_table:
        with open(A.export_table, "w", encoding="utf-8") as f:
            f.write('{"rows": [\n' + ",\n".join(json.dumps(r, separators=(",", ":")) for r in compact_table(T)) + "\n]}\n")
        return 0
    table = read_arena_def(A.arena_def)
    if A.self_check:
        return self_check(T, table)

    notes = []
    pairs = []
    for kv in A.set:
        k, eq, v = kv.partition("=")
        if not eq:
            raise PlanError(f"--set {kv}: expected KEY=VALUE")
        pairs.append((k.strip(), v))
    env = [(k, v) for k, v in sorted(os.environ.items()) if A.env and (k in DEFAULTS or k in ALIASES or k == "NC_KV_POOL_PAGES")]
    idle = pair_of(A.idle_gib, "--idle-gib")
    residual = [RESIDUAL_GIB] * 2
    if A.calib:
        try:
            with open(A.calib, encoding="utf-8") as f:
                residual = [float(x) + 0.3 for x in json.load(f)["residual_gib"]]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise PlanError(f"cannot use {A.calib}: {e}") from None
        if len(residual) != 2:
            raise PlanError(f"cannot use {A.calib}: two residuals expected")
    if A.residual_gib:
        residual = pair_of(A.residual_gib, "--residual-gib")

    def preset_pairs(name):
        if name.endswith(".conf"):
            return read_preset(os.path.dirname(name) or ".", os.path.basename(name)[:-5])
        if not A.presets:
            raise PlanError("--preset NAME needs --presets DIR")
        return read_preset(A.presets, name)

    def judge(cfg, notes):
        errors = static_errors(cfg)
        if errors:
            return [], errors
        ranks = plan(T, cfg, table, idle, residual)
        return ranks, [m for p in ranks for m in memory_errors(p, cfg, notes)]

    if A.matrix:
        if not A.presets:
            raise PlanError("--matrix needs --presets DIR")
        worst = 0
        print(f"{'free GiB: steady / shadows / during an image':46s}{'rank 0':>22s}{'rank 1':>22s}")
        for p in sorted(glob.glob(os.path.join(glob.escape(A.presets), "*.conf"))):
            name = os.path.basename(p)[:-5]
            ranks, errors = judge(settle(make_config(preset_pairs(name) + env + pairs, [], "preset"), []), [])
            cells = "".join(f"{r['steady'] / GiB:8.2f} /{sum(r['shadows'].values()) / GiB:5.2f} /{r['transient'] / GiB:6.2f}" for r in ranks)
            print(f"{name:46s}{cells}  {'REFUSED: ' + '; '.join(errors) if errors else 'fits'}")
            worst = max(worst, 3 if errors else 0)
        return worst

    cfg = make_config((preset_pairs(A.preset) if A.preset else []) + env, notes, "preset")
    for k, v in pairs:
        set_key(cfg, k, v, notes, "--set")
    cfg = settle(cfg, notes)
    if A.inventory:
        for r in (0, 1):
            w, sh = weights(T, r, cfg)
            print(f"rank {r}: weights {w.total() / GiB:.3f} GiB, optional shadows {sum(map(sum, sh.values())) / GiB:.3f} GiB")
            parts = list(w.by().items()) + [("shadow " + k, sum(v)) for k, v in sh.items()]
            parts += [("scratch " + k, v) for k, v in {**scratch_upstream(cfg["AF_CHUNK"], cfg), **scratch_separate(cfg["AF_CHUNK"], cfg, r)}.items()]
            for c, b in sorted(parts, key=lambda x: -x[1]):
                print(f"  {c:30s} {b:>14d} {b / MiB:11.2f} MiB")
        return 0
    ranks, errors = judge(cfg, notes)
    if A.layout:
        if not ranks or ranks[0]["arena"] is None:
            raise PlanError("--layout needs AF_SCRATCH_ARENA=1 and valid settings" + "".join("\n  - " + e for e in errors))
        for r in (0, 1):
            a = arena_for(cfg, r, table)
            print(f"rank {r}: {a.total / MiB:.0f} MiB, largest phase {a.floor_phase} {a.floor / MiB:.1f} MiB")
            for n in sorted(a.names, key=a.off.get):
                where = " ".join(p for p, o in a.occupied.items() if n in o)
                print(f"  {n:18s} {a.off[n] / MiB:9.1f} .. {(a.off[n] + a.full[n]) / MiB:9.1f}  {where}")
        return 0
    if A.compare:
        if not ranks:
            raise PlanError("settings are not valid:" + "".join("\n  - " + e for e in errors))
        bad = compare(A.compare, ranks, A.save_calib)
        return 1 if bad else 0
    if A.json:
        json.dump({"schema": 1, "fits": not errors, "errors": errors, "notes": notes, "config": cfg, "headers": origin,
                   "residual_gib": residual, "ranks": ranks}, sys.stdout, indent=1)
        print()
    elif ranks:
        print_plan(cfg, ranks, errors, notes)
    else:
        print("RESULT: REFUSED")
        for m in errors:
            print("  -", m)
    return 3 if errors else 0


def main():
    try:
        return run()
    except PlanError as e:
        print(f"memplan: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
