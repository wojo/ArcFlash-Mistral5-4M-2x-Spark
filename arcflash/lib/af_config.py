#!/usr/bin/env python3
"""Configuration resolver of the ArcFlash launcher. Standard library only, no side effects besides the files it is told to write.

Precedence: command line > process environment > arcflash/local.sh > preset > default. Every value keeps its source, and a value
that loses is reported. Three name classes exist:
  launch    declared in LAUNCH below, used by the launcher, never sent to the engine
  engine    declared in include/af_knobs.def, sent to both ranks when something other than the default set them
  upstream  NC_*, NCCL_* and CUDA_* variables, sent to both ranks as they are

An AF_ name that is in neither the launch table nor the registry is an error, with the closest known name as a hint.

Subcommands: peek, resolve, overrides, messages, table, assign, get, args, env, http-env, http-set, digest, capacity, registry, coverage.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field

KV_PAGE_TOKENS = 256
KV_LAYERS = 13
KV_ROW_BYTES, IDX_ROW_BYTES = 528, 132
PAGE_BUNDLE_BYTES = KV_LAYERS * KV_PAGE_TOKENS * (KV_ROW_BYTES + IDX_ROW_BYTES)
SLOT_BYTES = 75_404_800          # GDP ring, anchor and replay banks of one slot (engine.cu, SequenceState::allocate)
PREFIX_ENTRY_BYTES = 29_604_864  # conv state, SSM state and last hidden row of one RAM prefix entry
MAX_REPLICATED_PAGES = 8192      # 2,097,152 tokens, 16.76 GiB per rank
GIB = 1 << 30
PREVIEW_REPO_ID = "Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw"
DERISK_REPO_ID = "Mia-AiLab/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
DERISK_MODEL_REL = "models/hf/NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw"
DERISK_MODEL_NAME = "NemoChonk-Flash-422B-Derisked-FITQ2-3.5bpw"


# ----------------------------------------------------------------------------------------------------------------------
# Launcher settings
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Setting:
    name: str
    kind: str            # int | float | bool | str | enum
    default: str
    help: str
    lo: float | None = None
    hi: float | None = None
    choices: tuple = ()


def _s(name, kind, default, help, lo=None, hi=None, choices=()):
    return name, Setting(name, kind, str(default), help, lo, hi, tuple(choices))


LAUNCH: dict[str, Setting] = dict([
    # capacity
    _s("AF_PROFILE", "str", "turbo", "preset, a file in arcflash/presets"),
    _s("AF_POOL_TOKENS", "int", 1638400, "shared KV pool in tokens, NC_KV_POOL_PAGES is this divided by 256", 256, 1 << 26),
    _s("AF_SLOTS", "int", 4, "concurrent sessions", 1, 32),
    _s("AF_CTX", "int", 1048576, "longest context of one session", 2048, 1048576),
    _s("AF_CHUNK", "int", 16384, "prefill chunk in rows", 2048, 32768),
    _s("AF_MTP", "int", 3, "draft depth", 0, 3),
    _s("AF_RESERVE_GIB", "float", 5, "memory the engine keeps free when it admits optional shadows", 2, 64),
    _s("AF_PREFIX_ENTRIES", "int", 16, "RAM prefix checkpoints", 1, 64),
    _s("AF_GDP_QUANT", "enum", "mxfp8", "GDP projection format", choices=("bf16", "mxfp8", "mxfp4")),
    _s("AF_TRUNK_QUANT", "enum", "mxfp8", "trunk format", choices=("bf16", "mxfp8", "mxfp4")),
    _s("AF_LM_HEAD_QUANT", "enum", "mxfp8", "LM head format", choices=("bf16", "mxfp8")),
    # pair
    _s("AF_WORKER", "str", "", "ssh target of rank 1, user@host or an alias from ~/.ssh/config"),
    _s("AF_RAILS", "int", 2, "RDMA rails expected on both ranks", 1, 2),
    _s("AF_MASTER_ADDR", "str", "", "address of rank 0 for the rank handshake, default: rank 0 on rail 0"),
    _s("AF_MASTER_PORT", "int", 29591, "rank handshake port", 1024, 65535),
    _s("AF_NCCL_PORT", "int", 29592, "NCCL bootstrap port", 1024, 65535),
    _s("AF_NCCL_CHANNELS", "int", 4, "NCCL channels", 1, 32),
    _s("AF_SOCKET_IFNAME", "str", "", "bootstrap interface on both ranks, default: found from AF_MASTER_ADDR"),
    _s("AF_SSH_OPTS", "str", "-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new", "ssh options"),
    _s("AF_LINKS_FILE", "str", "", "inventory file for --offline, nothing is contacted"),
    # model
    _s("AF_MODEL_DIR", "str", "", "checkpoint folder on rank 0"),
    _s("AF_MODEL_NAME", "str", "NemoChonk-Flash-422B-FITQ2-3.5bpw", "model name in the API"),
    _s("AF_DERISK", "bool", 0, "use the Derisked FITQ2 checkpoint and model name"),
    _s("AF_WEIGHT_OVERLAY", "str", "", "optional weight overlay safetensors file or folder mounted at /overlay"),
    _s("AF_ABLIT_HOST_DIR", "str", "", "optional rank-1 ablit sidecar file or folder mounted at /ablit (sets AF_ABLIT_SIDECAR)"),
    _s("AF_WORKER_WEIGHTS", "enum", "auto", "where rank 1 reads the weights", choices=("auto", "local", "nfs")),
    _s("AF_WORKER_MODEL_DIR", "str", "", "checkpoint folder on rank 1, default: same path"),
    _s("AF_PCA_SIDECAR", "str", "auto", "PCA draft head file inside AF_MODEL_DIR, auto, or none"),
    _s("AF_NFS_PORT", "int", 2053, "port of the read-only NFS sidecar", 1024, 65535),
    _s("AF_NFS_EXPORT_ID", "int", 153, "export id of the NFS sidecar", 1, 65535),
    # serving
    _s("AF_HOST", "str", "0.0.0.0", "HTTP address"),
    _s("AF_PORT", "int", 8888, "HTTP port", 1, 65535),
    _s("AF_HTTP_WORKERS", "int", 2, "HTTP processes", 1, 16),
    _s("AF_MODEL_CHECK", "bool", 1, "refuse requests that name another model than AF_MODEL_NAME (off in neutral mode)"),
    _s("AF_PYTHON", "str", "", "python with the server's packages, default: .venv, then python3"),
    # engine and containers
    _s("AF_ENGINE", "str", "", "engine id (12 hex digits) or folder, default: newest build of this source tree"),
    _s("AF_IMAGE", "str", "", "runtime image, default: derived from Dockerfile.runtime"),
    _s("AF_CONTAINER", "str", "arcflash-m5", "container name on both nodes"),
    _s("AF_RUN_DIR", "str", "", "folder of the engine socket, default: arcflash/state/run"),
    _s("AF_RANK0_DOCKER_ARGS", "str", "", "extra docker run arguments for rank 0"),
    _s("AF_RANK1_DOCKER_ARGS", "str", "", "extra docker run arguments for rank 1"),
    _s("AF_RANK0_WRAP", "str", "", "command placed in front of the engine on rank 0"),
    _s("AF_RANK1_WRAP", "str", "", "command placed in front of the engine on rank 1"),
    _s("AF_SESSION_HOST_DIR", "str", "", "folder for disk sessions on both nodes, default: ~/.cache/arcflash-m5/sessions"),
    # safety
    _s("AF_MEMGUARD_GIB", "float", 2.0, "kill the engine when MemAvailable stays below this for 4 s, 0 disables the guard", 0, 32),
    _s("AF_MEMGUARD_HARD_GIB", "float", 1.0, "kill the engine at once below this", 0, 32),
    _s("AF_MEM_CHECK", "bool", 1, "refuse a start that does not fit in memory"),
    _s("AF_ALLOW_REMOTE", "bool", 0, "allow ssh from a machine that is not a DGX Spark"),
    _s("AF_ALLOW_FOREIGN", "bool", 0, "start next to a GPU container of another recipe"),
    _s("AF_ALLOW_UNSAFE_POOL", "bool", 0, "allow a replicated pool above 2,097,152 tokens"),
    _s("AF_ALLOW_BIG_CHUNK", "bool", 0, "allow AF_CHUNK above 16384 (needs an engine without the 16-entry launch tables)"),
    # timing and behaviour
    _s("AF_BOOT_TIMEOUT", "int", 1800, "seconds until both ranks must be ready", 30, 86400),
    _s("AF_STALL_SEC", "int", 60, "stall limit when the engine reports progress", 10, 86400),
    _s("AF_STALL_SEC_LEGACY", "int", 900, "stall limit when only counters are available", 60, 86400),
    _s("AF_DRAIN_SEC", "int", 30, "time for active requests to finish at stop", 0, 3600),
    _s("AF_STOP_WAIT", "int", 30, "seconds docker stop waits for a clean end before it kills, longer than the deadline of the engine itself", 1, 600),
    _s("AF_SSH_TIMEOUT", "int", 120, "limit for one remote command", 5, 3600),
    _s("AF_SHIP_TIMEOUT", "int", 3600, "limit for sending an image or an engine", 30, 86400),
    _s("AF_SMOKE", "enum", "warn", "after a failed smoke test: warn keeps the pair up, stop stops it, off skips it",
       choices=("warn", "stop", "off")),
    _s("AF_WATCHDOG", "bool", 1, "watch the pair after a start"),
    _s("AF_DROP_CACHES", "bool", 1, "drop Linux page cache on both nodes before boot when passwordless sudo allows it"),
    _s("AF_DRY_RUN", "bool", 0, "print the plan and the commands, change nothing"),
    # the other model that takes turns with this one on AF_PORT, only read by arcflash/swap.sh
    _s("AF_OTHER_NAME", "str", "", "short name of the other model, as in arcflash/swap.sh NAME"),
    _s("AF_OTHER_MODEL_ID", "str", "", "its model name in the API"),
    _s("AF_OTHER_HEALTH", "str", "http://127.0.0.1:8888/health", "its health address, the port has to be AF_PORT"),
    _s("AF_OTHER_START", "str", "", "command that starts it on both nodes"),
    _s("AF_OTHER_STOP", "str", "", "command that stops it on both nodes"),
    _s("AF_OTHER_CONTAINERS", "str", "", "names of its containers on both nodes, with spaces between them"),
    _s("AF_OTHER_IMAGES", "str", "", "images it needs on both nodes, with spaces between them"),
    _s("AF_OTHER_FILES", "str", "", "files and folders it needs on this machine, with : between them"),
    _s("AF_OTHER_WORKER_FILES", "str", "", "the same for rank 1"),
    _s("AF_OTHER_HOLD", "str", "", "command that keeps units and timers from starting it until the next boot"),
    _s("AF_OTHER_RELEASE", "str", "", "command that undoes AF_OTHER_HOLD"),
    _s("AF_OTHER_CHECK", "str", "", "command that ends with 0 when the other model runs as it should, asked after it answers. A failure is only reported"),
    _s("AF_OTHER_BUSY", "str", "", "command that ends with 0 while the other model must not be stopped, for example during a benchmark, else with 1"),
    _s("AF_SWAP_QUIET", "int", 15, "seconds without any request before arcflash/swap.sh stops a model", 0, 3600),
    _s("AF_OTHER_TIMEOUT", "int", 1200, "seconds until it has to answer", 30, 86400),
])

# Set by the launcher when the engine knows them. They compare the two ranks, report progress, and allow prompt-NLL scoring; they do not touch the model.
SUPPORT_KNOBS = {"AF_PAIR_CHECK": "1", "AF_HEALTH": "1", "AF_OP_RING": "1", "AF_SCORE": "1"}
# Socket commands for arcflash/bench/ab.py. No preset sets them.
BENCH_KNOBS = {"AF_ALLOW_RUNTIME_KNOBS": "1", "AF_SCORE": "1"}

# Classes whose knobs trade exactness for speed. The owner decides on each of them, so nothing turns one on without saying so.
NUMERIC = ("PREFILL_NUM", "DECODE_NUM")

# Upstream variables that a launch setting owns. Setting them directly would silently win over the shown value.
OWNED_NC = {
    "NC_KV_POOL_PAGES": "AF_POOL_TOKENS",
    "NC_SPARK_MEM_RESERVE_GIB": "AF_RESERVE_GIB",
    "NC_PREFIX_GLOBAL_LRU": "AF_PREFIX_ENTRIES",
    "NC_TP_WORLD": "(fixed to 2)",
    "NC_TP_RANK": "(per rank)",
    "NC_TP_MASTER": "AF_MASTER_ADDR",
    "NC_TP_MASTER_PORT": "AF_MASTER_PORT",
    "NC_RDMA_HCAS": "AF_RAILS (rails are paired by subnet)",
    "NCCL_IB_HCA": "AF_RAILS (rails are paired by subnet)",
    "NCCL_IB_GID_INDEX": "(found per rank)",
    "NCCL_SOCKET_IFNAME": "AF_SOCKET_IFNAME",
    "NCCL_COMM_ID": "AF_MASTER_ADDR and AF_NCCL_PORT",
    "NCCL_MIN_NCHANNELS": "AF_NCCL_CHANNELS",
    "NCCL_MAX_NCHANNELS": "AF_NCCL_CHANNELS",
}
# What the upstream two-Spark launcher sets besides the values above.
UPSTREAM_NC_DEFAULTS = {"NC_FITQ2_TP2_VISION_RANK1": "1"}
PER_RANK = ("NC_TP_RANK", "NCCL_IB_HCA", "NCCL_SOCKET_IFNAME", "NCCL_IB_GID_INDEX")
FIXED_NCCL = (
    ("NCCL_IB_DISABLE", "0"), ("NCCL_P2P_DISABLE", "1"), ("NCCL_SHM_DISABLE", "1"), ("NCCL_RUNTIME_CONNECT", "1"),
    ("NCCL_CUMEM_ENABLE", "1"), ("NCCL_CUMEM_HOST_ENABLE", "0"),
)
# Host installation paths that shells export. They mean nothing inside the container.
HOST_ONLY = re.compile(r"^(CUDA_(HOME|PATH|ROOT|DIR|BIN|INC|LIB|VERSION|TOOLKIT|INSTALL)|NCCL_(VERSION|HOME|ROOT|DIR)$)")
SECRET = re.compile(r"(^|_)(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(_|$)")
# Read by server/http_server.py, not by the engine.
HTTP_ENV = (
    "API_KEY", "NC_API_KEY", "NC_ALLOW_LOCAL_IMAGES", "NC_ALLOW_REMOTE_IMAGES", "NC_MAX_BODY_BYTES", "NC_MAX_IMAGE_BYTES",
    "NC_DEFAULT_MAX_TOKENS", "NC_MAX_OUTPUT_TOKENS", "NC_DEFAULT_REASONING_EFFORT", "NC_THINKING_BUDGET", "NC_IPC_TIMEOUT",
    "NC_DIRECT_PREFIX_CACHE", "NC_DROP_OLD_REASONING", "NC_ALLOW_FALLBACK_TOKENIZER",
)
HTTP_ONLY = set(HTTP_ENV)
HTTP_SWITCHES = ("NC_DROP_OLD_REASONING", "NC_ALLOW_FALLBACK_TOKENIZER")        # on with exactly 1, the server takes everything else as off
CONTAINER_SESSION_DIR = "/sessions"


class ConfigError(Exception):
    pass


# ----------------------------------------------------------------------------------------------------------------------
# Engine knob registry
# ----------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Knob:
    name: str
    klass: str
    numerics: str        # "" for a string knob
    default: str
    off: str
    lo: int | None
    hi: int | None
    help: str

    @property
    def is_int(self):
        return self.numerics != ""


KNOB_RE = re.compile(r'^\s*AF_KNOB\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,(.*?),\s*"((?:[^"\\]|\\.)*)"\s*\)\s*(?://.*)?$')
SKNOB_RE = re.compile(r'^\s*AF_SKNOB\(\s*(\w+)\s*,\s*(\w+)\s*,\s*"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*\)\s*(?://.*)?$')
RULE_RE = re.compile(r'^\s*AF_RULE\(\s*"([^"\\]+)"\s*,\s*"([^"\\]+)"\s*\)\s*(?://.*)?$')


def c_int(text: str) -> int:
    """An integer constant expression as the registry writes them: literals, + - * <<, parentheses, suffixes."""
    src = re.sub(r"(?<=[0-9a-fA-F])[uUlL]+\b", "", text.strip())

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) is int:
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.LShift) and 0 <= b < 63:
                return a << b
        raise ValueError(text)

    try:
        return ev(ast.parse(src, mode="eval"))
    except (SyntaxError, ValueError) as e:
        raise ConfigError(f"af_knobs.def: cannot read the integer {text.strip()!r}") from e


class Registry(dict):
    """name -> Knob, and the combinations the engine refuses: (((name, differs, value), ...), message)"""
    def __init__(self, knobs=(), rules=()):
        super().__init__(knobs)
        self.rules = list(rules)


def parse_rule(text: str, message: str, n: int) -> tuple:
    conds = []
    for word in text.split():
        m = re.fullmatch(r"([A-Z][A-Z0-9_]*)(!?)=(\S*)", word)
        if not m:
            raise ConfigError(f"af_knobs.def l.{n}: cannot read the condition {word!r}")
        conds.append((m[1], m[2] == "!", m[3]))
    return tuple(conds), message


def parse_registry(text: str) -> Registry:
    out = Registry()
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("AF_RULE("):
            if not (m := RULE_RE.match(line)):
                raise ConfigError(f"af_knobs.def l.{n}: cannot parse: {s[:100]}")
            out.rules.append(parse_rule(m[1], m[2], n))
            continue
        if not s.startswith(("AF_KNOB(", "AF_SKNOB(")):
            continue
        if m := KNOB_RE.match(line):
            parts = m[4].split(",")
            if len(parts) != 4:
                raise ConfigError(f"af_knobs.def l.{n}: expected off, default, min, max")
            off, dflt, lo, hi = (c_int(p) for p in parts)
            k = Knob(m[1], m[2], m[3], str(dflt), str(off), lo, hi, m[5])
            if k.klass not in ("BOOT", "GRAPH", "RUNTIME"):
                raise ConfigError(f"af_knobs.def l.{n}: unknown class {k.klass}")
            if k.numerics not in ("SAME_BITS", "PREFILL_NUM", "DECODE_NUM", "FIX"):
                raise ConfigError(f"af_knobs.def l.{n}: unknown numerics {k.numerics}")
        elif m := SKNOB_RE.match(line):
            k = Knob(m[1], m[2], "", m[3], m[3], None, None, m[4])
        else:
            raise ConfigError(f"af_knobs.def l.{n}: cannot parse: {s[:100]}")
        if k.name in out:
            raise ConfigError(f"af_knobs.def l.{n}: {k.name} is declared twice")
        if k.name in LAUNCH or k.name == "AF_NEUTRAL":
            raise ConfigError(f"af_knobs.def l.{n}: {k.name} is already a launcher setting")
        out[k.name] = k
    for conds, _ in out.rules:
        for name, _, value in conds:
            if name not in out:
                raise ConfigError(f"af_knobs.def: a rule names {name}, which is not declared")
            if out[name].is_int:
                c_int(value)
    return out


def rule_applies(conds, value) -> bool:
    """`value` gives the text of a knob. Same meaning as af_rule_applies in src/af/af_knobs.cpp."""
    def same(name, want):
        try:
            return int(value(name), 0) == int(want, 0)
        except ValueError:
            return value(name) == want
    return all(same(name, want) != differs for name, differs, want in conds)


def load_registry(path: str) -> Registry:
    with open(path, encoding="utf-8") as f:
        return parse_registry(f.read())


# ----------------------------------------------------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------------------------------------------------
@dataclass
class Preset:
    name: str
    about: str = ""
    unmeasured: bool = False
    forbid: set = field(default_factory=set)
    allow: set = field(default_factory=set)
    values: dict = field(default_factory=dict)      # name -> value
    optional: set = field(default_factory=set)      # names that may be missing from the engine


def preset_names(folder: str) -> list[str]:
    return sorted(f[:-5] for f in os.listdir(folder) if f.endswith(".conf"))


def load_preset(folder: str, name: str, _seen: tuple = ()) -> Preset:
    """Presets are data, never executed.
        NAME=value       needed, an error when the engine does not know the name
        ?NAME=value      used when the engine knows the name, otherwise reported as skipped
        @include NAME    @about TEXT    @unmeasured    @forbid PREFILL_NUM DECODE_NUM    @allow NAME (exempt from @forbid)
    """
    path = os.path.join(folder, name + ".conf")
    if not os.path.isfile(path) and name == "upstream":
        bench_path = os.path.join(os.path.dirname(os.path.abspath(folder)), "bench", "presets", "upstream.conf")
        if os.path.isfile(bench_path):
            path = bench_path
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or not os.path.isfile(path):
        raise ConfigError(f"unknown preset {name!r}, available: {', '.join(preset_names(folder))}")
    if name in _seen:
        raise ConfigError(f"preset {name} includes itself")
    p = Preset(name)
    with open(path, encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            line = re.sub(r"(^|\s)#.*$", "", raw).strip()
            if not line:
                continue
            if line.startswith("@"):
                word, _, rest = line[1:].partition(" ")
                rest = rest.strip()
                if word == "include":
                    base = load_preset(folder, rest, _seen + (name,))
                    p.values.update(base.values)
                    p.optional |= base.optional
                    p.forbid |= base.forbid
                    p.allow |= base.allow
                    p.unmeasured |= base.unmeasured
                elif word == "about":
                    p.about = rest
                elif word == "unmeasured":
                    p.unmeasured = True
                elif word == "forbid":
                    p.forbid |= set(rest.split())
                elif word == "allow":
                    p.allow |= set(rest.split())
                else:
                    raise ConfigError(f"preset {name} l.{n}: unknown directive @{word}")
                continue
            m = re.fullmatch(r"(\?)?((?:AF|NC)_[A-Z0-9_]+)=(.*)", line)
            if not m:
                raise ConfigError(f"preset {name} l.{n}: expected NAME=value, got {line!r}")
            if m[2] == "AF_PROFILE":
                raise ConfigError(f"preset {name} l.{n}: a preset cannot set AF_PROFILE")
            p.values[m[2]] = m[3]
            (p.optional.add if m[1] else p.optional.discard)(m[2])
    return p


# ----------------------------------------------------------------------------------------------------------------------
# Resolution
# ----------------------------------------------------------------------------------------------------------------------
SOURCES = ("cli", "env", "local", "preset", "launcher", "default")


def _is_preview_model_dir(path: str) -> bool:
    base = os.path.basename(path.rstrip("/"))
    return base in ("NemoChonk-Flash-422B-FITQ2", "NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw") or "Preview" in base


def read_nul(path: str | None) -> dict[str, str]:
    """NAME=value records separated by NUL, as `env -0` writes them."""
    if not path:
        return {}
    with open(path, "rb") as f:
        data = f.read()
    out = {}
    for rec in data.split(b"\0"):
        name, eq, value = rec.partition(b"=")
        if eq:
            out[name.decode("utf-8", "surrogateescape")] = value.decode("utf-8", "surrogateescape")
    return out


def managed_name(name: str) -> bool:
    if name in HTTP_ONLY:
        return True
    return bool(re.match(r"^(AF|NC|NCCL|CUDA)_[A-Za-z0-9_]+$", name)) and not HOST_ONLY.match(name)


def check_value(s: Setting, v: str) -> str | None:
    if s.kind == "int":
        if not re.fullmatch(r"-?[0-9]+", v):
            return f"{s.name}={v!r} is not a whole number"
    elif s.kind == "float":
        if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", v):
            return f"{s.name}={v!r} is not a number"
    elif s.kind == "bool":
        if v not in ("0", "1"):
            return f"{s.name}={v!r} must be 0 or 1"
    elif s.kind == "enum":
        if v not in s.choices:
            return f"{s.name}={v!r} must be one of {', '.join(s.choices)}"
    if s.kind in ("int", "float") and s.lo is not None and not s.lo <= float(v) <= s.hi:
        return f"{s.name}={v} is outside [{s.lo:g}, {s.hi:g}]"
    return None


def check_knob(k: Knob, v: str) -> str | None:
    if not k.is_int:
        return None
    try:
        i = int(v, 0)
    except ValueError:
        return f"{k.name}={v!r} is not an integer"
    if not k.lo <= i <= k.hi:
        return f"{k.name}={v} is outside [{k.lo}, {k.hi}]"
    return None


def hint(name: str, known) -> str:
    near = difflib.get_close_matches(name, known, n=1, cutoff=0.6)
    return f", did you mean {near[0]}?" if near else ""


# Text knobs that can change a token. The registry has a numerics class for numbers only.
NUMERIC_TEXT = {"AF_MTP_ADAPTER": "DECODE_NUM", "AF_ABLIT_SIDECAR": "DECODE_NUM"}


def numerics_of(k: Knob) -> str:
    """The numerics class of a knob, "" for a text that changes no token."""
    return NUMERIC_TEXT.get(k.name, k.numerics)


def can_change(values: dict, registry: dict) -> list[str]:
    """["AF_X=1 (DECODE_NUM)"] for every knob in `values` that is on and can change a token."""
    return [f"{n}={v} ({numerics_of(registry[n])})" for n, v in sorted(values.items()) if n in registry and numerics_of(registry[n]) in NUMERIC and v != registry[n].off]


def resolve(cli: dict, env: dict, local: dict, registry: dict[str, Knob], presets: str, *, home: str = "~",
            root: str = "", need_pair: bool = True, env_names: set | None = None, lenient: bool = False) -> dict:
    """lenient: a value that cannot be used is still an error in the plan, but its default takes its place. For commands that stop or
    look at a pair and must work with a local.sh that somebody is editing."""
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    layers = {"cli": {k: v for k, v in cli.items()},
              "env": {k: v for k, v in env.items() if managed_name(k)},
              "local": {k: v for k, v in local.items() if managed_name(k)}}
    for k in cli:
        if not managed_name(k):
            errors.append(f"{k} cannot be set on the command line, only AF_, NC_, NCCL_ and CUDA_ names can")

    def pick(name):
        for src in ("cli", "env", "local"):
            if name in layers[src]:
                return layers[src][name], src
        return None, None

    prof, prof_src = pick("AF_PROFILE")
    if prof is None:
        prof, prof_src = LAUNCH["AF_PROFILE"].default, "default"
    try:
        preset = load_preset(presets, prof)
    except ConfigError as e:
        errors.append(str(e))
        preset = Preset(prof)

    neutral, neutral_src = pick("AF_NEUTRAL")
    if neutral is None:
        neutral, neutral_src = preset.values.get("AF_NEUTRAL", "0"), "preset" if "AF_NEUTRAL" in preset.values else "default"
    if neutral not in ("0", "1"):
        errors.append(f"AF_NEUTRAL={neutral!r} must be 0 or 1")
        neutral = "0"

    skipped, dropped = [], []
    pvals = {}
    exceptions = preset.values.get("AF_NEUTRAL") == "1"         # a preset that is neutral itself names the knobs it wants all the same
    for k, v in preset.values.items():
        if k in LAUNCH or k == "AF_NEUTRAL" or not k.startswith("AF_"):
            pvals[k] = v
        elif neutral == "1" and not exceptions:
            dropped.append(k)
        elif k in registry:
            pvals[k] = v
        elif k in preset.optional:
            skipped.append(k)
        else:
            errors.append(f"preset {preset.name} needs {k}, which this engine does not have")
    layers["preset"] = pvals
    layers["launcher"] = {} if neutral == "1" else {k: v for k, v in SUPPORT_KNOBS.items() if k in registry}
    if dropped:
        notes.append("neutral mode leaves out the preset's engine knobs: " + ", ".join(dropped))
    if skipped:
        notes.append("not in this engine, skipped: " + ", ".join(skipped))

    names = {n for lay in layers.values() for n in lay}
    known = set(LAUNCH) | set(registry) | {"AF_NEUTRAL"}
    for n in sorted(names):
        if n.startswith("AF_") and n not in known:
            where = next(s for s in SOURCES if n in layers.get(s, {}))
            errors.append(f"unknown setting {n} ({where}){hint(n, known)}")

    def settle(name, default):
        chosen, src = None, None
        lost = []
        for s in SOURCES[:-1]:
            if name in layers[s]:
                if src is None:
                    chosen, src = layers[s][name], s
                elif layers[s][name] != chosen:
                    lost.append([s, layers[s][name]])
        if src is None:
            chosen, src = default, "default"
        return {"value": chosen, "source": src, "lost": lost}

    settings, knobs, passthrough = {}, {}, {}
    for n, s in LAUNCH.items():
        r = settle(n, s.default)
        if n == "AF_PROFILE":
            r["value"] = prof
        settings[n] = r
        if msg := check_value(s, r["value"]):
            errors.append(f"{msg} ({r['source']})")
            if lenient:
                r["value"] = s.default
    derisk = settings["AF_DERISK"]
    if derisk["value"] == "1":
        derisk_dir = os.path.join(home, DERISK_MODEL_REL)
        src_rank = {s: i for i, s in enumerate(SOURCES)}
        d_rank = src_rank[derisk["source"]]
        md = settings["AF_MODEL_DIR"]
        md_rank = src_rank[md["source"]]
        if md["value"] == "" or d_rank < md_rank or (d_rank == md_rank and _is_preview_model_dir(md["value"])):
            if md["value"] and md["value"] != derisk_dir:
                md["lost"].insert(0, [md["source"], md["value"]])
            md["value"] = derisk_dir
            md["source"] = "derived"
            wmd = settings["AF_WORKER_MODEL_DIR"]
            if wmd["value"] and (d_rank < src_rank[wmd["source"]] or (d_rank == src_rank[wmd["source"]] and _is_preview_model_dir(wmd["value"]))):
                wmd["lost"].insert(0, [wmd["source"], wmd["value"]])
                wmd["value"] = ""
                wmd["source"] = "default"
        mn = settings["AF_MODEL_NAME"]
        if mn["source"] == "default":
            mn["value"] = DERISK_MODEL_NAME
            mn["source"] = "derived"
    for n, k in registry.items():
        r = settle(n, k.off if neutral == "1" else k.default)
        r.update(klass=k.klass, numerics=k.numerics or "STRING", off=k.off, default=k.default)
        knobs[n] = r
        if msg := check_knob(k, r["value"]):
            errors.append(f"{msg} ({r['source']})")
            if lenient:
                r["value"] = k.default
    pool = settings["AF_POOL_TOKENS"]
    if neutral == "1" and "AF_KV_SPLIT" in dropped and "AF_KV_SPLIT" not in names and pool["source"] == "preset":
        small = LAUNCH["AF_POOL_TOKENS"].default              # the preset's pool only fits as a split one
        notes.append(f"neutral mode has no split pool, so AF_POOL_TOKENS is upstream's {small} instead of {pool['value']} from the preset")
        settings["AF_POOL_TOKENS"] = {"value": small, "source": "derived", "lost": []}
    for n in sorted(names):
        if n.startswith(("NC_", "NCCL_", "CUDA_")) and n not in HTTP_ONLY:
            r = settle(n, "")
            if n in OWNED_NC:
                errors.append(f"{n} ({r['source']}) is controlled by {OWNED_NC[n]}, unset it")
                continue
            if SECRET.search(n):
                notes.append(f"{n} looks like a secret and is not forwarded")
                continue
            passthrough[n] = r
    for n, v in UPSTREAM_NC_DEFAULTS.items():
        passthrough.setdefault(n, {"value": v, "source": "default", "lost": []})
    for r_name, r in list(settings.items()) + list(knobs.items()) + list(passthrough.items()):
        for s, v in r["lost"]:
            if s in ("env", "local"):
                notes.append(f"{r_name}={v} from {s} is overridden by {r['value']} ({r['source']})")
    if env_names is not None:
        dead = [n for n in passthrough if n.startswith("NC_") and n not in env_names]
        if dead:
            warnings.append("set but never read by this engine: " + ", ".join(dead))

    http = {n: pick(n)[1] for n in HTTP_ENV if pick(n)[1]}
    http_set = {}
    if neutral == "1" and "NC_DROP_OLD_REASONING" not in http:
        # Neutral means upstream's prompts as well: the server of commit 8300e537 leaves the reasoning of earlier turns out. Once upstream
        # has merged its pull request 42 its server keeps it, and this has to go.
        http_set["NC_DROP_OLD_REASONING"] = "1"
        notes.append("neutral mode sets NC_DROP_OLD_REASONING=1 for the HTTP server: upstream leaves the reasoning of earlier turns out of the prompt")
    for n in HTTP_SWITCHES:
        if n in http and pick(n)[0] not in ("", "0", "1"):
            warnings.append(f"{n}={pick(n)[0]!r} does nothing, only 1 turns it on")

    changers = can_change({n: r["value"] for n, r in knobs.items()}, registry)
    if changers:
        notes.append("can change tokens: " + ", ".join(f"{t}, {knobs[t.split('=')[0]]['source']}" for t in changers))

    plan = {"schema": 1, "can_change": changers, "profile": prof, "about": preset.about, "unmeasured": preset.unmeasured, "neutral": int(neutral),
            "neutral_source": neutral_src, "settings": settings, "knobs": knobs, "passthrough": passthrough,
            "skipped": skipped, "http": http, "http_set": http_set,
            "errors": errors, "warnings": warnings, "notes": notes}
    if not any("is not a" in e or "must be" in e or "outside" in e for e in errors):
        _derive(plan, home, root)
        _validate(plan, preset, registry, need_pair)
    elif lenient:
        _derive(plan, home, root)
    if preset.unmeasured:
        on = [n for n, r in knobs.items() if r["source"] == "preset" and r["value"] != r["off"]]
        warnings.append(f"preset {prof} turns on {len(on)} engine knobs that have no hardware measurement yet")
    return plan


def val(plan, name) -> str:
    return plan["settings"][name]["value"]


def knob(plan, name, missing="0") -> str:
    r = plan["knobs"].get(name)
    return r["value"] if r else missing


def knob_on(plan, name) -> bool:
    r = plan["knobs"].get(name)
    return bool(r) and r["value"] != r["off"]


def kv_split(plan) -> int:
    try:
        return int(knob(plan, "AF_KV_SPLIT"), 0)
    except ValueError:
        return 0


def _derive(plan, home, root):
    st = plan["settings"]

    def fill(name, value):
        if st[name]["value"] == "":
            st[name]["value"] = value

    fill("AF_WORKER_MODEL_DIR", st["AF_MODEL_DIR"]["value"])
    fill("AF_RUN_DIR", os.path.join(root, "arcflash/state/run") if root else "arcflash/state/run")
    fill("AF_SESSION_HOST_DIR", os.path.join(home, ".cache/arcflash-m5/sessions"))
    for n in ("AF_MODEL_DIR", "AF_WORKER_MODEL_DIR", "AF_WEIGHT_OVERLAY", "AF_ABLIT_HOST_DIR", "AF_RUN_DIR", "AF_SESSION_HOST_DIR", "AF_LINKS_FILE", "AF_PCA_SIDECAR"):
        v = st[n]["value"]
        if v == "~" or v.startswith("~/"):
            st[n]["value"] = home + v[1:]
    if st["AF_ABLIT_HOST_DIR"]["value"] and "AF_ABLIT_SIDECAR" in plan["knobs"] and plan["knobs"]["AF_ABLIT_SIDECAR"]["value"] == "":
        ab_host = st["AF_ABLIT_HOST_DIR"]["value"]
        ab_target = "/ablit/model-ablit-r1.safetensors" if ab_host.endswith(".safetensors") else "/ablit"
        plan["knobs"]["AF_ABLIT_SIDECAR"].update(value=ab_target, source="launcher")
        plan["can_change"] = can_change({n: r["value"] for n, r in plan["knobs"].items()}, {n: Knob(n, r["klass"], "" if r["numerics"] == "STRING" else r["numerics"], r["default"], r["off"], None, None, "") for n, r in plan["knobs"].items()})
    if knob_on(plan, "AF_SESSION_DISK") and "AF_SESSION_DIR" in plan["knobs"] and plan["knobs"]["AF_SESSION_DIR"]["value"] == "":
        plan["knobs"]["AF_SESSION_DIR"].update(value=CONTAINER_SESSION_DIR, source="launcher")
    pages = int(val(plan, "AF_POOL_TOKENS")) // KV_PAGE_TOKENS
    reserve = val(plan, "AF_RESERVE_GIB")
    plan["derived"] = {
        "NC_KV_POOL_PAGES": str(pages),
        "NC_SPARK_MEM_RESERVE_GIB": reserve[:-2] if reserve.endswith(".0") else reserve,
        "NC_PREFIX_GLOBAL_LRU": val(plan, "AF_PREFIX_ENTRIES"),
    }


# Knobs that act on captured decode graphs only
GRAPH_KNOBS = ("AF_MULTI_B8_TP2", "AF_MULTI_CONF_CAP", "AF_MULTI_K0", "AF_MULTI_MIXED", "AF_GRAPH_CANON", "AF_GRAPH_PREWARM", "AF_NODE_PRIO_TP2",
               "AF_DSA_WIDE8", "AF_DSA_SHARED8", "AF_MULTI_EVEN2")

WORKER_RE = re.compile(r"^(?:[A-Za-z0-9_][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._-]*$")


def _validate(plan, preset, registry, need_pair):
    err, warn = plan["errors"].append, plan["warnings"].append
    pool, ctx, chunk = (int(val(plan, n)) for n in ("AF_POOL_TOKENS", "AF_CTX", "AF_CHUNK"))
    split = kv_split(plan)
    if pool % (512 if split else 256):
        err(f"AF_POOL_TOKENS={pool} must be a multiple of {512 if split else 256}")
    pages = pool // KV_PAGE_TOKENS
    split_missing = "AF_KV_SPLIT" in preset.values and "AF_KV_SPLIT" not in registry     # already reported
    if not split and not split_missing and pages > MAX_REPLICATED_PAGES and val(plan, "AF_ALLOW_UNSAFE_POOL") != "1":
        gib = pages * PAGE_BUNDLE_BYTES / GIB
        err(f"a replicated pool of {pool} tokens needs {gib:.1f} GiB on each rank. Set AF_KV_SPLIT=2, or a pool of at most "
            f"{MAX_REPLICATED_PAGES * KV_PAGE_TOKENS} tokens")
    if pool < ctx:
        err(f"AF_POOL_TOKENS={pool} is smaller than one context (AF_CTX={ctx})")
    if chunk % 256:
        err(f"AF_CHUNK={chunk} must be a multiple of 256")
    if chunk > 16384 and val(plan, "AF_ALLOW_BIG_CHUNK") != "1":
        err(f"AF_CHUNK={chunk}: upstream's RDMA launchers use 16-entry tables that overflow above 16384. Set AF_ALLOW_BIG_CHUNK=1 "
            "only with an engine that removed them")
    soft, hard, reserve = (float(val(plan, n)) for n in ("AF_MEMGUARD_GIB", "AF_MEMGUARD_HARD_GIB", "AF_RESERVE_GIB"))
    if soft and hard >= soft:
        err(f"AF_MEMGUARD_HARD_GIB={hard:g} must be below AF_MEMGUARD_GIB={soft:g}")
    if reserve <= soft + 1:
        err(f"AF_RESERVE_GIB={reserve:g} must be more than 1 GiB above AF_MEMGUARD_GIB={soft:g}, or shadows fill the guard band")
    for conds, msg in getattr(registry, "rules", ()):       # the engine refuses the same ones, see AF_RULE in af_knobs.def
        if rule_applies(conds, lambda n: knob(plan, n)):
            err(msg)
    for n, r in plan["knobs"].items():
        if r["numerics"] in preset.forbid and n not in preset.allow and r["value"] != r["off"]:
            err(f"preset {preset.name} does not allow {n}={r['value']} ({r['source']}), it can change tokens ({r['numerics']})")
    ports = {}
    for n in ("AF_PORT", "AF_MASTER_PORT", "AF_NCCL_PORT", "AF_NFS_PORT"):
        other = ports.setdefault(val(plan, n), n)
        if other != n:
            err(f"{other} and {n} are both {val(plan, n)}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", val(plan, "AF_CONTAINER")):
        err(f"AF_CONTAINER={val(plan, 'AF_CONTAINER')!r} is not a container name")
    if len(val(plan, "AF_RUN_DIR")) > 88:
        err("AF_RUN_DIR is too long for a Unix socket path (88 characters at most). Set a short one, for example /tmp/arcflash-m5")
    if need_pair:
        w = val(plan, "AF_WORKER")
        if not w:
            err("AF_WORKER is not set. Copy arcflash/local.sh.example to arcflash/local.sh and fill in the two lines")
        elif not WORKER_RE.match(w):
            err(f"AF_WORKER={w!r} is not user@host or an ssh alias")
        elif re.sub(r"^.*@", "", w) in ("localhost", "127.0.0.1"):
            err("AF_WORKER points at this machine. Rank 1 needs the other Spark")
        d = val(plan, "AF_MODEL_DIR")
        if not d:
            err("AF_MODEL_DIR is not set")
        elif not d.startswith("/"):
            err(f"AF_MODEL_DIR={d!r} must be an absolute path")
    ov = val(plan, "AF_WEIGHT_OVERLAY")
    if ov and not ov.startswith("/"):
        err(f"AF_WEIGHT_OVERLAY={ov!r} must be an absolute path")
    ab = val(plan, "AF_ABLIT_HOST_DIR")
    if ab and not ab.startswith("/"):
        err(f"AF_ABLIT_HOST_DIR={ab!r} must be an absolute path")
    if knob_on(plan, "AF_SCRATCH_ARENA") and knob_on(plan, "AF_TP2_SEQ_TRUNK"):
        warn("AF_SCRATCH_ARENA with AF_TP2_SEQ_TRUNK: both reuse the wide prefill buffers and the pair has never run on hardware. "
             "Boot once with AF_SCRATCH_CANARY=1 AF_RDMA_ORDER=2 before trusting it")
    if split and knob(plan, "AF_KV_SPLIT_DECODE", "1") == "0" and (idle := [n for n in GRAPH_KNOBS if knob_on(plan, n)]):
        warn("AF_KV_SPLIT_DECODE=0 decodes without graphs, so these have no effect: " + ", ".join(idle))
    if knob_on(plan, "AF_TP2_SEQ_TRUNK") and knob_on(plan, "AF_PREFILL_YIELD"):     # idle_chunk_path in include/af_sched_policy.h
        warn("AF_PREFILL_YIELD has no effect with AF_TP2_SEQ_TRUNK=1, which runs every idle chunk whole")
    if knob_on(plan, "AF_TP2_SEQ_TRUNK") and (idle := [n for n in ("AF_WIN3_PIPE", "AF_FFN_PIPE") if knob_on(plan, n)]):     # seq_takes_chunk in src/af/seq_engine.cu
        warn("no effect on whole idle chunks of 2,048 rows and more with AF_TP2_SEQ_TRUNK=1, whose trunk has no such pipeline: " + ", ".join(idle))
    if "AF_MULTI_K4_ROWFIX" in registry and not knob_on(plan, "AF_MULTI_K4_ROWFIX") and int(val(plan, "AF_SLOTS")) > 1 and val(plan, "AF_MTP") != "0":
        warn("AF_MULTI_K4_ROWFIX=0 with several slots: replies that run together can contain wrong text (upstream's issue 49, where upstream's "
             "own engine crashes). Set AF_MULTI_K4_ROWFIX=1, also with --neutral, or AF_SLOTS=1")
    if val(plan, "AF_NCCL_CHANNELS") != "4":
        warn("AF_NCCL_CHANNELS differs from upstream's 4")


# ----------------------------------------------------------------------------------------------------------------------
# What the engine gets
# ----------------------------------------------------------------------------------------------------------------------
def engine_args(plan, pca: str = "", master: str = "") -> list[str]:
    a = ["--model-dir", "/model", "--tp", "2", "--master", master, "--master-port", val(plan, "AF_MASTER_PORT"),
         "--gdp-quant", val(plan, "AF_GDP_QUANT"), "--trunk-quant", val(plan, "AF_TRUNK_QUANT"),
         "--lm-head-quant", val(plan, "AF_LM_HEAD_QUANT"), "--max-seq-len", val(plan, "AF_CTX"), "--slots", val(plan, "AF_SLOTS"),
         "--mtp", val(plan, "AF_MTP"), "--max-batch", val(plan, "AF_CHUNK")]
    if pca and val(plan, "AF_MTP") != "0":
        a += ["--pca-sidecar", "/model/" + os.path.basename(pca)]
    if val(plan, "AF_WEIGHT_OVERLAY"):
        a += ["--weight-overlay", "/overlay"]
    return a


def rank_env(plan, rank: int, links: dict, engine_sha: str = "") -> list[tuple[str, str]]:
    """The complete, ordered environment of one rank. Values go to docker as arguments, never through a shell string."""
    master = links.get("master_addr") or val(plan, "AF_MASTER_ADDR") or "<MASTER_ADDR>"
    me = (links.get("ranks") or [{}, {}])[rank]
    ch = val(plan, "AF_NCCL_CHANNELS")
    out = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "NC_TP_WORLD": "2",
        "NC_TP_RANK": str(rank),
        "NC_TP_MASTER": master,
        "NC_TP_MASTER_PORT": val(plan, "AF_MASTER_PORT"),
        "NCCL_COMM_ID": f"{master}:{val(plan, 'AF_NCCL_PORT')}",
        "NCCL_IB_HCA": me.get("hcas") or f"<RANK{rank}_HCAS>",
        "NCCL_SOCKET_IFNAME": me.get("ifname") or f"<RANK{rank}_IFNAME>",
        "NCCL_IB_GID_INDEX": str(me["gid"]) if me.get("gid") is not None else f"<RANK{rank}_GID>",
        "NCCL_MIN_NCHANNELS": ch,
        "NCCL_MAX_NCHANNELS": ch,
        **dict(FIXED_NCCL),
        **plan["derived"],
    }
    for n, r in plan["passthrough"].items():
        out[n] = r["value"]
    if plan["neutral"]:
        out["AF_NEUTRAL"] = "1"
    for n, r in plan["knobs"].items():
        if r["source"] != "default":
            out[n] = r["value"]
    if engine_sha and "AF_ENGINE_SHA" in plan["knobs"]:
        out["AF_ENGINE_SHA"] = engine_sha
    return sorted(out.items())


def env_digest(env: list[tuple[str, str]]) -> str:
    """Both ranks must have the same digest, so the names that differ by design are left out."""
    text = "".join(f"{n}={v}\n" for n, v in sorted(env) if n not in PER_RANK)
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def capacity(plan) -> dict:
    pages = int(plan["derived"]["NC_KV_POOL_PAGES"])
    pool = pages * PAGE_BUNDLE_BYTES // (2 if kv_split(plan) else 1)
    slots = int(val(plan, "AF_SLOTS")) * SLOT_BYTES
    pre = int(val(plan, "AF_PREFIX_ENTRIES")) * PREFIX_ENTRY_BYTES
    up = 6400 * PAGE_BUNDLE_BYTES + 4 * SLOT_BYTES + 16 * PREFIX_ENTRY_BYTES
    return {"kv_pool": pool, "slots": slots, "prefix_entries": pre, "total": pool + slots + pre, "vs_upstream": pool + slots + pre - up}


def table(plan) -> str:
    rows = []
    shown = [("AF_PROFILE", plan["settings"]["AF_PROFILE"])]
    shown += [(n, r) for n, r in plan["settings"].items() if n != "AF_PROFILE" and r["value"] != ""]
    if plan["neutral"]:
        shown.append(("AF_NEUTRAL", {"value": "1", "source": plan["neutral_source"]}))
    shown += [(n, r) for n, r in sorted(plan["knobs"].items()) if r["source"] != "default" or r["value"] != r["off"]]
    shown += [(n, {"value": v, "source": "derived"}) for n, v in plan.get("derived", {}).items()]
    shown += sorted(plan["passthrough"].items())
    for n, r in shown:
        rows.append(f"  {n:<28} {r['value']:<44} {r['source']}")
    return "\n".join(rows)


def coverage(folder: str, registry: dict[str, Knob]) -> tuple[list[str], list[str]]:
    """For the person who merges engine work: (names max.conf wants that the registry lacks, speed knobs max.conf does not mention)."""
    p = load_preset(folder, "max")
    missing = sorted(n for n in p.values if n.startswith("AF_") and n not in LAUNCH and n not in registry)
    support = set(SUPPORT_KNOBS) | set(BENCH_KNOBS) | {"AF_LOG_KNOBS"}
    quiet = sorted(n for n, k in registry.items()
                   if n not in p.values and n not in support and k.is_int and k.numerics != "FIX" and k.default == k.off)
    return missing, quiet


# ----------------------------------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------------------------------
def _nul(items):
    sys.stdout.buffer.write(b"".join(str(i).encode("utf-8", "surrogateescape") + b"\0" for i in items))


def _load(path):
    with open(path, encoding="utf-8", errors="surrogateescape") as f:
        return json.load(f)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("resolve", help="write the plan, exit 2 when it has errors")
    for o in ("--registry", "--presets", "--out"):
        p.add_argument(o, required=True)
    for o in ("--cli", "--env", "--local"):
        p.add_argument(o)
    p.add_argument("--env-names")
    p.add_argument("--home", default=os.path.expanduser("~"))
    p.add_argument("--root", default="")
    p.add_argument("--no-pair", action="store_true")
    p.add_argument("--lenient", action="store_true")
    p = sub.add_parser("peek", help="one launch setting before the engine is known")
    p.add_argument("--name", required=True)
    for o in ("--cli", "--env", "--local"):
        p.add_argument(o)
    for name in ("messages", "table", "assign", "get", "args", "env", "digest", "capacity", "http-env", "http-set"):
        q = sub.add_parser(name)
        q.add_argument("--plan", required=True)
        if name == "get":
            q.add_argument("names", nargs="+")
        if name == "args":
            q.add_argument("--pca", default="")
        if name in ("args", "env", "digest"):
            q.add_argument("--links")
        if name in ("env", "digest"):
            q.add_argument("--rank", type=int, default=0, choices=(0, 1))
            q.add_argument("--engine-sha", default="")
        if name == "env":
            q.add_argument("--text", action="store_true")
        if name == "capacity":
            q.add_argument("--json", action="store_true")
    p = sub.add_parser("overrides", help="lines of local.sh that win over a value of a preset")
    for o in ("--presets", "--name", "--local"):
        p.add_argument(o, required=True)
    q = sub.add_parser("registry")
    q.add_argument("registry")
    q = sub.add_parser("coverage")
    q.add_argument("--registry", required=True)
    q.add_argument("--presets", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "resolve":
        names = None
        if a.env_names and os.path.isfile(a.env_names):
            with open(a.env_names, encoding="utf-8") as f:
                names = set(f.read().split())
        plan = resolve(read_nul(a.cli), read_nul(a.env), read_nul(a.local), load_registry(a.registry), a.presets,
                       home=a.home, root=a.root, need_pair=not a.no_pair, env_names=names, lenient=a.lenient)
        with open(a.out, "w", encoding="utf-8", errors="surrogateescape") as f:
            json.dump(plan, f, indent=1)
        return 2 if plan["errors"] else 0
    if a.cmd == "peek":
        for src in (a.cli, a.env, a.local):
            v = read_nul(src)
            if a.name in v:
                print(v[a.name])
                return 0
        print(LAUNCH[a.name].default if a.name in LAUNCH else "")
        return 0
    if a.cmd == "overrides":
        mine = read_nul(a.local)
        for n, v in load_preset(a.presets, a.name).values.items():
            if n in mine and mine[n] != v:
                print(f"{n}={mine[n]} instead of {v} from preset {a.name}")
        return 0
    if a.cmd == "registry":
        for k in load_registry(a.registry).values():
            print(f"{k.name:<28} {k.klass:<8} {k.numerics or 'STRING':<12} off={k.off or '-'} default={k.default or '-'} "
                  f"range=[{k.lo}, {k.hi}] {k.help}")
        return 0
    if a.cmd == "coverage":
        missing, quiet = coverage(a.presets, load_registry(a.registry))
        print("in max.conf, not in the engine registry:", ", ".join(missing) or "none")
        print("speed knobs max.conf does not mention:  ", ", ".join(quiet) or "none")
        return 1 if missing or quiet else 0

    plan = _load(a.plan)
    links = _load(a.links) if getattr(a, "links", None) else {}
    if a.cmd == "messages":
        for kind, key in (("FAIL", "errors"), ("WARN", "warnings"), ("INFO", "notes")):
            for m in plan[key]:
                print(f"{kind}\t{m}")
        if not plan["errors"]:
            print(f"PASS\tpreset {plan['profile']}: {plan['about']}")
    elif a.cmd == "table":
        print(table(plan))
    elif a.cmd == "assign":
        _nul(f"{n}={r['value']}" for n, r in plan["settings"].items())
    elif a.cmd == "get":
        for n in a.names:
            r = plan["settings"].get(n) or plan["knobs"].get(n) or {}
            print(r.get("value", plan.get("derived", {}).get(n, plan.get(n, ""))))
    elif a.cmd == "args":
        _nul(engine_args(plan, a.pca, links.get("master_addr") or val(plan, "AF_MASTER_ADDR") or "<MASTER_ADDR>"))
    elif a.cmd == "env":
        env = rank_env(plan, a.rank, links, a.engine_sha)
        if a.text:
            for n, v in env:
                print(f"  {n}={v}")
        else:
            _nul(f"{n}={v}" for n, v in env)
    elif a.cmd == "digest":
        print(env_digest(rank_env(plan, a.rank, links, a.engine_sha)))
    elif a.cmd == "capacity":
        if "derived" not in plan:
            return 0
        c = capacity(plan)
        if a.json:
            print(json.dumps(c))
        else:
            for n, label in (("kv_pool", "KV pool"), ("slots", "slots"), ("prefix_entries", "prefix entries"), ("total", "sum"),
                             ("vs_upstream", "against upstream TP=2")):
                print(f"  {label:<22} {c[n]:>16,} B  {c[n] / GIB:>7.2f} GiB per rank")
    elif a.cmd == "http-env":
        _nul(plan["http"])
    elif a.cmd == "http-set":
        _nul(f"{n}={v}" for n, v in plan["http_set"].items())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ConfigError as e:
        print(f"af_config: {e}", file=sys.stderr)
        sys.exit(2)
