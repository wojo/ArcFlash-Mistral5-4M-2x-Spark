#!/usr/bin/env bash
# Starts, checks and stops one ArcFlash pair.
#
#   boot.sh start [preset] [options] [NAME=value...]
#   boot.sh stop [options]
#
# Start options:
#   --dry-run             print settings, checks and the exact commands of both ranks, change nothing
#   --offline             like --dry-run without network or Docker, adapters come from AF_LINKS_FILE
#   --check               run every check on both nodes, change nothing
#   --derisk              use the Derisked FITQ2 checkpoint and model name (same as AF_DERISK=1)
#   --download            download weights and build nc_pca256.bin via arcflash/download.sh before boot
#   --weight-overlay PATH mount an optional safetensors overlay file or folder at /overlay (AF_WEIGHT_OVERLAY)
#   --ablit PATH          mount an optional 3.2 MB rank-1 ablit sidecar file or folder at /ablit (AF_ABLIT_HOST_DIR)
#   --neutral             every ArcFlash engine knob at its off value (same as AF_NEUTRAL=1)
#   --verify-weights      also hash every weight file on both nodes (reads about 170 GiB per node)
#   --no-smoke            skip the requests after the start
# Stop options:
#   --now             do not wait for active requests
#   --all             also remove the NFS sidecar, its pin container and its volume
#
# Settings: arcflash/config.sh lists all of them. Precedence: command line > environment > arcflash/local.sh > preset > default.
#
# arcflash/swap.sh runs --check with ARCFLASH_SWAP_FROM="container...": these containers, their port and their memory count as gone.
#
# Exit codes: 0 done, 1 dry run or check found a problem, 2 settings or checks failed and nothing was touched, 3 another start or stop
# runs, 4 a GPU container of another recipe runs, 5 old pair, memory or stop problem, 6 the engine did not start, 7 HTTP did not start,
# 8 up, but the smoke test failed.
set -uo pipefail

af_boot_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=../config.sh
source "$af_boot_dir/../config.sh"
# shellcheck source=nodes.sh
source "$af_boot_dir/nodes.sh"
# shellcheck source=cmd.sh
source "$af_boot_dir/cmd.sh"
# shellcheck source=upstream.sh
source "$af_boot_dir/upstream.sh"

af_pair_file="$af_state/pair.txt"         # what was started, so that stop does not depend on settings that changed since
af_stop_mark="$af_state/stop-requested"   # tells the watchdog that the end of the containers is wanted
af_calib_file="$af_state/memory-plan.json"
af_sidecars=nc_pca256_cov.bin,nc_pca256.bin   # draft head files upstream's launchers look for, best first
af_live=0                                 # 1 once containers of this start exist
af_interrupted=0                          # 1 after Ctrl-C during a stop
af_mode=start                             # start | dry | check
af_download=0                             # 1 when --download was passed

declare -A n0=() n1=()                    # probe results of the nodes
declare -a foreign0=() foreign1=() ports0=()

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }

# ----------------------------------------------------------------------------------------------------------------------
# Record of the running pair
# ----------------------------------------------------------------------------------------------------------------------
af_pair_write() {
  local k
  : > "$af_pair_file.tmp"
  for k in "$@"; do printf '%s\n' "$k" >> "$af_pair_file.tmp"; done
  mv -f "$af_pair_file.tmp" "$af_pair_file"
}

# af_pair_get NAME
af_pair_get() {
  [[ -f "$af_pair_file" ]] || return 1
  sed -n "s/^$1=//p" "$af_pair_file" | tail -n 1
}

# af_as_pair FUNCTION args...   runs it with the worker, container and folder of the recorded pair, which can differ from local.sh now
af_as_pair() {
  local AF_WORKER="$AF_WORKER" AF_SSH_OPTS="$AF_SSH_OPTS" AF_CONTAINER="$AF_CONTAINER" AF_RUN_DIR="$AF_RUN_DIR" v
  v="$(af_pair_get worker)"; AF_WORKER="${v:-$AF_WORKER}"
  v="$(af_pair_get ssh_opts)"; AF_SSH_OPTS="${v:-$AF_SSH_OPTS}"
  v="$(af_pair_get container)"; AF_CONTAINER="${v:-$AF_CONTAINER}"
  v="$(af_pair_get run_dir)"; AF_RUN_DIR="${v:-$AF_RUN_DIR}"
  "$@"
}

# ----------------------------------------------------------------------------------------------------------------------
# Checks. None of them changes anything on either node.
# ----------------------------------------------------------------------------------------------------------------------
af_probe_nodes() {
  local r line why
  for r in 0 1; do
    : > "$af_tmp/node$r"
    [[ "$af_offline" != 1 ]] || continue
    af_call "$r" af_node_probe "$AF_IMAGE" "$AF_CONTAINER" "$af_engine_id" "$AF_PORT $AF_MASTER_PORT $AF_NCCL_PORT" \
      > "$af_tmp/node$r" 2> "$af_tmp/node$r.err"
    if [[ "$r" == 1 && ! -s "$af_tmp/node1" ]]; then
      af_worker_note="$(tail -n 2 "$af_tmp/node1.err" | tr '\n' ' ')"
    fi
  done
  [[ "$af_offline" != 1 ]] || af_worker_note="offline mode"
  while IFS= read -r line; do
    case "$line" in
      foreign=*) foreign0+=("${line#*=}") ;;
      port=*) ports0+=("${line#*=}") ;;
      *=*) n0["${line%%=*}"]="${line#*=}" ;;
    esac
  done < "$af_tmp/node0"
  while IFS= read -r line; do
    case "$line" in
      foreign=*) foreign1+=("${line#*=}") ;;
      *=*) n1["${line%%=*}"]="${line#*=}" ;;
    esac
  done < "$af_tmp/node1"
  af_worker_home="${n1[home]:-}"
  [[ "$af_offline" == 1 || -n "$af_worker_home" ]] || why="${af_worker_note:-no answer}"
  [[ -z "${why:-}" ]] || af_check FAIL worker "cannot check rank 1: $why"
}

af_check_nodes() {
  local r
  if [[ "$af_offline" == 1 ]]; then
    af_check SKIP nodes "offline, nothing is contacted"
    return
  fi
  for r in 0 1; do
    local -n n="n$r"
    [[ -n "${n[home]:-}" ]] || continue
    local name="rank $r"
    if [[ "${n[docker]:-no}" == no ]]; then
      af_check FAIL "$name" "Docker does not answer for this user"
    elif [[ "${n[runtime]:-}" != nvidia ]]; then
      af_check FAIL "$name" "Docker has no NVIDIA runtime"
    elif [[ -z "${n[driver]:-}" ]]; then
      af_check FAIL "$name" "nvidia-smi does not answer"
    elif [[ "${n[verbs]:-0}" == 0 ]]; then
      af_check FAIL "$name" "/dev/infiniband has no uverbs device"
    else
      af_check PASS "$name" "${n[host]:-?}, ${n[gpu]:-?}, driver ${n[driver]}, Docker ${n[docker]}"
    fi
    if [[ "${n[disk_kb]:-0}" =~ ^[0-9]+$ ]] && (( ${n[disk_kb]:-0} < 6291456 )); then
      af_check WARN "$name" "only $(( ${n[disk_kb]:-0} / 1048576 )) GiB free in the home folder"
    fi
    [[ -z "${n[gpu_idle]:-}" ]] || af_check INFO "$name" "container ${n[gpu_idle]} may use the GPU, but holds little memory"
    [[ -z "${n[gpu_process]:-}" ]] || af_check WARN "$name" "a process outside Docker uses the GPU: ${n[gpu_process]}"
  done
  if [[ -n "${n0[driver]:-}" && -n "${n1[driver]:-}" && "${n0[driver]}" != "${n1[driver]}" ]]; then
    af_check FAIL driver "rank 0 has ${n0[driver]}, rank 1 has ${n1[driver]}"
  fi
  if [[ -n "${n0[time]:-}" && -n "${n1[time]:-}" ]]; then
    local d=$(( n1[time] - n0[time] ))
    (( d > 30 || d < -30 )) && af_check WARN clock "the clocks of the nodes differ by $d s"
  fi
}

af_check_links() {
  af_links="$af_tmp/links.json"
  local inv="$af_tmp/inventory" kind text
  if [[ "$af_offline" == 1 ]]; then
    if [[ -n "$AF_LINKS_FILE" && -f "$AF_LINKS_FILE" ]]; then
      cat "$AF_LINKS_FILE" > "$inv"
    else
      printf '{"master_addr": "%s", "ranks": [{}, {}], "rails": []}\n' "$AF_MASTER_ADDR" > "$af_links"
      af_check SKIP rails "no AF_LINKS_FILE, adapter values are placeholders"
      return
    fi
  else
    af_call 0 af_links_probe | sed 's/^/0 /' > "$inv"
    if [[ -z "$af_worker_home" ]]; then
      printf '{"master_addr": "%s", "ranks": [{}, {}], "rails": []}\n' "$AF_MASTER_ADDR" > "$af_links"
      af_check SKIP rails "rank 1 did not answer, adapter values are placeholders"
      return
    fi
    af_call 1 af_links_probe 2>/dev/null | sed 's/^/1 /' >> "$inv"
  fi
  while read -r kind text; do
    [[ -z "$kind" ]] || af_check "$kind" rails "$text"
  done < <(af_py "$af_dir/lib/af_links.py" --inventory "$inv" --out "$af_links" --rails "$AF_RAILS" --master "$AF_MASTER_ADDR" \
           --ifname "$AF_SOCKET_IFNAME")
  [[ "$af_offline" == 1 ]] && return
  local ip mtu got
  while read -r ip mtu; do
    [[ -n "$ip" ]] || continue
    got="$(af_call 0 af_rail_ping "$ip" $((mtu - 28)))"
    if [[ "$got" == ok ]]; then af_check PASS rails "$ip answers full size packets"; else af_check FAIL rails "$got"; fi
  done < <(af_json "$af_links" 'for r in d["rails"]: print(r["rank1"]["ip"], r["rank1"]["mtu"])')
}

# af_json FILE 'python code using d'   prints nothing for a file or a field that is not there. A mistake in the code itself is reported.
af_json() { af_py -c 'import json, sys
code = compile(sys.argv[2], "af_json", "exec")
try:
    d = json.load(open(sys.argv[1]))
    exec(code)
except (OSError, ValueError, LookupError, TypeError):
    sys.exit(1)' "$1" "$2"; }

af_check_weights() {
  local r key val side="$AF_PCA_SIDECAR"
  declare -A w0=() w1=()
  af_weights="$AF_WORKER_WEIGHTS"
  af_pca=""
  [[ "$side" == auto ]] && side="$af_sidecars"
  [[ "$side" == none ]] && side=""
  side="${side##*/}"
  if [[ "$af_offline" == 1 ]]; then
    [[ "$af_weights" != auto ]] || af_weights=local
    af_pca="${side%%,*}"
    af_check SKIP weights "offline"
    return
  fi
  while IFS='=' read -r key val; do [[ -z "$key" ]] || w0["$key"]="$val"; done \
    < <(python3 -I "$af_dir/lib/af_weights.py" fingerprint "$AF_MODEL_DIR" "$side" 2>/dev/null)
  if [[ ! -d "$AF_MODEL_DIR" ]]; then
    if [[ "$AF_DERISK" == 1 ]]; then
      af_check FAIL weights "rank 0: $AF_MODEL_DIR does not exist. Run ./arcflash/download.sh --derisk (or ./start-arcflash.sh --derisk --download)"
    else
      af_check FAIL weights "rank 0: $AF_MODEL_DIR is not a complete checkpoint (${w0[missing]:-?} of ${w0[shards]:-0} shards missing)"
    fi
  elif [[ "${w0[complete]:-0}" != 1 ]]; then
    if [[ "$AF_DERISK" == 1 ]]; then
      af_check FAIL weights "rank 0: $AF_MODEL_DIR is not a complete checkpoint (${w0[missing]:-?} of ${w0[shards]:-0} shards missing). Run ./arcflash/download.sh --derisk (or ./start-arcflash.sh --derisk --download)"
    else
      af_check FAIL weights "rank 0: $AF_MODEL_DIR is not a complete checkpoint (${w0[missing]:-?} of ${w0[shards]:-0} shards missing)"
    fi
  else
    af_check PASS weights "rank 0: ${w0[shards]} shards, $(( ${w0[bytes]} / 1073741824 )) GiB"
  fi
  if [[ -n "$side" && "${w0[sidecar]:-none}" != none ]]; then
    af_pca="${w0[sidecar]}"
  elif [[ -n "$side" && "$AF_MTP" != 0 ]]; then
    if [[ "$AF_DERISK" == 1 && "$AF_PCA_SIDECAR" == auto ]]; then
      [[ ! -d "$AF_MODEL_DIR" ]] || af_check FAIL weights "nc_pca256.bin is missing in $AF_MODEL_DIR (Derisked omits it). Run ./arcflash/download.sh --derisk (or ./start-arcflash.sh --derisk --download), or set AF_PCA_SIDECAR=none"
    elif [[ "$AF_PCA_SIDECAR" == auto ]]; then
      af_check WARN weights "no draft head file (${side//,/ or }) in AF_MODEL_DIR. Drafts then use a larger head, see guide/INSTALL.md"
    else
      af_check FAIL weights "AF_PCA_SIDECAR=$side is not in AF_MODEL_DIR"
    fi
  fi
  [[ -n "$af_worker_home" ]] || { [[ "$af_weights" != auto ]] || af_weights=local; return; }
  if [[ "$af_weights" != nfs ]]; then
    while IFS='=' read -r key val; do [[ -z "$key" ]] || w1["$key"]="$val"; done \
      < <(af_ssh -i python3 -I - fingerprint "$AF_WORKER_MODEL_DIR" "$af_pca" < "$af_dir/lib/af_weights.py" 2>/dev/null)
    if [[ "${w1[complete]:-0}" == 1 && "${w1[digest]}" == "${w0[digest]:-}" ]]; then
      af_weights=local
      af_check PASS weights "rank 1 has the same files in $AF_WORKER_MODEL_DIR"
      if [[ -n "$af_pca" && "${w1[sidecar]:-none}" == none ]]; then
        af_check FAIL weights "$af_pca is missing on rank 1. Copy it next to the shards, or set AF_WORKER_WEIGHTS=nfs"
      fi
    elif [[ "$af_weights" == local ]]; then
      af_check FAIL weights "rank 1: $AF_WORKER_MODEL_DIR is missing or differs from rank 0"
    else
      af_weights=nfs
    fi
  fi
  [[ "$af_weights" != nfs ]] || af_check INFO weights "rank 1 reads the weights from rank 0 over NFS (port $AF_NFS_PORT)"
  if [[ "${af_verify_weights:-0}" == 1 && "$af_weights" == local ]]; then
    log "hashing the weights on both nodes, this takes a while"
    af_ssh -i -t 7200 python3 -I - hash "$AF_WORKER_MODEL_DIR" < "$af_dir/lib/af_weights.py" > "$af_tmp/hash1" &
    python3 -I "$af_dir/lib/af_weights.py" hash "$AF_MODEL_DIR" > "$af_tmp/hash0"
    wait $!
    if [[ -s "$af_tmp/hash0" ]] && cmp -s "$af_tmp/hash0" "$af_tmp/hash1"; then
      af_check PASS weights "every file has the same sha256 on both nodes"
    else
      af_check FAIL weights "hashes differ: $(diff "$af_tmp/hash0" "$af_tmp/hash1" | awk '/^[<>]/ {print $3}' | sort -u | head -n 5 | tr '\n' ' ')"
    fi
  fi
}

af_ship_image=0
af_ship_engine=0
af_check_builds() {
  local line
  if [[ -z "$af_engine_dir" ]]; then
    af_check "$([[ "$af_offline" == 1 ]] && echo SKIP || echo FAIL)" engine "${af_engine_note:-no engine build found}"
  else
    if line="$(af_py "$af_dir/lib/af_dist.py" verify "$af_engine_dir" 2>&1)"; then
      af_engine_sha="$line"
      af_check PASS engine "$af_engine_id, $(af_json "$af_engine_dir/manifest.json" 'print("commit", (d.get("git") or "unknown")[:12] + ("+ local changes" if d.get("dirty") else ""), "built", d["built_at"])')"
    else
      af_check FAIL engine "$line"
    fi
    [[ -z "$af_engine_note" ]] || af_check WARN engine "${af_engine_note#WARN }"
  fi
  [[ "$af_offline" != 1 ]] || return 0
  if [[ -n "$af_engine_dir" && -n "$af_worker_home" ]]; then
    if [[ -n "${n1[engine]:-}" && "${n1[engine]}" == "$af_engine_sha" ]]; then
      af_check PASS engine "rank 1 has the same build"
    else
      af_ship_engine=1
      af_check INFO engine "rank 1 has no good copy yet, the start sends it"
    fi
  fi
  if [[ -z "${n0[image]:-}" ]]; then
    af_check FAIL image "$AF_IMAGE is not on this machine. Run arcflash/build.sh --image, or load a shipped image"
  elif [[ -n "$af_worker_home" ]]; then
    if af_same_image; then
      af_check PASS image "$AF_IMAGE is equal on both nodes"
    else
      af_ship_image=1
      af_check INFO image "rank 1 has no equal copy of $AF_IMAGE yet, the start sends it"
    fi
  fi
}
af_same_image() { [[ -n "${n1[image]:-}" && ( "${n0[image]}" == "${n1[image]}" || "${n0[layers]}" == "${n1[layers]}" ) ]]; }

# A pair of ours that is running now is replaced by the start. Anything else that holds the GPU, a port or the name is not touched.
af_leaving() { [[ "$af_mode" == check && -n "${ARCFLASH_SWAP_FROM:-}" && ( -z "$1" || " $ARCFLASH_SWAP_FROM " == *" $1 "* ) ]]; }
af_check_occupied() {
  [[ "$af_offline" != 1 ]] || return 0
  local r c p mine=0
  for r in 0 1; do
    local -n n="n$r" f="foreign$r"
    for c in "${f[@]}"; do
      if af_leaving "$c"; then
        af_check INFO "rank $r" "container $c is running, the swap stops it first"
      elif [[ "$AF_ALLOW_FOREIGN" == 1 ]]; then
        af_check WARN "rank $r" "GPU container $c of another recipe is running (AF_ALLOW_FOREIGN=1)"
      else
        af_check FAIL "rank $r" "foreign GPU container $c is running. Stop it with its own tools, ArcFlash never does"
        af_foreign=1
      fi
    done
    case "${n[ours]:-}" in
      "") ;;
      *unlabelled) af_check FAIL "rank $r" "a container named $AF_CONTAINER exists that ArcFlash did not create"; af_foreign=1 ;;
      true*) af_check INFO "rank $r" "the running pair will be replaced"; [[ "$r" != 0 ]] || mine=1 ;;
      *) af_check INFO "rank $r" "a stopped container of an earlier start will be removed" ;;
    esac
  done
  for p in "${ports0[@]}"; do
    if [[ "$mine" == 1 && ( "$p" != "$AF_PORT" || "$(af_pair_get http_port)" == "$AF_PORT" ) ]]; then continue; fi
    # After a crash of the engines only the HTTP server is left. This start stops it before it uses the port.
    if [[ "$p" == "$AF_PORT" && "$(af_pair_get http_port)" == "$AF_PORT" && -n "$(af_http_pids "$(af_pair_get run_dir)")" ]]; then
      af_check INFO ports "the HTTP server of an earlier start still has port $p and will be replaced"
      continue
    fi
    if [[ "$p" == "$AF_PORT" ]] && af_leaving ""; then af_check INFO ports "port $p is in use by the model that leaves"; continue; fi
    af_check FAIL ports "port $p on this machine is in use"
  done
}

# One process tries the server's packages, the model's tokenizer and a short chat. An old mistral-common cannot read the tokenizer or leaves parts of a
# chat out, and only the answers get worse.
af_check_python() {
  local allow line rc=0 limit="${ARCFLASH_TOKENIZER_WAIT:-90}"
  af_python="$AF_PYTHON"
  if [[ -z "$af_python" ]]; then
    if [[ -x "$af_root/.venv/bin/python" ]]; then af_python="$af_root/.venv/bin/python"; else af_python="$(command -v python3)"; fi
  fi
  if [[ "$af_offline" == 1 ]]; then
    af_check SKIP http "offline, the server's packages and the tokenizer are not tried"
    return 0
  fi
  allow="$(af_py "$af_dir/lib/af_config.py" peek --name NC_ALLOW_FALLBACK_TOKENIZER --cli "$af_tmp/cli" --env "$af_tmp/env" --local "$af_tmp/local")"
  PYTHONPATH="$af_root/server" timeout "$limit" "$af_python" "$af_dir/lib/af_tokenizer.py" "$AF_MODEL_DIR" "$allow" > "$af_tmp/py.out" 2> "$af_tmp/py.err" || rc=$?
  line="$(sed -n 's/^af_tokenizer //p' "$af_tmp/py.out" | tail -n 1)"
  if [[ -n "$line" ]]; then
    af_check "${line%% *}" http "${line#* }"
  elif [[ "$rc" == 124 ]]; then
    af_check WARN http "the check of the tokenizer was not done after $limit s, so nothing is known about it. The HTTP server refuses to start if it does not load"
  else
    af_check FAIL http "$af_python ended with code $rc in the check of the server's packages: $(tail -n 1 "$af_tmp/py.err"). See guide/INSTALL.md"
  fi
}

# Free memory only means something when no engine is running, otherwise the comparison is done after the old pair is gone.
af_check_memory() {
  local a="${n0[mem]:-}" b="${n1[mem]:-}" extra=() rc busy="" idle line
  a="${a%% *}"; b="${b%% *}"
  [[ "${n0[ours]:-}${n1[ours]:-}" != *true* && ${#foreign0[@]} -eq 0 && ${#foreign1[@]} -eq 0 ]] || busy=1
  idle="${a:-0},${b:-0}"
  [[ -z "$busy" ]] || idle=0,0
  if [[ -n "$busy" ]] && af_leaving ""; then        # what a stopped engine leaves behind: what the last start found, else all but 3 GiB
    idle="$(af_json "$af_calib_file" 'print("%s,%s" % tuple(list(d.values())[-1]["before_gib"]))')"
    idle="${idle:-$(awk -v a="${n0[mem_total]:-0}" -v b="${n1[mem_total]:-0}" 'BEGIN {printf "%.1f,%.1f", (a > 8 ? a - 3 : 0), (b > 8 ? b - 3 : 0)}')}"
    af_check INFO memory "expected free memory after the other model has stopped: ${idle/,/ and } GiB (assumed, measured again before the start)"
  fi
  [[ -n "$af_pca" ]] || extra=(--no-sidecar)
  extra+=(--calib "$af_calib_file" --key "$af_engine_id/$AF_PROFILE")
  echo
  af_py "$af_dir/lib/af_mem.py" --plan "$af_plan" --idle "$idle" "${extra[@]}" --out "$af_tmp/mem.json"
  rc=$?
  echo
  while IFS= read -r line; do af_check WARN memory "$line"; done < <(af_json "$af_tmp/mem.json" 'for e in d["warnings"]: print(e)')
  if (( rc == 3 )); then
    while IFS= read -r line; do
      af_check "$([[ "$AF_MEM_CHECK" == 1 ]] && echo FAIL || echo WARN)" memory "$line"
    done < <(af_json "$af_tmp/mem.json" 'for e in d["refused"]: print(e)')
  elif (( rc != 0 )); then              # without a plan nobody knows whether the start takes the machine down
    af_check "$([[ "$AF_MEM_CHECK" == 1 ]] && echo FAIL || echo WARN)" memory "lib/af_mem.py made no memory plan (code $rc). AF_MEM_CHECK=0 starts anyway"
  elif [[ "$af_offline" == 1 ]]; then
    af_check SKIP memory "free memory unknown"
  elif [[ -n "$busy" ]]; then
    af_check INFO memory "an engine is running now, free memory is checked again after the old pair has stopped"
  elif [[ -n "$a" && -n "$b" ]]; then
    [[ "$(af_json "$af_tmp/mem.json" 'print(len(d["warnings"]))')" != 0 ]] || af_check PASS memory "fits, free now: $a and $b GiB"
  else
    af_check SKIP memory "free memory unknown on one node"
  fi
}

af_check_overlay() {
  [[ -n "$AF_WEIGHT_OVERLAY" ]] || return 0
  if [[ "$af_offline" == 1 ]]; then
    af_check SKIP overlay "offline"
    return 0
  fi
  local p0 p1 ov1
  p0="$(af_call 0 af_overlay_probe "$AF_WEIGHT_OVERLAY")"
  case "$p0" in
    file) af_check PASS overlay "rank 0: file $AF_WEIGHT_OVERLAY" ;;
    dir\ *) af_check PASS overlay "rank 0: folder $AF_WEIGHT_OVERLAY (${p0#dir } safetensors file(s))" ;;
    missing) af_check FAIL overlay "rank 0: $AF_WEIGHT_OVERLAY does not exist" ;;
    unreadable) af_check FAIL overlay "rank 0: $AF_WEIGHT_OVERLAY is not readable" ;;
    empty_file) af_check FAIL overlay "rank 0: $AF_WEIGHT_OVERLAY is an empty file" ;;
    empty_dir) af_check FAIL overlay "rank 0: $AF_WEIGHT_OVERLAY has no readable .safetensors files" ;;
    *) af_check FAIL overlay "rank 0: $AF_WEIGHT_OVERLAY is not a regular file or folder" ;;
  esac
  [[ -n "$af_worker_home" ]] || return 0
  ov1="$(af_worker_path "$AF_WEIGHT_OVERLAY")"
  p1="$(af_call 1 af_overlay_probe "$ov1" 2>/dev/null || true)"
  case "$p1" in
    file) af_check PASS overlay "rank 1: file $ov1" ;;
    dir\ *) af_check PASS overlay "rank 1: folder $ov1 (${p1#dir } safetensors file(s))" ;;
    missing) af_check FAIL overlay "rank 1: $ov1 does not exist" ;;
    unreadable) af_check FAIL overlay "rank 1: $ov1 is not readable" ;;
    empty_file) af_check FAIL overlay "rank 1: $ov1 is an empty file" ;;
    empty_dir) af_check FAIL overlay "rank 1: $ov1 has no readable .safetensors files" ;;
    *) af_check FAIL overlay "rank 1: cannot check $ov1" ;;
  esac
  if [[ ( "$p0" == file && "$p1" == dir\ * ) || ( "$p0" == dir\ * && "$p1" == file ) ]]; then
    af_check FAIL overlay "rank 0 ($p0) and rank 1 ($p1) overlay types differ"
  fi
}

af_check_ablit() {
  [[ -n "$AF_ABLIT_HOST_DIR" ]] || return 0
  if [[ "$af_offline" == 1 ]]; then
    af_check SKIP ablit "offline"
    return 0
  fi
  local p0 p1 ab1
  p0="$(af_call 0 af_overlay_probe "$AF_ABLIT_HOST_DIR")"
  case "$p0" in
    file) af_check PASS ablit "rank 0: file $AF_ABLIT_HOST_DIR" ;;
    dir\ *) af_check PASS ablit "rank 0: folder $AF_ABLIT_HOST_DIR (${p0#dir } safetensors file(s))" ;;
    missing) af_check FAIL ablit "rank 0: $AF_ABLIT_HOST_DIR does not exist" ;;
    unreadable) af_check FAIL ablit "rank 0: $AF_ABLIT_HOST_DIR is not readable" ;;
    empty_file) af_check FAIL ablit "rank 0: $AF_ABLIT_HOST_DIR is an empty file" ;;
    empty_dir) af_check FAIL ablit "rank 0: $AF_ABLIT_HOST_DIR has no readable .safetensors files" ;;
    *) af_check FAIL ablit "rank 0: $AF_ABLIT_HOST_DIR is not a regular file or folder" ;;
  esac
  [[ -n "$af_worker_home" ]] || return 0
  ab1="$(af_worker_path "$AF_ABLIT_HOST_DIR")"
  p1="$(af_call 1 af_overlay_probe "$ab1" 2>/dev/null || true)"
  case "$p1" in
    file) af_check PASS ablit "rank 1: file $ab1" ;;
    dir\ *) af_check PASS ablit "rank 1: folder $ab1 (${p1#dir } safetensors file(s))" ;;
    missing) af_check FAIL ablit "rank 1: $ab1 does not exist" ;;
    unreadable) af_check FAIL ablit "rank 1: $ab1 is not readable" ;;
    empty_file) af_check FAIL ablit "rank 1: $ab1 is an empty file" ;;
    empty_dir) af_check FAIL ablit "rank 1: $ab1 has no readable .safetensors files" ;;
    *) af_check FAIL ablit "rank 1: cannot check $ab1" ;;
  esac
  if [[ ( "$p0" == file && "$p1" == dir\ * ) || ( "$p0" == dir\ * && "$p1" == file ) ]]; then
    af_check FAIL ablit "rank 0 ($p0) and rank 1 ($p1) ablit sidecar types differ"
  fi
}

af_preflight() {
  af_sock="$AF_RUN_DIR/engine.sock"
  if [[ "$af_offline" != 1 ]] && ! af_worker_note="$(af_gate)"; then
    af_check "$([[ "$af_mode" == start ]] && echo FAIL || echo WARN)" remote "$af_worker_note"
  fi
  af_probe_nodes
  af_check_nodes
  af_check_links
  af_check_weights
  af_check_overlay
  af_check_ablit
  af_check_builds
  af_check_occupied
  af_check_python
  af_worker_ids=""
  if af_sessions_on && [[ -n "$af_worker_home" ]]; then af_worker_ids="$(af_ssh_script 'echo "$(id -u):$(id -g)"')"; fi
  af_check_memory
  af_build_cmds
}

# ----------------------------------------------------------------------------------------------------------------------
# Steps that change something
# ----------------------------------------------------------------------------------------------------------------------
af_ship() {
  if [[ "$af_ship_image" == 1 ]]; then
    log "sending $AF_IMAGE to rank 1 (about 2 GB on first use)"
    docker save "$AF_IMAGE" | af_ssh -i -t "$AF_SHIP_TIMEOUT" docker load >/dev/null || die "could not send the image"
  fi
  if [[ "$af_ship_engine" == 1 ]]; then
    log "sending engine $af_engine_id to rank 1"
    tar -C "$af_engine_dir" -cf - nemochonk_engine libnc_shm.so af_knobs.def env_names.txt manifest.json SHA256SUMS \
      | af_ssh -i -t "$AF_SHIP_TIMEOUT" bash -c "$(declare -f af_recv_engine); af_recv_engine $af_engine_id" >/dev/null \
      || die "could not send the engine"
  fi
  if [[ "$af_ship_image$af_ship_engine" != 00 ]]; then
    local line
    while IFS= read -r line; do
      case "$line" in image=*|layers=*|engine=*) n1["${line%%=*}"]="${line#*=}" ;; esac
    done < <(af_call 1 af_node_probe "$AF_IMAGE" "$AF_CONTAINER" "$af_engine_id" "")
    [[ "${n1[engine]:-}" == "$af_engine_sha" ]] || die "rank 1 has engine ${n1[engine]:-none} instead of $af_engine_sha"
    af_same_image || die "the image on rank 1 differs from the one here"
  fi
  if [[ "$af_weights" == nfs ]]; then
    local a b
    a="$(af_json "$af_links" 'print(d["rails"][0]["rank0"]["ip"])')"
    b="$(af_json "$af_links" 'print(d["rails"][0]["rank1"]["ip"])')"
    af_nfs_prepare "$a" "$b" || die "the NFS export for rank 1 does not work"
  fi
}

# Container logs, the HTTP log and the guard logs of the current pair go into one new folder. Prints its name.
af_save_logs() {
  local dest run="$AF_RUN_DIR" name="$AF_CONTAINER"
  dest="$af_archive/$1-$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$dest"
  docker logs "$name" > "$dest/rank0.txt" 2>&1 || true
  af_ssh docker logs "$name" > "$dest/rank1.txt" 2>&1 || true
  [[ ! -f "$run/http.txt" ]] || cp -f "$run/http.txt" "$dest/http.txt"
  [[ ! -f "$af_state/memguard.txt" ]] || cp -f "$af_state/memguard.txt" "$dest/memguard0.txt"
  af_ssh_script "cat \"\$HOME/$af_cache_rel/memguard.txt\" 2>/dev/null" > "$dest/memguard1.txt" 2>/dev/null || true
  [[ ! -f "$af_state/boot.json" ]] || cp -f "$af_state/boot.json" "$dest/boot.json"
  echo "$dest"
}

af_guard_start() {
  local r tool
  [[ "$AF_MEMGUARD_GIB" != 0 && "$AF_MEMGUARD_GIB" != 0.0 ]] || { warn "AF_MEMGUARD_GIB=0, no memory guard"; return 0; }
  "$af_dir/memguard.sh" start "$AF_CONTAINER" "$AF_MEMGUARD_GIB" "$af_state/memguard.txt" "$af_state/memguard.pid" 4 "$AF_MEMGUARD_HARD_GIB" \
    "$af_state/memory.txt" \
    || return 1
  tool="\$HOME/$af_cache_rel"
  af_ssh -i bash -c "mkdir -p \"$tool\" && cat > \"$tool/memguard.sh.tmp\" && chmod 755 \"$tool/memguard.sh.tmp\" && mv -f \"$tool/memguard.sh.tmp\" \"$tool/memguard.sh\"" \
    < "$af_dir/memguard.sh" || return 1
  af_ssh_script "\"$tool/memguard.sh\" start $(af_quote "$AF_CONTAINER" "$AF_MEMGUARD_GIB") \"$tool/memguard.txt\" \"$tool/memguard.pid\" 4 $(af_quote "$AF_MEMGUARD_HARD_GIB") \"$tool/memory.txt\""
}
af_guard_stop() {
  "$af_dir/memguard.sh" stop "$af_state/memguard.pid" 2>/dev/null
  af_ssh_script "g=\"\$HOME/$af_cache_rel\"; [ ! -x \"\$g/memguard.sh\" ] || \"\$g/memguard.sh\" stop \"\$g/memguard.pid\"" 2>/dev/null
}

# Waits until both nodes have the memory the plan needs. The kernel gives a stopped engine's memory back over some seconds.
af_free_before=""
af_wait_memory() {
  local end=$((SECONDS + ${ARCFLASH_MEM_WAIT:-120})) a b extra=() rc=0 last=""
  [[ -n "$af_pca" ]] || extra=(--no-sidecar)
  extra+=(--calib "$af_calib_file" --key "$af_engine_id/$AF_PROFILE")
  while :; do
    read -r a _ < <(af_call 0 af_free_gib)
    read -r b _ < <(af_call 1 af_free_gib)
    af_py "$af_dir/lib/af_mem.py" --plan "$af_plan" --idle "${a:-0},${b:-0}" "${extra[@]}" --out "$af_tmp/mem.json" >/dev/null
    rc=$?
    # With a warning it also waits while the free memory is still growing.
    if (( rc == 0 )) && [[ "$last" == "$a,$b" || "$(af_json "$af_tmp/mem.json" 'print(len(d["warnings"]))')" == 0 ]]; then
      af_free_before="${a:-0},${b:-0}"
      log "free memory: rank 0 ${a:-?} GiB, rank 1 ${b:-?} GiB"
      return 0
    fi
    (( SECONDS < end )) || break
    last="$a,$b"
    sleep 3
  done
  if (( rc == 3 )); then af_json "$af_tmp/mem.json" 'for e in d["refused"]: print(e)' >&2; else warn "lib/af_mem.py made no memory plan (code $rc)"; fi
  return 1
}

# af_http_pids RUN_DIR   our HTTP server processes that use the socket of this folder. Not from the pid file alone: the server may run as a
# systemd unit that this session cannot reach, and a number in a file can belong to somebody else by now.
af_http_pids() {
  local p
  for p in $(pgrep -u "$(id -u)" -f http_server.py); do
    if tr '\0' '\n' 2>/dev/null < "/proc/$p/cmdline" | grep -qxF -- "$1/engine.sock"; then echo "$p"; fi
  done
}

# Takes the output of af_drop_container apart: `got` keeps the result, the rest goes to last-stop.txt, and an end that was not clean is named.
af_stop_words() {
  local r="$1" all="$got" line code
  got="${all##*$'\n'}"
  while IFS= read -r line; do
    [[ -n "$line" && "$line" != "$got" ]] || continue
    echo "rank$r $line" >> "$told"
    code="$(sed -n 's/^ended \([0-9]*\) after.*/\1/p' <<< "$line")"
    [[ -z "$code" || "$code" == 0 ]] || log "rank $r ended with code $code$(af_exit_note "$code"), ${line#*after }"
  done <<< "$all"
}

# Stops the pair in the record, or a labelled leftover of the current settings. Only this worker and this container name are used.
# af_as_pair af_stop_pair now|drain
af_stop_pair() {
  local name="$AF_CONTAINER" run="$AF_RUN_DIR" bad=0 got pid AF_SSH_TIMEOUT="$AF_SSH_TIMEOUT" held t0 told="$af_state/last-stop.txt"
  (( AF_SSH_TIMEOUT >= AF_STOP_WAIT + 60 )) || AF_SSH_TIMEOUT=$((AF_STOP_WAIT + 60))        # docker stop alone may take AF_STOP_WAIT
  : > "$af_stop_mark"
  # Half a stop leaves one rank behind, and an engine that was told to drain takes no requests any more. So Ctrl-C ends the waiting, not the
  # stop, and the commands that stop a rank do not see it.
  held="$(trap -p INT TERM HUP)"
  trap 'af_interrupted=1; warn "the stop goes on"' INT TERM HUP
  if [[ "$1" == drain && -S "$run/engine.sock" ]]; then
    af_py "$af_dir/lib/af_sock.py" drain "$run/engine.sock" --max "$AF_DRAIN_SEC" || log "stopping with requests still active"
  fi
  if af_systemd_user; then
    systemctl --user stop "$name-http" >/dev/null 2>&1
    systemctl --user reset-failed "$name-http" >/dev/null 2>&1
  fi
  for pid in $(af_http_pids "$run"); do kill "$pid" 2>/dev/null; done
  for _ in {1..50}; do [[ -n "$(af_http_pids "$run")" ]] || break; sleep 0.2; done
  for pid in $(af_http_pids "$run"); do kill -9 "$pid" 2>/dev/null; done
  rm -f "$run/http.pid"
  t0=$SECONDS
  echo "stop $(af_now_iso)" > "$told"
  got="$(trap '' INT TERM HUP; af_call 0 af_drop_container "$name" "$AF_STOP_WAIT")"
  af_stop_words 0
  [[ "$got" == removed || "$got" == absent ]] || { warn "rank 0 container $name: ${got:-Docker does not answer}"; bad=1; }
  got="$(trap '' INT TERM HUP; af_call 1 af_drop_container "$name" "$AF_STOP_WAIT" $((SECONDS - t0)) 2>"$af_tmp/stop.err")"
  af_stop_words 1
  echo "both $((SECONDS - t0)) s" >> "$told"
  if [[ "$got" != removed && "$got" != absent ]]; then
    warn "rank 1 on ${AF_WORKER:-?} was not stopped: ${got:-$(tail -n 1 "$af_tmp/stop.err")}"
    warn "a surviving rank 1 holds more than 100 GiB there. Check with: docker ps --filter name=$name"
    bad=1
  fi
  ( trap '' INT TERM HUP; af_guard_stop )
  rm -f "$run/engine.sock"
  if [[ "$bad" == 0 ]]; then
    rm -f "$af_pair_file" "${ARCFLASH_DEV:-/dev}/shm/$(af_ring_name "$run/engine.sock")"      # 81 MiB that an engine ended by a signal leaves
  fi
  trap - INT TERM HUP
  eval "$held"
  return "$bad"
}

# Ends a start that got as far as containers: keep the evidence, stop both ranks, leave with the given code.
af_abort() {
  local code="$1"
  shift
  trap '' INT TERM HUP                   # a second Ctrl-C must not leave one rank behind
  warn "$*"
  if [[ "$af_live" == 1 ]]; then
    local dest
    if [[ "$code" == 6 && "${af_capture:-0}" == 1 ]]; then
      "$af_dir/hang-capture.sh" "$af_archive/hang-$(date -u +%Y%m%dT%H%M%SZ)" || true
    fi
    dest="$(af_as_pair af_save_logs failed)"
    [[ ! -f "$af_tmp/facts.json" ]] || cp -f "$af_tmp/facts.json" "$dest/facts.json"
    log "logs of the failed start: $dest"
    for r in 0 1; do
      [[ ! -s "$dest/rank$r.txt" ]] || { echo "--- rank $r, last lines"; tail -n 12 "$dest/rank$r.txt"; }
    done >&2
    af_as_pair af_stop_pair now || code=5
  fi
  exit "$code"
}

# The folders of the new pair, made while the old one still runs.
af_make_folders() {
  mkdir -p "$AF_RUN_DIR" && [[ -w "$AF_RUN_DIR" ]] || { warn "cannot write to AF_RUN_DIR=$AF_RUN_DIR"; return 1; }
  af_sessions_on || return 0
  mkdir -p "$AF_SESSION_HOST_DIR" || { warn "cannot make AF_SESSION_HOST_DIR=$AF_SESSION_HOST_DIR"; return 1; }
  af_ssh mkdir -p "$(af_worker_path "$AF_SESSION_HOST_DIR")" || { warn "cannot make the session folder on rank 1"; return 1; }
}

af_run_engines() {
  rm -f "$AF_RUN_DIR/engine.sock" "$af_stop_mark"
  af_pair_write "worker=$AF_WORKER" "ssh_opts=$AF_SSH_OPTS" "container=$AF_CONTAINER" "run_dir=$AF_RUN_DIR" "http_port=$AF_PORT" \
    "engine=$af_engine_id" "profile=$AF_PROFILE" "env=$af_digest" "started=$(af_now_iso)" "stall=$AF_STALL_SEC" "stall_legacy=$AF_STALL_SEC_LEGACY"
  af_live=1
  trap 'af_abort 130 "interrupted"' INT TERM HUP
  log "starting rank 1 on $AF_WORKER"
  af_ssh "${R1_CMD[@]}" >/dev/null || af_abort 6 "rank 1 did not start"
  log "starting rank 0"
  "${R0_CMD[@]}" >/dev/null || af_abort 6 "rank 0 did not start"
}

# Follows both logs until lib/boot_facts.py says ready.
af_wait_ready() {
  local end=$((SECONDS + AF_BOOT_TIMEOUT)) t0=$SECONDS want rc told=$SECONDS r s arena
  arena="$(af_py "$af_dir/lib/af_config.py" get --plan "$af_plan" AF_SCRATCH_ARENA)"
  want="$(af_json "$af_tmp/mem.json" 'print("%.2f, %.2f" % tuple(sum(v for k, v in r["rows"].items() if k in ("weights", "KV pool, slots, prefix entries", "scratch")) / 2**30 for r in d["ranks"]) if d["source"].startswith("built") else "null, null")')"
  want="{\"rails\": $AF_RAILS, \"kv_tokens\": $AF_POOL_TOKENS, \"slots\": $AF_SLOTS, \"resident_gib\": [${want:-null, null}], \"arena\": ${arena:-0}}"
  while :; do
    docker logs "$AF_CONTAINER" > "$af_tmp/rank0.txt" 2>&1
    af_ssh docker logs "$AF_CONTAINER" > "$af_tmp/rank1.txt" 2>&1
    af_py "$af_dir/lib/boot_facts.py" "$af_tmp/rank0.txt" "$af_tmp/rank1.txt" --want "$want" --out "$af_tmp/facts.json" > "$af_tmp/judge"
    rc=$?
    case "$rc" in
      0|10) ;;
      1) af_abort 6 "the engine did not come up as planned: $(sed -n 's/^FAIL //p' "$af_tmp/judge" | paste -sd ';' -)" ;;
      *) af_abort 6 "cannot read the boot logs" ;;
    esac
    for r in 0 1; do
      s="$(af_on "$r" docker inspect -f '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}' "$AF_CONTAINER" 2>/dev/null)"
      [[ "$s" == running* || ( -z "$s" && "$r" == 1 ) ]] || af_abort 6 "rank $r ended during the start (${s:-container is gone})$(af_exit_note "$(cut -d' ' -f2 <<< "$s")")"
    done
    (( rc != 0 )) || break
    if (( SECONDS >= end )); then
      af_capture=1
      af_abort 6 "not ready after $AF_BOOT_TIMEOUT s, waiting for: $(sed -n 's/^WAIT //p' "$af_tmp/judge" | paste -sd ',' -)"
    fi
    if (( SECONDS - told >= 30 )); then told=$SECONDS; log "loading, $((SECONDS - t0)) s"; fi
    sleep "${ARCFLASH_POLL:-3}"
  done
  sed -n 's/^WARN //p' "$af_tmp/judge" | while IFS= read -r s; do warn "$s"; done
  log "both ranks are ready after $((SECONDS - t0)) s"
}

af_start_http() {
  local -a names=() setenv=()
  local n v url host="$AF_HOST" log_file="$AF_RUN_DIR/http.txt"
  [[ "$host" != 0.0.0.0 && "$host" != "::" ]] || host=127.0.0.1
  url="http://$host:$AF_PORT"
  af_url="$url"
  # The server finds libnc_shm.so next to its own folder, so it runs from a folder with links to this tree and to the engine build.
  mkdir -p "$af_state/app"
  ln -sfn "$af_root/server" "$af_state/app/server"
  ln -sfn "$af_engine_dir" "$af_state/app/build"
  af_read_array names af_py "$af_dir/lib/af_config.py" http-env --plan "$af_plan"
  (
    for n in "${names[@]}"; do
      v="$(af_py "$af_dir/lib/af_config.py" peek --name "$n" --cli "$af_tmp/cli" --env "$af_tmp/env" --local "$af_tmp/local")"
      export "$n=$v"
      setenv+=("--setenv=$n")          # without a value, so a key never shows up in a process list
    done
    for n in "${HTTP_SET[@]}"; do
      export "${n%%=*}=${n#*=}"
      setenv+=("--setenv=${n%%=*}")
    done
    if af_systemd_user; then
      systemd-run --user --quiet --collect --unit="$AF_CONTAINER-http" "${setenv[@]}" --property="StandardOutput=file:$log_file" \
        --property="StandardError=file:$log_file" "${HTTP_CMD[@]}" 9>&-
    else
      setsid "${HTTP_CMD[@]}" > "$log_file" 2>&1 < /dev/null 9>&- &
      echo $! > "$AF_RUN_DIR/http.pid"
    fi
  ) || af_abort 7 "could not start the HTTP server"
  for (( n = 0; n < ${ARCFLASH_HTTP_WAIT:-90}; n++ )); do
    if curl -fsS --noproxy '*' --max-time 2 "$url/health" >/dev/null 2>&1; then
      log "HTTP server is up on $url"
      return 0
    fi
    if [[ -f "$AF_RUN_DIR/http.pid" ]] && ! kill -0 "$(cat "$AF_RUN_DIR/http.pid")" 2>/dev/null; then break; fi
    sleep 1
  done
  tail -n 20 "$log_file" >&2
  af_abort 7 "the HTTP server did not answer on $url/health"
}

af_smoke() {
  local n v kind what text klass rc=0
  local -a names=()
  [[ "$AF_SMOKE" != off ]] || return 0
  klass="$AF_PROFILE-$(af_json "$af_plan" '
import hashlib
k = sorted(n + "=" + str(r["value"]) for n, r in d["knobs"].items() if r["numerics"] in ("PREFILL_NUM", "DECODE_NUM") and r["value"] != r["off"])
s = d["settings"]
k += [s[n]["value"] for n in ("AF_GDP_QUANT", "AF_TRUNK_QUANT", "AF_LM_HEAD_QUANT", "AF_MODEL_NAME", "AF_CHUNK")]
print(hashlib.sha256("|".join(k).encode()).hexdigest()[:8])')"
  af_read_array names af_py "$af_dir/lib/af_config.py" http-env --plan "$af_plan"
  (
    for n in "${names[@]}"; do
      [[ "$n" == API_KEY || "$n" == NC_API_KEY ]] || continue
      v="$(af_py "$af_dir/lib/af_config.py" peek --name "$n" --cli "$af_tmp/cli" --env "$af_tmp/env" --local "$af_tmp/local")"
      export "$n=$v"
    done
    af_py "$af_dir/lib/af_smoke.py" --url "$af_url" --model "$AF_MODEL_NAME" --refs "$af_state/smoke-answers.json" --class "$klass"
  ) > "$af_tmp/smoke" 2>&1 || rc=1
  while IFS=$'\t' read -r kind what text; do af_check "$kind" "$what" "$text"; done < "$af_tmp/smoke"
  return "$rc"
}

af_record() {
  local smoke="$1"
  printf '%s\0' "${R0_CMD[@]}" > "$af_tmp/r0"
  printf '%s\0' "${R1_CMD[@]}" > "$af_tmp/r1"
  af_py - "$af_state/boot.json" "$af_plan" "$af_links" "$af_tmp/facts.json" "$af_tmp/mem.json" "$af_tmp/r0" "$af_tmp/r1" \
    "started=$(af_pair_get started)" "ready=$(af_now_iso)" "engine=$af_engine_sha" "image=${n0[image]:-}" "env_digest=$af_digest" "smoke=$smoke" \
    "url=$af_url" "driver=${n0[driver]:-}" <<'PY'
import json, os, sys
out, plan, links, facts, mem, r0, r1, *kv = sys.argv[1:]
load = lambda p: json.load(open(p, encoding="utf-8", errors="surrogateescape")) if os.path.isfile(p) else None
cmd = lambda p: [x.decode("utf-8", "replace") for x in open(p, "rb").read().split(b"\0")[:-1]]
d = {"schema": 1, **dict(x.split("=", 1) for x in kv), "plan": load(plan), "links": load(links), "facts": load(facts), "memory": load(mem),
     "rank0": cmd(r0), "rank1": cmd(r1)}
with open(out + ".tmp", "w", encoding="utf-8") as f:
    json.dump(d, f, indent=1)
os.replace(out + ".tmp", out)
PY
}

# What the pair takes beyond the parts that can be counted, for the memory plan of the next start.
af_calibrate() {
  local a b
  read -r a _ < <(af_call 0 af_free_gib)
  read -r b _ < <(af_call 1 af_free_gib)
  [[ -n "$a" && -n "$b" && "$af_free_before" == *[1-9]*,*[1-9]* ]] || return 0
  if a="$(af_py "$af_dir/lib/af_mem.py" --calib "$af_calib_file" --key "$af_engine_id/$AF_PROFILE" \
          --save "$af_tmp/mem.json" "$af_tmp/facts.json" "$af_free_before" "$a,$b" 2>&1)"; then
    log "memory outside the plan: $a, saved for the next start"
  else
    log "$a"
  fi
}

af_start_watchdog() {
  [[ "$AF_WATCHDOG" == 1 && "${ARCFLASH_SUPERVISED:-0}" != 1 ]] || return 0
  local -a cmd=("$af_dir/lib/watch.sh")
  if af_systemd_user; then
    systemctl --user stop "$AF_CONTAINER-watch" >/dev/null 2>&1
    systemd-run --user --quiet --collect --unit="$AF_CONTAINER-watch" --setenv=PATH --setenv=HOME ${SSH_AUTH_SOCK:+--setenv=SSH_AUTH_SOCK} \
      --setenv=AF_ALLOW_REMOTE="$AF_ALLOW_REMOTE" "${cmd[@]}" 9>&- || { warn "the watchdog did not start"; return 0; }
    log "watchdog: journalctl --user -u $AF_CONTAINER-watch"
  else
    AF_ALLOW_REMOTE="$AF_ALLOW_REMOTE" setsid "${cmd[@]}" > "$af_state/watch.txt" 2>&1 < /dev/null 9>&- &
    log "watchdog: $af_state/watch.txt"
  fi
}

# ----------------------------------------------------------------------------------------------------------------------
af_run_download() {
  local -a dl_cmd=("$af_dir/download.sh")
  [[ "$AF_DERISK" != 1 ]] || dl_cmd+=(--derisk)
  [[ -z "$AF_MODEL_DIR" ]] || dl_cmd+=(--dir "$AF_MODEL_DIR")
  if [[ -n "$AF_WORKER" && "$AF_WORKER_WEIGHTS" == local ]]; then
    dl_cmd+=(--sync-worker --worker "$AF_WORKER")
  else
    dl_cmd+=(--no-sync-worker)
  fi
  if [[ "$af_mode" != start ]]; then
    dl_cmd+=(--dry-run)
  fi
  "${dl_cmd[@]}" || die "download failed, nothing was started"
}

af_cmd_start() {
  local a
  local -a set=()
  while (( $# )); do
    a="$1"
    case "$a" in
      --dry-run) af_mode=dry ;;
      --offline) af_mode=dry; af_offline=1 ;;
      --check) af_mode=check ;;
      --derisk) set+=(AF_DERISK=1) ;;
      --download) af_download=1 ;;
      --weight-overlay)
        (( $# >= 2 )) || die "--weight-overlay needs a path"
        shift
        set+=("AF_WEIGHT_OVERLAY=$1")
        ;;
      --weight-overlay=*) set+=("AF_WEIGHT_OVERLAY=${a#*=}") ;;
      --ablit)
        (( $# >= 2 )) || die "--ablit needs a path"
        shift
        set+=("AF_ABLIT_HOST_DIR=$1")
        ;;
      --ablit=*) set+=("AF_ABLIT_HOST_DIR=${a#*=}") ;;
      --neutral) set+=(AF_NEUTRAL=1) ;;
      --verify-weights) af_verify_weights=1 ;;
      --no-smoke) set+=(AF_SMOKE=off) ;;
      -h|--help) usage; exit 0 ;;
      -*) die "unknown option $a, see --help" ;;
      *=*) set+=("$a") ;;
      *) set+=("AF_PROFILE=$a") ;;
    esac
    shift
  done
  if [[ "$af_offline" == 1 ]]; then af_load_config --no-pair "${set[@]}"; else af_load_config "${set[@]}"; fi
  [[ "$AF_DRY_RUN" != 1 || "$af_mode" != start ]] || af_mode=dry
  [[ "$af_mode" != start ]] || af_lock
  if [[ -z "$AF_IMAGE" ]]; then AF_IMAGE="$("$af_dir/build.sh" --print-image)"; fi

  if [[ "$af_mode" == dry ]]; then
    af_py "$af_dir/lib/af_config.py" table --plan "$af_plan"
  fi
  echo
  af_config_report
  if (( af_config_rc != 0 )); then
    die "fix the settings first, nothing was touched"
  fi
  if [[ "$af_download" == 1 ]]; then
    af_run_download
  fi
  af_preflight
  if [[ "$af_mode" == dry ]]; then
    printf '\n[environment of rank 0, digest %s]\n' "$af_digest"
    af_py "$af_dir/lib/af_config.py" env --plan "$af_plan" --rank 0 --links "$af_links" --engine-sha "${af_engine_sha:-<ENGINE_SHA256>}" --text
    printf '\n[environment of rank 1, digest %s]\n' "$af_digest"
    af_py "$af_dir/lib/af_config.py" env --plan "$af_plan" --rank 1 --links "$af_links" --engine-sha "${af_engine_sha:-<ENGINE_SHA256>}" --text
    af_show_cmds
  fi
  if [[ "$af_mode" != start ]]; then
    if (( af_fails )); then log "$af_fails check(s) failed, nothing was changed"; exit 1; fi
    log "all checks passed, nothing was changed"
    exit 0
  fi
  if (( af_fails )); then
    [[ "$af_foreign" != 1 ]] || die_with 4 "the GPU is in use by something else. Nothing was touched"
    die "$af_fails check(s) failed. Nothing was touched, a running pair keeps serving"
  fi

  af_make_folders || die "the folders of the new pair cannot be made. A running pair keeps serving"
  af_ship
  if [[ -f "$af_pair_file" || -n "${n0[ours]:-}${n1[ours]:-}" ]]; then
    log "stopping the old pair, its logs are in $(af_as_pair af_save_logs run)"
    af_as_pair af_stop_pair drain || die_with 5 "the old pair did not stop completely"
    [[ "$af_interrupted" != 1 ]] || die_with 130 "interrupted. The old pair is down and nothing was started"
  fi
  if [[ "$AF_DROP_CACHES" == 1 && "$af_offline" != 1 ]]; then
    af_call 0 af_drop_caches
    af_call 1 af_drop_caches
  fi
  if ! af_wait_memory; then
    [[ "$AF_MEM_CHECK" != 1 ]] || die_with 5 "not enough free memory. Nothing was started"
    warn "starting anyway, AF_MEM_CHECK=0"
  fi
  af_guard_start || { af_guard_stop; die_with 5 "the memory guard did not start on both nodes"; }
  af_run_engines
  af_wait_ready
  af_start_http
  local smoke=passed code=0
  if ! af_smoke; then
    smoke=failed
    [[ "$AF_SMOKE" != stop ]] || af_abort 8 "the smoke test failed (AF_SMOKE=stop)"
    code=8
  fi
  [[ "$AF_SMOKE" != off ]] || smoke=skipped
  af_calibrate
  af_record "$smoke"
  trap - INT TERM HUP
  af_start_watchdog
  log "up: $AF_PROFILE, $AF_POOL_TOKENS tokens, $AF_SLOTS slots, engine $af_engine_id, $af_url/v1"
  log "$(af_json "$af_plan" 'print("knobs that can change tokens: " + (", ".join(d["can_change"]) or "none is on"))')"
  (( code == 0 )) || warn "the pair is up, but the smoke test failed. Look at the lines above before you use it"
  exit "$code"
}

af_cmd_stop() {
  local a how=drain all=0 rc=0
  for a in "$@"; do
    case "$a" in
      --now) how=now ;;
      --all) all=1 ;;
      -h|--help) usage; exit 0 ;;
      *) die "unknown option $a, see --help" ;;
    esac
  done
  af_load_config --lenient --no-pair
  af_lock
  if [[ -z "$AF_WORKER" && ! -f "$af_pair_file" ]]; then die "AF_WORKER is not set and no started pair is on record"; fi
  if [[ -f "$af_pair_file" ]] || docker container inspect "$AF_CONTAINER" >/dev/null 2>&1; then
    log "logs: $(af_as_pair af_save_logs stop)"
  fi
  af_as_pair af_stop_pair "$how" || rc=5
  [[ "$all" != 1 ]] || af_nfs_remove
  if (( rc )); then warn "the pair is not completely stopped"; else log "stopped"; fi
  exit "$rc"
}

# A reader of our output that ends first (start-arcflash.sh | tee, Ctrl-C) must not end us between the two ranks.
trap : PIPE
case "${1:-}" in
  start) shift; af_cmd_start "$@" ;;
  stop) shift; af_cmd_stop "$@" ;;
  -h|--help|help) usage ;;
  *) usage >&2; exit 2 ;;
esac
