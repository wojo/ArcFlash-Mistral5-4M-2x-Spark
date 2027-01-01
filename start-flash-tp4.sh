#!/usr/bin/env bash
# Start (or manage) mistralai/NemoChonk-Flash-422B-A24B-Preview in TP=4 across
# spark5 (rank 0, API + NFS-Ganesha server) and spark6..spark8 (ranks 1..3, NFS).
#
# Weights live once on spark5 (~/models/hf/NemoChonk-Flash-422B-A24B-Preview) and
# are exported read-only over ConnectX-7 via userspace NFSv4.2 (NFS-Ganesha, no host
# sudo). spark6..spark8 mount the export via rootless Docker NFSv4.2 local volumes
# inside a thin CUDA 13 + NCCL 2 + RDMA/RoCE runtime container (docker/Dockerfile.tp4),
# with the compiled build/nemochonk_engine binary synced directly (<1s per rebuild).
#
# Usage:
#   ./start-flash-tp4.sh                    Start TP=4 lossless (default)
#   ./start-flash-tp4.sh lossless           Same as above (explicit)
#   ./start-flash-tp4.sh fitq               Start TP=4 FITQ-2 3.5 bpw (also: fitq2, 3.5bpw)
#   ./start-flash-tp4.sh derisked           Start TP=4 Derisked checkpoint
#   ./start-flash-tp4.sh restart            Restart using selected quant/mode
#   ./start-flash-tp4.sh status             Show NFS sidecar, download progress, ranks, /health
#   ./start-flash-tp4.sh nfs-setup          Start/verify NFS-Ganesha + worker NFS volumes only
#   ./start-flash-tp4.sh download [quant]   Start/check background max-speed HF download
#   DRY_RUN=1 ./start-flash-tp4.sh          Print resolved cluster plan & docker commands
#   ./start-flash-tp4.sh -h|--help          Show this help
#
# Common overrides (exported env > scripts/local.sh > .env > scripts/tp4_config.sh defaults):
#   QUANT=lossless|fitq|derisked  (lossless is default; shorthand for FITQ/DERISKED)
#   AUTO_DOWNLOAD=1|0             (default: 1 — auto-download missing weights on start)
#   DERISKED=0|1   (0: mistralai/NemoChonk-Flash-422B-A24B-Preview,
#                   1: Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked)
#   MODEL_DIR=~/models/hf/NemoChonk-Flash-422B-A24B-Preview
#   WORKER1=spark6 WORKER2=spark7 WORKER3=spark8
#   MASTER_ADDR=10.80.0.5 MASTER_PORT=29591 NCCL_PORT=29592
#   NFS_PORT=2052 NFS_DOCKER=auto WORKER_WEIGHTS=nfs
#   HOST=0.0.0.0 PORT=8888 MAX_SEQ_LEN=1048576 MAX_SLOTS=16 HTTP_WORKERS=2 MTP_STEPS=3
#   GDP_QUANT=mxfp8 TRUNK_QUANT=mxfp8 LM_HEAD_QUANT=mxfp8
#   MEM_NEED_GIB=76 MEM_CHECK=1 SMOKE_TEST=1 SKIP_TP_FLAG_CHECK=0
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd -P)"

usage() {
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

# Pre-parse optional quant selector before sourcing tp4_config.sh
case "${1:-}" in
  lossless|mxfp4|fp4)
    export QUANT="lossless"
    shift
    ;;
  fitq|fitq2|3.5bpw|fitq2-3.5bpw)
    export QUANT="fitq"
    shift
    ;;
  derisked)
    export QUANT="derisked"
    shift
    ;;
  download)
    case "${2:-}" in
      lossless|mxfp4|fp4) export QUANT="lossless" ;;
      fitq|fitq2|3.5bpw|fitq2-3.5bpw) export QUANT="fitq" ;;
      derisked) export QUANT="derisked" ;;
    esac
    ;;
esac

# shellcheck source=scripts/tp4_config.sh
source "${ROOT}/scripts/tp4_config.sh"
# shellcheck source=scripts/tp4_cluster.sh
source "${ROOT}/scripts/tp4_cluster.sh"
# shellcheck source=scripts/banner.sh
source "${ROOT}/scripts/banner.sh"

# --- Subcommands ------------------------------------------------------------------------------------------------------

start_background_download() {
  local dest="${MODEL_DIR}"
  local log_file="${dest}.download.log"
  local pid_file="${dest}.download.pid"

  if flash_model_complete "${dest}"; then
    log "Checkpoint already complete in ${dest} ($(flash_model_progress "${dest}") shards)."
    return 0
  fi

  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(tr -d '[:space:]' < "${pid_file}")"
    if [[ "${pid}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${pid}" 2>/dev/null; then
      local sz
      sz="$(du -sh "${dest}" 2>/dev/null | awk '{print $1}')"
      log "Download already running (PID ${pid}, size=${sz:-?}, complete shards=$(flash_model_progress "${dest}"))."
      log "Log: ${log_file}"
      return 0
    fi
  fi

  local free_gib need_gib="${MODEL_DISK_GIB:-260}" size_lbl="${MODEL_SIZE_LABEL:-~241 GiB}"
  free_gib="$(df -BG --output=avail "$(dirname "${dest}")" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  if [[ -n "${free_gib}" && "${free_gib}" -lt "${need_gib}" && "${ALLOW_LOW_DISK:-0}" != "1" ]]; then
    die "Only ${free_gib} GiB free in $(dirname "${dest}"); need ~${need_gib} GiB for ${HF_REPO_ID} (ALLOW_LOW_DISK=1 to override)."
  fi

  local hf_bin=""
  if command -v hf >/dev/null 2>&1; then
    hf_bin="$(command -v hf)"
  elif [[ -x "${HOME}/.local/bin/hf" ]]; then
    hf_bin="${HOME}/.local/bin/hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    hf_bin="$(command -v huggingface-cli)"
  else
    die "Neither 'hf' nor 'huggingface-cli' found in PATH. Install huggingface_hub[hf_xet] first."
  fi

  mkdir -p "${dest}"
  log "Starting background max-speed download of ${HF_REPO_ID} (${size_lbl}) -> ${dest}"
  setsid env \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_XET_NUM_CONCURRENT_RANGE_GETS=32 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    "${hf_bin}" download "${HF_REPO_ID}" \
      --local-dir "${dest}" \
      --max-workers 16 \
      >"${log_file}" 2>&1 </dev/null &
  local new_pid=$!
  echo "${new_pid}" > "${pid_file}"
  log "Background download launched (PID ${new_pid}). Follow progress: du -sh ${dest} ; tail -f ${log_file}"
}

ensure_model_downloaded() {
  local dest="${MODEL_DIR}"
  local log_file="${dest}.download.log"
  local pid_file="${dest}.download.pid"

  if flash_model_complete "${dest}"; then
    return 0
  fi

  if [[ "${AUTO_DOWNLOAD:-1}" == "0" ]]; then
    die "Checkpoint incomplete in ${dest} (shards=$(flash_model_progress "${dest}")). Run: ./start-flash-tp4.sh download"
  fi

  # If a background download is already running, wait for it instead of launching a duplicate.
  if [[ -f "${pid_file}" ]]; then
    local pid
    pid="$(tr -d '[:space:]' < "${pid_file}")"
    if [[ "${pid}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${pid}" 2>/dev/null; then
      log "Waiting for active download (PID ${pid}, log: ${log_file})..."
      while kill -0 "${pid}" 2>/dev/null; do
        log "  progress: $(du -sh "${dest}" 2>/dev/null | awk '{print $1}') | shards=$(flash_model_progress "${dest}")"
        sleep 15
      done
      if flash_model_complete "${dest}"; then
        log "Download complete in ${dest} ($(flash_model_progress "${dest}") shards)."
        return 0
      fi
      die "Active download finished but checkpoint is still incomplete in ${dest}. Check ${log_file}"
    fi
  fi

  local free_gib need_gib="${MODEL_DISK_GIB:-260}" size_lbl="${MODEL_SIZE_LABEL:-~241 GiB}"
  mkdir -p "$(dirname "${dest}")"
  free_gib="$(df -BG --output=avail "$(dirname "${dest}")" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 0)"
  if [[ -n "${free_gib}" && "${free_gib}" -lt "${need_gib}" && "${ALLOW_LOW_DISK:-0}" != "1" ]]; then
    die "Only ${free_gib} GiB free in $(dirname "${dest}"); need ~${need_gib} GiB for ${HF_REPO_ID} (ALLOW_LOW_DISK=1 to override)."
  fi

  local hf_bin=""
  if command -v hf >/dev/null 2>&1; then
    hf_bin="$(command -v hf)"
  elif [[ -x "${HOME}/.local/bin/hf" ]]; then
    hf_bin="${HOME}/.local/bin/hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    hf_bin="$(command -v huggingface-cli)"
  else
    die "Checkpoint incomplete in ${dest} and neither 'hf' nor 'huggingface-cli' is installed. Install huggingface_hub[hf_xet] first."
  fi

  mkdir -p "${dest}"
  log "Checkpoint incomplete in ${dest}; auto-downloading ${HF_REPO_ID} (${size_lbl})..."
  HF_XET_HIGH_PERFORMANCE=1 \
  HF_XET_NUM_CONCURRENT_RANGE_GETS=32 \
  HF_HUB_ENABLE_HF_TRANSFER=0 \
  "${hf_bin}" download "${HF_REPO_ID}" \
    --local-dir "${dest}" \
    --max-workers 16

  flash_model_complete "${dest}" || die "Download finished but checkpoint is still incomplete in ${dest} (shards=$(flash_model_progress "${dest}"))."
  log "Downloaded ${HF_REPO_ID} cleanly ($(flash_model_progress "${dest}") shards)."
}

ensure_pca_sidecar() {
  if [[ "${MTP_STEPS}" -le 0 || "${SKIP_PCA}" == "1" ]]; then
    return 0
  fi
  if [[ -f "${PCA_SIDECAR}" ]]; then
    return 0
  fi
  local fallback="${HOME}/models/hf/NemoChonk-Flash-422B-A24B-Preview/nc_pca256.bin"
  if [[ -f "${fallback}" && "${PCA_SIDECAR}" != "${fallback}" ]]; then
    log "Copying PCA-256 sidecar from ${fallback} -> ${PCA_SIDECAR}"
    cp -n "${fallback}" "${PCA_SIDECAR}" || true
    return 0
  fi
  if [[ "${FITQ}" != "1" && -f "${ROOT}/scripts/build_pca_head.py" ]]; then
    log "Building PCA-256 MTP draft head sidecar -> ${PCA_SIDECAR}..."
    "${PY_BIN}" "${ROOT}/scripts/build_pca_head.py" \
      --model-dir "${MODEL_DIR}" --out "${PCA_SIDECAR}" --rank 256 || warn "PCA sidecar build failed; continuing without it."
  else
    warn "PCA sidecar missing at ${PCA_SIDECAR}; continuing without it (set SKIP_PCA=1 to silence)."
  fi
}

show_status() {
  local hhost lan_ip url i host st
  hhost="$(health_host)"
  lan_ip="$(primary_lan_addr)"
  url="http://${hhost}:${PORT}"

  echo "=== ${MODEL_NAME} TP=${TP} Status ==="
  echo "derisked  : ${DERISKED}"
  echo "model     : ${HF_REPO_ID}"
  echo "model_dir : ${MODEL_DIR} (shards=$(flash_model_progress "${MODEL_DIR}"), complete=$(flash_model_complete "${MODEL_DIR}" && echo yes || echo no))"
  if [[ -f "${MODEL_DIR}.download.pid" ]]; then
    local dpid
    dpid="$(tr -d '[:space:]' < "${MODEL_DIR}.download.pid")"
    if [[ "${dpid}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${dpid}" 2>/dev/null; then
      echo "download  : active (PID ${dpid}, $(du -sh "${MODEL_DIR}" 2>/dev/null | awk '{print $1}'))"
    else
      echo "download  : idle"
    fi
  fi

  # NFS sidecar
  if [[ "${WORKER_WEIGHTS}" == "nfs" ]]; then
    st="$(docker inspect -f '{{.State.Status}}' "${NFS_DOCKER_CONTAINER}" 2>/dev/null | tr -d '[:space:]' || true)"
    echo "nfs-server: ${NFS_DOCKER_CONTAINER} (${st:-absent}) on ${NFS_SERVER:-${MASTER_ADDR}}:${NFS_PORT}"
  else
    echo "nfs-server: disabled (WORKER_WEIGHTS=${WORKER_WEIGHTS})"
  fi

  # Rank containers
  st="$(docker inspect -f '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null | tr -d '[:space:]' || true)"
  echo "rank 0    : $(hostname) -> ${CONTAINER_NAME} (${st:-absent})"
  for i in $(worker_ids); do
    host="$(whost "${i}")"
    if wssh_n "${i}" true >/dev/null 2>&1; then
      st="$(wssh_n "${i}" docker inspect -f '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null | tr -d '[:space:]' || true)"
      st="${st:-absent}"
      local vst
      vst="$(wssh_n "${i}" docker volume inspect -f '{{.Name}}' "${NFS_MODEL_VOLUME}" 2>/dev/null | tr -d '[:space:]' || true)"
      echo "rank ${i}    : ${host} -> ${CONTAINER_NAME} (${st}) | nfs_vol=${vst:-missing}"
    else
      echo "rank ${i}    : ${host} -> unreachable"
    fi
  done

  # HTTP frontend
  if command -v systemctl >/dev/null 2>&1 && [[ "$(systemctl --user is-system-running 2>/dev/null || true)" =~ ^(running|degraded)$ ]]; then
    st="$(systemctl --user is-active nemochonk-flash-tp4-http 2>/dev/null || true)"
    echo "http      : nemochonk-flash-tp4-http (${st:-inactive})"
  elif [[ -f "${RUN_DIR}/http.pid" ]] && kill -0 "$(cat "${RUN_DIR}/http.pid")" 2>/dev/null; then
    echo "http      : active (PID $(cat "${RUN_DIR}/http.pid"))"
  else
    echo "http      : inactive"
  fi
  echo "endpoint  : http://${HOST}:${PORT} (LAN: http://${lan_ip}:${PORT})"

  if command -v curl >/dev/null 2>&1; then
    local health
    if health="$(curl -fsS --max-time 3 "${url}/health" 2>/dev/null)"; then
      echo "health    : ${health}"
    else
      echo "health    : unreachable (${url}/health)"
    fi
  fi
}

run_nfs_setup() {
  log "Setting up & verifying NFSv4.2 export from $(hostname) -> $(active_workers ', ')..."
  [[ -d "${MODEL_DIR}" ]] || die "MODEL_DIR does not exist: ${MODEL_DIR}"
  tp4_probe_workers
  tp4_detect_links
  tp4_ensure_nfs_export
  local probe="tekken.json"
  [[ -s "${MODEL_DIR}/${probe}" ]] || probe="."
  if [[ "${probe}" == "." ]]; then
    warn "tekken.json not yet present in ${MODEL_DIR}; probing directory readability only."
    for i in $(worker_ids); do
      local server have img out
      server="$(tp4_nfs_server "${i}")"
      have="$(wssh_n "${i}" docker volume inspect -f '{{index .Options "device"}} {{index .Options "o"}}' "${NFS_MODEL_VOLUME}" 2>/dev/null || true)"
      if [[ -z "${have}" ]]; then
        wssh_n "${i}" docker volume create --driver local --opt type=nfs --opt "device=:${NFS_MODEL_PATH}" --opt "o=addr=${server},${NFS_OPTS}" "${NFS_MODEL_VOLUME}" >/dev/null
      fi
      img="$(tp4_pick_probe_image "${i}")"
      out="$(wssh_n "${i}" docker run --rm --network host -v "${NFS_MODEL_VOLUME}:/w:ro" --entrypoint /bin/sh "${img}" -c "test -d /w" 2>&1)" \
        || die "$(whost "${i}") cannot mount ${NFS_MODEL_PATH} over NFS: ${out}"
      tp4_pin_volume "${i}" "${NFS_MODEL_VOLUME}" "${img}"
      log "Rank ${i} ($(whost "${i}")): NFSv4.2 mount verified (${server}:${NFS_PORT}:${NFS_MODEL_PATH} -> ${NFS_MODEL_VOLUME})"
    done
  else
    tp4_prepare_worker_weights "${probe}"
  fi
  log "NFS setup complete: spark5:${NFS_PORT} -> $(active_workers ', ') (${NFS_MODEL_VOLUME})"
}

case "${1:-}" in
  -h|--help|help)
    usage
    exit 0
    ;;
  status)
    show_status
    exit 0
    ;;
  nfs-setup|nfs)
    run_nfs_setup
    exit 0
    ;;
  download)
    start_background_download
    exit 0
    ;;
  restart)
    shift
    ;;
esac

# --- Main TP=4 cluster launch -----------------------------------------------------------------------------------------
[[ "${TP}" == "4" || "${TP}" == "2" ]] || die "TP must be 4 (default: spark5..spark8) or 2, got: ${TP}"
command -v docker >/dev/null 2>&1 || die "docker is not installed on $(hostname)."

USE_SYSTEMD=0
if [[ "${NC_USE_SYSTEMD:-auto}" != "0" ]] && command -v systemd-run >/dev/null 2>&1 && \
   [[ "$(systemctl --user is-system-running 2>/dev/null || true)" =~ ^(running|degraded)$ ]]; then
  if [[ "${NC_USE_SYSTEMD:-auto}" == "1" ]]; then
    USE_SYSTEMD=1
  else
    _nc_user="${USER:-$(id -un)}"
    _nc_linger="$(loginctl show-user "${_nc_user}" -p Linger --value 2>/dev/null || true)"
    if [[ "${_nc_linger}" == "yes" || -f "/var/lib/systemd/linger/${_nc_user}" ]]; then
      USE_SYSTEMD=1
    fi
    unset _nc_user _nc_linger
  fi
fi

# Engine CLI arguments (TP=4 contract for nemochonk_engine):
#   Rank 0: --model-dir /model --tp 4 --rank 0 --master 10.80.0.5 --master-port 29591 ... --serve-socket <SOCK_PATH>
#   Rank i: --model-dir /model --tp 4 --rank i --master 10.80.0.5 --master-port 29591 ...
COMMON_ENGINE_ARGS=(
  --model-dir "${MODEL_MOUNT}"
  --tp "${TP}"
  --master "${MASTER_ADDR}"
  --master-port "${MASTER_PORT}"
  --gdp-quant "${GDP_QUANT}"
  --trunk-quant "${TRUNK_QUANT}"
  --lm-head-quant "${LM_HEAD_QUANT}"
  --max-seq-len "${MAX_SEQ_LEN}"
  --slots "${MAX_SLOTS}"
  --mtp "${MTP_STEPS}"
  --max-batch "${MAX_BATCH:-8192}"
)
if [[ "${MTP_STEPS}" -gt 0 && "${SKIP_PCA}" != "1" && -f "${PCA_SIDECAR}" ]]; then
  COMMON_ENGINE_ARGS+=(--pca-sidecar "${MODEL_MOUNT}/$(basename "${PCA_SIDECAR}")")
fi

HTTP_ARGS=(
  --socket "${SOCK_PATH}"
  --model-dir "${MODEL_DIR}"
  --model-name "${MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --workers "${HTTP_WORKERS}"
)

HTTP_ENV_VARS=(
  API_KEY NC_API_KEY NC_ALLOW_LOCAL_IMAGES NC_ALLOW_REMOTE_IMAGES NC_MAX_BODY_BYTES NC_MAX_IMAGE_BYTES
  NC_DROP_OLD_REASONING
)

LAN_IP="$(primary_lan_addr)"
HEALTH_HOST="$(health_host)"
HEALTH_URL="http://${HEALTH_HOST}:${PORT}"

DOCKER_RUN_COMMON=(
  --gpus all
  --ipc=host
  --network host
  --shm-size 16g
  --cap-add IPC_LOCK
  --ulimit memlock=-1
  --ulimit stack=67108864
  --ulimit core=0
)
[[ ! -e /dev/infiniband ]] || DOCKER_RUN_COMMON+=(--device /dev/infiniband)
# NC_SPARK_ATTIC=1 keeps the saved prompt states in the display carveout that atticd lends (both ranks).
# atticd's socket and key are root only, so rank 0 runs as root too (the worker rank always did).
if [[ "${NC_SPARK_ATTIC:-0}" == "1" ]]; then
  DOCKER_RUN_COMMON+=(-v /run/spark-attic:/run/spark-attic -v /etc/spark-attic/key:/etc/spark-attic/key:ro
    -e NC_SPARK_ATTIC=1 -e SPARK_ATTIC_KEY_FILE=/etc/spark-attic/key)
  RANK0_USER="0:0"
fi

archive_previous_logs() {
  local has_logs=0
  [[ -s "${RUN_DIR}/http.log" ]] && has_logs=1
  docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1 && has_logs=1
  (( has_logs == 1 )) || return 0
  local ts dest
  ts="$(date -u +%Y%m%dT%H%M%SZ)-$$"
  dest="${LOG_ARCHIVE_DIR}/run-${ts}"
  tp4_collect_logs "${dest}" || true
  if [[ -s "${RUN_DIR}/http.log" ]]; then
    mv "${RUN_DIR}/http.log" "${dest}/http.log"
  fi
  ln -sfn "${dest}" "${LOG_ARCHIVE_DIR}/latest"
  log "Archived previous logs to ${dest}"
}

run_smoke_test() {
  local hurl="$1"
  if [[ "${SMOKE_TEST}" != "1" ]] || ! command -v curl >/dev/null 2>&1; then
    return 0
  fi
  local payload auth_hdr=() tok="${API_KEY:-${NC_API_KEY:-}}" t0 t1 resp summary
  payload="$("${PY_BIN}" -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Reply with OK"}], "max_tokens": 8, "temperature": 0}))' "${MODEL_NAME}")"
  [[ -n "${tok}" ]] && auth_hdr=(-H "Authorization: Bearer ${tok}")
  t0="$("${PY_BIN}" -c 'import time; print(time.monotonic_ns() // 1_000_000)')"
  if ! resp="$(curl -fsS --max-time "${SMOKE_TIMEOUT}" \
      -H 'Content-Type: application/json' \
      "${auth_hdr[@]}" \
      -d "${payload}" \
      "${hurl}/v1/chat/completions" 2>&1)"; then
    warn "Smoke test failed (${hurl}/v1/chat/completions): ${resp}"
    return 1
  fi
  t1="$("${PY_BIN}" -c 'import time; print(time.monotonic_ns() // 1_000_000)')"
  summary="$(printf '%s' "${resp}" | "${PY_BIN}" -c '
import json, sys
d = json.load(sys.stdin)
msg = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
msg = " ".join(msg.split())[:60]
toks = (d.get("usage") or {}).get("completion_tokens", "?")
print(f"tokens={toks} reply={msg!r}")
' 2>/dev/null || echo "ok")"
  log "Smoke test passed in $((t1 - t0)) ms (${summary})"
}

# --- DRY_RUN preview --------------------------------------------------------------------------------------------------
if [[ "${DRY_RUN}" == "1" ]]; then
  print_banner 1
  log "DRY_RUN=1: probing cluster topology & printing resolved TP=${TP} launch plan (no changes made)..."
  tp4_probe_workers
  tp4_detect_links
  tp4_check_memory "${MEM_NEED_GIB}"
  tp4_ensure_nfs_export
  tp4_prepare_worker_weights "tekken.json"
  tp4_prepare_image
  tp4_sync_engine_bin

  echo ""
  echo "[dry-run] Summary:"
  echo "  MODEL           = ${HF_REPO_ID}"
  echo "  MODEL_DIR       = ${MODEL_DIR} (shards=$(flash_model_progress "${MODEL_DIR}"), complete=$(flash_model_complete "${MODEL_DIR}" && echo yes || echo no))"
  echo "  CLUSTER         = TP=${TP} | rank 0: $(hostname) (${MASTER_ADDR}) | workers: $(active_workers ', ')"
  echo "  NFS             = ${WORKER_WEIGHTS} | container=${NFS_DOCKER_CONTAINER} (${NFS_DOCKER_IMAGE}) | ${MASTER_ADDR}:${NFS_PORT}:${NFS_MODEL_PATH} -> vol:${NFS_MODEL_VOLUME}"
  echo "  RUNTIME_IMAGE   = ${TP4_IMAGE} (base=${CUDA_BASE_IMAGE}, hash=$(tp4_image_hash))"
  echo "  ENGINE_BIN      = ${ENGINE_BIN} ($([[ -x "${ENGINE_BIN}" ]] && echo present || echo not-built-yet))"
  echo "  QUANT/CAPACITY  = gdp=${GDP_QUANT} trunk=${TRUNK_QUANT} lm_head=${LM_HEAD_QUANT} mtp=${MTP_STEPS} ctx=${MAX_SEQ_LEN} slots=${MAX_SLOTS}"
  echo "  LISTEN          = http://${HOST}:${PORT} (LAN: http://${LAN_IP}:${PORT}, workers=${HTTP_WORKERS})"
  echo "  SOCKET          = ${SOCK_PATH}"
  echo ""

  for i in $(worker_ids | sort -rn); do
    tp4_rank_env "${i}"
    tp4_worker_mounts "${i}"
    wcmd=(docker run -d --name "${CONTAINER_NAME}" --init --restart=no
          "${DOCKER_RUN_COMMON[@]}"
          "${RANK_ENV[@]}"
          "${WMOUNTS[@]}"
          "${TP4_IMAGE}"
          /opt/nemochonk/bin/nemochonk_engine --rank "${i}" "${COMMON_ENGINE_ARGS[@]}")
    printf '[dry-run rank %s on %s]\n  %s\n' "${i}" "$(whost "${i}")" "$(printf '%q ' "${wcmd[@]}" | sed 's/ $//')"
  done

  tp4_rank_env 0
  r0_user="${RANK0_USER:-$(id -u):$(id -g)}"
  r0cmd=(docker run -d --name "${CONTAINER_NAME}" --init --restart=no
         --pid=host --user "${r0_user}"
         "${DOCKER_RUN_COMMON[@]}"
         "${RANK_ENV[@]}"
         -v "${MODEL_DIR}:${MODEL_MOUNT}:ro"
         -v "$(dirname "${ENGINE_BIN}"):/opt/nemochonk/bin:ro"
         -v "${RUN_DIR}:${RUN_DIR}"
         "${TP4_IMAGE}"
         /opt/nemochonk/bin/nemochonk_engine --rank 0 "${COMMON_ENGINE_ARGS[@]}" --serve-socket "${SOCK_PATH}")
  printf '[dry-run rank 0 on %s]\n  %s\n' "$(hostname)" "$(printf '%q ' "${r0cmd[@]}" | sed 's/ $//')"
  printf '[dry-run http on %s]\n  %s %s %s\n' "$(hostname)" "${PY_BIN}" "${ROOT}/server/http_server.py" "$(printf '%q ' "${HTTP_ARGS[@]}" | sed 's/ $//')"
  log "DRY_RUN=1 — nothing stopped, built, or started."
  exit 0
fi

# --- Live start -------------------------------------------------------------------------------------------------------
mkdir -p "${RUN_DIR}" "${STATE_DIR}" "${LOG_ARCHIVE_DIR}"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  die "Another start/stop is already in progress (lock: ${LOCK_FILE})."
fi

print_banner

# 1. Auto-download checkpoint (and PCA sidecar) if missing
ensure_model_downloaded
ensure_pca_sidecar
if [[ "${MTP_STEPS}" -gt 0 && "${SKIP_PCA}" != "1" && -f "${PCA_SIDECAR}" ]]; then
  _has_pca=0
  for _arg in "${COMMON_ENGINE_ARGS[@]}"; do
    [[ "${_arg}" == "--pca-sidecar" ]] && _has_pca=1
  done
  (( _has_pca == 1 )) || COMMON_ENGINE_ARGS+=(--pca-sidecar "${MODEL_MOUNT}/$(basename "${PCA_SIDECAR}")")
  unset _has_pca _arg
fi

# 2. Build nemochonk_engine if missing & verify TP=4 CLI contract
if [[ ! -x "${ENGINE_BIN}" ]]; then
  log "Building nemochonk_engine (TARGET=spark, SM121a)..."
  make -C "${ROOT}" -j"$(nproc)" TARGET=spark
fi

if [[ "${SKIP_TP_FLAG_CHECK}" != "1" ]]; then
  if ! "${ENGINE_BIN}" --help 2>&1 | grep -q -- '--tp'; then
    die "${ENGINE_BIN} does not support --tp yet (currently single-GPU Nano build).
Expected TP=4 CLI contract used by start-flash-tp4.sh:
  nemochonk_engine --model-dir /model --tp 4 --rank <0..3> --master ${MASTER_ADDR} --master-port ${MASTER_PORT} [--serve-socket ${SOCK_PATH}]
Tip: run './start-flash-tp4.sh nfs-setup' to set up & verify spark5->spark6..8 NFS now,
     or 'DRY_RUN=1 ./start-flash-tp4.sh' to inspect the full cluster launch commands,
     or set SKIP_TP_FLAG_CHECK=1 to bypass this preflight check."
  fi
fi

# 3. Stop any previous TP=4 run cleanly
archive_previous_logs
NC_HOLDING_LOCK=1 ARCHIVE_ON_STOP=0 "${ROOT}/stop-flash-tp4.sh" >/dev/null 2>&1 || true

# 4. Probe workers, discover ConnectX-7 RoCE fabric, check RAM
tp4_probe_workers
tp4_detect_links
tp4_check_memory "${MEM_NEED_GIB}"

# 5. Start/verify NFS-Ganesha sidecar on spark5 + rootless Docker NFS volumes on spark6..spark8
tp4_ensure_nfs_export
tp4_prepare_worker_weights "tekken.json"

# 6. Build/sync thin CUDA/NCCL/RDMA runtime image and sync nemochonk_engine binary
tp4_prepare_image
tp4_sync_engine_bin

# 7. Launch worker ranks (3, 2, 1) first, then rank 0 on spark5
rm -f "${SOCK_PATH}"

for i in $(worker_ids | sort -rn); do
  tp4_rank_env "${i}"
  tp4_worker_mounts "${i}"
  wcmd=(docker run -d --name "${CONTAINER_NAME}" --init --restart=no
        "${DOCKER_RUN_COMMON[@]}"
        "${RANK_ENV[@]}"
        "${WMOUNTS[@]}"
        "${TP4_IMAGE}"
        /opt/nemochonk/bin/nemochonk_engine --rank "${i}" "${COMMON_ENGINE_ARGS[@]}")
  log "Launching rank ${i} on $(whost "${i}") (NFS volume ${NFS_MODEL_VOLUME})..."
  if ! wssh_n "${i}" "${wcmd[@]}" >/dev/null; then
    NC_HOLDING_LOCK=1 ARCHIVE_ON_STOP=0 "${ROOT}/stop-flash-tp4.sh" >/dev/null 2>&1 || true
    die "Failed to launch rank ${i} on $(whost "${i}")."
  fi
done

tp4_rank_env 0
r0_user="${RANK0_USER:-$(id -u):$(id -g)}"
log "Launching rank 0 on $(hostname) (local ${MODEL_DIR} -> ${MODEL_MOUNT}, socket ${SOCK_PATH})..."
if ! docker run -d --name "${CONTAINER_NAME}" --init --restart=no \
    --pid=host --user "${r0_user}" \
    "${DOCKER_RUN_COMMON[@]}" \
    "${RANK_ENV[@]}" \
    -v "${MODEL_DIR}:${MODEL_MOUNT}:ro" \
    -v "$(dirname "${ENGINE_BIN}"):/opt/nemochonk/bin:ro" \
    -v "${RUN_DIR}:${RUN_DIR}" \
    ${RANK0_EXTRA_DOCKER_ARGS:-} \
    "${TP4_IMAGE}" \
    ${RANK0_WRAP:-} /opt/nemochonk/bin/nemochonk_engine --rank 0 "${COMMON_ENGINE_ARGS[@]}" --serve-socket "${SOCK_PATH}" >/dev/null; then
  NC_HOLDING_LOCK=1 ARCHIVE_ON_STOP=0 "${ROOT}/stop-flash-tp4.sh" >/dev/null 2>&1 || true
  die "Failed to launch rank 0 on $(hostname)."
fi

# 8. Wait for rank 0 engine Unix socket while monitoring all 4 rank containers
log "Waiting for rank 0 engine socket ${SOCK_PATH} (timeout ${ENGINE_TIMEOUT}s)..."
for elapsed in $(seq 1 "${ENGINE_TIMEOUT}"); do
  if [[ -S "${SOCK_PATH}" ]]; then
    break
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null || echo false)" != "true" ]]; then
    log "Rank 0 container exited early. Last logs:"
    docker logs --tail 40 "${CONTAINER_NAME}" || true
    die "Rank 0 exited before socket became ready."
  fi
  if (( elapsed % 15 == 0 )); then
    for i in $(worker_ids); do
      wrun="$(wssh_n "${i}" docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}" 2>/dev/null || echo dead)"
      if [[ "${wrun}" != "true" ]]; then
        warn "Rank ${i} on $(whost "${i}") stopped (${wrun}). Last logs:"
        wssh_n "${i}" docker logs --tail 40 "${CONTAINER_NAME}" || true
        die "Worker rank ${i} (${whost_msg:-$(whost "${i}")}) exited during startup."
      fi
    done
  fi
  sleep 1
done

if [[ ! -S "${SOCK_PATH}" ]]; then
  docker logs --tail 40 "${CONTAINER_NAME}" || true
  die "Timed out waiting for engine socket ${SOCK_PATH} after ${ENGINE_TIMEOUT}s."
fi

# 9. Launch OpenAI HTTP server on spark5
log "Launching OpenAI HTTP server on http://${HOST}:${PORT}..."
if [[ "${USE_SYSTEMD}" == "1" ]]; then
  HTTP_ENV_ARGS=()
  for var in "${HTTP_ENV_VARS[@]}"; do
    [[ -n "${!var:-}" ]] && HTTP_ENV_ARGS+=(--setenv="${var}=${!var}")
  done
  systemd-run --user --unit=nemochonk-flash-tp4-http --collect \
    "${HTTP_ENV_ARGS[@]}" \
    --property="StandardOutput=file:${RUN_DIR}/http.log" \
    --property="StandardError=file:${RUN_DIR}/http.log" \
    "${PY_BIN}" "${ROOT}/server/http_server.py" \
    "${HTTP_ARGS[@]}" 9>&-
else
  setsid "${PY_BIN}" "${ROOT}/server/http_server.py" \
    "${HTTP_ARGS[@]}" \
    >"${RUN_DIR}/http.log" 2>&1 </dev/null 9>&- &
  echo $! > "${RUN_DIR}/http.pid"
fi

if command -v curl >/dev/null 2>&1; then
  READY=0
  for _ in $(seq 1 "${HTTP_TIMEOUT}"); do
    if curl -fsS --max-time 2 "${HEALTH_URL}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    if [[ "${USE_SYSTEMD}" == "1" ]]; then
      if ! systemctl --user is-active --quiet nemochonk-flash-tp4-http; then
        tail -n 40 "${RUN_DIR}/http.log" || true
        die "HTTP unit exited early."
      fi
    elif [[ -f "${RUN_DIR}/http.pid" ]] && ! kill -0 "$(cat "${RUN_DIR}/http.pid")" 2>/dev/null; then
      tail -n 40 "${RUN_DIR}/http.log" || true
      die "HTTP server exited early."
    fi
    sleep 1
  done
  if [[ "${READY}" != "1" ]]; then
    tail -n 40 "${RUN_DIR}/http.log" || true
    die "HTTP server did not become healthy on ${HEALTH_URL}/health."
  fi
else
  sleep 2
fi

run_smoke_test "${HEALTH_URL}" || true

log "NemoChonk-Flash-422B TP=${TP} LIVE on http://${HOST}:${PORT} (LAN: http://${LAN_IP}:${PORT})"
log "Cluster: $(hostname) (rank 0, NFS :${NFS_PORT}) + $(active_workers ', ') (ranks 1-$((TP - 1)), NFS vol ${NFS_MODEL_VOLUME})"
log "Logs   : docker logs -f ${CONTAINER_NAME}  |  ${RUN_DIR}/http.log"
