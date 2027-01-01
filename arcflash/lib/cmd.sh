# shellcheck shell=bash
# Builds the exact commands of a start. No side effects. The dry run prints these arrays and the live start runs them.
[[ -z "${af_cmd_loaded:-}" ]] || return 0
af_cmd_loaded=1

declare -a R0_CMD=() R1_CMD=() HTTP_CMD=() HTTP_SET=()
af_digest=""

# Inputs: the resolved settings, af_plan, af_links (JSON), af_engine_dir/_id/_sha, af_worker_home, af_weights (local|nfs), af_pca
af_build_cmds() {
  local -a env0=() env1=() args=() r0_env=() r1_env=() x0=() x1=() w0=() w1=() common=() r0_user=(--user "$(id -u):$(id -g)") r1_user=() sess0=() sess1=() attic=() overlay0=() overlay1=() ablit0=() ablit1=()
  local kv sha="${af_engine_sha:-<ENGINE_SHA256>}" id="${af_engine_id:-<ENGINE>}" home1="${af_worker_home:-<WORKER_HOME>}"
  af_read_array env0 af_py "$af_dir/lib/af_config.py" env --plan "$af_plan" --rank 0 --links "$af_links" --engine-sha "$sha"
  af_read_array env1 af_py "$af_dir/lib/af_config.py" env --plan "$af_plan" --rank 1 --links "$af_links" --engine-sha "$sha"
  af_read_array args af_py "$af_dir/lib/af_config.py" args --plan "$af_plan" --links "$af_links" --pca "${af_pca:-}"
  af_digest="$(af_py "$af_dir/lib/af_config.py" digest --plan "$af_plan" --links "$af_links" --engine-sha "$sha")"
  for kv in "${env0[@]}"; do r0_env+=(-e "$kv"); done
  for kv in "${env1[@]}"; do r1_env+=(-e "$kv"); done
  read -r -a x0 <<< "$AF_RANK0_DOCKER_ARGS"
  read -r -a x1 <<< "$AF_RANK1_DOCKER_ARGS"
  read -r -a w0 <<< "$AF_RANK0_WRAP"
  read -r -a w1 <<< "$AF_RANK1_WRAP"
  common=(--gpus all --ipc=host --network host --shm-size 16g --cap-add IPC_LOCK --ulimit memlock=-1 --ulimit stack=67108864
          --ulimit core=0 --device /dev/infiniband --log-opt max-size=200m --log-opt max-file=3
          --label "arcflash.engine=$sha" --label "arcflash.env=$af_digest" --label "arcflash.profile=$AF_PROFILE")
  if af_sessions_on; then
    # Session files belong to the user on both nodes, so rank 1 does not run as root in this case.
    sess0=(-v "$AF_SESSION_HOST_DIR:/sessions")
    sess1=(-v "$(af_worker_path "$AF_SESSION_HOST_DIR"):/sessions")
    r1_user=(--user "${af_worker_ids:-<WORKER_UID:GID>}")
  fi
  if af_attic_on; then
    # spark-attic's socket and key are root-owned; mount read-only and hand socket/shm ownership back to the invoking user.
    # Pass NC_IPC_OWNER to both ranks so AF_PAIR_CHECK=1 sees identical NC_* environments.
    attic=(-v /run/spark-attic:/run/spark-attic:ro -v /etc/spark-attic/key:/etc/spark-attic/key:ro)
    if [[ "$(af_json "$af_plan" 'print(d["passthrough"].get("NC_SPARK_ATTIC", {}).get("value", ""))' 2>/dev/null || true)" == 1 ]]; then
      attic+=(-e SPARK_ATTIC_KEY_FILE=/etc/spark-attic/key)
    fi
    r0_user=(-e "NC_IPC_OWNER=$(id -u):$(id -g)")
    r1_user=(-e "NC_IPC_OWNER=$(id -u):$(id -g)")
  fi
  if [[ -n "$AF_WEIGHT_OVERLAY" ]]; then
    local ov_target="/overlay"
    if [[ -f "$AF_WEIGHT_OVERLAY" || ( ! -d "$AF_WEIGHT_OVERLAY" && "$AF_WEIGHT_OVERLAY" == *.safetensors ) ]]; then
      ov_target="/overlay/overlay.safetensors"
    fi
    overlay0=(-v "$AF_WEIGHT_OVERLAY:$ov_target:ro")
    overlay1=(-v "$(af_worker_path "$AF_WEIGHT_OVERLAY"):$ov_target:ro")
  fi
  if [[ -n "$AF_ABLIT_HOST_DIR" ]]; then
    local ab_target="/ablit"
    if [[ -f "$AF_ABLIT_HOST_DIR" || ( ! -d "$AF_ABLIT_HOST_DIR" && "$AF_ABLIT_HOST_DIR" == *.safetensors ) ]]; then
      ab_target="/ablit/model-ablit-r1.safetensors"
    fi
    ablit0=(-v "$AF_ABLIT_HOST_DIR:$ab_target:ro")
    ablit1=(-v "$(af_worker_path "$AF_ABLIT_HOST_DIR"):$ab_target:ro")
  fi
  local model1="$AF_WORKER_MODEL_DIR"
  [[ "${af_weights:-local}" != nfs ]] || model1="arcflash-m5-model"
  R1_CMD=(docker run -d --name "$AF_CONTAINER" --init --restart=no "${r1_user[@]}" "${common[@]}" "${r1_env[@]}"
          -v "$model1:/model:ro" -v "$home1/$af_cache_rel/engines/$id:/opt/nemochonk/bin:ro" "${sess1[@]}" "${attic[@]}" "${overlay1[@]}" "${ablit1[@]}" "${x1[@]}"
          "$AF_IMAGE" "${w1[@]}" /opt/nemochonk/bin/nemochonk_engine --rank 1 "${args[@]}")
  R0_CMD=(docker run -d --name "$AF_CONTAINER" --init --restart=no --pid=host "${r0_user[@]}" "${common[@]}" "${r0_env[@]}"
          -v "$AF_MODEL_DIR:/model:ro" -v "${af_engine_dir:-<ENGINE_DIR>}:/opt/nemochonk/bin:ro" -v "$AF_RUN_DIR:$AF_RUN_DIR" "${sess0[@]}" "${attic[@]}" "${overlay0[@]}" "${ablit0[@]}"
          "${x0[@]}" "$AF_IMAGE" "${w0[@]}" /opt/nemochonk/bin/nemochonk_engine --rank 0 "${args[@]}" --serve-socket "$af_sock")
  HTTP_CMD=("$af_python" "$af_state/app/server/http_server.py" --socket "$af_sock" --model-dir "$AF_MODEL_DIR"
            --model-name "$AF_MODEL_NAME" --host "$AF_HOST" --port "$AF_PORT" --workers "$AF_HTTP_WORKERS")
  if [[ "$AF_MODEL_CHECK" == 1 && "$(af_json "$af_plan" 'print(int(d["neutral"]))')" == 0 ]]; then HTTP_CMD+=(--strict-model); fi
  # Variables of the HTTP server that this start sets by itself, http_set of the plan
  af_read_array HTTP_SET af_py "$af_dir/lib/af_config.py" http-set --plan "$af_plan"
}

# A path below this user's home, seen from the worker, whose home can be elsewhere.
af_worker_path() {
  if [[ "$1" == "$HOME"/* ]]; then printf '%s' "${af_worker_home:-<WORKER_HOME>}/${1#"$HOME"/}"; else printf '%s' "$1"; fi
}

af_sessions_on() {
  local v
  v="$(af_py "$af_dir/lib/af_config.py" get --plan "$af_plan" AF_SESSION_DISK)"
  [[ -n "$v" && "$v" != 0 ]]
}

af_attic_on() {
  local v
  v="$(af_py "$af_dir/lib/af_config.py" get --plan "$af_plan" AF_KV_ATTIC 2>/dev/null || true)"
  [[ -n "$v" && "$v" != 0 ]] && return 0
  v="$(af_json "$af_plan" 'print(d["passthrough"].get("NC_SPARK_ATTIC", {}).get("value", ""))' 2>/dev/null || true)"
  [[ "$v" == 1 ]]
}

# The three commands as they would be typed. API keys are never part of them.
af_show_cmds() {
  printf '\n[rank 1 on %s]\n%s\n' "${AF_WORKER:-<WORKER>}" "$(af_quote "${R1_CMD[@]}")"
  printf '\n[rank 0 on this machine]\n%s\n' "$(af_quote "${R0_CMD[@]}")"
  printf '\n[http on this machine]\n%s\n\n' "$(af_quote "${HTTP_SET[@]}" "${HTTP_CMD[@]}")"
}
