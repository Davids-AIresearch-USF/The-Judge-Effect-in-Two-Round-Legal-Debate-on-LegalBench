#!/usr/bin/env bash
set -euo pipefail

# Shared helpers for GAIVI Slurm jobs.
#
# Goals:
# - Avoid "stuck" runs due to stale lock directories.
# - Retry common transient failures (HF/network hiccups) inside the same allocation.
#
# Usage (in a Slurm script):
#   source /home/d/daj3/for_nov_19_meeting_gptoss/slurm_run_utils.sh
#   acquire_run_lock "$RUN_DIR" || exit 0
#   run_with_retries "$RUN_DIR/logs/eval.log" python ... --resume ...
#

RUN_LOCK_DIR=""

_ensure_pytorch_allocator() {
  # Help avoid allocator fragmentation near the VRAM limit (common source of overnight OOMs).
  # Safe to set globally; ignored by older PyTorch builds.
  if [[ -z "${PYTORCH_CUDA_ALLOC_CONF-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  fi
}

_ensure_tmp_and_cache_dirs() {
  # Avoid node-local /tmp exhaustion (common "No space left on device" failure during Triton compilation).
  local base="${RUN_TMP_BASE:-/storage3-ciber/daj3/gaivi-llm/tmp}"
  mkdir -p "${base}" || true
  export TMPDIR="${TMPDIR:-${base}}"
  export TMP="${TMP:-${TMPDIR}}"
  export TEMP="${TEMP:-${TMPDIR}}"

  # Keep JIT/compiler caches off home and off node-local scratch.
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/storage3-ciber/daj3/gaivi-llm/xdg_cache}"
  export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/storage3-ciber/daj3/gaivi-llm/triton_cache}"
  export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/storage3-ciber/daj3/gaivi-llm/torchinductor_cache}"
  export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-/storage3-ciber/daj3/gaivi-llm/cuda_cache}"
  mkdir -p "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${CUDA_CACHE_PATH}" || true
}

_now_epoch() {
  date +%s
}

_stat_mtime() {
  # Prints mtime epoch seconds or 0.
  local path="$1"
  stat -c %Y "$path" 2>/dev/null || echo 0
}

_in_squeue() {
  local jobid="$1"
  if ! command -v squeue >/dev/null 2>&1; then
    return 0
  fi
  squeue -j "$jobid" -h >/dev/null 2>&1
}

_current_slurm_job_token() {
  if [[ -n "${SLURM_ARRAY_JOB_ID-}" && -n "${SLURM_ARRAY_TASK_ID-}" ]]; then
    echo "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    return 0
  fi
  if [[ -n "${SLURM_JOB_ID-}" ]]; then
    echo "${SLURM_JOB_ID}"
    return 0
  fi
  echo "manual"
}

acquire_run_lock() {
  _ensure_pytorch_allocator
  _ensure_tmp_and_cache_dirs
  local run_dir="$1"
  local lock_dir="${run_dir}/.lock_run"
  local eval_log="${run_dir}/logs/eval.log"
  local my_jobid
  my_jobid="$(_current_slurm_job_token)"

  local stale_minutes="${STALE_LOCK_MINUTES:-120}"
  local stale_seconds="$((stale_minutes * 60))"
  local now
  now="$(_now_epoch)"

  if mkdir "${lock_dir}" 2>/dev/null; then
    echo "${my_jobid}" > "${lock_dir}/jobid" 2>/dev/null || true
    echo "${SLURMD_NODENAME:-$(hostname)}" > "${lock_dir}/node" 2>/dev/null || true
    date -Is > "${lock_dir}/created_at" 2>/dev/null || true
    RUN_LOCK_DIR="${lock_dir}"
    trap 'rm -rf "${RUN_LOCK_DIR:-}" >/dev/null 2>&1 || true' EXIT
    return 0
  fi

  # Lock exists: attempt to detect staleness.
  local old_jobid=""
  if [[ -f "${lock_dir}/jobid" ]]; then
    old_jobid="$(cat "${lock_dir}/jobid" 2>/dev/null || true)"
  fi

  if [[ -n "${old_jobid}" ]]; then
    if _in_squeue "${old_jobid}"; then
      echo "[lock] ${run_dir} already locked (jobid=${old_jobid} running); exiting."
      return 1
    fi
    echo "[lock] stale lock detected (jobid=${old_jobid} not in squeue); stealing ${lock_dir}"
    rm -rf "${lock_dir}" || true
    mkdir "${lock_dir}"
    echo "${my_jobid}" > "${lock_dir}/jobid" 2>/dev/null || true
    echo "${SLURMD_NODENAME:-$(hostname)}" > "${lock_dir}/node" 2>/dev/null || true
    date -Is > "${lock_dir}/created_at" 2>/dev/null || true
    RUN_LOCK_DIR="${lock_dir}"
    trap 'rm -rf "${RUN_LOCK_DIR:-}" >/dev/null 2>&1 || true' EXIT
    return 0
  fi

  # Fallback staleness check for legacy empty lock dirs:
  # If eval.log hasn't been updated recently, treat the lock as stale.
  if [[ -f "${eval_log}" ]]; then
    local mtime
    mtime="$(_stat_mtime "${eval_log}")"
    if [[ "${mtime}" =~ ^[0-9]+$ ]] && (( now - mtime > stale_seconds )); then
      echo "[lock] lock exists but eval.log mtime is stale (> ${stale_minutes} min); stealing ${lock_dir}"
      rm -rf "${lock_dir}" || true
      mkdir "${lock_dir}"
      echo "${my_jobid}" > "${lock_dir}/jobid" 2>/dev/null || true
      echo "${SLURMD_NODENAME:-$(hostname)}" > "${lock_dir}/node" 2>/dev/null || true
      date -Is > "${lock_dir}/created_at" 2>/dev/null || true
      RUN_LOCK_DIR="${lock_dir}"
      trap 'rm -rf "${RUN_LOCK_DIR:-}" >/dev/null 2>&1 || true' EXIT
      return 0
    fi
  else
    local mtime
    mtime="$(_stat_mtime "${lock_dir}")"
    if [[ "${mtime}" =~ ^[0-9]+$ ]] && (( now - mtime > stale_seconds )); then
      echo "[lock] lock exists and is old (> ${stale_minutes} min) with no eval.log; stealing ${lock_dir}"
      rm -rf "${lock_dir}" || true
      mkdir "${lock_dir}"
      echo "${my_jobid}" > "${lock_dir}/jobid" 2>/dev/null || true
      echo "${SLURMD_NODENAME:-$(hostname)}" > "${lock_dir}/node" 2>/dev/null || true
      date -Is > "${lock_dir}/created_at" 2>/dev/null || true
      RUN_LOCK_DIR="${lock_dir}"
      trap 'rm -rf "${RUN_LOCK_DIR:-}" >/dev/null 2>&1 || true' EXIT
      return 0
    fi
  fi

  echo "[lock] ${run_dir} already locked; exiting."
  return 1
}

run_with_retries() {
  local log_file="$1"
  shift

  local max_retries="${MAX_RETRIES:-3}"
  local attempt=1
  local backoff=60

  mkdir -p "$(dirname "$log_file")"

  while true; do
    echo "[run] attempt ${attempt}/${max_retries}: $*" | tee -a "$log_file"

    set +e
    local attempt_capture
    attempt_capture="$(mktemp)"
    # Capture current attempt output separately so we don't misclassify based on old
    # errors already present in the accumulated log file.
    "$@" 2>&1 | tee -a "$log_file" | tee "$attempt_capture" >/dev/null
    local rc="${PIPESTATUS[0]}"
    set -e

    if [[ "${rc}" -eq 0 ]]; then
      rm -f "$attempt_capture" >/dev/null 2>&1 || true
      return 0
    fi

    local tail_txt
    tail_txt="$(tail -n 200 "$attempt_capture" 2>/dev/null || true)"
    rm -f "$attempt_capture" >/dev/null 2>&1 || true

    # Treat both hard OOM and "bnb offload required" errors as OOM-class failures.
    if echo "${tail_txt}" | grep -Eqi "CUDA out of memory|OutOfMemoryError|dispatched on the CPU or the disk|Make sure you have enough GPU RAM"; then
      echo "[run] detected OOM; rc=${rc}" | tee -a "$log_file"
      return 42
    fi

    # Retry common transient issues (HF downloads, network hiccups).
    if echo "${tail_txt}" | grep -Eqi "ReadTimeout|ConnectionError|RemoteDisconnected|ChunkedEncodingError|Temporary failure|Connection reset|TLS|502 Bad Gateway|503 Service Unavailable|504 Gateway|Too Many Requests|RateLimit"; then
      if (( attempt < max_retries )); then
        echo "[run] transient failure; sleeping ${backoff}s then retrying (rc=${rc})" | tee -a "$log_file"
        sleep "${backoff}"
        attempt="$((attempt + 1))"
        backoff="$((backoff * 2))"
        continue
      fi
    fi

    # Occasionally Slurm kills a process (SIGKILL=137 / SIGTERM=143). Retry once.
    if [[ "${rc}" -eq 137 || "${rc}" -eq 143 ]]; then
      if (( attempt < max_retries )); then
        echo "[run] process was killed (rc=${rc}); sleeping ${backoff}s then retrying" | tee -a "$log_file"
        sleep "${backoff}"
        attempt="$((attempt + 1))"
        backoff="$((backoff * 2))"
        continue
      fi
    fi

    echo "[run] giving up (rc=${rc})" | tee -a "$log_file"
    return "${rc}"
  done
}
