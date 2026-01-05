#!/bin/bash -l
#
# Safeguard + Llama-4 runs (client only): uses filesystem RPC workers for
# - debater: unsloth/Llama-4-Scout-17B-16E-Instruct (A100:3 worker)
# - judge:   openai/gpt-oss-safeguard-20b (A100:1 worker)
#
# This avoids the persistent OOM we see when trying to co-locate Llama-4 + judge
# inside a single allocation.
#
# Runs: tasks={hearsay,contracts} × seeds={101,102,103} (6 total)
#
# Submit (after starting workers):
#   sbatch slurm_judge_effect_safeguard_llama4_rpc_clients.sh
#

#SBATCH -p Contributors,Quick,nopreempt
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=lb-je-safeguard-llama4-rpc-client
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --array=0-5%4

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss
mkdir -p logs

RESULTS_ROOT="${RESULTS_ROOT:-/storage3-ciber/daj3/legalbench_judge_effect_runs}"
CONDITION="safeguard"
SETUP="llama4"

TASKS=(hearsay contracts)
SEEDS=(101 102 103)

N_TASKS="${#TASKS[@]}"
N_SEEDS="${#SEEDS[@]}"
TOTAL="$((N_TASKS * N_SEEDS))"

IDX="${SLURM_ARRAY_TASK_ID}"
if [[ "${IDX}" -ge "${TOTAL}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID=${IDX} out of range (TOTAL=${TOTAL})" >&2
  exit 2
fi

SEED_IDX="$((IDX / N_TASKS))"
TASK_IDX="$((IDX % N_TASKS))"
SEED="${SEEDS[${SEED_IDX}]}"
TASK="${TASKS[${TASK_IDX}]}"

RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
OUT_FILE="${RUN_DIR}/results.jsonl"
mkdir -p "${RUN_DIR}/logs"

echo "[job] RPC client setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

source /home/d/daj3/for_nov_19_meeting_gptoss/slurm_run_utils.sh
acquire_run_lock "${RUN_DIR}" || exit 0

# Environment
source /storage3-ciber/daj3/gaivi-llm/venv/bin/activate

export PYTHONPATH=/home/d/daj3/for_nov_19_meeting_gptoss/mad_framework
export HF_HOME=/storage3-ciber/daj3/gaivi-llm/hf_cache
export TRANSFORMERS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_cache/transformers
export HF_DATASETS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

# RPC settings
RPC_DIR_DEFAULT="/storage3-ciber/daj3/gaivi-llm/rpc_queue/lb_je_safeguard_llama4_shared"
export MAD_RPC_DIR="${MAD_RPC_DIR:-${RPC_DIR_DEFAULT}}"
export MAD_RPC_MODE=client
export MAD_RPC_POLL_INTERVAL="${MAD_RPC_POLL_INTERVAL:-0.2}"
# Large timeouts are required if multiple runs are active and requests queue up.
export MAD_RPC_TIMEOUT="${MAD_RPC_TIMEOUT:-3600}"
export MAD_RPC_TIMEOUT_RETRIES="${MAD_RPC_TIMEOUT_RETRIES:-12}"
export MAD_RPC_KEEP_ERRORS=1

mkdir -p "${MAD_RPC_DIR}"

slug() {
  echo "$1" | sed 's|/|__|g; s|[^A-Za-z0-9._-]|_|g'
}
LLAMA_SLUG="$(slug "unsloth/Llama-4-Scout-17B-16E-Instruct")"
JUDGE_SLUG="$(slug "openai/gpt-oss-safeguard-20b")"

echo "[rpc] dir=${MAD_RPC_DIR}" | tee -a "${RUN_DIR}/logs/eval.log"
for s in "${LLAMA_SLUG}" "${JUDGE_SLUG}"; do
  ready="${MAD_RPC_DIR}/${s}/ready.json"
  echo "[rpc] waiting for ready: ${ready}" | tee -a "${RUN_DIR}/logs/eval.log"
  # Wait up to 2 hours; this is just for startup/queueing.
  for _ in $(seq 1 720); do
    if [[ -s "${ready}" ]]; then
      break
    fi
    sleep 10
  done
  if [[ ! -s "${ready}" ]]; then
    echo "[rpc] ERROR: worker not ready after waiting: ${ready}" | tee -a "${RUN_DIR}/logs/eval.log"
    exit 3
  fi
done

HF_TOKEN_ARGS=()
if [[ -n "${HUGGING_FACE_HUB_TOKEN-}" ]]; then
  HF_TOKEN_ARGS=(--hf-token "$HUGGING_FACE_HUB_TOKEN" --judge-hf-token "$HUGGING_FACE_HUB_TOKEN")
fi

MODEL_LLAMA="unsloth/Llama-4-Scout-17B-16E-Instruct"
JUDGE_MODEL="openai/gpt-oss-safeguard-20b"

run_with_retries "${RUN_DIR}/logs/eval.log" \
  python run_legalbench_experiment.py \
  --mode debate_judge \
  --task "${TASK}" \
  --max-samples 94 \
  --rounds-debate 2 \
  --seed "${SEED}" \
  --debater-model "${MODEL_LLAMA}" \
  --advocate-a-model "${MODEL_LLAMA}" \
  --advocate-b-model "${MODEL_LLAMA}" \
  --judge-model "${JUDGE_MODEL}" \
  "${HF_TOKEN_ARGS[@]}" \
  --output "${OUT_FILE}" \
  --resume \
  --save-transcripts
