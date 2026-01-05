#!/bin/bash
# CPU orchestrator for Llama-4 debater + gpt-oss judge via filesystem RPC queue.

#SBATCH -p Quick
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=lb_orchestrator_llama4_gptoss_rpc_cpu
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss

source /storage3-ciber/daj3/gaivi-llm/venv/bin/activate

export HF_HOME=/storage3-ciber/daj3/gaivi-llm/hf_cache
export TRANSFORMERS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_cache/transformers
export HF_DATASETS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_datasets
export PYTHONPATH=/home/d/daj3/for_nov_19_meeting_gptoss/mad_framework

export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

export MAD_MAX_NEW_TOKENS=512

# Best-effort: read HUGGING_FACE_HUB_TOKEN from ~/.bashrc without sourcing it.
if [[ -z "${HUGGING_FACE_HUB_TOKEN-}" && -f "$HOME/.bashrc" ]]; then
  token_line="$(grep -E '^[[:space:]]*export[[:space:]]+HUGGING_FACE_HUB_TOKEN=' "$HOME/.bashrc" | tail -n 1 || true)"
  if [[ -n "${token_line}" ]]; then
    token_value="${token_line#*=}"
    token_value="${token_value%\"}"
    token_value="${token_value#\"}"
    token_value="${token_value%\'}"
    token_value="${token_value#\'}"
    export HUGGING_FACE_HUB_TOKEN="${token_value}"
  fi
fi

RPC_DIR="${MAD_RPC_DIR:-/storage3-ciber/daj3/gaivi-llm/rpc_queue}"
export MAD_RPC_DIR="$RPC_DIR"
export MAD_RPC_MODE=client
export MAD_RPC_POLL_INTERVAL=0.2
export MAD_RPC_TIMEOUT=900
export MAD_RPC_TIMEOUT_RETRIES=3
export MAD_RPC_KEEP_ERRORS=1

mkdir -p logs "$MAD_RPC_DIR"

HF_TOKEN_ARGS=()
if [[ -n "${HUGGING_FACE_HUB_TOKEN-}" ]]; then
  HF_TOKEN_ARGS=(--hf-token "$HUGGING_FACE_HUB_TOKEN" --judge-hf-token "$HUGGING_FACE_HUB_TOKEN")
else
  echo "WARN: HUGGING_FACE_HUB_TOKEN is not set; running without HF auth"
fi

echo "=== Host: $(hostname)"
echo "=== RPC queue: $MAD_RPC_DIR"

slug() {
  echo "$1" | sed 's|/|__|g; s|[^A-Za-z0-9._-]|_|g'
}

DEBATER_SLUG="$(slug "unsloth/Llama-4-Scout-17B-16E-Instruct")"
JUDGE_SLUG="$(slug "openai/gpt-oss-safeguard-20b")"
for s in "$DEBATER_SLUG" "$JUDGE_SLUG"; do
  ready="$MAD_RPC_DIR/$s/ready.json"
  echo "=== Waiting for worker ready: $ready"
  while [[ ! -s "$ready" ]]; do
    sleep 10
  done
done

python run_legalbench_experiment.py \
  --task hearsay \
  --max-samples 94 \
  --rounds-debate 2 \
  --seed 42 \
  --debater-model unsloth/Llama-4-Scout-17B-16E-Instruct \
  --judge-model openai/gpt-oss-safeguard-20b \
  --resume \
  --save-transcripts \
  --save-discussion-log \
  "${HF_TOKEN_ARGS[@]}" \
  --output results_hearsay_llama4_gptoss_safeguard_full94.jsonl \
  2>&1 | tee logs/hearsay_llama4_gptoss_safeguard_full94_rpc.log

python run_legalbench_experiment.py \
  --task contracts \
  --max-samples 94 \
  --rounds-debate 2 \
  --seed 42 \
  --debater-model unsloth/Llama-4-Scout-17B-16E-Instruct \
  --judge-model openai/gpt-oss-safeguard-20b \
  --resume \
  --save-transcripts \
  --save-discussion-log \
  "${HF_TOKEN_ARGS[@]}" \
  --output results_contracts_llama4_gptoss_safeguard_full94.jsonl \
  2>&1 | tee logs/contracts_llama4_gptoss_safeguard_full94_rpc.log

echo "DONE"
