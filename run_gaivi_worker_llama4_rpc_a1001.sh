#!/bin/bash
# Llama-4 debater worker (RPC queue)

#SBATCH -p Contributors,nopreempt
#SBATCH --gres=gpu:A100:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=lb_worker_llama4_rpc_a1001
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss

source /storage3-ciber/daj3/gaivi-llm/venv/bin/activate

export HF_HOME=/storage3-ciber/daj3/gaivi-llm/hf_cache
export TRANSFORMERS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_cache/transformers
export HF_DATASETS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_datasets
export PYTHONPATH=/home/d/daj3/for_nov_19_meeting_gptoss/mad_framework

export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

export MAD_DEVICE_MAP=balanced
export MAD_GPU_MAX_MEMORY_FRACTION=0.90
export MAD_CPU_MAX_MEMORY=220GiB
export MAD_MAX_NEW_TOKENS=512
export MAD_LOW_CPU_MEM_USAGE=1
export MAD_DISABLE_BNB=1
export MAD_TORCH_DTYPE=bf16
export MAD_MAX_MEMORY="0=74GiB,1=74GiB,2=74GiB,cpu=220GiB"
export MAD_DISABLE_SDPA=1
export MAD_ATTN_IMPL=eager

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

: "${HUGGING_FACE_HUB_TOKEN:?Set HUGGING_FACE_HUB_TOKEN in your environment}"

RPC_DIR="${MAD_RPC_DIR:-/storage3-ciber/daj3/gaivi-llm/rpc_queue}"
export MAD_RPC_DIR="$RPC_DIR"
export MAD_RPC_MODE=worker
export MAD_RPC_POLL_INTERVAL=0.2

mkdir -p logs "$MAD_RPC_DIR"

slug() {
  echo "$1" | sed 's|/|__|g; s|[^A-Za-z0-9._-]|_|g'
}
MODEL_SLUG="$(slug "unsloth/Llama-4-Scout-17B-16E-Instruct")"
mkdir -p "$MAD_RPC_DIR/$MODEL_SLUG"
rm -f "$MAD_RPC_DIR/$MODEL_SLUG/ready.json"

echo "=== Host: $(hostname)"
echo "=== GPUs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python mad_rpc_worker.py \
  --model unsloth/Llama-4-Scout-17B-16E-Instruct \
  --rpc-dir "$MAD_RPC_DIR" \
  --hf-token "$HUGGING_FACE_HUB_TOKEN" \
  2>&1 | tee logs/worker_llama4_rpc.log
