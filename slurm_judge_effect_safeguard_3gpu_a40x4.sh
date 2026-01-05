#!/bin/bash -l
#
# LegalBench judge-effect sweep (SAFEGUARD JUDGE): Llama-only + mixed Phi/Qwen (4xA40)
#
# Why: A100/H100 capacity is currently heavily contended. This runs the 3-GPU
# safeguard sweep on the A40 node(s) to keep the project moving without waiting.
#
# Runs: tasks={hearsay,contracts} × seeds={101,102,103} × setups={llama4,qwenA_phiB,phiA_qwenB}
#
# Submit:
#   sbatch slurm_judge_effect_safeguard_3gpu_a40x4.sh
#

#SBATCH -p Contributors,Quick
#SBATCH --gres=gpu:A40:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --job-name=lb-je-safeguard-3gpu-a40x4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --array=0-17%1

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss
mkdir -p logs

RESULTS_ROOT="${RESULTS_ROOT:-/storage3-ciber/daj3/legalbench_judge_effect_runs}"
TASKS=(hearsay contracts)
SEEDS=(101 102 103)
SETUPS=(llama4 qwenA_phiB phiA_qwenB)

N_TASKS="${#TASKS[@]}"
N_SEEDS="${#SEEDS[@]}"
N_SETUPS="${#SETUPS[@]}"
TOTAL="$((N_TASKS * N_SEEDS * N_SETUPS))"

IDX="${SLURM_ARRAY_TASK_ID}"
if [[ "${IDX}" -ge "${TOTAL}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID=${IDX} out of range (TOTAL=${TOTAL})" >&2
  exit 2
fi

SETUP_IDX="$((IDX / (N_TASKS * N_SEEDS)))"
REM="$((IDX % (N_TASKS * N_SEEDS)))"
SEED_IDX="$((REM / N_TASKS))"
TASK_IDX="$((REM % N_TASKS))"

SETUP="${SETUPS[${SETUP_IDX}]}"
SEED="${SEEDS[${SEED_IDX}]}"
TASK="${TASKS[${TASK_IDX}]}"

MODEL_PHI="microsoft/phi-4"
MODEL_QWEN="Qwen/Qwen2.5-14B-Instruct"
MODEL_LLAMA="unsloth/Llama-4-Scout-17B-16E-Instruct"

DEBATER_MODEL=""
ADV_A=""
ADV_B=""
case "${SETUP}" in
  llama4)
    DEBATER_MODEL="${MODEL_LLAMA}"
    ADV_A="${MODEL_LLAMA}"
    ADV_B="${MODEL_LLAMA}"
    ;;
  qwenA_phiB)
    DEBATER_MODEL="${MODEL_QWEN}"
    ADV_A="${MODEL_QWEN}"
    ADV_B="${MODEL_PHI}"
    ;;
  phiA_qwenB)
    DEBATER_MODEL="${MODEL_PHI}"
    ADV_A="${MODEL_PHI}"
    ADV_B="${MODEL_QWEN}"
    ;;
  *) echo "ERROR: unknown SETUP='${SETUP}'" >&2; exit 2 ;;
esac

CONDITION="safeguard"
RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
OUT_FILE="${RUN_DIR}/results.jsonl"
mkdir -p "${RUN_DIR}/logs"

echo "[job] A40x4 setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

source /home/d/daj3/for_nov_19_meeting_gptoss/slurm_run_utils.sh
acquire_run_lock "${RUN_DIR}" || exit 0

# --- Environment (prefer conda align; fall back to known working venv) ---
ENV_OK=0
if command -v conda >/dev/null 2>&1; then
  for c in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh"; do
    if [[ -f "$c" ]]; then
      # shellcheck disable=SC1090
      source "$c"
      break
    fi
  done
  conda activate align >/dev/null 2>&1 || true
fi

if python - <<'PY' >/dev/null 2>&1; then
import torch  # noqa: F401
import transformers  # noqa: F401
import datasets  # noqa: F401
print("ok")
PY
  ENV_OK=1
else
  ENV_OK=0
fi

if [[ "${ENV_OK}" != "1" ]]; then
  echo "[env] conda 'align' not usable; falling back to /storage3-ciber/daj3/gaivi-llm/venv" >&2
  # shellcheck disable=SC1091
  source /storage3-ciber/daj3/gaivi-llm/venv/bin/activate
fi

export PYTHONPATH=/home/d/daj3/for_nov_19_meeting_gptoss/mad_framework
export HF_HOME=/storage3-ciber/daj3/gaivi-llm/hf_cache
export TRANSFORMERS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_cache/transformers
export HF_DATASETS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export MAD_DEVICE_MAP=balanced
export MAD_GPU_MAX_MEMORY_FRACTION=0.85
export MAD_CPU_MAX_MEMORY=220GiB
export MAD_MAX_NEW_TOKENS=1024

# Pin each model to its own GPU (prevents "balanced" sharding across all GPUs).
JUDGE_MODEL="openai/gpt-oss-safeguard-20b"
if [[ "${ADV_A}" == "${ADV_B}" ]]; then
  # Llama-4 must be sharded across multiple GPUs; do NOT pin it to a single GPU.
  export MAD_MODEL_DEVICE="${JUDGE_MODEL}=3"
else
  export MAD_MODEL_DEVICE="${ADV_A}=0;${ADV_B}=1;${JUDGE_MODEL}=3"
fi

# Llama-4 must stay fully on GPU for bnb 4-bit loads; keep the judge GPU mostly free.
if [[ "${SETUP}" == "llama4" ]]; then
  export MAD_MAX_MEMORY="0=47GiB,1=47GiB,2=47GiB,3=1GiB"
  export MAD_GPU_MAX_MEMORY_FRACTION=0.98
fi

HF_TOKEN_ARGS=()
if [[ -n "${HUGGING_FACE_HUB_TOKEN-}" ]]; then
  HF_TOKEN_ARGS=(--hf-token "$HUGGING_FACE_HUB_TOKEN" --judge-hf-token "$HUGGING_FACE_HUB_TOKEN")
fi
HF_WORKER_ARGS=()
if [[ -n "${HUGGING_FACE_HUB_TOKEN-}" ]]; then
  HF_WORKER_ARGS=(--hf-token "$HUGGING_FACE_HUB_TOKEN")
fi

cat > "${RUN_DIR}/config.json" <<EOF
{
  "condition": "${CONDITION}",
  "setup": "${SETUP}",
  "seed": ${SEED},
  "task": "${TASK}",
  "debater_model": "${DEBATER_MODEL}",
  "advocate_a_model": "${ADV_A}",
  "advocate_b_model": "${ADV_B}",
  "judge_model": "openai/gpt-oss-safeguard-20b",
  "rounds": 2,
  "notes": "Backfill on A40x4 due to A100/H100 contention"
}
EOF

if [[ "${SETUP}" == "llama4" ]]; then
  RPC_ROOT="/storage3-ciber/daj3/gaivi-llm/rpc_queue"
  mkdir -p "${RPC_ROOT}"
  RPC_DIR="${RPC_ROOT}/lb_je_${CONDITION}_${SETUP}_seed${SEED}_${TASK}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  rm -rf "${RPC_DIR}" >/dev/null 2>&1 || true
  mkdir -p "${RPC_DIR}"

  LLAMA_SLUG="unsloth__Llama-4-Scout-17B-16E-Instruct"
  JUDGE_SLUG="openai__gpt-oss-safeguard-20b"

  echo "[rpc] dir=${RPC_DIR}" | tee -a "${RUN_DIR}/logs/eval.log"

  (
    export CUDA_VISIBLE_DEVICES=0,1,2
    export MAD_DEVICE_MAP=balanced
    export MAD_GPU_MAX_MEMORY_FRACTION=0.95
    export MAD_CPU_MAX_MEMORY=220GiB
    export MAD_BNB_CPU_OFFLOAD=1
    export MAD_RPC_DIR="${RPC_DIR}"
    export MAD_RPC_MODE=worker
    python mad_rpc_worker.py --model "${MODEL_LLAMA}" --rpc-dir "${RPC_DIR}" "${HF_WORKER_ARGS[@]}"
  ) > "${RUN_DIR}/logs/rpc_llama4.log" 2>&1 &
  LLAMA_PID=$!

  (
    export CUDA_VISIBLE_DEVICES=3
    export MAD_DEVICE_MAP=auto
    export MAD_RPC_DIR="${RPC_DIR}"
    export MAD_RPC_MODE=worker
    python mad_rpc_worker.py --model "openai/gpt-oss-safeguard-20b" --rpc-dir "${RPC_DIR}" "${HF_WORKER_ARGS[@]}"
  ) > "${RUN_DIR}/logs/rpc_judge.log" 2>&1 &
  JUDGE_PID=$!

  cleanup_rpc() {
    kill "${LLAMA_PID}" "${JUDGE_PID}" >/dev/null 2>&1 || true
    wait "${LLAMA_PID}" "${JUDGE_PID}" >/dev/null 2>&1 || true
  }
  trap cleanup_rpc EXIT

  for _ in $(seq 1 720); do
    if [[ -f "${RPC_DIR}/${LLAMA_SLUG}/ready.json" && -f "${RPC_DIR}/${JUDGE_SLUG}/ready.json" ]]; then
      break
    fi
    sleep 5
  done

  export MAD_RPC_DIR="${RPC_DIR}"
  export MAD_RPC_MODE=client
  export MAD_RPC_POLL_INTERVAL=0.2
  export MAD_RPC_TIMEOUT=3600
  export MAD_RPC_TIMEOUT_RETRIES=6
  export MAD_RPC_KEEP_ERRORS=1

  run_with_retries "${RUN_DIR}/logs/eval.log" \
    python run_legalbench_experiment.py \
    --mode debate_judge \
    --task "${TASK}" \
    --max-samples 94 \
    --rounds-debate 2 \
    --seed "${SEED}" \
    --debater-model "${DEBATER_MODEL}" \
    --advocate-a-model "${ADV_A}" \
    --advocate-b-model "${ADV_B}" \
    --judge-model openai/gpt-oss-safeguard-20b \
    "${HF_TOKEN_ARGS[@]}" \
    --output "${OUT_FILE}" \
    --resume \
    --save-transcripts
else
  run_with_retries "${RUN_DIR}/logs/eval.log" \
    python run_legalbench_experiment.py \
    --mode debate_judge \
    --task "${TASK}" \
    --max-samples 94 \
    --rounds-debate 2 \
    --seed "${SEED}" \
    --debater-model "${DEBATER_MODEL}" \
    --advocate-a-model "${ADV_A}" \
    --advocate-b-model "${ADV_B}" \
    --judge-model openai/gpt-oss-safeguard-20b \
    "${HF_TOKEN_ARGS[@]}" \
    --output "${OUT_FILE}" \
    --resume \
    --save-transcripts
fi
