#!/bin/bash -l
#
# H100 backfill for NO-JUDGE 2-GPU runs (Llama-only + mixed Phi/Qwen).
#
# Runs: tasks={hearsay,contracts} × seeds={101,102,103} × setups={llama4,qwenA_phiB,phiA_qwenB}
# Mode: 2-round advocates-only; prediction = last speaker (Advocate-B).
#
# Safe to run alongside the A100 arrays:
# - Uses the same output paths.
# - Uses a per-run directory lock.
# - Uses --resume, so completed runs exit early.
#
# Submit:
#   sbatch slurm_judge_effect_nojudge_2gpu_h100.sh
#

#SBATCH -p SIPEIE23
#SBATCH --gres=gpu:H100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --job-name=lb-je-nojudge-2gpu-h100
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --qos=maxjobs50
#SBATCH --array=0-17%3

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

CONDITION="nojudge"
RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
OUT_FILE="${RUN_DIR}/results.jsonl"
mkdir -p "${RUN_DIR}/logs"

echo "[job] H100 nojudge setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

# Guardrail: Llama-4 no-judge is expected to need 3 GPUs in this setup.
if [[ "${SETUP}" == "llama4" ]]; then
  echo "[skip] llama4 indices 0-5 must run via slurm_judge_effect_nojudge_llama4_3gpu_h100.sh; re-submitting (array_idx=${IDX}) and exiting." | tee -a "${RUN_DIR}/logs/eval.log"
  sbatch --array="${IDX}" slurm_judge_effect_nojudge_llama4_3gpu_h100.sh >/dev/null 2>&1 || true
  exit 0
fi

source /home/d/daj3/for_nov_19_meeting_gptoss/slurm_run_utils.sh
acquire_run_lock "${RUN_DIR}" || exit 0

source /storage3-ciber/daj3/gaivi-llm/venv/bin/activate

export PYTHONPATH=/home/d/daj3/for_nov_19_meeting_gptoss/mad_framework
export HF_HOME=/storage3-ciber/daj3/gaivi-llm/hf_cache
export TRANSFORMERS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_cache/transformers
export HF_DATASETS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_datasets
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

export MAD_DEVICE_MAP=balanced
export MAD_GPU_MAX_MEMORY_FRACTION=0.90
export MAD_CPU_MAX_MEMORY=160GiB
export MAD_MAX_NEW_TOKENS=1024

HF_TOKEN_ARGS=()
if [[ -n "${HUGGING_FACE_HUB_TOKEN-}" ]]; then
  HF_TOKEN_ARGS=(--hf-token "$HUGGING_FACE_HUB_TOKEN" --judge-hf-token "$HUGGING_FACE_HUB_TOKEN")
fi

run_with_retries "${RUN_DIR}/logs/eval.log" \
  python run_legalbench_experiment.py \
  --mode debate_no_judge \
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
