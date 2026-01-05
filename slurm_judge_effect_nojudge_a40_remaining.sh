#!/bin/bash -l
#
# LegalBench judge-effect sweep (NO-JUDGE on A40): remaining Phi/Qwen jobs.
#
# Purpose: use idle A40 capacity (GPU43) to accelerate the no-judge 1-GPU runs while A100s are saturated.
#
# This script runs only the remaining indices of the original 1-GPU nojudge array:
#   IDX=3..11  (i.e., phi4 seed102/contracts + phi4 seed103/* + all qwen25 seeds/tasks)
#
# Submit:
#   sbatch slurm_judge_effect_nojudge_a40_remaining.sh
#

#SBATCH -p Contributors,Quick
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=12:00:00
#SBATCH --job-name=lb-je-nojudge-a40
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --array=3-11%4

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss
mkdir -p logs

RESULTS_ROOT="${RESULTS_ROOT:-/storage3-ciber/daj3/legalbench_judge_effect_runs}"
TASKS=(hearsay contracts)
SEEDS=(101 102 103)
SETUPS=(phi4 qwen25)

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

DEBATER_MODEL=""
case "${SETUP}" in
  phi4) DEBATER_MODEL="microsoft/phi-4" ;;
  qwen25) DEBATER_MODEL="Qwen/Qwen2.5-14B-Instruct" ;;
  *) echo "ERROR: unknown SETUP='${SETUP}'" >&2; exit 2 ;;
esac

CONDITION="nojudge"
RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
OUT_FILE="${RUN_DIR}/results.jsonl"
mkdir -p "${RUN_DIR}/logs"

echo "[job] A40 nojudge setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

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
export MAD_CPU_MAX_MEMORY=100GiB
export MAD_MAX_NEW_TOKENS=1024

HF_TOKEN_ARGS=()
if [[ -n "${HUGGING_FACE_HUB_TOKEN-}" ]]; then
  HF_TOKEN_ARGS=(--hf-token "$HUGGING_FACE_HUB_TOKEN" --judge-hf-token "$HUGGING_FACE_HUB_TOKEN")
fi

cat > "${RUN_DIR}/config.json" <<EOF
{
  "condition": "${CONDITION}",
  "setup": "${SETUP}",
  "seed": ${SEED},
  "task": "${TASK}",
  "debater_model": "${DEBATER_MODEL}",
  "advocate_a_model": "${DEBATER_MODEL}",
  "advocate_b_model": "${DEBATER_MODEL}",
  "judge_model": null,
  "rounds": 2,
  "notes": "A40 backfill run for throughput"
}
EOF

run_with_retries "${RUN_DIR}/logs/eval.log" \
  python run_legalbench_experiment.py \
  --mode debate_no_judge \
  --task "${TASK}" \
  --max-samples 94 \
  --rounds-debate 2 \
  --seed "${SEED}" \
  --debater-model "${DEBATER_MODEL}" \
  --advocate-a-model "${DEBATER_MODEL}" \
  --advocate-b-model "${DEBATER_MODEL}" \
  --judge-model openai/gpt-oss-safeguard-20b \
  "${HF_TOKEN_ARGS[@]}" \
  --output "${OUT_FILE}" \
  --resume \
  --save-transcripts
