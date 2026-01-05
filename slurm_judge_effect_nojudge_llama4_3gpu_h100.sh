#!/bin/bash -l
#
# LegalBench judge-effect sweep (NO-JUDGE): Llama-4 only (3xH100)
#
# Purpose: robust backfill when A100:3 is unavailable or for OOM fallback.
#
# Runs: tasks={hearsay,contracts} × seeds={101,102,103}
#
# Submit:
#   sbatch slurm_judge_effect_nojudge_llama4_3gpu_h100.sh
#

#SBATCH -p SIPEIE23
#SBATCH --gres=gpu:H100:3
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --job-name=lb-je-nojudge-llama4-3gpu-h100
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --qos=maxjobs50
#SBATCH --array=0-5%2

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss
mkdir -p logs

RESULTS_ROOT="${RESULTS_ROOT:-/storage3-ciber/daj3/legalbench_judge_effect_runs}"
TASKS=(hearsay contracts)
SEEDS=(101 102 103)

IDX="${SLURM_ARRAY_TASK_ID}"
SEED_IDX="$((IDX / 2))"
TASK_IDX="$((IDX % 2))"

SEED="${SEEDS[${SEED_IDX}]}"
TASK="${TASKS[${TASK_IDX}]}"

DEBATER_MODEL="unsloth/Llama-4-Scout-17B-16E-Instruct"
CONDITION="nojudge"
SETUP="llama4"

RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
OUT_FILE="${RUN_DIR}/results.jsonl"
mkdir -p "${RUN_DIR}/logs"

echo "[job] H100x3 setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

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
export MAD_GPU_MAX_MEMORY_FRACTION=0.85
export MAD_CPU_MAX_MEMORY=200GiB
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
  "notes": "Llama4 nojudge H100x3 backfill"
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
