#!/bin/bash -l
#
# LegalBench judge-effect sweep (NO-JUDGE): Llama-4 only (3xA100)
#
# Why: Llama-4 nojudge OOMs on 2xA100 because both advocates load the model.
# This script runs those 6 runs on 3xA100 to avoid the OOM and keep throughput high.
#
# Runs: tasks={hearsay,contracts} × seeds={101,102,103}
#
# Submit:
#   sbatch slurm_judge_effect_nojudge_llama4_3gpu.sh
#

#SBATCH -p Contributors,Quick,nopreempt,AMHR
#SBATCH --gres=gpu:A100:3
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --job-name=lb-je-nojudge-llama4-3gpu
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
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

echo "[job] setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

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
  "notes": "Llama4 nojudge needs 3xA100 (2xA100 OOM)"
}
EOF

set +e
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
rc=$?
set -e

if [[ "${rc}" -eq 42 ]]; then
  echo "[oom] llama4 nojudge OOM'd on 3xA100; submitting H100x3 fallback for array_idx=${IDX}" | tee -a "${RUN_DIR}/logs/eval.log"
  sbatch --array="${IDX}" slurm_judge_effect_nojudge_llama4_3gpu_h100.sh >/dev/null 2>&1 || true
  exit 0
fi
exit "${rc}"
