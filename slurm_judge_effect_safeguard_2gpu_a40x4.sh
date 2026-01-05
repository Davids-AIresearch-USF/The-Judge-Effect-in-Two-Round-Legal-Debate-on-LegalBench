#!/bin/bash -l
#
# LegalBench judge-effect sweep (SAFEGUARD JUDGE): Phi-only + Qwen-only (A40x4 backfill)
#
# Why: A100s are scarce; this backfills the same 12 safeguard runs on A40 nodes.
# Safe to run alongside the A100 arrays:
# - Same output paths.
# - Per-run directory lock prevents concurrent writers.
# - Uses --resume so completed runs exit early.
#
# Runs: tasks={hearsay,contracts} × seeds={101,102,103} × setups={phi4,qwen25}
# Mode: 2-round debate with interactive Judge-Neutral (openai/gpt-oss-safeguard-20b) + post-hoc MDIA.
#
# Submit:
#   sbatch slurm_judge_effect_safeguard_2gpu_a40x4.sh
#

#SBATCH -p Contributors,Quick
#SBATCH --gres=gpu:A40:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --job-name=lb-je-safeguard-2gpu-a40x4
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --array=0-11%2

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

CONDITION="safeguard"
RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
OUT_FILE="${RUN_DIR}/results.jsonl"
mkdir -p "${RUN_DIR}/logs"

echo "[job] A40x4 safeguard setup=${SETUP} seed=${SEED} task=${TASK} out=${OUT_FILE}"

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
  "judge_model": "openai/gpt-oss-safeguard-20b",
  "rounds": 2,
  "notes": "A40x4 backfill for safeguard 2gpu runs"
}
EOF

run_with_retries "${RUN_DIR}/logs/eval.log" \
  python run_legalbench_experiment.py \
  --mode debate_judge \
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
