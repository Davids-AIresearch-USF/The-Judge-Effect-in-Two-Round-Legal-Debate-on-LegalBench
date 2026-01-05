#!/bin/bash -l
#
# UniEval post-hoc scoring for judge-effect sweep outputs (both conditions).
#
# Scores both:
# - condition_b.unieval_reasoning (final decision-maker raw output)
# - condition_b.unieval_summary   (debate summary; for nojudge runs we auto-generate a comparable summary)
#
# Submit (after debate runs exist):
#   sbatch slurm_judge_effect_unieval_array.sh
#

#SBATCH -p Contributors,Quick,nopreempt,AMHR
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=lb-je-unieval
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --array=0-59

set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss
mkdir -p logs

RESULTS_ROOT="${RESULTS_ROOT:-/storage3-ciber/daj3/legalbench_judge_effect_runs}"
CONDITIONS=(nojudge safeguard)
TASKS=(hearsay contracts)
SEEDS=(101 102 103)
SETUPS=(phi4 llama4 qwen25 qwenA_phiB phiA_qwenB)

N_CONDITIONS="${#CONDITIONS[@]}"
N_TASKS="${#TASKS[@]}"
N_SEEDS="${#SEEDS[@]}"
N_SETUPS="${#SETUPS[@]}"
RUNS_PER_CONDITION="$((N_TASKS * N_SEEDS * N_SETUPS))"
TOTAL="$((N_CONDITIONS * RUNS_PER_CONDITION))"

IDX="${SLURM_ARRAY_TASK_ID}"
if [[ "${IDX}" -ge "${TOTAL}" ]]; then
  echo "ERROR: SLURM_ARRAY_TASK_ID=${IDX} out of range (TOTAL=${TOTAL})" >&2
  exit 2
fi

COND_IDX="$((IDX / RUNS_PER_CONDITION))"
REM0="$((IDX % RUNS_PER_CONDITION))"

SETUP_IDX="$((REM0 / (N_TASKS * N_SEEDS)))"
REM="$((REM0 % (N_TASKS * N_SEEDS)))"
SEED_IDX="$((REM / N_TASKS))"
TASK_IDX="$((REM % N_TASKS))"

CONDITION="${CONDITIONS[${COND_IDX}]}"
SETUP="${SETUPS[${SETUP_IDX}]}"
SEED="${SEEDS[${SEED_IDX}]}"
TASK="${TASKS[${TASK_IDX}]}"

RUN_DIR="${RESULTS_ROOT}/${CONDITION}/${SETUP}/seed${SEED}/${TASK}"
IN_FILE_FIXED="${RUN_DIR}/results_fixed.jsonl"
IN_FILE="${RUN_DIR}/results.jsonl"
if [[ -s "${IN_FILE_FIXED}" ]]; then
  IN_FILE="${IN_FILE_FIXED}"
fi
OUT_FILE="${RUN_DIR}/results_unieval.jsonl"

if [[ ! -s "${IN_FILE}" ]]; then
  echo "[unieval] missing input: ${IN_FILE}" >&2
  exit 0
fi

# Skip if UniEval output already exists and looks complete (prevents duplicate work on requeue/backfill).
if [[ -s "${OUT_FILE}" ]]; then
  if python - "${OUT_FILE}" <<'PY' >/dev/null 2>&1; then
import json, sys
path = sys.argv[1]
seen = set()
ok = True
with open(path, "r", encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        idx = obj.get("sample_index")
        if idx is None:
            continue
        seen.add(str(idx))
        cb = obj.get("condition_b")
        if not isinstance(cb, dict):
            ok = False
            break
        if not isinstance(cb.get("unieval_reasoning"), dict):
            ok = False
            break
        if not isinstance(cb.get("unieval_summary"), dict):
            ok = False
            break
if ok and len(seen) >= 94:
    sys.exit(0)
sys.exit(1)
PY
  then
    echo "[unieval] already complete: ${OUT_FILE}"
    exit 0
  fi
fi

source /home/d/daj3/for_nov_19_meeting_gptoss/slurm_run_utils.sh

# Avoid concurrent writers to the same output file, with stale-lock recovery.
LOCK_DIR="${RUN_DIR}/.lock_unieval"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  old_jobid="$(cat "${LOCK_DIR}/jobid" 2>/dev/null || true)"
  if [[ -n "${old_jobid}" ]] && command -v squeue >/dev/null 2>&1 && ! squeue -j "${old_jobid}" -h >/dev/null 2>&1; then
    echo "[lock] stale UniEval lock (jobid=${old_jobid}); stealing ${LOCK_DIR}"
    rm -rf "${LOCK_DIR}" || true
    mkdir "${LOCK_DIR}"
  else
    echo "[lock] ${RUN_DIR} UniEval already locked; exiting."
    exit 0
  fi
fi
echo "${SLURM_JOB_ID:-manual}" > "${LOCK_DIR}/jobid" 2>/dev/null || true
trap 'rm -rf "${LOCK_DIR}" >/dev/null 2>&1 || true' EXIT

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
import nltk  # noqa: F401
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

export HF_HOME=/storage3-ciber/daj3/gaivi-llm/hf_cache
export TRANSFORMERS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_cache/transformers
export HF_DATASETS_CACHE=/storage3-ciber/daj3/gaivi-llm/hf_datasets
export NLTK_DATA=/storage3-ciber/daj3/gaivi-llm/nltk_data
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

python - <<'PY'
import os
import nltk

root = os.environ.get("NLTK_DATA", "/storage3-ciber/daj3/gaivi-llm/nltk_data")
os.makedirs(root, exist_ok=True)
for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, download_dir=root)
PY

echo "[unieval] ${IN_FILE} -> ${OUT_FILE}"
run_with_retries "${RUN_DIR}/logs/unieval.log" \
  python run_unieval_metrics.py --input "${IN_FILE}" --output "${OUT_FILE}" --device cuda:0
