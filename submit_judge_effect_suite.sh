#!/bin/bash
set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss

echo "Submitting judge-effect sweep (generation only)..."
echo "Output root (override with RESULTS_ROOT env var): ${RESULTS_ROOT:-/storage3-ciber/daj3/legalbench_judge_effect_runs}"

JOB_NOJUDGE_1GPU="$(sbatch slurm_judge_effect_nojudge_1gpu.sh | awk '{print $4}')"
JOB_NOJUDGE_LLAMA4_3GPU="$(sbatch slurm_judge_effect_nojudge_llama4_3gpu.sh | awk '{print $4}')"
# NOTE: llama4 nojudge OOMs on 2xA100, so we submit only the mixed indices here:
JOB_NOJUDGE_2GPU="$(sbatch --array=6-17 slurm_judge_effect_nojudge_2gpu.sh | awk '{print $4}')"
JOB_SAFE_2GPU="$(sbatch slurm_judge_effect_safeguard_2gpu.sh | awk '{print $4}')"
JOB_SAFE_2GPU_A40="$(sbatch slurm_judge_effect_safeguard_2gpu_a40x4.sh | awk '{print $4}')"
JOB_SAFE_3GPU="$(sbatch slurm_judge_effect_safeguard_3gpu.sh | awk '{print $4}')"
JOB_SAFE_LLAMA4_RPC=""
if [[ -f "slurm_judge_effect_safeguard_llama4_rpc_clients.sh" ]]; then
  # This does not submit workers; use `submit_llama4_safeguard_rpc.sh` if you want llama4+safeguard.
  JOB_SAFE_LLAMA4_RPC="(see slurm_judge_effect_safeguard_llama4_rpc_clients.sh)"
fi

echo ""
echo "Submitted:"
echo "  nojudge_1gpu=${JOB_NOJUDGE_1GPU}"
echo "  nojudge_llama4_3gpu=${JOB_NOJUDGE_LLAMA4_3GPU}"
echo "  nojudge_2gpu=${JOB_NOJUDGE_2GPU}"
echo "  safeguard_2gpu=${JOB_SAFE_2GPU}"
echo "  safeguard_2gpu_a40=${JOB_SAFE_2GPU_A40}"
echo "  safeguard_3gpu=${JOB_SAFE_3GPU}"
echo "  safeguard_llama4_rpc=${JOB_SAFE_LLAMA4_RPC}"

echo ""
echo "Submitting UniEval (dependency: afterok on safeguard arrays)..."
JOB_UNIEVAL="$(sbatch --dependency=afterok:${JOB_SAFE_2GPU}:${JOB_SAFE_2GPU_A40}:${JOB_SAFE_3GPU} slurm_judge_effect_unieval_array.sh | awk '{print $4}')"
echo "  unieval=${JOB_UNIEVAL}"
