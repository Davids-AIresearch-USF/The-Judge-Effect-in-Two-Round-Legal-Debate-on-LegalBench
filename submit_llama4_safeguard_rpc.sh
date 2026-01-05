#!/bin/bash
set -euo pipefail

cd /home/d/daj3/for_nov_19_meeting_gptoss

RPC_DIR="${MAD_RPC_DIR:-/storage3-ciber/daj3/gaivi-llm/rpc_queue/lb_je_safeguard_llama4_shared}"
mkdir -p "${RPC_DIR}"

echo "Submitting Llama-4 + gpt-oss RPC workers + clients"
echo "  RPC_DIR=${RPC_DIR}"
echo "  Results: /storage3-ciber/daj3/legalbench_judge_effect_runs/safeguard/llama4/"

JOB_LLAMA="$(sbatch --export=ALL,MAD_RPC_DIR=${RPC_DIR} run_gaivi_worker_llama4_rpc_a1001.sh | awk '{print $4}')"
JOB_JUDGE="$(sbatch --export=ALL,MAD_RPC_DIR=${RPC_DIR} run_gaivi_worker_gptoss_rpc_a1001.sh | awk '{print $4}')"

# Start clients after workers have started. The client script itself waits for ready.json.
JOB_CLIENTS="$(sbatch --dependency=after:${JOB_LLAMA}:${JOB_JUDGE} --export=ALL,MAD_RPC_DIR=${RPC_DIR} slurm_judge_effect_safeguard_llama4_rpc_clients.sh | awk '{print $4}')"

echo ""
echo "Submitted:"
echo "  llama_worker=${JOB_LLAMA}"
echo "  judge_worker=${JOB_JUDGE}"
echo "  clients=${JOB_CLIENTS}"
