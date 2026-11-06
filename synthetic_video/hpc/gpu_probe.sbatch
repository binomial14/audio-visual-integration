#!/bin/bash
#SBATCH --job-name=gpu-probe
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=gpu-probe-%j.out

# Same CPU/memory/GPU request as the Unity pilot; no application dependencies.
set -euo pipefail
printf 'BATCH_STARTED job=%s restart=%s\n' "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}"
date -u '+UTC: %Y-%m-%d %H:%M:%S'
hostname
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
echo GPU_PROBE_PASSED
