#!/bin/bash
#SBATCH --job-name=unity-a100-cpu
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=unity-a100-cpu-%j.out

# Explicit experiment: Unity renders on CPUs; the A100 is not used for graphics.
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit using sbatch from synthetic_video/}"
# Run the shared body inside this allocation; its #SBATCH comments are ignored by bash.
exec bash hpc/cloudburst_pilot.sbatch software
