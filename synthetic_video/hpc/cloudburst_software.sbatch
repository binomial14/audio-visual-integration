#!/bin/bash
#SBATCH --job-name=unity-cpu-pilot
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=unity-cpu-%j.out

# Same Unity experiment using software Vulkan, with no GPU allocation.
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit using sbatch from synthetic_video/}"
exec bash hpc/cloudburst_pilot.sbatch software
