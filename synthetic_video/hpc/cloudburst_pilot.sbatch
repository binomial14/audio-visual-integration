#!/bin/bash
#SBATCH --job-name=unity-cloud-pilot
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=g2-standard-12
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=unity-cloud-%j.out

# Submit from synthetic_video/ in a Cloud Bursting terminal: sbatch hpc/cloudburst_pilot.sbatch
set -euo pipefail
umask 077
render_mode="${1:-nvidia}"
case "$render_mode" in nvidia|software) ;; *) echo 'Unknown render mode.' >&2; exit 1 ;; esac
cd -- "${SLURM_SUBMIT_DIR:?Submit using sbatch from synthetic_video/}"
source hpc/common.sh
reject_torch_compute
test -f scenes.json && test -f generate_unity.py || { echo 'Submit from synthetic_video/' >&2; exit 1; }
runtime="$(select_container_runtime)"
# Use the explicit binds below rather than inheriting the notebook's mounts.
unset SINGULARITY_BIND SINGULARITY_BINDPATH APPTAINER_BIND APPTAINER_BINDPATH
unset SINGULARITY_FAKEROOT APPTAINER_FAKEROOT
image="$PWD/containers/unity-runtime.sif"
player="$PWD/builds/linux/SyntheticVideo.x86_64"
test -s "$image" || { echo "Missing runtime image: $image; run the setup job first." >&2; exit 1; }
test -x "$player" || { echo "Missing Linux worker: $player; transfer the complete build bundle." >&2; exit 1; }
# SLURM_RESTART_COUNT increases when the scheduler requeues this job. Each launch
# gets a new attempt directory, preserving partial files on persistent scratch.
run_root="$PWD/runs/cloudburst-${SLURM_JOB_ID}"
mkdir -p -- "$run_root" "$PWD/containers/cache"
attempt="$(mktemp -d "$run_root/attempt-${SLURM_RESTART_COUNT:-0}-XXXXXX")"
output="$attempt/output"
diagnostics="$attempt/diagnostics"
mkdir -- "$diagnostics"
# Keep runtime caches off the nearly-full home directory as well.
job_tmp="$(mktemp -d "$attempt/.runtime-XXXXXX")"
trap 'rm -rf -- "$job_tmp"' EXIT
export APPTAINER_TMPDIR="$job_tmp"
export SINGULARITY_TMPDIR="$job_tmp"
export APPTAINER_CACHEDIR="$PWD/containers/cache"
export SINGULARITY_CACHEDIR="$PWD/containers/cache"
printf 'Cloud Bursting job %s, restart %s, node %s\n' "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}" "$(hostname)"
printf 'Container runtime: %s\nOutput: %s\n' "$runtime" "$output"
printf 'Rendering mode: %s\n' "$render_mode" | tee "$diagnostics/render-mode.txt"

container=("$runtime" exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD")
if [[ "$render_mode" == nvidia ]]; then
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv | tee "$diagnostics/nvidia-smi.csv"
    container+=(--nv)
    for icd in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do
        if [[ -f "$icd" ]]; then
            container+=(--bind "$icd:/etc/vulkan/icd.d/nvidia_icd.json:ro")
            container+=(--env VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json)
            break
        fi
    done
else
    echo 'Software Vulkan uses node CPUs. Any allocated GPU remains unused.'
fi
"${container[@]}" "$image" bash hpc/run_worker.sh "$player" "$output" "$diagnostics" "$job_tmp" "$render_mode"
# Publish this pointer only after all rendering and acceptance checks pass.
printf '%s\n' "$output" > "$run_root/.latest-success-${SLURM_JOB_ID}.tmp"
mv -- "$run_root/.latest-success-${SLURM_JOB_ID}.tmp" "$run_root/latest-success.txt"
echo "SUCCESS: $output/preview.html"
