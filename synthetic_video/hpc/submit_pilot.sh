#!/bin/bash
# Submit exactly one job. Run setup first, then render after setup succeeds.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source hpc/common.sh
reject_torch_compute
case "${1:-}" in
    setup) script=hpc/build_runtime.sbatch; label='CPU setup'; log=runtime-setup ;;
    render) script=hpc/cloudburst_pilot.sbatch; label='GPU pilot'; log=unity-cloud ;;
    render-cpu) script=hpc/cloudburst_software.sbatch; label='CPU software pilot'; log=unity-cpu ;;
    render-a100-cpu) script=hpc/cloudburst_a100_software.sbatch; label='A100 node CPU software pilot'; log=unity-a100-cpu ;;
    *) echo 'Usage: bash hpc/submit_pilot.sh setup|render|render-cpu|render-a100-cpu' >&2; exit 1 ;;
esac
[[ $# == 1 ]] || { echo 'Supply exactly one mode; course settings are already configured.' >&2; exit 1; }
command -v sbatch >/dev/null || { echo 'Run this script in the Cloud Bursting terminal, not on your Mac.' >&2; exit 1; }
test -x builds/linux/SyntheticVideo.x86_64 || { echo 'Transfer the Linux build first; see hpc/README.md.' >&2; exit 1; }
if [[ "$1" != setup && ! -s containers/unity-runtime.sif ]]; then
    echo 'No completed runtime image. Submit setup and wait for COMPLETED / 0:0 before rendering.' >&2
    exit 1
fi
# A Jupyter terminal can itself belong to a Slurm job. Its SBATCH_* settings
# must not override these job files, and its allocation/GPU mask is not ours.
# This changes only this helper's environment, not the user's terminal.
for variable in $(compgen -v); do
    case "$variable" in
        SBATCH_*|SLURM_*|SRUN_*|CUDA_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL) unset "$variable" ;;
    esac
done
job="$(sbatch --parsable --chdir="$PWD" "$script")"
job="${job%%;*}"
[[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 1; }
echo "$label job: $job"
echo "Monitor: squeue -j $job"
echo "Status: sacct -j $job --format=JobID,JobName,State,ExitCode,Elapsed"
echo "Log: $PWD/$log-$job.out"
if [[ "$1" == setup ]]; then
    echo 'Wait for COMPLETED / 0:0 and RUNTIME_READY in the log, then run: bash hpc/submit_pilot.sh render-cpu'
else
    echo "Result pointer after success: $PWD/runs/cloudburst-$job/latest-success.txt"
fi
