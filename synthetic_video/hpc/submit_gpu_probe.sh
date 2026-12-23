#!/bin/bash
# Submit one independent job from a Jupyter terminal, preserving its environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
command -v sbatch >/dev/null || { echo 'Run this on NYU Cloud Bursting, not on your Mac.' >&2; exit 1; }
# A notebook is itself a Slurm allocation. Clear inherited scheduler options
# only in this helper process, so they cannot change the new job request.
for probe_variable in $(compgen -v); do
    case "$probe_variable" in
        SBATCH_*|SLURM_*|SRUN_*|CUDA_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL) unset "$probe_variable" ;;
    esac
done
probe_job="$(sbatch --parsable --chdir="$PWD" gpu_probe.sbatch)"
probe_job="${probe_job%%;*}"
[[ "$probe_job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $probe_job" >&2; exit 1; }
echo "GPU probe job: $probe_job"
echo "Log: $PWD/gpu-probe-$probe_job.out"
echo "Status: sacct -j $probe_job --format=JobID,State%60,ExitCode,Elapsed,Timelimit"
echo "Read log: tail -n 40 $PWD/gpu-probe-$probe_job.out"
