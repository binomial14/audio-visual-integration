#!/bin/bash
# Shared helpers; the caller enables set -euo pipefail.
select_container_runtime() {
    if [[ -n "${HPC_CONTAINER_RUNTIME:-}" ]]; then
        command -v "$HPC_CONTAINER_RUNTIME" || {
            echo "Container runtime unavailable: $HPC_CONTAINER_RUNTIME" >&2
            return 1
        }
        return
    fi
    local candidate
    for candidate in singularity apptainer; do
        if command -v "$candidate" >/dev/null; then
            command -v "$candidate"
            return
        fi
    done
    echo 'Neither singularity nor apptainer is on PATH. Load the course/site container module and retry; see hpc/README.md.' >&2
    return 1
}

reject_torch_compute() {
    local host_name
    host_name="$(hostname -f 2>/dev/null || hostname)"
    if [[ "$host_name" == *torch.hpc.nyu.edu || "${SLURM_CLUSTER_NAME:-}" == *torch* ]]; then
        echo 'This course uses HPC Cloud Bursting. Open https://ood.burst.hpc.nyu.edu/ and submit there; do not run this workload on Torch.' >&2
        return 1
    fi
}
