#!/bin/bash
#SBATCH --job-name=unity-runtime-setup
#SBATCH --account=csci_ga_2271-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=runtime-setup-%j.out

# Offline setup: verify an included SIF, or convert an included Docker archive.
set -euo pipefail
umask 077
cd -- "${SLURM_SUBMIT_DIR:?Submit from the synthetic_video directory}"
source hpc/common.sh
reject_torch_compute
test -f hpc/check_runtime.sh || { echo 'Submit from synthetic_video/' >&2; exit 1; }
runtime="$(select_container_runtime)"
unset SINGULARITY_FAKEROOT APPTAINER_FAKEROOT
unset SINGULARITY_BIND SINGULARITY_BINDPATH APPTAINER_BIND APPTAINER_BINDPATH
mkdir -p containers/cache
image="$PWD/containers/unity-runtime.sif"
verify_checksum() {
    test -s "$1.sha256" || { echo "Missing checksum: $1.sha256; upload the complete offline bundle." >&2; return 1; }
    (cd -- "$(dirname -- "$1")" && sha256sum --check "$(basename -- "$1").sha256")
}
verify_image() {
    "$runtime" exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD" "$1" sh hpc/check_runtime.sh
}
printf 'Container runtime: %s\n' "$runtime"
"$runtime" --version
if [[ -e "$image" ]]; then
    verify_checksum "$image"
    verify_image "$image"
    echo "RUNTIME_READY: $image (included image passed checksum and dependency checks)"
    exit 0
fi
archive="$PWD/containers/unity-runtime.docker.tar"
test -s "$archive" || { echo 'No prebuilt SIF or Docker archive. Upload the complete offline bundle; setup never installs packages on NYU.' >&2; exit 1; }
verify_checksum "$archive"
build_stage="$(mktemp -d "$PWD/containers/.build-${SLURM_JOB_ID}.XXXXXX")"
trap 'rm -rf -- "$build_stage"' EXIT
mkdir "$build_stage/tmp"
export APPTAINER_TMPDIR="$build_stage/tmp" SINGULARITY_TMPDIR="$build_stage/tmp"
export APPTAINER_CACHEDIR="$PWD/containers/cache" SINGULARITY_CACHEDIR="$PWD/containers/cache"
partial="$build_stage/unity-runtime.sif"
echo 'Importing the locally built image offline; no package installation, PRoot, or fakeroot.'
"$runtime" build "$partial" "docker-archive://$archive"
verify_image "$partial"
(cd -- "$build_stage" && sha256sum unity-runtime.sif > unity-runtime.sif.sha256)
mv -- "$partial.sha256" "$image.sha256"
mv -- "$partial" "$image"
echo "RUNTIME_READY: $image"
