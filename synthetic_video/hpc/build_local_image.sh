#!/bin/bash
# Build/test one immutable amd64 image locally, then export it for Singularity.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
docker_executable="${DOCKER_CLI:-$(command -v docker || true)}"
if [[ -z "$docker_executable" && -x /Applications/Docker.app/Contents/Resources/bin/docker ]]; then
    docker_executable=/Applications/Docker.app/Contents/Resources/bin/docker
fi
[[ -n "$docker_executable" ]] || { echo 'Install/start Docker Desktop first; see hpc/LOCAL_IMAGE.md.' >&2; exit 1; }
docker_command=("$docker_executable")
smoke=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --context) docker_command+=(--context "${2:?Docker context name}"); shift 2 ;;
        --smoke) smoke=true; shift ;;
        *) echo 'Usage: bash hpc/build_local_image.sh [--context NAME] [--smoke]' >&2; exit 1 ;;
    esac
done
command -v python3 >/dev/null
"${docker_command[@]}" info >/dev/null
tag=synthetic-video-runtime:pilot-amd64
"${docker_command[@]}" build --platform linux/amd64 --file hpc/Dockerfile --tag "$tag" .
image_id="$("${docker_command[@]}" image inspect --format '{{.Id}}' "$tag")"
target="$("${docker_command[@]}" image inspect --format '{{.Os}}/{{.Architecture}}' "$image_id")"
[[ "$target" == linux/amd64 ]] || { echo "Wrong image platform: $target" >&2; exit 1; }
"${docker_command[@]}" run --rm --platform linux/amd64 "$image_id" sh /opt/synthetic-video/check_runtime.sh
mkdir -p containers
if [[ "$smoke" == true ]]; then
    smoke_output="runs/local-linux-smoke-$(date -u +%Y%m%dT%H%M%SZ)"
    "${docker_command[@]}" run --rm --platform linux/amd64 --mount "type=bind,source=$PWD,target=/work" \
        --env QEMU_CPU=Nehalem --workdir /work "$image_id" bash hpc/local_linux_smoke.sh "/work/$smoke_output"
fi
partial="$(mktemp "$PWD/containers/.docker-export-XXXXXX")"
trap 'rm -f -- "$partial"' EXIT
"${docker_command[@]}" save --output "$partial" "$image_id"
mv -- "$partial" containers/unity-runtime.docker.tar
python3 - "$image_id" "$smoke" <<'PY'
from pathlib import Path
import datetime, hashlib, json, sys
archive=Path('containers/unity-runtime.docker.tar')
digest=hashlib.sha256()
with archive.open('rb') as stream:
    for block in iter(lambda: stream.read(1024*1024), b''):
        digest.update(block)
checksum=digest.hexdigest()
archive.with_name(archive.name+'.sha256').write_text(f'{checksum}  {archive.name}\n')
record={'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'image_id':sys.argv[1], 'platform':'linux/amd64', 'dependency_check_passed':True,
        'software_vulkan_smoke_passed':sys.argv[2]=='true', 'nvidia_gpu_tested':False,
        'archive_sha256':checksum}
Path('containers/local-image-validation.json').write_text(json.dumps(record,indent=2)+'\n')
print('LOCAL_IMAGE_VALIDATED_AND_EXPORTED:', archive.resolve())
PY
echo 'Upload the tar and its .sha256 into the remote project containers/ directory, then submit CPU setup to import it.'
