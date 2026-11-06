#!/bin/bash
# Inside the local amd64 container: software Vulkan smoke test, not NVIDIA validation.
set -euo pipefail
output="${1:?fresh output directory under the mounted project}"
work_tmp="$(mktemp -d /tmp/unity-local-XXXXXX)"
display_pid=''
cleanup() {
    if [[ -n "$display_pid" ]]; then kill "$display_pid" 2>/dev/null || true; wait "$display_pid" 2>/dev/null || true; fi
    rm -rf -- "$work_tmp"
}
trap cleanup EXIT
export XDG_RUNTIME_DIR="$work_tmp/xdg" XDG_CACHE_HOME="$work_tmp/cache" XDG_CONFIG_HOME="$work_tmp/config"
mkdir -p "$XDG_RUNTIME_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$output/diagnostics"
chmod 700 "$XDG_RUNTIME_DIR"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ALSA_CONFIG_PATH=/dev/null
for icd in /usr/share/vulkan/icd.d/lvp_icd*.json; do
    if [[ -f "$icd" ]]; then export VK_ICD_FILENAMES="$icd"; break; fi
done
ldd builds/linux/SyntheticVideo.x86_64 builds/linux/UnityPlayer.so > "$output/diagnostics/ldd.txt" 2>&1
if grep -q 'not found' "$output/diagnostics/ldd.txt"; then cat "$output/diagnostics/ldd.txt"; exit 1; fi
# xvfb-run's SIGUSR1 readiness handshake can hang under user-mode QEMU.
# Xvfb's displayfd protocol gives us an explicit, bounded readiness check.
Xvfb -displayfd 3 -screen 0 640x360x24 -nolisten tcp 3> "$work_tmp/display" > "$output/diagnostics/xvfb.txt" 2>&1 &
display_pid=$!
for ((attempt=0; attempt<100; attempt++)); do
    [[ -s "$work_tmp/display" ]] && break
    kill -0 "$display_pid" 2>/dev/null || { cat "$output/diagnostics/xvfb.txt"; exit 1; }
    sleep .1
done
[[ -s "$work_tmp/display" ]] || { echo 'Xvfb did not become ready.' >&2; exit 1; }
export DISPLAY=":$(cat "$work_tmp/display")"
vulkaninfo --summary > "$output/diagnostics/vulkan.txt" 2>&1
python3 generate_unity.py --player builds/linux/SyntheticVideo.x86_64 --output "$output/output" \
    --graphics-api vulkan --graphics-device-index 0 --fresh-output --only 01_ball_move --timeout 900
echo 'LOCAL_LINUX_SMOKE_PASSED: one five-second clip; software Vulkan; NVIDIA/Slurm remain untested.'
