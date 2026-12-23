#!/bin/bash
# Executed inside the dependency container on the allocated node.
set -euo pipefail
player="${1:?worker executable}"
output="${2:?output directory}"
diagnostics="${3:?diagnostics directory}"
work_tmp="${4:?runtime scratch directory}"
render_mode="${5:-nvidia}"
case "$render_mode" in nvidia|software) ;; *) echo 'Unknown render mode.' >&2; exit 1 ;; esac
export TMPDIR="$work_tmp"
export XDG_RUNTIME_DIR="$work_tmp/xdg"
export XDG_CACHE_HOME="$work_tmp/cache"
export XDG_CONFIG_HOME="$work_tmp/config"
export __GL_SHADER_DISK_CACHE_PATH="$work_tmp/nvidia-cache"
mkdir -p -- "$XDG_RUNTIME_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$__GL_SHADER_DISK_CACHE_PATH"
chmod 700 "$XDG_RUNTIME_DIR"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export ALSA_CONFIG_PATH=/dev/null
if [[ "$render_mode" == software ]]; then
    icd=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
    [[ -s "$icd" ]] || { echo "Missing software Vulkan driver: $icd" >&2; exit 1; }
    export VK_ICD_FILENAMES="$icd" VK_DRIVER_FILES="$icd"
    export LP_NUM_THREADS="$OMP_NUM_THREADS" LIBGL_ALWAYS_SOFTWARE=1
fi
ldd "$player" "$(dirname -- "$player")/UnityPlayer.so" > "$diagnostics/worker-ldd.txt" 2>&1
if grep -q 'not found' "$diagnostics/worker-ldd.txt"; then
    cat "$diagnostics/worker-ldd.txt" >&2
    exit 1
fi
python3 -c 'import PIL; print("Pillow", PIL.__version__)'
python3 generate_unity.py --validate-only
# Xvfb supplies X11. The selected Vulkan renderer is checked separately.
exec xvfb-run --auto-servernum --server-args='-screen 0 640x360x24 -nolisten tcp' \
    bash hpc/render_in_display.sh "$player" "$output" "$diagnostics" "$render_mode"
