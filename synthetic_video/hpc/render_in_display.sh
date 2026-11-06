#!/bin/bash
set -euo pipefail
player="${1:?worker executable}"
output="${2:?output directory}"
diagnostics="${3:?diagnostics directory}"
render_mode="${4:-nvidia}"
case "$render_mode" in
    nvidia) graphics=(--require-hardware-gpu); timeout=600 ;;
    software) graphics=(--graphics-device-index 0); timeout=900 ;;
    *) echo 'Unknown render mode.' >&2; exit 1 ;;
esac
vulkaninfo --summary > "$diagnostics/vulkan-summary.txt" 2>&1 || {
    cat "$diagnostics/vulkan-summary.txt" >&2
    echo "Vulkan initialization failed in $render_mode mode; see hpc/README.md." >&2
    exit 1
}
python3 hpc/check_vulkan.py "$diagnostics/vulkan-summary.txt" --mode "$render_mode"
python3 generate_unity.py --player "$player" --output "$output" \
    --graphics-api vulkan "${graphics[@]}" --fresh-output --timeout "$timeout"
python3 hpc/check_pilot.py "$output" --mode "$render_mode"
