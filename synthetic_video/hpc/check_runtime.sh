#!/bin/sh
# Dependency checks only; this does not claim NVIDIA GPU support.
set -eu
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
python3 -c 'import PIL; assert PIL.__version__ == "12.3.0"; print("Pillow", PIL.__version__)'
ffmpeg -version
ffprobe -version
ffmpeg -hide_banner -encoders | grep -q '[[:space:]]libx264[[:space:]]'
command -v xvfb-run
command -v vulkaninfo
echo RUNTIME_DEPENDENCIES_PASSED
