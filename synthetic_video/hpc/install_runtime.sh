#!/bin/sh
# Run inside the image build, shared by Docker and Singularity.
set -eu
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export DEBIAN_FRONTEND=noninteractive
sh /opt/synthetic-video/configure_apt.sh /
test "$(dpkg --print-architecture)" = amd64
apt-get update
apt-get install -y --no-install-recommends \
    ca-certificates python3 python3-pip ffmpeg xvfb xauth vulkan-tools \
    libvulkan1 mesa-vulkan-drivers libgl1 libglu1-mesa libx11-6 libxcursor1 libxrandr2 libxi6 \
    libxinerama1 libxss1 libgtk-3-0 libnss3 libasound2 libpulse0 libgbm1 libgomp1
python3 -m pip --isolated install --no-cache-dir Pillow==12.3.0
mkdir -p /scratch /share/apps /mnt
rm -rf /var/lib/apt/lists/*
