#!/bin/sh
# Configure only the supplied Ubuntu container root; no network commands here.
set -eu
apt_root="${1:?Pass the container root filesystem explicitly}"
apt_root="${apt_root%/}"
. "$apt_root/etc/os-release"
if [ "${ID:-}" != ubuntu ] || [ "${VERSION_ID:-}" != 22.04 ]; then
    echo 'This runtime requires an Ubuntu 22.04 base.' >&2
    exit 1
fi
keyring=/usr/share/keyrings/ubuntu-archive-keyring.gpg
test -r "$apt_root$keyring" || { echo "Missing Ubuntu archive keyring: $keyring" >&2; exit 1; }
mkdir -p "$apt_root/etc/apt/sources.list.d"
# The site image contains a broken PPA and a xenial repository. Replace sources
# in this build's private rootfs; the shared site image is never modified.
rm -f "$apt_root/etc/apt/sources.list.d/"*.list "$apt_root/etc/apt/sources.list.d/"*.sources
cat > "$apt_root/etc/apt/sources.list" <<'SOURCES'
deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://archive.ubuntu.com/ubuntu jammy main restricted universe multiverse
deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://archive.ubuntu.com/ubuntu jammy-updates main restricted universe multiverse
deb [arch=amd64 signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] http://security.ubuntu.com/ubuntu jammy-security main restricted universe multiverse
SOURCES
rm -rf "$apt_root/var/lib/apt/lists"
mkdir -p "$apt_root/var/lib/apt/lists/partial"
echo 'Configured signed Ubuntu 22.04 repositories only.'
