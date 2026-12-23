#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
if [ ! -x .venv/bin/python ]; then
    printf '%s\n' 'Create a Python environment with Pillow first; see README_Unity.md.' >&2
    exit 1
fi
exec .venv/bin/python generate_unity.py "$@"
