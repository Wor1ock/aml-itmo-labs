#!/bin/sh
# In-container entry point. The Docker image already uses this CLI.
set -eu
CONFIG="${CONFIG:-configs/cpu.yaml}"
exec python -m mel_diffusion.cli all --config "$CONFIG" "$@"
