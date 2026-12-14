#!/usr/bin/env bash
# Run from the unpacked private bundle or a prepared checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export MPLBACKEND=Agg
root=artifacts/runs/full
mkdir -p "$root"
uv run --locked --no-dev python -u -m tokop.cli campaign "$@" 2>&1 | tee -a "$root/campaign.log"
