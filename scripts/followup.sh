#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src
mkdir -p artifacts/runs/followup
/srv/tokop/tokop-h100/.venv/bin/python -u scripts/followup_gpu.py 2>&1 | tee -a artifacts/runs/followup/campaign.log
