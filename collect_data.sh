#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: bash collect_data.sh TASK TASK_CONFIG GPU_ID" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="$3"
PYTHONWARNINGS=ignore::UserWarning python -m scripts.collect_data "$1" "$2"
