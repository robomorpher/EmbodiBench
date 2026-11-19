#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 7 ]]; then
    echo "Usage: bash gen_pipeline.sh PROJECT COUNT MIN_JOINTS MAX_JOINTS WORKERS PAIR_COUNT GPU_ID" >&2
    exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")"
project_name=$1
if [[ ! $project_name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Use letters, numbers, hyphens or underscores for the project name." >&2
    exit 2
fi
if [[ -e "MorphGen/embodiments/$project_name" ]]; then
    echo "MorphGen/embodiments/$project_name already exists. Choose a new project name." >&2
    exit 2
fi
(
    cd MorphGen
    bash scripts/generate.sh "$2" "$3" "$4" "$5" "$project_name"
    bash scripts/run_augment.sh "$project_name" "$7"
)
python scripts/get_embodiment_group.py "$project_name" "$6"
