#!/bin/bash
set -euo pipefail

CURRENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EMBODIBENCH_ROOT="$(cd "${CURRENT_DIR}/.." && pwd)"
PYTHON_BIN="${EMBODIBENCH_PYTHON:-python}"

cd "${EMBODIBENCH_ROOT}"

if [[ "${1:-}" == "serve" || "${1:-}" == "multitask" ]]; then
    echo "[EmbodiBench] server pools and multitask scheduling use RoboTwin/scripts/eval_policy.sh" >&2
    exit 2
fi

EVAL_ARGS=()
if [[ -n "${ROBOTWIN_EVAL_ARGS_FILE:-}" ]]; then
    if [[ ! -f "${ROBOTWIN_EVAL_ARGS_FILE}" ]]; then
        echo "[EmbodiBench][ERROR] Eval args file does not exist: ${ROBOTWIN_EVAL_ARGS_FILE}" >&2
        exit 1
    fi
    mapfile -t EVAL_ARGS < "${ROBOTWIN_EVAL_ARGS_FILE}"
fi

PYTHONWARNINGS=ignore::UserWarning \
exec "${PYTHON_BIN}" -u "${EMBODIBENCH_ROOT}/scripts/eval_policy_xpolicylab.py" "$@" "${EVAL_ARGS[@]}"
