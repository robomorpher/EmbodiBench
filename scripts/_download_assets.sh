#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../assets"

if [[ -f embodiments.zip ]]; then
    echo "Using the existing embodiments.zip archive."
else
    echo "Downloading RoboTwin embodiment assets ..."
    python3 _download.py
fi

echo "Extracting embodiment assets and configuring their paths ..."
python3 ../scripts/update_embodiment_config_path.py --extract
