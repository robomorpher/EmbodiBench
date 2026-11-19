#!/usr/bin/env bash
set -euo pipefail
config_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cp -- "$config_dir/_config_template.yml" "$config_dir/${1:?Usage: create_task_config.sh CONFIG_NAME}.yml"
