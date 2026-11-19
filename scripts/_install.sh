#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
prefix=${CONDA_PREFIX:-}
if [[ ${prefix##*/} != EmbodiBench ]]; then
    echo "Activate the EmbodiBench Conda environment before installing." >&2
    echo "For a new environment, follow the Conda setup commands in the EmbodiBench README." >&2
    echo "Then run: conda activate EmbodiBench" >&2
    exit 1
fi
echo "Checking the active EmbodiBench Python environment ..."
python - "$prefix" <<'PY'
from pathlib import Path
import sys

if Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve() or sys.version_info[:2] != (3, 10):
    raise SystemExit("Expected Python 3.10 from the active EmbodiBench Conda environment.")
PY

# The benchmark and MorphGen import the MotionGen API from the cuRobo 0.7 series.
curobo_dir="$root/EmbodiBench/curobo"
curobo_tag=v0.7.8
curobo_commit=d64c4b005459db10c5dd867d8b30a87d5bda9bdb
if [[ ! -e "$curobo_dir" ]]; then
    echo "Cloning cuRobo $curobo_tag ..."
    git clone --branch "$curobo_tag" --depth 1 https://github.com/NVlabs/curobo.git "$curobo_dir"
fi
echo "Checking the cuRobo $curobo_tag checkout ..."
if [[ ! -e "$curobo_dir/.git" ]] || [[ $(git -C "$curobo_dir" rev-parse HEAD) != "$curobo_commit" ]]; then
    echo "Expected cuRobo $curobo_tag in $curobo_dir. Move that checkout aside or select the required tag, then rerun." >&2
    exit 1
fi

echo "Installing native build tools in the active environment ..."
python -m pip install "setuptools==69.5.1" "setuptools-scm==8.3.1" wheel ninja
echo "Installing simulator and policy-client dependencies ..."
python -m pip install -r "$root/scripts/requirements.txt"
echo "Building PyTorch3D against the installed PyTorch ..."
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
echo "Building cuRobo $curobo_tag against the installed PyTorch ..."
python -m pip install --no-build-isolation -e "$curobo_dir"

echo "Configuring the SAPIEN URDF loader and MPLib planner ..."
python - <<'PY'
from importlib.metadata import distribution

def patch(package, relative_path, old, new):
    path = distribution(package).locate_file(relative_path)
    source = path.read_text(encoding="utf-8")
    if new in source:
        return
    if source.count(old) != 1:
        raise SystemExit(f"Could not find the expected source in {path}. Check the installed {package} version.")
    path.write_text(source.replace(old, new), encoding="utf-8")

for filename in ("urdf_file", "srdf_file"):
    patch("sapien", "sapien/wrapper/urdf_loader.py",
          f'open({filename}, "r") as f:', f'open({filename}, "r", encoding="utf-8") as f:')
patch("mplib", "mplib/planner.py",
      "if np.linalg.norm(delta_twist) < 1e-4 or collide or not within_joint_limit:",
      "if np.linalg.norm(delta_twist) < 1e-4 or not within_joint_limit:")
PY

echo "Download robot assets with bash scripts/_download_assets.sh."
echo "Install your XPolicyLab policy in its own Python environment using the policy README."
