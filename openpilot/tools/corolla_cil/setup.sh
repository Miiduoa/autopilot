#!/usr/bin/env bash
# Everything the camera-in-the-loop simulation needs on top of a normal checkout of this repo, on a PC (x86_64 Linux).
# Safe to run again: every step skips what is already there. Needs about 1 GB of disk and 10 minutes.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
[ -d .venv ] || { echo "no .venv here. Run 'uv sync --frozen --all-extras' first (after 'git submodule update --init')"; exit 1; }
source .venv/bin/activate

# 1. the 3D world. comma's fork of MetaDrive is the one that runs on this Python, but it ships without most 3D models
uv pip install "metadrive-simulator @ git+https://github.com/commaai/metadrive.git@minimal"
ASSETS="$(python -c 'import os, metadrive; print(os.path.dirname(metadrive.__file__))')/assets"
if [ ! -d "$ASSETS/models/pedestrian" ]; then
  TMP="$(mktemp -d)"
  curl -fL --retry 3 -o "$TMP/assets.zip" https://github.com/metadriverse/metadrive/releases/download/MetaDrive-0.4.2.3/assets.zip
  unzip -q "$TMP/assets.zip" -d "$TMP"
  cp -rn "$TMP/assets/." "$ASSETS/"     # adds people, cars, bicycles and cones, keeps the files that are already there
  rm -rf "$TMP"
fi

# 2. the driving model that ships on the device, compiled for this machine
git lfs pull --include "openpilot/selfdrive/modeld/models/driving_supercombo.onnx"
scons -j"$(nproc)" --minimal openpilot/common openpilot/cereal msgq_repo openpilot/selfdrive/controls/lib/longitudinal_mpc_lib
scons -j"$(nproc)" openpilot/selfdrive/modeld/models/driving_tinygrad.pkl \
                   openpilot/selfdrive/modeld/models/driving_warp_1928x1208_tinygrad.pkl \
                   openpilot/selfdrive/modeld/models/driving_warp_1344x760_tinygrad.pkl

# 3. a screen to draw on, when the machine has none
command -v xvfb-run > /dev/null || echo "no xvfb-run found. Without a display, install it: sudo apt-get install -y xvfb"

echo "ready: python openpilot/tools/corolla_cil/run.py --list"
