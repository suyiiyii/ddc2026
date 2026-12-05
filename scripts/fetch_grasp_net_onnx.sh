#!/usr/bin/env bash
# GR-ConvNet grasp networks as ONNX for ddc.grasp_net (planning's network grip candidates). Never in git
# (models/ is ignored). Grasp-Anything weights: MIT (andvg3/Grasp-Anything); Jacquard weights: BSD-3-Clause
# (skumra/robotic-grasping). See THIRD_PARTY.md.
#
#   scripts/fetch_grasp_net_onnx.sh            # print how to export them on a Linux box with PyTorch
#   scripts/fetch_grasp_net_onnx.sh --fetch    # team shortcut: copy our exports from the build host (ssh alias dev54)
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${DDC_EXPORT_HOST:-dev54}
DIR=/root/dev/ddc-grasp-net
# exported 2026-12-06 with torch 2.5.1+cpu, opset 17
SUMS="feb3d7b0cf6c1379f67c866b2c1576042b6b73d37793eca97962127c6fdfefac  models/ga-grconvnet3-rgb.onnx
2eeb68e914f225b034adcc3ccdda7e846185d9024feaca2769acfb143d149e85  models/jacquard-grconvnet3-d.onnx
5f8f5ad11ff16ae8189426366f402cebf7d823a0f415806143532240ac3a3b0d  models/jacquard-grconvnet3-rgbd.onnx"

if [[ ${1:-} != --fetch ]]; then
  cat <<'TXT'
On a Linux x86_64 host (not the MBA), in its own directory, with a venv holding torch (cpu) + onnx:
  git clone --depth 1 https://github.com/andvg3/Grasp-Anything
  git clone --depth 1 https://github.com/skumra/robotic-grasping
  # Grasp-Anything README "Pretrained weights": Google Drive file 1OXVFXqv0rgxiVLz89tnSj0Xb-20ZJ4fH
  curl -L -o ICRA_2024_weights.zip \
    'https://drive.usercontent.google.com/download?id=1OXVFXqv0rgxiVLz89tnSj0Xb-20ZJ4fH&export=download&confirm=t'
  # sha256 7d4a6a10c04c003a573a3e4c836c8a069f2e66c98995859149d4e397a7ba2831 (35357644 bytes)
  unzip ICRA_2024_weights.zip -d w
  T=robotic-grasping/trained-models
  PYTHONPATH=Grasp-Anything python export_grasp_net_onnx.py w/ICRA_2024_weights/model_grasp_anything ga-grconvnet3-rgb.onnx
  PYTHONPATH=robotic-grasping python export_grasp_net_onnx.py $T/jacquard-d-grconvnet3-drop0-ch32/epoch_50_iou_0.94 jacquard-grconvnet3-d.onnx
  PYTHONPATH=robotic-grasping python export_grasp_net_onnx.py $T/jacquard-rgbd-grconvnet3-drop0-ch32/epoch_48_iou_0.93 jacquard-grconvnet3-rgbd.onnx
Copy the .onnx files to models/ here (export_grasp_net_onnx.py is in scripts/).
TXT
  echo "Our exports' sha256 (another torch may give other bytes):"; echo "$SUMS"
  exit 0
fi

mkdir -p models
for f in ga-grconvnet3-rgb jacquard-grconvnet3-d jacquard-grconvnet3-rgbd; do
  rsync -z --partial "$HOST:$DIR/$f.onnx" "models/$f.onnx"
done
echo "$SUMS" | shasum -a 256 -c -
