#!/usr/bin/env bash
# The GR-ConvNet Jacquard depth network as ONNX for ddc.grasp_net (planning's retry grips after a missed grasp).
# Never in git (models/ is ignored). Weights: BSD-3-Clause (skumra/robotic-grasping, in the repository); the Jacquard
# dataset's own terms not checked. See THIRD_PARTY.md and docs/grasp-net.md.
#
#   scripts/fetch_grasp_net_onnx.sh            # print how to export it on a Linux box with PyTorch
#   scripts/fetch_grasp_net_onnx.sh --fetch    # team shortcut: copy our export from the build host (ssh alias dev54)
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${DDC_EXPORT_HOST:-dev54}
DIR=/root/dev/ddc-grasp-net
SUM="2eeb68e914f225b034adcc3ccdda7e846185d9024feaca2769acfb143d149e85  models/jacquard-grconvnet3-d.onnx"  # torch 2.5.1+cpu, opset 17, 2026-12-06

if [[ ${1:-} != --fetch ]]; then
  cat <<'TXT'
On a Linux x86_64 host (not the MBA), in its own directory, with a venv holding torch (cpu) + onnx:
  git clone --depth 1 https://github.com/skumra/robotic-grasping
  T=robotic-grasping/trained-models
  PYTHONPATH=robotic-grasping python export_grasp_net_onnx.py $T/jacquard-d-grconvnet3-drop0-ch32/epoch_50_iou_0.94 jacquard-grconvnet3-d.onnx
Copy jacquard-grconvnet3-d.onnx to models/ here (export_grasp_net_onnx.py is in scripts/).
TXT
  echo "Our export's sha256 (another torch may give other bytes): $SUM"
  exit 0
fi

mkdir -p models
rsync -z --partial "$HOST:$DIR/jacquard-grconvnet3-d.onnx" models/jacquard-grconvnet3-d.onnx
echo "$SUM" | shasum -a 256 -c -
