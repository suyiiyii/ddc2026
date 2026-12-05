#!/usr/bin/env bash
# YOLOE-11s-seg-pf as ONNX for the sim's fast layer (ddc.yoloe.OnnxRuntime), the same model as the S100P's
# yoloe_11s_seg_pf_nashe_640x640_nv12.hbm. Never in git (models/ is ignored). Weights: Ultralytics, AGPL-3.0.
#
#   scripts/fetch_yoloe_onnx.sh            # print how to export it on a Linux box with PyTorch (reproducible route)
#   scripts/fetch_yoloe_onnx.sh --fetch    # team shortcut: copy our export from the build host (ssh alias dev54)
set -euo pipefail
cd "$(dirname "$0")/.."
SHA=bbc11ec5c9a9af8d9f6731c1bb00b2370c1375a36f4ee574abd9be7db7b50145  # 47504276 bytes, exported 2026-12-06
PT_SHA=292bdf157a9ec7315f34b567cb93467c5043cd1889a1cc18abbfdeb88d7a948d  # yoloe-11s-seg-pf.pt (ultralytics/assets v8.3.0)
DST=models/yoloe-11s-seg-pf.onnx
HOST=${DDC_EXPORT_HOST:-dev54}
DIR=/root/dev/ddc-yoloe-export

if [[ ${1:-} != --fetch ]]; then
  cat <<EOF
On a Linux x86_64 host (not the MBA: no PyTorch there), in its own directory:
  python3 -m venv .venv && . .venv/bin/activate
  printf 'torch==2.5.1+cpu\ntorchvision==0.20.1+cpu\n' > constraints.txt   # else pip pulls CUDA torch (GBs)
  pip install ultralytics onnx onnxslim onnxruntime -c constraints.txt \\
      -i https://mirrors.aliyun.com/pypi/simple --extra-index-url https://download.pytorch.org/whl/cpu
  curl -LO https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt   # sha256 $PT_SHA
  python export_yoloe_onnx.py yoloe-11s-seg-pf.pt yoloe-11s-seg-pf.onnx   # scripts/export_yoloe_onnx.py
Copy yoloe-11s-seg-pf.onnx to models/ here (or point DDC_YOLOE_ONNX at it).
(ultralytics 8.4.227, torch 2.5.1+cpu, opset 17 gave sha256 $SHA; a newer toolchain may give other bytes:
 check with scripts/eval_perception.py --scene real instead.)
EOF
  exit 0
fi

mkdir -p models
rsync -z --partial --append-verify "$HOST:$DIR/yoloe-11s-seg-pf.onnx" "$DST"
echo "$SHA  $DST" | shasum -a 256 -c -
