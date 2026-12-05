# Third-party components

| Component | Used for | Licence | Source |
|---|---|---|---|
| YOLOE-11s-seg-pf weights (`yoloe-11s-seg-pf.pt`, and the ONNX we export from it; not in this repository) | Fast-layer segmentation in the sim (`ddc.yoloe.OnnxRuntime`); the S100P runs D-Robotics' compiled `.hbm` of the same model | AGPL-3.0 | Ultralytics, <https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt>, licence <https://github.com/ultralytics/ultralytics/blob/main/LICENSE> |
| Ultralytics YOLOE head code | `scripts/export_yoloe_onnx.py` (`raw_head()` re-implements the prompt-free head's static-export path from `ultralytics/nn/modules/head.py`; the script imports `ultralytics` at export time) | AGPL-3.0 (file marked `SPDX-License-Identifier: AGPL-3.0-only`) | <https://github.com/ultralytics/ultralytics> |
| D-Robotics YOLOE11-seg sample | Pre/post-processing in `src/ddc/yoloe.py` follows `/app/pydev_demo/05_open_instance_seg_sample/01_yoloe11_seg/` on the RDK image | Apache-2.0 | D-Robotics RDK system image |

The ONNX model is not distributed here: `scripts/fetch_yoloe_onnx.sh` prints how to export it from the official weights.
