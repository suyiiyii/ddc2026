This repository is licensed under the GNU Affero General Public License v3.0 only (`LICENSE`). The components below keep their own licences.

# Third-party components

| Component | Used for | Licence | Source |
|---|---|---|---|
| YOLOE-11s-seg-pf weights (`yoloe-11s-seg-pf.pt`, and the ONNX we export from it; not in this repository) | Fast-layer segmentation in the sim (`ddc.yoloe.OnnxRuntime`); the S100P runs D-Robotics' compiled `.hbm` of the same model | AGPL-3.0 | Ultralytics, <https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt>, licence <https://github.com/ultralytics/ultralytics/blob/main/LICENSE> |
| Ultralytics YOLOE head code | `scripts/export_yoloe_onnx.py` (`raw_head()` re-implements the prompt-free head's static-export path from `ultralytics/nn/modules/head.py`; the script imports `ultralytics` at export time) | AGPL-3.0 (file marked `SPDX-License-Identifier: AGPL-3.0-only`) | <https://github.com/ultralytics/ultralytics> |
| D-Robotics YOLOE11-seg sample | Pre/post-processing in `src/ddc/yoloe.py` follows `/app/pydev_demo/05_open_instance_seg_sample/01_yoloe11_seg/` on the RDK image | Apache-2.0 | D-Robotics RDK system image |
| alldayrec server (`vendor/alldayrec/`, hard fork) | Speech / memory services | MIT | <https://github.com/suyiiyii/alldayrec>, see `vendor/alldayrec/LICENSE` and `VENDORED.md` |
| Real-object meshes and textures (`assets/sim/real/*`) | Sim scenes `--scene real` / `clutter` | CC BY 4.0 (each object's `SOURCE.md` names the author, source and changes) | YCB / Google Scanned Objects / Sketchfab, per `SOURCE.md` |
| GR-ConvNet Jacquard depth weights (`trained-models/jacquard-d-grconvnet3-drop0-ch32/epoch_50_iou_0.94`, and the ONNX we export, `models/jacquard-grconvnet3-d.onnx`; not in this repository) | Opt-in retry grips after a missed grasp (`DDC_GRASP_NET`, `ddc.grasp_net`, `Agent.pick`; off by default, sim only so far) | BSD-3-Clause (the robotic-grasping repository, which contains the weights) | Kumra et al., IROS 2020, <https://github.com/skumra/robotic-grasping> |

The Jacquard dataset the grasp network was trained on has its own terms of use; not checked. (Grasp-Anything's weights, compared in `docs/grasp-net.md`, are not used: their licence is not stated.)

The ONNX models are not distributed here: `scripts/fetch_yoloe_onnx.sh` and `scripts/fetch_grasp_net_onnx.sh` print how to export them from the official weights.
