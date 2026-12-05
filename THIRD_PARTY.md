This repository is licensed under the GNU Affero General Public License v3.0 only (`LICENSE`). The components below keep their own licences.

# Third-party components

| Component | Used for | Licence | Source |
|---|---|---|---|
| YOLOE-11s-seg-pf weights (`yoloe-11s-seg-pf.pt`, and the ONNX we export from it; not in this repository) | Fast-layer segmentation in the sim (`ddc.yoloe.OnnxRuntime`); the S100P runs D-Robotics' compiled `.hbm` of the same model | AGPL-3.0 | Ultralytics, <https://github.com/ultralytics/assets/releases/download/v8.3.0/yoloe-11s-seg-pf.pt>, licence <https://github.com/ultralytics/ultralytics/blob/main/LICENSE> |
| Ultralytics YOLOE head code | `scripts/export_yoloe_onnx.py` (`raw_head()` re-implements the prompt-free head's static-export path from `ultralytics/nn/modules/head.py`; the script imports `ultralytics` at export time) | AGPL-3.0 (file marked `SPDX-License-Identifier: AGPL-3.0-only`) | <https://github.com/ultralytics/ultralytics> |
| D-Robotics YOLOE11-seg sample | Pre/post-processing in `src/ddc/yoloe.py` follows `/app/pydev_demo/05_open_instance_seg_sample/01_yoloe11_seg/` on the RDK image | Apache-2.0 | D-Robotics RDK system image |
| alldayrec server (`vendor/alldayrec/`, hard fork) | Speech / memory services | MIT | <https://github.com/suyiiyii/alldayrec>, see `vendor/alldayrec/LICENSE` and `VENDORED.md` |
| Real-object meshes and textures (`assets/sim/real/*`) | Sim scenes `--scene real` / `clutter` | CC BY 4.0 (each object's `SOURCE.md` names the author, source and changes) | YCB / Google Scanned Objects / Sketchfab, per `SOURCE.md` |
| Grasp-Anything GR-ConvNet weights (`model_grasp_anything` from `ICRA_2024_weights.zip`, and the ONNX we export; not in this repository) | Network grip candidates in planning (`ddc.grasp_net`) | Not stated for the weights; the code repository is MIT (the weights are linked from its README) | Vuong et al., ICRA 2024, <https://github.com/andvg3/Grasp-Anything> |
| GR-ConvNet Jacquard weights (`jacquard-d` / `jacquard-rgbd-grconvnet3`, and the ONNX we export; not in this repository) | Same, depth / RGB-D variants compared in `scripts/grasp_net_eval.py` | BSD-3-Clause | Kumra et al., IROS 2020, <https://github.com/skumra/robotic-grasping> |

The grasp networks' training datasets (Grasp-Anything, Jacquard) have their own terms of use; not checked.

The ONNX models are not distributed here: `scripts/fetch_yoloe_onnx.sh` and `scripts/fetch_grasp_net_onnx.sh` print how to export them from the official weights.
