"""Prompt-free YOLOE-11s-seg on the RDK S100P BPU, and the YOLOE + vision-LLM hybrid ("scheme C").

``YoloeDetector`` finds objects with boxes and instance masks and names them from a fixed English
vocabulary of 4585 words. It cannot read free-form Chinese requests, so a query only keeps
detections whose name contains a word of the query (English words, or the Chinese words in
``ZH_WORDS``). ``HybridDetector`` lets a vision LLM pick (and name) the matching objects from a
numbered overlay of YOLOE's detections, keeping YOLOE's masks for depth localisation.

Pre/post-processing follows D-Robotics' sample (Apache-2.0)
``/app/pydev_demo/05_open_instance_seg_sample/01_yoloe11_seg/yoloe11_seg.py`` and
``/app/pydev_demo/utils/``, rewritten to dequantize only the anchors that pass the score threshold
and to return full-frame masks. ``hbm_runtime`` exists only on the board and is imported lazily.

Off the board (the MuJoCo sim on a laptop) the same network runs as ONNX on onnxruntime
(``OnnxRuntime``): exported from the same Ultralytics ``yoloe-11s-seg-pf.pt`` with the board's output
layout and NV12 input, so everything after ``run()`` is shared. Get it with ``scripts/fetch_yoloe_onnx.sh``.
Weights: Ultralytics YOLOE, AGPL-3.0.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .perception import SCAN_QUERY, Detection

MODEL_PATH = "/opt/hobot/model/s100/basic/yoloe_11s_seg_pf_nashe_640x640_nv12.hbm"
LABELS_PATH = "/app/res/labels/coco_extended.names"
ONNX_PATH = Path(os.environ.get("DDC_YOLOE_ONNX", Path(__file__).resolve().parents[2] / "models" / "yoloe-11s-seg-pf.onnx"))
_STRIDES = (8, 16, 32)
_REG = 16  # DFL bins per box side
_MASK_THRESH = 0.5  # on the raw prototype combination, as in the D-Robotics sample

# Chinese object words -> vocabulary words. Longest key wins ("笔记本电脑" is a laptop, not a notebook).
# shortcut: a hand-picked list of workbench objects; the hybrid detector covers everything else
ZH_WORDS = {
    "笔记本电脑": ("laptop",), "电脑": ("laptop", "computer"), "笔记本": ("notebook",), "杯": ("cup", "mug"),
    "鼠标": ("mouse",), "键盘": ("keyboard",), "瓶": ("bottle",), "剪刀": ("scissors",),
    "螺丝刀": ("screwdriver",), "钳": ("pliers",), "扳手": ("wrench",), "锤": ("hammer",),
    "胶带": ("tape",), "书": ("book",), "铅笔": ("pencil",), "笔": ("pen", "marker"), "盒": ("box",),
    "方块": ("block", "cube"), "积木": ("block", "toy"), "手机": ("phone", "cellphone"), "数据线": ("cable",),
    "线": ("cable",), "充电器": ("charger",), "电池": ("battery",), "碗": ("bowl",), "盘": ("plate",),
    "勺": ("spoon",), "叉": ("fork",), "刀": ("knife",), "苹果": ("apple",), "香蕉": ("banana",),
    "橙": ("orange",), "眼镜": ("glasses",), "订书机": ("stapler",), "纸巾": ("tissue",), "纸": ("paper",),
    "卡": ("card",), "玩具": ("toy",), "袋": ("bag",), "工具": ("tool",),
}


def query_words(query: str) -> set[str]:
    """Vocabulary words a query asks for: its English words plus the translations of known Chinese words."""
    words = {w for w in re.findall(r"[a-z]+", query.lower()) if len(w) >= 3}
    rest = query
    for zh in sorted(ZH_WORDS, key=len, reverse=True):
        if zh in rest:
            words.update(ZH_WORDS[zh])
            rest = rest.replace(zh, " ")
    return words


def match(dets: list[Detection], query: str) -> list[Detection]:
    """All of ``dets`` for SCAN_QUERY, else those whose name has a query word as a whole word."""
    if query == SCAN_QUERY:
        return dets
    words = query_words(query)
    return [d for d in dets if words & set(d.label.lower().split())]


class OnnxRuntime:
    """The board's ``hbm_runtime.HB_HBMRuntime`` interface over onnxruntime: NV12 in, the .hbm's raw
    head outputs out (per stride: class logits, DFL box bins, mask coefficients, NHWC; then prototypes),
    float32 so no dequantisation. ``labels`` come from the ONNX metadata (the model's own vocabulary)."""

    _NAME = "yoloe"

    def __init__(self, path: Path = ONNX_PATH, coreml: bool = os.environ.get("DDC_YOLOE_COREML", "1") != "0"):
        import onnxruntime as ort  # sim extra only

        if not Path(path).exists():
            raise FileNotFoundError(f"{path}: run scripts/fetch_yoloe_onnx.sh (or set DDC_YOLOE_ONNX)")
        # Apple GPU / Neural Engine via CoreML: ~40 ms a frame on an M-series MBA against ~600 ms on its CPU
        # (2026-12-06, loaded machine); ~5 s to compile at start. DDC_YOLOE_COREML=0: CPU only.
        providers = ["CPUExecutionProvider"]
        if coreml and "CoreMLExecutionProvider" in ort.get_available_providers():
            providers.insert(0, ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL", "ModelFormat": "MLProgram"}))
        self.sess = ort.InferenceSession(str(path), providers=providers)
        n = self._NAME
        outs = [o.name for o in self.sess.get_outputs()]
        self.model_names = [n]
        self.input_names = {n: ["y", "uv"]}
        _, _, h, w = self.sess.get_inputs()[0].shape
        self.input_shapes = {n: {"y": [1, h, w, 1], "uv": [1, h // 2, w // 2, 2]}}
        self.output_names = {n: outs}
        self.output_quants = {n: {o: SimpleNamespace(scale=np.zeros(0), zero_point=np.zeros(0)) for o in outs}}
        self.labels = json.loads(self.sess.get_modelmeta().custom_metadata_map["labels"])

    def run(self, inputs: dict) -> dict:
        x = inputs[self._NAME]
        y, uv = x["y"][0, :, :, 0], x["uv"][0]
        nv12 = np.concatenate([y, uv.reshape(uv.shape[0], -1)])  # the colour conversion the BPU does in hardware
        rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) / 255.0
        return {self._NAME: dict(zip(self.output_names[self._NAME], self.sess.run(None, {self.sess.get_inputs()[0].name: blob})))}


def default_runtime(model_path: str = MODEL_PATH):
    """The board's BPU when ``hbm_runtime`` is there, else the same model as ONNX on onnxruntime."""
    try:
        import hbm_runtime  # only on the RDK board
    except ImportError:
        return OnnxRuntime()
    return hbm_runtime.HB_HBMRuntime(model_path)


class YoloeDetector:
    def __init__(self, model_path: str = MODEL_PATH, labels_path: str = LABELS_PATH, score_thres: float = 0.25,
                 iou_thres: float = 0.6, runtime=None, labels: list[str] | None = None):
        if runtime is None:
            runtime = default_runtime(model_path)
        labels = labels if labels is not None else getattr(runtime, "labels", None)
        self.rt = runtime
        self.name = runtime.model_names[0]
        self.inputs = runtime.input_names[self.name]
        self.outputs = runtime.output_names[self.name]  # (cls, box, mask coef) per stride, then protos
        self.quants = runtime.output_quants[self.name]
        _, self.in_h, self.in_w, _ = runtime.input_shapes[self.name][self.inputs[0]]
        self.labels = labels if labels is not None else Path(labels_path).read_text().splitlines()
        self.raw_thres = -np.log(1 / score_thres - 1)  # compare logits, skip a sigmoid over 8400x4585
        # Class-agnostic NMS: with 4585 near-synonyms one object often scores as "cup" and "mug".
        self.iou_thres = iou_thres

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        return match(self.infer(rgb), query)

    def infer(self, rgb: np.ndarray) -> list[Detection]:
        """Every detection above the score threshold, best first, with a full-frame bool mask."""
        H, W = rgb.shape[:2]
        s = min(self.in_w / W, self.in_h / H)
        nw, nh = int(W * s), int(H * s)
        left, top = (self.in_w - nw) // 2, (self.in_h - nh) // 2
        img = cv2.copyMakeBorder(cv2.resize(rgb, (nw, nh)), top, self.in_h - nh - top, left, self.in_w - nw - left,
                                 cv2.BORDER_CONSTANT, value=(127, 127, 127))
        yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV_I420).ravel()
        n = self.in_h * self.in_w
        y = yuv[:n].reshape(1, self.in_h, self.in_w, 1)
        uv = np.stack([yuv[n:n + n // 4], yuv[n + n // 4:]], -1).reshape(1, self.in_h // 2, self.in_w // 2, 2)
        out = self.rt.run({self.name: {self.inputs[0]: y, self.inputs[1]: uv}})[self.name]

        boxes, scores, ids, coefs = [], [], [], []
        for i, stride in enumerate(_STRIDES):
            cls_name, box_name, coef_name = self.outputs[3 * i:3 * i + 3]
            cls = out[cls_name].reshape(-1, out[cls_name].shape[-1])
            best = cls.max(axis=1)
            keep = np.flatnonzero(best >= self.raw_thres)
            ids.append(cls[keep].argmax(axis=1))
            scores.append(1 / (1 + np.exp(-best[keep])))
            dist = self._rows(out, box_name, keep).reshape(-1, 4, _REG)
            dist = np.exp(dist - dist.max(axis=2, keepdims=True))
            ltrb = (dist / dist.sum(axis=2, keepdims=True)) @ np.arange(_REG, dtype=np.float32)
            g = self.in_w // stride
            anchor = np.stack([keep % g, keep // g], axis=1) + 0.5
            boxes.append(np.hstack([anchor - ltrb[:, :2], anchor + ltrb[:, 2:]]) * stride)
            coefs.append(self._rows(out, coef_name, keep))
        boxes, scores, ids, coefs = (np.concatenate(a) for a in (boxes, scores, ids, coefs))
        if not len(boxes):
            return []
        xywh = np.hstack([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]])
        kept = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, self.iou_thres), int).ravel()
        protos = self._rows(out, self.outputs[-1], slice(None)).reshape(out[self.outputs[-1]].shape[1:])

        dets = []
        for k in kept:
            ix0, iy0, ix1, iy1 = boxes[k]  # network-input pixels
            x0, x1 = (np.clip((np.array([ix0, ix1]) - left) / s, 0, W))
            y0, y1 = (np.clip((np.array([iy0, iy1]) - top) / s, 0, H))
            bbox = (int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1)))
            if bbox[2] - bbox[0] < 2 or bbox[3] - bbox[1] < 2:
                continue
            dets.append(Detection(self.labels[ids[k]], bbox, float(scores[k]), self._mask(protos, coefs[k], boxes[k], bbox, (H, W))))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets

    def _rows(self, out: dict, name: str, rows) -> np.ndarray:
        """Dequantized float32 rows (anchors) of an NHWC output; quant scales are per last-axis channel."""
        q = self.quants[name]
        x = out[name].reshape(-1, out[name].shape[-1])[rows].astype(np.float32)
        if np.size(q.scale) == 0:  # not quantized
            return x
        return (x - np.asarray(q.zero_point, np.float32)) * np.asarray(q.scale, np.float32)

    def _mask(self, protos, coef, in_box, bbox, shape) -> np.ndarray | None:
        """Prototype combination cropped to the box, resized onto the box in the original frame."""
        ph, pw = protos.shape[:2]
        sx, sy = pw / self.in_w, ph / self.in_h
        px0, py0 = max(int(in_box[0] * sx), 0), max(int(in_box[1] * sy), 0)
        px1, py1 = min(int(np.ceil(in_box[2] * sx)), pw), min(int(np.ceil(in_box[3] * sy)), ph)
        if px1 <= px0 or py1 <= py0:
            return None
        logit = protos[py0:py1, px0:px1] @ coef
        x0, y0, x1, y1 = bbox
        mask = np.zeros(shape, bool)
        mask[y0:y1, x0:x1] = cv2.resize(logit, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > _MASK_THRESH
        return mask


class HybridDetector:
    """Scheme C: YOLOE finds the objects (boxes, masks) on the BPU; a vision LLM picks the ones that
    match the query from a numbered overlay and names them in Chinese. Without the LLM (network or
    API error) it falls back to YOLOE's own names."""

    def __init__(self, yoloe, vlm, max_candidates: int = 20):
        self.yoloe, self.vlm, self.max_candidates = yoloe, vlm, max_candidates

    def detect(self, rgb: np.ndarray, query: str) -> list[Detection]:
        t0 = time.monotonic()
        dets = self.yoloe.detect(rgb, SCAN_QUERY)[:self.max_candidates]
        t1 = time.monotonic()
        self.seconds = {"yoloe_s": round(t1 - t0, 3), "vlm_s": 0.0}  # this call's split, for Skills.scan's timing
        if not dets:
            return []
        try:
            picks = self.vlm.pick(rgb, dets, query)
        except RuntimeError as e:  # VLMError
            print(f"  (视觉大模型不可用，改用 YOLOE 自带名字: {e})", flush=True)
            return match(dets, query)
        finally:
            self.seconds["vlm_s"] = round(time.monotonic() - t1, 3)
        return [dataclasses.replace(dets[i], label=name or dets[i].label) for i, name in picks]
