"""Grasp-Anything (ICRA 2024, GR-ConvNet3) ONNX inference via OpenCV DNN."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

HBM_PATH = Path("/root/agx_arm_ws/grasp_anything/model/grasp_anything.hbm")
MODEL_PATH = Path("/root/agx_arm_ws/grasp_anything/model/grasp_anything.onnx")
INPUT_SIZE = 224


@dataclass
class Grasp2D:
    u: float                # center x in original image pixels
    v: float                # center y in original image pixels
    angle_rad: float        # Grasp-Anything opening angle in [-pi/2, pi/2]
    width_px: float         # gripper opening width in original image pixels
    quality: float          # peak Q score
    crop_box: tuple[int, int, int, int]  # (x0, y0, x1, y1) square crop used
    q_crop: np.ndarray      # (224, 224) smoothed Q map


class GraspAnythingNet:
    def __init__(self, model_path: Path | None = None):
        self.backend = "none"
        self.hbm_rt = None
        self.ort_sess = None
        self.net = None

        if model_path is None:
            use_bpu = os.environ.get("USE_BPU", "0").lower() in ("1", "true", "yes")
            model_path = HBM_PATH if (use_bpu and HBM_PATH.is_file()) else MODEL_PATH
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing Grasp-Anything model: {model_path}")

        if model_path.suffix == ".hbm":
            import hbm_runtime
            self.hbm_rt = hbm_runtime.HB_HBMRuntime(str(model_path))
            self.hbm_name = self.hbm_rt.model_names[0]
            self.hbm_in = self.hbm_rt.input_names[self.hbm_name][0]
            self.hbm_out = self.hbm_rt.output_names[self.hbm_name][0]
            self.backend = "bpu_hbm"
        else:
            try:
                import onnxruntime as ort
                ort.set_default_logger_severity(3)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 4
                self.ort_sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self.ort_in = self.ort_sess.get_inputs()[0].name
                self.backend = "onnxruntime_cpu"
            except Exception:
                self.net = cv2.dnn.readNetFromONNX(str(model_path))
                self.backend = "cv2_dnn" 

    @staticmethod
    def _square_crop_box(
        img_w: int, img_h: int, bbox: tuple[int, int, int, int] | None, pad_scale: float = 2.4
    ) -> tuple[int, int, int, int]:
        if bbox is None:
            side = min(img_w, img_h)
            x0 = (img_w - side) // 2
            y0 = (img_h - side) // 2
            return (x0, y0, x0 + side, y0 + side)
        bx0, by0, bx1, by1 = bbox
        cx = 0.5 * (bx0 + bx1)
        cy = 0.5 * (by0 + by1)
        bw = max(1, bx1 - bx0)
        bh = max(1, by1 - by0)
        side = int(round(max(bw, bh) * pad_scale))
        side = max(INPUT_SIZE, min(side, min(img_w, img_h)))
        x0 = int(round(cx - side / 2))
        y0 = int(round(cy - side / 2))
        x0 = max(0, min(x0, img_w - side))
        y0 = max(0, min(y0, img_h - side))
        return (x0, y0, x0 + side, y0 + side)

    def predict(
        self,
        rgb: np.ndarray,
        target_bbox: tuple[int, int, int, int] | None = None,
        target_mask: np.ndarray | None = None,
    ) -> Grasp2D:
        """Run Grasp-Anything GR-ConvNet3 on RGB image (H, W, 3) uint8.

        If target_bbox / target_mask is provided, crops a square context window around the
        target and selects the highest-quality grasp point inside the target's core body.
        """
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = self._square_crop_box(W, H, target_bbox)
        side = x1 - x0
        crop = rgb[y0:y1, x0:x1]
        resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)

        # Exact Fsoft-AIC/Grasp-Anything Image.normalise()
        inp = resized.astype(np.float32) / 255.0
        inp -= inp.mean()
        blob = np.transpose(inp, (2, 0, 1))[None, :, :, :].copy()

        if self.backend == "bpu_hbm":
            res = self.hbm_rt.run({self.hbm_name: {self.hbm_in: blob}})
            out = np.asarray(res[self.hbm_name][self.hbm_out], dtype=np.float32)
        elif self.backend == "onnxruntime_cpu":
            out = self.ort_sess.run(None, {self.ort_in: blob})[0]
        else:
            self.net.setInput(blob)
            out = self.net.forward()  # (1, 4, 224, 224)

        pos = out[0, 0]
        cos2 = out[0, 1]
        sin2 = out[0, 2]
        wid = out[0, 3]

        # Exact inference/post_process.py
        q_img = gaussian_filter(pos, sigma=2.0)
        ang_img = gaussian_filter(0.5 * np.arctan2(sin2, cos2), sigma=2.0)
        width_img = gaussian_filter(wid * 150.0, sigma=1.0)

        # Build ROI mask in 224x224 crop space + gentle interior distance weight to avoid slippery edges
        roi = np.ones((INPUT_SIZE, INPUT_SIZE), dtype=bool)
        if target_mask is not None:
            m_crop = target_mask[y0:y1, x0:x1].astype(np.uint8)
            m_224 = cv2.resize(m_crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_NEAREST) > 0
            if m_224.sum() >= 16:
                roi = m_224
        elif target_bbox is not None:
            bx0, by0, bx1, by1 = target_bbox
            sx = INPUT_SIZE / float(side)
            rx0 = max(0, int(math.floor((bx0 - x0) * sx)))
            ry0 = max(0, int(math.floor((by0 - y0) * sx)))
            rx1 = min(INPUT_SIZE, int(math.ceil((bx1 - x0) * sx)))
            ry1 = min(INPUT_SIZE, int(math.ceil((by1 - y0) * sx)))
            if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                roi = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=bool)
                roi[ry0:ry1, rx0:rx1] = True

        score_map = np.where(roi, np.maximum(q_img, 0.0), -1e9)
        if (target_mask is not None or target_bbox is not None) and roi.sum() >= 25:
            # Distance-to-boundary + centroid prior keeps grasp squarely on object body instead of rounded tips
            dt = cv2.distanceTransform(roi.astype(np.uint8), cv2.DIST_L2, 5)
            if dt.max() > 2.0:
                dt_norm = dt / dt.max()
                # Stay inside the solid inner core (dt_norm >= 0.50) centered on object CoM
                core = roi & (dt_norm >= 0.50)
                if core.sum() < 10:
                    core = roi & (dt_norm >= 0.25)
                if core.sum() >= 6:
                    ys, xs = np.nonzero(roi)
                    yc, xc = float(ys.mean()), float(xs.mean())
                    yy, xx = np.mgrid[0:INPUT_SIZE, 0:INPUT_SIZE]
                    sigma = max(6.0, 0.22 * max(ys.max() - ys.min(), xs.max() - xs.min()))
                    center_w = np.exp(-0.5 * (((yy - yc) ** 2 + (xx - xc) ** 2) / (sigma ** 2)))
                    score_map = np.where(core, (np.maximum(q_img, 0.0) + 0.05) * center_w, -1e9)

        flat_idx = int(np.argmax(score_map))
        cy_224, cx_224 = divmod(flat_idx, INPUT_SIZE)
        q_val = float(q_img[cy_224, cx_224])
        angle = float(ang_img[cy_224, cx_224])
        width_224 = float(np.clip(width_img[cy_224, cx_224], 12.0, 150.0))

        # Map back to original image pixels
        scale = side / float(INPUT_SIZE)
        u = x0 + (cx_224 + 0.5) * scale
        v = y0 + (cy_224 + 0.5) * scale
        width_px = width_224 * scale

        return Grasp2D(
            u=u,
            v=v,
            angle_rad=angle,
            width_px=width_px,
            quality=q_val,
            crop_box=(x0, y0, x1, y1),
            q_crop=q_img,
        )


def draw_grasp_overlay(
    bgr: np.ndarray,
    grasp: Grasp2D,
    target_bbox: tuple[int, int, int, int] | None = None,
    target_mask: np.ndarray | None = None,
    label: str = "",
    extra_lines: list[str] | None = None,
) -> np.ndarray:
    vis = bgr.copy()
    x0, y0, x1, y1 = grasp.crop_box
    side = x1 - x0

    q_norm = grasp.q_crop - grasp.q_crop.min()
    if q_norm.max() > 1e-6:
        q_u8 = np.clip(255.0 * q_norm / q_norm.max(), 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(cv2.resize(q_u8, (side, side)), cv2.COLORMAP_JET)
        vis[y0:y1, x0:x1] = cv2.addWeighted(vis[y0:y1, x0:x1], 0.72, heat, 0.28, 0)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (180, 180, 180), 1)

    if target_mask is not None:
        vis[target_mask] = (0.75 * vis[target_mask] + 0.25 * np.array([255, 255, 0])).astype(np.uint8)
    if target_bbox is not None:
        bx0, by0, bx1, by1 = target_bbox
        cv2.rectangle(vis, (bx0, by0), (bx1, by1), (255, 255, 0), 2)
        ascii_label = label if (label and label.isascii()) else "TARGET"
        cv2.putText(vis, ascii_label, (bx0, max(18, by0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    dx = math.cos(grasp.angle_rad)
    dy = -math.sin(grasp.angle_rad)
    nx, ny = -dy, dx
    hl = 0.5 * grasp.width_px
    hw = max(8.0, 0.22 * grasp.width_px)

    p1 = (grasp.u - hl * dx, grasp.v - hl * dy)
    p2 = (grasp.u + hl * dx, grasp.v + hl * dy)
    j1a = (int(round(p1[0] - hw * nx)), int(round(p1[1] - hw * ny)))
    j1b = (int(round(p1[0] + hw * nx)), int(round(p1[1] + hw * ny)))
    j2a = (int(round(p2[0] - hw * nx)), int(round(p2[1] - hw * ny)))
    j2b = (int(round(p2[0] + hw * nx)), int(round(p2[1] + hw * ny)))

    cv2.line(vis, j1a, j2a, (0, 0, 255), 2)
    cv2.line(vis, j1b, j2b, (0, 0, 255), 2)
    cv2.line(vis, j1a, j1b, (0, 255, 0), 3)
    cv2.line(vis, j2a, j2b, (0, 255, 0), 3)
    cv2.circle(vis, (int(round(grasp.u)), int(round(grasp.v))), 4, (0, 255, 255), -1)

    lines = [
        f"Grasp-Anything (Close-Up) Q={grasp.quality:.3f} angle={math.degrees(grasp.angle_rad):.1f}deg w={grasp.width_px:.1f}px"
    ] + (extra_lines or [])
    for i, line in enumerate(lines):
        cv2.putText(vis, line, (10, 24 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3)
        cv2.putText(vis, line, (10, 24 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    return vis
