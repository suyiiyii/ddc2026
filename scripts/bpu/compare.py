"""Run src/ddc/yoloe.py's YoloeDetector once per image and print names, counts and per-frame time.

Board (BPU, .hbm via hbm_runtime):   python compare.py --model m.hbm --names m.names imgs/*
Host (float ONNX via onnxruntime):   python compare.py --model m.onnx --names m.names imgs/*
The ONNX path feeds the detector's own NV12 input (converted back to RGB), so pre/post-processing is the
same code as on the board. One warm-up call, then one timed call per image; no loop over a camera.
"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ddc.yoloe import YoloeDetector


class OrtRuntime:
    """The slice of hbm_runtime.HB_HBMRuntime that YoloeDetector uses, backed by a float ONNX."""

    def __init__(self, path):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(path)
        outs = [o.name for o in self.sess.get_outputs()]
        self.model_names = ["m"]
        self.input_names = {"m": ["y", "uv"]}
        self.output_names = {"m": outs}
        self.output_quants = {"m": {n: SimpleNamespace(scale=np.empty(0), zero_point=np.empty(0)) for n in outs}}
        self.input_shapes = {"m": {"y": (1, 640, 640, 1)}}

    def run(self, feeds):
        y, uv = feeds["m"]["y"], feeds["m"]["uv"]
        nv12 = np.concatenate([y.ravel(), uv.ravel()]).reshape(y.shape[1] * 3 // 2, y.shape[2])
        x = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12).transpose(2, 0, 1)[None].astype(np.float32) / 255
        return {"m": dict(zip(self.output_names["m"], self.sess.run(None, {"images": x})))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--out", type=Path, help="write box overlays here")
    ap.add_argument("images", nargs="+", type=Path)
    args = ap.parse_args()

    t = time.perf_counter()
    rt = OrtRuntime(args.model) if args.model.endswith(".onnx") else None
    det = YoloeDetector(args.model, args.names, runtime=rt)
    print(f"model {args.model}: {len(det.labels)} classes, load {time.perf_counter() - t:.2f} s")
    frames = [(p, cv2.imread(str(p))[:, :, ::-1].copy()) for p in args.images]
    det.infer(frames[0][1])  # warm-up
    for p, rgb in frames:
        t = time.perf_counter()
        dets = det.infer(rgb)
        ms = (time.perf_counter() - t) * 1000
        print(f"{p.name}\t{len(dets)} dets\t{ms:.1f} ms\t" + ", ".join(f"{d.label} {d.score:.2f}" for d in dets[:12]))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            img = rgb[:, :, ::-1].copy()
            for d in dets:
                x0, y0, x1, y1 = d.bbox
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(img, f"{d.label} {d.score:.2f}", (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(args.out / f"{p.stem}.jpg"), img)


if __name__ == "__main__":
    main()
