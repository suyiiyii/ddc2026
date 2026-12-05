"""Calibration tensors for hb_compile: the board's letterbox (src/ddc/yoloe.py: truncated resize, pad 127,
centred), RGB, NCHW, float32 in 0..1 (S-series rule: same range as the float ONNX; the YAML's
scale_value=1/255 covers the runtime NV12 input). Each real frame also yields a mirrored and a 70 %
centre-crop copy, because we only have a handful of real frames.

    python prep_calib.py imgs/ calib/
"""

import sys
from pathlib import Path

import cv2
import numpy as np


def letterbox(bgr, size=640):
    h, w = bgr.shape[:2]
    s = min(size / w, size / h)
    nw, nh = int(w * s), int(h * s)
    left, top = (size - nw) // 2, (size - nh) // 2
    img = cv2.copyMakeBorder(cv2.resize(bgr, (nw, nh)), top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(127, 127, 127))
    return img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255


def main(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.iterdir()):
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        crop = bgr[int(h * .15):int(h * .85), int(w * .15):int(w * .85)]
        for tag, img in (("", bgr), ("_flip", bgr[:, ::-1]), ("_crop", crop)):
            np.save(dst / f"{p.stem}{tag}.npy", letterbox(np.ascontiguousarray(img)))
            n += 1
    assert n, f"no images in {src}"
    print(f"{n} calibration tensors in {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
