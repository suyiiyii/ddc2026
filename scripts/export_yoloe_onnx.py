# SPDX-License-Identifier: AGPL-3.0-only
# raw_head() is derived from Ultralytics' YOLOE head (ultralytics/nn/modules/head.py, AGPL-3.0); see THIRD_PARTY.md.
"""Export Ultralytics ``yoloe-11s-seg-pf.pt`` (the model behind the S100P's
``yoloe_11s_seg_pf_nashe_640x640_nv12.hbm``) to ONNX with the .hbm's output layout, for the sim's fast layer.

Runs on a Linux build host with PyTorch + ultralytics (never on the MBA): see ``scripts/fetch_yoloe_onnx.sh``.

    python export_yoloe_onnx.py yoloe-11s-seg-pf.pt yoloe-11s-seg-pf.onnx

Input ``images`` (1, 3, 640, 640) RGB in 0..1 (``ddc.yoloe.OnnxRuntime`` turns the board's NV12 into it).
Outputs, NHWC like the .hbm, float32: per stride 8 / 16 / 32 the class logits (4585), the DFL box bins
(4 x 16) and the mask coefficients (32), then the prototypes (1, 160, 160, 32). Prompt-free head in its
static-export form: every anchor scored with the vocabulary, no proposal filter (the board's decode
thresholds the logits itself). The vocabulary goes into the metadata as ``labels`` (JSON list).
Weights: Ultralytics, AGPL-3.0.
"""

import json
import sys

import onnx
import torch
from ultralytics import YOLOE


def raw_head(h, x):
    outs = []
    for i in range(h.nl):
        cls_feat, loc_feat = h.cv3[i](x[i]), h.cv2[i](x[i])
        lrpc = h.lrpc[i]
        if lrpc.enabled:  # vocab is a Linear over channels
            b, c, hh, ww = cls_feat.shape
            cls = lrpc.vocab(cls_feat.flatten(2).transpose(-1, -2)).view(b, hh, ww, -1)
        else:  # vocab is a 1x1 conv
            cls = lrpc.vocab(cls_feat).permute(0, 2, 3, 1)
        outs += [cls, lrpc.loc(loc_feat).permute(0, 2, 3, 1), h.cv5[i](x[i]).permute(0, 2, 3, 1)]
    return outs + [h.proto(x[0]).permute(0, 2, 3, 1)]


def main(src: str, dst: str) -> None:
    y = YOLOE(src)
    model = y.model.eval()
    model.fuse()
    head = model.model[-1]
    head.forward = lambda x: raw_head(head, x)
    names = [f"{k}_{s}" for s in (8, 16, 32) for k in ("cls", "box", "coef")] + ["protos"]
    with torch.no_grad():
        outs = model(torch.zeros(1, 3, 640, 640))
        for n, o in zip(names, outs):
            print(n, tuple(o.shape))
        torch.onnx.export(model, torch.zeros(1, 3, 640, 640), dst, input_names=["images"], output_names=names, opset_version=17,
                          dynamo=False)
    m = onnx.load(dst)
    labels = [model.names[i] for i in range(len(model.names))]
    m.metadata_props.add(key="labels", value=json.dumps(labels))
    m.metadata_props.add(key="source", value=f"{src} (Ultralytics YOLOE, AGPL-3.0), ddc scripts/export_yoloe_onnx.py")
    onnx.save(m, dst)
    print(f"wrote {dst}: {len(labels)} labels")


if __name__ == "__main__":
    main(*sys.argv[1:3])
