"""Bake the tool vocabulary into Ultralytics YOLOE-11s-seg (text prompts) and export a BPU-ready ONNX.

The ONNX has the same 10 NHWC float outputs as the S100P's preinstalled prompt-free model, in the order
``src/ddc/yoloe.py`` reads them: (cls, box, mask coef) for strides 8/16/32, then protos. Only the class
count differs (vocabulary length instead of 4585). Head layout follows D-Robotics rdk_model_zoo
``samples/vision/yoloe/conversion/export_heads.py`` (Apache-2.0); there the head is prompt-free (LRPC),
here ``set_classes`` + ``fuse`` folds the text embeddings into ``cv3``'s last 1x1 conv.

Run on dev54 (see docs/bpu-vocab.md):
    python export_vocab_onnx.py --weights yoloe-11s-seg.pt --vocab tool_vocab.tsv --out export/
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics import YOLOE

# torch 2.15 oneDNN ConvTranspose2d dies with SIGFPE on dev54 (EPYC 7302 under VMware); the plain kernel is fine.
torch.backends.mkldnn.enabled = False


class RawHead(nn.Module):
    """Backbone + neck as in the source model, then the fused head's raw per-stride tensors, NHWC."""

    def __init__(self, net):
        super().__init__()
        self.model, self.save, self.head = net.model, set(net.save), net.model[-1]

    def features(self, x):
        saved = []
        for layer in self.model[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if i == -1 else saved[i] for i in layer.f]
            x = layer(x)
            saved.append(x if layer.i in self.save else None)
        return [x if i == -1 else saved[i] for i in self.head.f]

    def forward(self, x):
        f = self.features(x)
        h, out = self.head, []
        for i in range(3):
            out += [t.permute(0, 2, 3, 1) for t in (h.cv3[i](f[i]), h.cv2[i](f[i]), h.cv5[i](f[i]))]
        return tuple(out) + (h.proto(f[0]).permute(0, 2, 3, 1),)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", default="yoloe-11s-seg.pt")
    ap.add_argument("--vocab", type=Path, default=Path(__file__).with_name("tool_vocab.tsv"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names = [line.split("\t")[0] for line in args.vocab.read_text().splitlines() if line.strip()]
    model = YOLOE(args.weights)
    model.set_classes(names, model.get_text_pe(names))
    net = model.model.eval()
    ref_net = copy.deepcopy(net)  # unfused: classes scored by the text-contrastive head, the reference below
    net.fuse()
    head = net.model[-1]
    head.fuse(net.pe)  # as Ultralytics' exporter does: text embeddings -> cv3's last conv
    assert head.is_fused and head.nc == len(names) and head.reg_max == 16 and not head.end2end, "expected fused YOLOE-11 seg head"
    assert all(seq[-1].out_channels == len(names) for seq in head.cv3), "text embeddings not folded into cv3"

    raw = RawHead(net).eval()
    x = torch.rand(1, 3, 640, 640)
    with torch.inference_mode():
        ours = raw(x)
        # Self-check: all anchors' scores/boxes/coefs equal the unfused upstream head fed the text embeddings.
        ref_head = ref_net.model[-1]
        ref = ref_head.forward_head(RawHead(ref_net).features(x) + [net.pe], **ref_head.one2many)
        flat = lambda idx, c: torch.cat([ours[i].permute(0, 3, 1, 2).reshape(1, c, -1) for i in idx], 2)
        for got, key in ((flat((0, 3, 6), len(names)), "scores"), (flat((1, 4, 7), 64), "boxes"), (flat((2, 5, 8), 32), "mask_coefficient")):
            torch.testing.assert_close(got, ref[key], rtol=1e-3, atol=1e-3)

    args.out.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out / f"yoloe_11s_seg_tools{len(names)}.onnx"
    out_names = [f"{k}_{s}" for s in (8, 16, 32) for k in ("cls", "box", "mces")] + ["protos"]
    torch.onnx.export(raw, x, onnx_path, input_names=["images"], output_names=out_names, opset_version=11, dynamo=False)
    (args.out / f"yoloe_11s_seg_tools{len(names)}.names").write_text("\n".join(names) + "\n")

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    got = ort.InferenceSession(str(onnx_path), so).run(None, {"images": x.numpy()})
    err = {n: float(np.abs(g - t.numpy()).max()) for n, g, t in zip(out_names, got, ours)}
    assert max(err.values()) < 2e-3, err
    print(json.dumps({"onnx": str(onnx_path), "classes": len(names), "shapes": {n: "x".join(map(str, g.shape)) for n, g in zip(out_names, got)},
                      "ort_max_abs_err": max(err.values())}))


if __name__ == "__main__":
    main()
