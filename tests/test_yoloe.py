"""YOLOE detector with a fake BPU runtime (decode, letterbox mapping, masks, NMS, query filter) and the hybrid picker."""

from types import SimpleNamespace

import numpy as np

from ddc.perception import SCAN_QUERY, Detection
from ddc.vlm import VLMDetector, parse_picks
from ddc.yoloe import HybridDetector, YoloeDetector, query_words

LABELS = ["person", "cup", "laptop"]
C = len(LABELS)
BOX_SCALE = 0.5  # per-channel quant scale of the box outputs (int32 raw = value / scale)


def _q(scale):
    return SimpleNamespace(scale=np.asarray(scale, np.float32), zero_point=np.zeros(np.size(scale), np.float32))


class FakeRuntime:
    """640x640 YOLOE-shaped outputs with one confident 'cup' anchor at stride 8, cell (40, 40),
    a weaker overlapping 'laptop' duplicate in the next cell, and prototypes that fill every box."""

    def __init__(self):
        self.model_names = ["m"]
        self.input_names = {"m": ["images_y", "images_uv"]}
        self.input_shapes = {"m": {"images_y": [1, 640, 640, 1], "images_uv": [1, 320, 320, 2]}}
        names, quants, self.out = [], {}, {}
        for stride in (8, 16, 32):
            g = 640 // stride
            cls = np.full((1, g, g, C), -10.0, np.float32)
            box = np.zeros((1, g, g, 64), np.int32)
            coef = np.zeros((1, g, g, 32), np.int32)
            if stride == 8:
                cls[0, 40, 40, 1] = 3.0  # sigmoid 0.95
                cls[0, 40, 41, 2] = 1.0  # sigmoid 0.73, shifted by one cell: IoU ~0.8 with the cup
                for cell in ((40, 40), (40, 41)):
                    d = np.zeros((4, 16), np.float32)
                    d[:, 5] = 20.0  # each side 5 bins = 40 px at stride 8
                    box[0, cell[0], cell[1]] = (d.ravel() / BOX_SCALE).astype(np.int32)
                    coef[0, cell[0], cell[1], 0] = 1
            n = [f"cls{stride}", f"box{stride}", f"coef{stride}"]
            names += n
            self.out.update(zip(n, (cls, box, coef)))
            quants.update({n[0]: _q([]), n[1]: _q(np.full(64, BOX_SCALE)), n[2]: _q(np.ones(32))})
        protos = np.zeros((1, 160, 160, 32), np.int16)
        protos[..., 0] = 1
        names.append("protos")
        self.out["protos"] = protos
        quants["protos"] = _q([1.0])
        self.output_names = {"m": names}
        self.output_quants = {"m": quants}
        self.seen = None

    def run(self, inputs):
        self.seen = inputs
        return {"m": self.out}


def test_decode_maps_letterbox_back_and_fills_masks():
    rt = FakeRuntime()
    det = YoloeDetector(runtime=rt, labels=LABELS)
    out = det.detect(np.zeros((720, 1280, 3), np.uint8), SCAN_QUERY)
    y, uv = rt.seen["m"]["images_y"], rt.seen["m"]["images_uv"]
    assert y.shape == (1, 640, 640, 1) and uv.shape == (1, 320, 320, 2)
    # anchor (324, 324) +- 40 px in the 640x640 input; 1280x720 is scaled by 0.5 and padded 140 px top
    assert [d.label for d in out] == ["cup"]  # the overlapping laptop is suppressed
    d = out[0]
    assert np.allclose(d.bbox, (568, 288, 728, 448), atol=1)
    assert abs(d.score - 1 / (1 + np.exp(-3))) < 1e-6
    assert d.mask.shape == (720, 1280)
    x0, y0, x1, y1 = d.bbox
    assert d.mask[y0:y1, x0:x1].all() and d.mask.sum() == (x1 - x0) * (y1 - y0)


def test_query_filters_by_vocabulary_name():
    det = YoloeDetector(runtime=FakeRuntime(), labels=LABELS)
    rgb = np.zeros((640, 640, 3), np.uint8)
    assert [d.label for d in det.detect(rgb, "把杯子递给我")] == ["cup"]
    assert [d.label for d in det.detect(rgb, "the cup")] == ["cup"]
    assert det.detect(rgb, "螺丝刀") == []  # not seen: no invented match
    assert query_words("笔记本电脑") == {"laptop"}  # longest Chinese word wins over 笔记本 / 笔


class FakeYoloe:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, rgb, query):
        assert query == SCAN_QUERY
        return self.dets


def _dets():
    mask = np.zeros((360, 640), bool)
    return [Detection("box", (10, 10, 50, 50), 0.9), Detection("mug", (100, 100, 150, 150), 0.8, mask)]


def test_hybrid_keeps_yoloe_mask_and_takes_llm_name():
    seen = {}

    def fake_post(url, headers, body, timeout):
        seen["text"] = body["messages"][0]["content"][1]["text"]
        return {"choices": [{"message": {"content": '```json\n[{"id": 2, "name": "白色杯子"}, {"id": 9}]\n```'}}]}

    dets = _dets()
    out = HybridDetector(FakeYoloe(dets), VLMDetector("http://x", "k", transport=fake_post)).detect(np.zeros((360, 640, 3), np.uint8), "杯子")
    assert '"杯子"' in seen["text"] and "1 to 2" in seen["text"]
    assert len(out) == 1 and out[0].label == "白色杯子" and out[0].bbox == dets[1].bbox and out[0].mask is dets[1].mask


def test_hybrid_falls_back_to_yoloe_names_without_llm():
    def boom(*a):
        raise OSError("no network")

    out = HybridDetector(FakeYoloe(_dets()), VLMDetector("http://x", "k", transport=boom)).detect(np.zeros((360, 640, 3), np.uint8), "杯子")
    assert [d.label for d in out] == ["mug"]


def test_parse_picks_drops_bad_ids():
    assert parse_picks('[{"id": 1, "name": "a"}, {"id": 1}, {"id": 0}, {"id": "x"}, {"id": 3, "name": "c"}]', 3) == [(0, "a"), (2, "c")]
    assert parse_picks("no", 3) == []
