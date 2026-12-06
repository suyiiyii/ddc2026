"""VLM detector: response parsing, request shape (mocked transport), and bbox-only localisation."""

import dataclasses

import numpy as np
import pytest

from ddc.perception import ColorDetector, locate
from ddc.vlm import VLMDetector, VLMError, parse_detections


def test_parse_tolerates_fences_and_drops_bad_boxes():
    text = """Sure:
```json
[{"label": "screwdriver", "bbox_2d": [10, 20, 50, 60], "confidence": 0.9},
 {"label": "bad", "bbox_2d": [1, 2, 3]},
 {"label": "tiny", "bbox_2d": [5, 5, 6, 6]},
 {"label": "clipped", "bbox_2d": [600, -10, 700, 40]}]
```"""
    dets = parse_detections(text, 640, 360)
    assert [d.label for d in dets] == ["screwdriver", "clipped"]
    assert dets[0].bbox == (10, 20, 50, 60) and dets[0].score == 0.9
    assert dets[1].bbox == (600, 0, 640, 40)


@pytest.mark.parametrize("text", ["", "no idea", "[]", "[not json]", '{"label": "x"}'])
def test_parse_garbage_is_empty(text):
    assert parse_detections(text, 640, 360) == []


def test_detect_sends_image_and_query():
    seen = {}

    def fake_post(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=body)
        return {"choices": [{"message": {"content": '[{"label": "red block", "bbox_2d": [1, 2, 30, 40]}]'}}]}

    det = VLMDetector("https://example.invalid/v1/", "k", model="m", transport=fake_post)
    out = det.detect(np.zeros((360, 640, 3), np.uint8), "红色方块")
    assert seen["url"] == "https://example.invalid/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer k"
    content = seen["body"]["messages"][0]["content"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "红色方块" in content[1]["text"] and "640x360" in content[1]["text"]
    assert out[0].bbox == (1, 2, 30, 40)


def test_detect_downscales_wide_frames_and_maps_boxes_back():
    import base64

    import cv2

    seen = {}

    def fake_post(url, headers, body, timeout):
        seen["body"] = body
        return {"choices": [{"message": {"content": '[{"label": "meter", "bbox_2d": [488, 296, 577, 360]}]'}}]}

    out = VLMDetector("http://x", "k", transport=fake_post).detect(np.zeros((720, 1280, 3), np.uint8), "万用表")
    content = seen["body"]["messages"][0]["content"]
    png = base64.b64decode(content[0]["image_url"]["url"].split(",", 1)[1])
    assert cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (360, 640)
    assert "640x360" in content[1]["text"]
    assert out[0].bbox == (976, 592, 1154, 720)


def test_detect_wraps_transport_errors():
    def boom(*a):
        raise OSError("connection refused")

    with pytest.raises(VLMError):
        VLMDetector("http://x", "k", transport=boom).detect(np.zeros((10, 10, 3), np.uint8), "q")


@pytest.mark.parametrize("name,colour", [("red_block", "red"), ("blue_cylinder", "blue"), ("green_block", "green")])
def test_bbox_only_locate_matches_ground_truth(world, name, colour):
    """A loose bbox (as a VLM returns: padded, no mask) still localises via height segmentation."""
    world.settle(0.3)
    cam = world.cameras["overhead"]
    frame = cam.read()
    det = ColorDetector().detect(frame.rgb, colour)[0]
    x0, y0, x1, y1 = det.bbox
    loose = dataclasses.replace(det, mask=None, bbox=(x0 - 4, y0 - 4, x1 + 4, y1 + 4))
    loc = locate(loose, frame, cam.true_pose())
    T = world.object_pose(name)
    obj = next(o for o in world.cfg.objects if o.name == name)
    np.testing.assert_allclose(loc.position[:2], T[:2, 3], atol=0.008)
    assert abs(loc.top_z - (T[2, 3] + obj.half_height)) < 0.005


def test_bbox_locate_ignores_neighbour_in_box(world):
    """A box around the red block that also clips the (taller) arm must still give the red block."""
    from ddc import robot
    from ddc.geometry import invert, make_transform, top_down_rotation

    world.settle(0.3)
    red = world.object_pose("red_block")[:3, 3]
    # Park the gripper 6 cm beside the red block, low: inside a padded box around it in the image.
    T = make_transform(top_down_rotation(0.0), (red[0] - 0.06, red[1], 0.10)) @ invert(robot.T_FLANGE_TCP)
    assert world.arm.move_p(T)
    cam = world.cameras["overhead"]
    frame = cam.read()
    det = ColorDetector().detect(frame.rgb, "red")[0]
    x0, y0, x1, y1 = det.bbox
    pad = 3 * (x1 - x0) // 2
    loose = dataclasses.replace(det, mask=None, bbox=(x0 - pad, y0 - pad, x1 + pad, y1 + pad))
    loc = locate(loose, frame, cam.true_pose())
    np.testing.assert_allclose(loc.position[:2], red[:2], atol=0.01)
    assert abs(loc.top_z - 0.04) < 0.006


def test_norm1000_boxes_map_to_image_pixels():
    reply = '[{"label": "red cube", "bbox_2d": [500, 250, 600, 500]}]'
    det = VLMDetector("http://x.invalid/v1", "k", "m", coords="norm1000", transport=lambda *a: {"choices": [{"message": {"content": reply}}]})
    (d,) = det.detect(np.zeros((720, 1280, 3), np.uint8), "red")
    assert d.bbox == (640, 180, 768, 360)


def test_transport_retries_rate_limits_and_logs_them(tmp_path):
    import io
    import json as _json
    import urllib.error

    from ddc import vlm
    from ddc.runlog import RunLog

    def err(code, retry_after=None):
        hdrs = {"Retry-After": retry_after} if retry_after else {}
        return urllib.error.HTTPError("http://x", code, "busy", hdrs, io.BytesIO(b""))

    def scripted(*outcomes):
        it = iter(outcomes)

        def post(url, headers, body, timeout):
            o = next(it)
            if isinstance(o, Exception):
                raise o
            return o
        return post

    waits = []
    ok = {"choices": [{"message": {"content": "好"}}]}
    post = vlm.retrying(scripted(err(429), err(503, "2"), ok), sleep=waits.append)
    assert post("u", {}, {}, 1) == ok
    assert 0.25 <= waits[0] <= 0.75 and waits[1] == 2.0  # jittered backoff, then Retry-After honoured

    with pytest.raises(urllib.error.HTTPError):  # a client error is not retried
        vlm.retrying(scripted(err(400), ok), sleep=waits.append)("u", {}, {}, 1)
    with pytest.raises(urllib.error.HTTPError):  # past the waiting budget the 429 goes up
        vlm.retrying(scripted(err(429, "50"), err(429, "50"), ok), sleep=lambda s: None, budget_s=60)("u", {}, {}, 1)

    rl = RunLog(tmp_path)
    vlm_time_sleep, vlm.time.sleep = vlm.time.sleep, lambda s: None
    try:
        assert rl.transport("agent", scripted(err(429, "1"), ok))("u", {}, {"model": "m"}, 1) == ok
    finally:
        vlm.time.sleep = vlm_time_sleep
    [e] = [_json.loads(line) for line in (tmp_path / "llm.jsonl").read_text().splitlines()]
    assert e["retries"] == [{"status": 429, "wait_s": 1.0}] and e["error"] is None


def test_pick_sends_closeups_as_a_second_image():
    sent = []

    def post(url, headers, body, timeout):
        sent.append(body)
        return {"choices": [{"message": {"content": '[{"id": 1, "name": "RDK X5 包装盒"}]'}}]}

    rgb = np.zeros((360, 640, 3), np.uint8)
    from ddc.perception import Detection

    det = VLMDetector("http://x", "k", transport=post)
    assert det.pick(rgb, [Detection("b", (10, 10, 50, 50), 1.0)], "开发版", np.zeros((192, 192, 3), np.uint8)) == [(0, "RDK X5 包装盒")]
    content = sent[0]["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image_url", "image_url", "text"] and "second image" in content[2]["text"]
