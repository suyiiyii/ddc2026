import numpy as np

from ddc.assistant import FallbackDetector
from ddc.perception import Detection
from ddc.vlm import VLMError


class Boom:
    def detect(self, rgb, q):
        raise VLMError("timeout")


class Fixed:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, rgb, q):
        return self.dets


def test_fallback_on_error_and_empty():
    rgb = np.zeros((4, 4, 3), np.uint8)
    d = Detection("red", (0, 0, 2, 2), 1.0)
    assert FallbackDetector(Boom(), Fixed([d])).detect(rgb, "红色") == [d]
    assert FallbackDetector(Fixed([]), Fixed([d])).detect(rgb, "红色") == [d]
    v = Detection("vlm", (0, 0, 3, 3), 0.9)
    assert FallbackDetector(Fixed([v]), Fixed([d])).detect(rgb, "红色") == [v]
