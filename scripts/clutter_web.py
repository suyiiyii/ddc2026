"""Offline clutter-grasp replay, sharing SU-121's licensed meshes and WebGL viewer.

Call observe(phase) after settling, then once per physics step (including release
and retreat). finish(trial, camera_png, detections) returns a JSON-safe clip.
The image and pixel xyxy detections are the fixed 640×480 *decision* frame,
not a live feed. Only selected clips need to be passed to write_page().
CLI: python scripts/clutter_web.py OUTPUT.html CLIP.json [CLIP.json ...]
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from tool_grasp_web import capture_clip, write_page


class Capture:
    """Read-only sampler; retain phase endpoints and one state per 125 ms."""

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.records = []
        self.last_time = None
        self.last_phase = None
        self.last_qpos = data.qpos.copy()

    def _append_last(self):
        if self.last_time is not None and (not self.records or
                self.records[-1][:2] != (self.last_time, self.last_phase)):
            self.records.append((self.last_time, self.last_phase, self.last_qpos.copy()))

    def observe(self, phase):
        now = float(self.data.time)
        changed = phase != self.last_phase
        if changed:
            self._append_last()
        self.last_time, self.last_phase = now, phase
        self.last_qpos[:] = self.data.qpos
        if changed or not self.records or now - self.records[-1][0] >= .125 - 1e-9:
            self._append_last()

    def finish(self, trial, camera_png, detections):
        """trial: level, seed, target, success, reason (+ optional metrics).

        detections: [{bbox: [x1,y1,x2,y2], label, score, selected}, ...].
        A no-detection failure has an empty list, not a fabricated box.
        """
        if self.last_time is None:
            raise ValueError('record the actual initial state before finishing a clutter replay')
        if self.data.time != self.last_time:
            self.observe(self.last_phase)
        self._append_last()
        image = Path(camera_png).read_bytes() if isinstance(camera_png, (str, Path)) else camera_png
        if image[:8] != b'\x89PNG\r\n\x1a\n' or image[16:24] != b'\x00\x00\x02\x80\x00\x00\x01\xe0':
            raise ValueError('camera_png must be the original 640×480 overhead PNG')
        target = str(trial['target'])
        metadata = dict(trial, scenario=str(trial['level']), tool=target, tool_name=target,
                        trial=trial['seed'], camera_png=base64.b64encode(image).decode('ascii'),
                        detections=list(detections))
        return capture_clip(self.model, self.records, metadata, clutter=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('archives', nargs='+', type=Path)
    args = parser.parse_args()
    clips = []
    for path in args.archives:
        records = json.loads(path.read_text(encoding='utf-8'))
        clips.extend(records if isinstance(records, list) else [records])
    write_page(clips, args.output)


if __name__ == '__main__':
    main()
