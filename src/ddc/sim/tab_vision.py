"""Locate one drawer's removable purple fin from an aligned, calibrated RGB-D frame."""

from __future__ import annotations

import cv2
import numpy as np

from ..drawers import DrawerBox
from ..geometry import transform_points
from ..interfaces import RGBDFrame


def locate_fin(frame: RGBDFrame, base_from_camera: np.ndarray, box: DrawerBox, did: str) -> np.ndarray | None:
    """Use the visible +Y face and top edge; the known fin is 3 mm thick and 20 mm tall."""
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    purple = cv2.inRange(hsv, (135, 75, 45), (169, 255, 255))
    v, u = np.nonzero((purple != 0) & (frame.depth_m > 0))
    points = transform_points(base_from_camera, frame.intrinsics.deproject(u, v, frame.depth_m[v, u]))
    row, col = box.parse(did)
    origin = np.array([box.x_front, box.center_y(col), box.bottom_z(row)])
    relative = points - origin
    # Search only the requested cell's nominal lane, without using its actual tab offset.
    region = np.all((relative >= [-.051, -.012, .004]) & (relative <= [-.035, .012, .042]), axis=1)
    points = points[region]
    if len(points) < 60:
        return None
    # The shelf shares the colour, but is broad and nearly horizontal. The fin's vertical
    # face contributes a tight mode in Y; noise and shelf pixels spread over different bins.
    lanes = np.rint(points[:, 1] / .0005).astype(int)
    bins, counts = np.unique(lanes, return_counts=True)
    for lane in bins[np.argsort(-counts)]:
        face = points[lanes == lane]
        if len(face) >= 40 and np.ptp(face[:, 2]) >= .014 and np.ptp(face[:, 0]) >= .009:
            return np.array([box.x_front - .043, np.median(face[:, 1]) - .0015,
                             np.quantile(face[:, 2], .995) - .010])
    return None
