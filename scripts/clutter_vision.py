"""Visual localization for the offline tabletop experiment. No simulator state or imports.

The CPU CLI emits prompt-free YOLOE instance masks (lossless foreground runs,
row-major, original pixels). The ranking below uses visible colour, measured
footprint and name; no proposals means no detection. VLM uses one unchanged RGB
image and returns its own box, material point and axis. Both paths project an
actual aligned metric depth sample. Geometry priors are the SU-121 nominal tool
sizes, not measurements of any particular trial.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Rule:
    name: str
    aliases: tuple[str, ...]
    footprint: tuple[float, float]  # mm; laid-flat silhouette, NOT straight wire length
    top_to_tip: float  # metres from visible upper surface to SU-121 fingertip target
    part: str
    instruction: str


RULES = {
    'pen': Rule('blue signing pen', ('pen', 'marker', 'ballpoint'), (140, 10), .005, 'barrel midpoint',
                'Point on top of the barrel at its midpoint; axis along the barrel.'),
    'dupont_wire': Rule('single red U-shaped Dupont jumper wire', ('wire', 'cable', 'jumper'), (94, 26), .00125,
                        'single black connector', 'Point at the center of either black rectangular end housing, not the red cable. Axis along that individual housing.'),
    'dupont_bundle': Rule('bundle of ten multicolored U-shaped Dupont jumper wires', ('wires', 'cables', 'bundle'), (136, 74), .00125,
                          'ganged black connector bank', 'Point on a middle shell of the straight black bank where the ten plugs line up, not the staggered loose ends. Axis along ONE plug (perpendicular to the row of plugs).'),
    'solder_spool': Rule('white round spool of solder wire', ('spool', 'reel', 'bobbin'), (55, 55), .020,
                         'flange diameter', 'Point at the center of the solid white circular flange. Axis across a diameter.'),
    'needle_nose_pliers': Rule('yellow-handled needle-nose pliers', ('pliers', 'plier', 'pincers'), (160, 40), .012,
                               'steel pivot', 'Point at the steel pivot joining the handles and jaws. Axis along the pliers from the handles towards the jaws.'),
    'tweezers': Rule('slender silver tweezers', ('tweezers', 'tweezer', 'forceps'), (120, 11), .0015,
                     'across both legs at midpoint', 'Point ON one silver leg halfway along its length, not on the table between the legs. Axis endpoints on the centerline of the pair (heel center to midpoint between the two tips).'),
    'red_tape': Rule('red roll of adhesive tape', ('tape', 'adhesive'), (68, 68), .009,
                     'front annulus wall', 'Point halfway through the red ring wall at its LEFT side, not inside the hole. Axis from the hole center through that point towards the outer edge.'),
}


def vlm_prompt(target, width=640, height=480):
    rule = RULES[target]
    return (f'In this one {width}x{height} overhead RGB image locate the {rule.name}. '
            'Report raw pixel coordinates (u right, v down, origin upper left), NOT percentages or 0-1000 coordinates. '
            f'{rule.instruction} Give a tight box around the whole target. '
            'Return exactly one JSON object with keys bbox [left,top,right,bottom], point [u,v] on visible target material, '
            'axis [[u1,v1],[u2,v2]] as two distinct points, and part (name of selected part). '
            'If absent or the requested part is not visible return {"found":false}.')


def _box(box, shape):
    b = np.asarray(box, dtype=float)
    h, w = shape
    if b.shape != (4,) or not np.isfinite(b).all() or not (0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h):
        raise ValueError('invalid image bbox')
    return b.tolist()


def _axes(points):
    # Columns form an orthonormal major/minor basis. The sign is intentionally arbitrary.
    center = points.mean(axis=0)
    _, basis = np.linalg.eigh((points - center).T @ (points - center))
    basis = basis[:, ::-1]
    local = (points - center) @ basis
    low, high = local.min(axis=0), local.max(axis=0)
    return center + basis @ ((low + high) / 2), basis, high - low


def _nearest(points, location):
    delta = points - location
    return points[np.argmin(np.einsum('ij,ij->i', delta, delta))]


def _pose(target, depth, calib, bbox, pixel, center, direction, part, latency_ms):
    """center is the desired jaw midpoint in pixels; pixel is the observed nearby surface."""
    u, v = np.rint(pixel).astype(int)
    zc = float(depth[v, u])
    if not math.isfinite(zc) or zc <= 0:
        raise ValueError('no metric depth at selected material point')
    fx, fy, cx, cy = (calib[k] for k in ('fx', 'fy', 'cx', 'cy'))
    ex, ey, ez = calib['eye']
    top = ez - zc
    table_z = calib.get('table_z', 0.)
    if top <= table_z + .0002:
        raise ValueError('selected point is not above the table')
    # For the tweezer gap the jaw midpoint is on the same height plane as the observed leg.
    x = ex + (center[0] - cx) * zc / fx
    y = ey - (center[1] - cy) * zc / fy
    z = max(table_z + .001, top - RULES[target].top_to_tip)
    angle = math.atan2(-direction[1] / fy, direction[0] / fx) % math.pi
    return dict(bbox=bbox, pixel=[int(u), int(v)], xyz=[float(x), float(y), float(z)],
                xy=[float(x), float(y)], height=float(z - table_z), axis=angle,
                part=part, depth_m=zc, latency_ms=float(latency_ms))


def vlm_pose(target, rgb, depth_m, calib, reply, latency_ms=0.0):
    """Parse one reply; no model call, retry, segmentation or truth-based snapping."""
    start = time.perf_counter()
    shape = rgb.shape[:2]
    if depth_m.shape != shape:
        raise ValueError('RGB and depth image sizes disagree')
    if isinstance(reply, str):
        reply = re.sub(r'^```(?:json)?\s*|\s*```$', '', reply.strip(), flags=re.I)
        reply = json.loads(reply)
    if not isinstance(reply, dict) or reply.get('found') is False:
        raise ValueError('no target in model reply')
    try:
        bbox = _box(reply.get('bbox'), shape)
        point, ends = (np.asarray(reply.get(k), dtype=float) for k in ('point', 'axis'))
    except (TypeError, OverflowError) as ex:
        raise ValueError('model did not return numeric coordinate arrays') from ex
    if point.shape != (2,) or ends.shape != (2, 2) or not np.isfinite(ends).all() or not np.isfinite(point).all():
        raise ValueError('invalid point or axis in model reply')
    if not isinstance(reply.get('part'), str) or not reply['part'].strip():
        raise ValueError('missing grasp part')
    h, w = shape
    limits = np.array([w - 1, h - 1])
    if (np.any(ends < 0) or np.any(ends > limits) or np.any(point < 0) or np.any(point > limits)
            or np.any(point < bbox[:2]) or np.any(point > bbox[2:])):
        raise ValueError('model point outside box or coordinates outside image')
    direction = ends[1] - ends[0]
    length = np.linalg.norm(direction)
    if length < 1:
        raise ValueError('model axis endpoints coincide')
    unit = direction / length
    center = point
    if target == 'tweezers':
        center = ends[0] + unit * ((point - ends[0]) @ unit)
        # An axis far from the observed leg is not a coherent pair of tweezer legs.
        px_per_m = max(calib['fx'], calib['fy']) / (calib['eye'][2] - calib.get('table_z', 0.))
        if np.linalg.norm(center - point) > .007 * px_per_m + 1:
            raise ValueError('tweezer point is not beside the reported axis')
    return _pose(target, depth_m, calib, bbox, point, center, unit, reply['part'],
                 latency_ms + 1000 * (time.perf_counter() - start))


def _runs(mask):
    flat = mask.ravel().astype(bool, copy=False)
    edges = np.flatnonzero(np.diff(flat, prepend=False, append=False)).reshape(-1, 2)
    edges[:, 1] -= edges[:, 0]
    return edges.tolist()


def _pixels(runs, shape):
    """Decode only foreground pixels, retaining holes and disjoint parts of an instance."""
    h, w = shape
    r = np.asarray(runs, dtype=np.int64)
    if r.size == 0:
        return np.empty((0, 2), dtype=int)
    if (r.ndim != 2 or r.shape[1] != 2 or np.any(r[:, 0] < 0) or np.any(r[:, 1] <= 0)
            or np.any(r.sum(axis=1) > w * h) or np.any(r[:-1].sum(axis=1) > r[1:, 0])):
        raise ValueError('invalid original-resolution mask runs')
    flat = np.concatenate([np.arange(i, i + n) for i, n in r])
    return np.column_stack((flat % w, flat // w))


def _components(points):
    # Connected dark regions within one wire proposal (small: only the connector pixels).
    remaining = set(map(tuple, points.tolist()))
    while remaining:
        stack = [remaining.pop()]
        region = []
        while stack:
            u, v = stack.pop()
            region.append((u, v))
            for du, dv in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                q = (u + du, v + dv)
                if q in remaining:
                    remaining.remove(q)
                    stack.append(q)
        yield np.array(region)


def _connector(dark_points, px_mm, bundle):
    # Select the observed rectangle most like one 14 x 2.5 mm shell or the 26.35 x 14 mm bank.
    expected = np.array([26.35, 14.] if bundle else [14., 2.5])
    best = None
    for region in _components(dark_points):
        if len(region) < 3:
            continue
        center, basis, extent = _axes(region)
        ratios = (extent + 1) / (px_mm * expected)
        if min(ratios) < .45 or max(ratios) > 1.8:
            continue
        error = np.abs(np.log(ratios)).sum()
        # A single plug is long along its PCA axis; the bank is wide across the plugs.
        if best is None or error < best[0]:
            best = error, _nearest(region, center), basis[:, int(bundle)]
    if best is None:
        raise ValueError('no visible connector of the requested size')
    return best[1:]


def _proposal(target, det, rgb, depth, calib):
    """Rank ONLY masked, above-table pixels. Unknown detector names can win by visual evidence."""
    shape = depth.shape
    bbox = _box(det['bbox'], shape)
    p = _pixels(det['runs'], shape)
    z = depth[p[:, 1], p[:, 0]]
    ez = calib['eye'][2]
    valid = np.isfinite(z) & (z > 0) & (ez - z > calib.get('table_z', 0.) + .0002)
    p, z = p[valid], z[valid]
    if len(p) < 5:
        return None
    px_mm = math.sqrt(calib['fx'] * calib['fy']) / (float(np.median(z)) * 1000)
    center, basis, extent = _axes(p)
    direction = basis[:, 0]
    rule = RULES[target]
    ratios = (extent + 1) / (px_mm * np.array(rule.footprint))
    if min(ratios) < .43 or max(ratios) > 1.85:
        return None
    r, g, b = rgb[p[:, 1], p[:, 0], :3].astype(float).T
    bright = np.maximum.reduce([r, g, b])
    neutral = bright - np.minimum.reduce([r, g, b]) < np.maximum(14., .18 * bright)
    red = (r > 1.4 * g) & (r > 1.4 * b)
    yellow = (r > 1.65 * b) & (g > 1.45 * b) & (g > .55 * r)
    blue = (b > 1.2 * g) & (b > 1.4 * r)
    dark = neutral & (bright < 132)
    steel = neutral & (bright > 65)
    if target == 'dupont_bundle':
        # Several coloured strands, not a single red U. Count hues with measurable support.
        hues = (red, yellow & ~red, blue, (g > 1.25 * r) & (g > 1.25 * b))
        if sum(np.count_nonzero(c) >= max(2, .015 * len(p)) for c in hues) < 2:
            return None
        color = ~neutral
    else:
        color = {'pen': blue, 'dupont_wire': red, 'red_tape': red, 'solder_spool': steel,
                 'tweezers': steel, 'needle_nose_pliers': yellow}[target]
    fraction = float(color.mean())
    if fraction < (.12 if target in ('needle_nose_pliers', 'dupont_wire', 'dupont_bundle') else .38):
        return None
    # Tight physical footprint, class hint and colour fraction rank the remaining masks.
    # A class hint alone never accepts a mask. Word boundaries prevent 'pen' matching 'opener'.
    name = det.get('name', '').lower().replace('_', ' ')
    named = any(re.search(r'\b' + re.escape(s) + r'\b', name) for s in rule.aliases)
    score = fraction - .85 * np.abs(np.log(ratios)).sum() + .55 * named + .20 * det['confidence']
    if target.startswith('dupont_'):
        try:
            point, direction = _connector(p[dark], px_mm, target == 'dupont_bundle')
        except ValueError:
            return None
        center = point
    elif target == 'red_tape':
        # Front rim (-world X): SU-121's (bore radius + outer apothem)/2 ~= 26 mm.
        material = p[color]
        center = .5 * (material.min(axis=0) + material.max(axis=0))
        point = _nearest(material, center - [26 * px_mm, 0])
        direction = point - center
        if np.linalg.norm(direction) < 14 * px_mm:
            return None
        center = point
    elif target == 'needle_nose_pliers':
        # In SU-121 the two yellow handles are centered 0.24 * length behind the steel pivot.
        handles = p[yellow].mean(axis=0)
        if (center - handles) @ direction < 0:
            direction = -direction
        if not steel.any():
            return None
        point = _nearest(p[steel], handles + .24 * 165 * px_mm * direction)
        center = point
    elif target == 'tweezers':
        # Actual observed leg for depth; pinch between both legs, never blindly sample the gap.
        center, basis, _ = _axes(p[color])
        direction = basis[:, 0]
        point = _nearest(p[color], center)
    else:
        center, basis, _ = _axes(p[color])
        point = _nearest(p[color], center)
        direction = np.array([1., 0.]) if target == 'solder_spool' else basis[:, 0]
        center = point
    return score, bbox, point, center, direction


def yolo_pose(target, rgb, depth_m, calib, record):
    """Select a per-image CPU worker detection, or raise ValueError (no hidden oracle/fallback)."""
    start = time.perf_counter()
    if depth_m.shape != rgb.shape[:2] or tuple(record['shape']) != depth_m.shape:
        raise ValueError('YOLO, RGB and aligned depth image sizes disagree')
    best = None
    for i, det in enumerate(record['detections']):
        candidate = _proposal(target, det, rgb, depth_m, calib)
        if candidate is not None and (best is None or candidate[0] > best[0]):
            best = (*candidate, i)
    if best is None:
        raise ValueError('no YOLOE mask satisfies target footprint, colour and grasp-part rules')
    score, bbox, point, center, direction, i = best
    result = _pose(target, depth_m, calib, bbox, point, center, direction, RULES[target].part,
                   record['latency_ms'] + 1000 * (time.perf_counter() - start))
    det = record['detections'][i]
    result.update(detection_index=i, detector_name=det['name'], confidence=det['confidence'], rule_score=float(score))
    return result


def main():
    parser = argparse.ArgumentParser(description='Sequential local CPU YOLOE prompt-free segmentation to JSONL')
    parser.add_argument('--weights', type=Path, required=True, help='existing local YOLOE prompt-free segmentation checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conf', type=float, default=.05)
    parser.add_argument('images', nargs='+', type=Path)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error('checkpoint must already exist locally')

    import os
    os.environ['YOLO_OFFLINE'] = 'true'
    # Ultralytics falls back to shared /tmp when the configured parent does not exist yet.
    Path(os.environ.setdefault('YOLO_CONFIG_DIR', str(args.output.parent / 'yolo-config'))).mkdir(parents=True, exist_ok=True)
    import cv2
    import torch
    from ultralytics import YOLOE

    torch.backends.mkldnn.enabled = False
    model = YOLOE(str(args.weights.resolve()))
    model.model.model[-1].end2end = False  # SU-87 CPU one-to-many + NMS baseline
    # Prompt-free checkpoints have a vocabulary compiled into their segmentation head.
    # Do not call set_classes or generate text embeddings (would change the measured model).
    if not hasattr(model.model.model[-1], 'lrpc') and 'pf' not in args.weights.stem.lower().split('-'):
        parser.error('expected a prompt-free YOLOE checkpoint (e.g. yoloe-11s-seg-pf.pt)')
    with args.output.open('x', encoding='utf-8') as out:
        for path in args.images:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'cannot read input image: {path}')
            start = time.perf_counter()
            result, = model.predict(image, device='cpu', imgsz=640, conf=args.conf,
                                    retina_masks=True, verbose=False, save=False)
            detections = []
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                if masks.shape[1:] != image.shape[:2] or len(masks) != len(result.boxes):
                    raise ValueError('YOLOE did not return aligned original-resolution masks')
                for box, cls, conf, mask in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                                result.boxes.conf.tolist(), masks):
                    detections.append(dict(bbox=box, name=result.names[int(cls)], confidence=conf,
                                           runs=_runs(mask > .5)))
            row = dict(image=str(path), shape=list(image.shape[:2]), latency_ms=1000 * (time.perf_counter() - start),
                       detections=detections)
            out.write(json.dumps(row, separators=(',', ':')) + '\n')
            out.flush()


if __name__ == '__main__':
    main()
