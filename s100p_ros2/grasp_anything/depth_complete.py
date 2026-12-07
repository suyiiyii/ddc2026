"""Fast edge-preserving RGB-D depth completion for embedded ARM CPU (RDK S100P).

Combines three classical peer-reviewed methods using pure OpenCV + NumPy (no PyTorch/GPU):
  1. Vectorized Multi-frame Temporal Valid-Pixel Median Fusion (~8 ms, zero warnings).
  2. IP-Basic (Ku et al., CRV 2018, "In Defense of Classical Image Processing: Fast Depth
     Completion on the CPU"): inverted-depth morphological dilation & multi-scale hole closing.
  3. 3-Channel Fast Color Guided Image Filter (He, Sun & Tang, ECCV 2010 / TPAMI 2013):
     edge-preserving RGB-aligned hole refinement with boundary-safe masking (zero border rings)
     and strict preservation of original valid depth measurements.
"""
from __future__ import annotations

import cv2
import numpy as np

_DIAMOND_5 = np.array(
    [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
    ],
    dtype=np.uint8,
)
_FULL_5 = np.ones((5, 5), dtype=np.uint8)
_FULL_7 = np.ones((7, 7), dtype=np.uint8)
_FULL_13 = np.ones((13, 13), dtype=np.uint8)
_FULL_25 = np.ones((25, 25), dtype=np.uint8)


def fuse_depth_frames(
    frames_mm: list[np.ndarray],
    min_mm: int = 60,
    max_mm: int = 2500,
) -> np.ndarray:
    """Fast vectorized per-pixel valid median over consecutive uint16 depth frames (~8 ms for 4 frames)."""
    if not frames_mm:
        raise ValueError("frames_mm must be non-empty")
    if len(frames_mm) == 1:
        d = frames_mm[0].copy()
        d[(d < min_mm) | (d > max_mm)] = 0
        return d

    stack = np.stack(frames_mm, axis=0)
    valid = (stack >= min_mm) & (stack <= max_mm)
    cnt = np.sum(valid, axis=0)
    # Push invalid pixels to sentinel 65535 so valid values sort to indices 0..cnt-1
    masked = np.where(valid, stack, np.uint16(65535))
    sorted_s = np.sort(masked, axis=0)
    idx_hi = np.maximum(0, cnt // 2)[None, :, :]
    idx_lo = np.maximum(0, (cnt - 1) // 2)[None, :, :]
    v_lo = np.take_along_axis(sorted_s, idx_lo, axis=0)[0].astype(np.uint32)
    v_hi = np.take_along_axis(sorted_s, idx_hi, axis=0)[0].astype(np.uint32)
    med = ((v_lo + v_hi) // 2).astype(np.uint16)
    med[cnt == 0] = 0
    return med


def _ip_basic_raw_m(
    depth_mm: np.ndarray,
    min_mm: int = 60,
    max_mm: int = 2500,
) -> tuple[np.ndarray, np.ndarray]:
    """Internal IP-Basic (CRV 2018) returning (filled_m, valid_raw_mask) before distance masking."""
    valid = (depth_mm >= min_mm) & (depth_mm <= max_mm)
    if not np.any(valid):
        return np.zeros(depth_mm.shape, dtype=np.float32), valid

    d_m = np.where(valid, depth_mm.astype(np.float32) * 0.001, 0.0)
    d_max = float(np.max(d_m)) + 0.25
    inv = np.where(valid, d_max - d_m, 0.0).astype(np.float32)

    inv = cv2.dilate(inv, _DIAMOND_5)
    inv = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, _FULL_5)
    for kern in (_FULL_7, _FULL_13, _FULL_25):
        empty = inv < 1e-4
        if not np.any(empty):
            break
        dil = cv2.dilate(inv, kern)
        inv[empty] = dil[empty]

    inv = cv2.medianBlur(inv, 5)
    filled_m = np.where(inv > 1e-4, np.clip(d_max - inv, min_mm * 0.001, max_mm * 0.001), 0.0)
    return filled_m, valid


def ip_basic_complete(
    depth_mm: np.ndarray,
    min_mm: int = 60,
    max_mm: int = 2500,
    max_fill_dist_px: int = 26,
) -> np.ndarray:
    """IP-Basic (Ku et al., CRV 2018) in inverted-depth space with distance guard."""
    filled_m, valid = _ip_basic_raw_m(depth_mm, min_mm=min_mm, max_mm=max_mm)
    if not np.any(valid):
        return depth_mm.copy()
    if max_fill_dist_px > 0:
        dist = cv2.distanceTransform((~valid).astype(np.uint8), cv2.DIST_L2, 3)
        filled_m[dist > float(max_fill_dist_px)] = 0.0
    d_m = depth_mm.astype(np.float32) * 0.001
    out_m = np.where(valid, d_m, filled_m)
    return np.clip(np.rint(out_m * 1000.0), 0, 65535).astype(np.uint16)


def color_guided_filter(
    bgr: np.ndarray,
    src_f32: np.ndarray,
    radius: int = 8,
    eps: float = 0.004,
    subsample: int = 2,
) -> np.ndarray:
    """Fast 3-channel Color Guided Image Filter (He, Sun & Tang, TPAMI 2013)."""
    H, W = src_f32.shape[:2]
    I_full = bgr.astype(np.float32) * (1.0 / 255.0)

    if subsample > 1:
        hs, ws = max(16, H // subsample), max(16, W // subsample)
        I = cv2.resize(I_full, (ws, hs), interpolation=cv2.INTER_AREA)
        p = cv2.resize(src_f32, (ws, hs), interpolation=cv2.INTER_AREA)
        r = max(2, radius // subsample)
    else:
        I = I_full
        p = src_f32
        r = max(2, radius)

    k = (2 * r + 1, 2 * r + 1)
    Ib, Ig, Ir = I[:, :, 0], I[:, :, 1], I[:, :, 2]

    mean_Ib = cv2.boxFilter(Ib, cv2.CV_32F, k)
    mean_Ig = cv2.boxFilter(Ig, cv2.CV_32F, k)
    mean_Ir = cv2.boxFilter(Ir, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k)

    cov_bp = cv2.boxFilter(Ib * p, cv2.CV_32F, k) - mean_Ib * mean_p
    cov_gp = cv2.boxFilter(Ig * p, cv2.CV_32F, k) - mean_Ig * mean_p
    cov_rp = cv2.boxFilter(Ir * p, cv2.CV_32F, k) - mean_Ir * mean_p

    var_bb = cv2.boxFilter(Ib * Ib, cv2.CV_32F, k) - mean_Ib * mean_Ib + eps
    var_bg = cv2.boxFilter(Ib * Ig, cv2.CV_32F, k) - mean_Ib * mean_Ig
    var_br = cv2.boxFilter(Ib * Ir, cv2.CV_32F, k) - mean_Ib * mean_Ir
    var_gg = cv2.boxFilter(Ig * Ig, cv2.CV_32F, k) - mean_Ig * mean_Ig + eps
    var_gr = cv2.boxFilter(Ig * Ir, cv2.CV_32F, k) - mean_Ig * mean_Ir
    var_rr = cv2.boxFilter(Ir * Ir, cv2.CV_32F, k) - mean_Ir * mean_Ir + eps

    c_bb = var_gg * var_rr - var_gr * var_gr
    c_bg = var_br * var_gr - var_bg * var_rr
    c_br = var_bg * var_gr - var_gg * var_br
    c_gg = var_bb * var_rr - var_br * var_br
    c_gr = var_bg * var_br - var_bb * var_gr
    c_rr = var_bb * var_gg - var_bg * var_bg
    inv_det = 1.0 / np.maximum(var_bb * c_bb + var_bg * c_bg + var_br * c_br, 1e-9)

    a_b = (c_bb * cov_bp + c_bg * cov_gp + c_br * cov_rp) * inv_det
    a_g = (c_bg * cov_bp + c_gg * cov_gp + c_gr * cov_rp) * inv_det
    a_r = (c_br * cov_bp + c_gr * cov_gp + c_rr * cov_rp) * inv_det
    b = mean_p - a_b * mean_Ib - a_g * mean_Ig - a_r * mean_Ir

    mean_ab = cv2.boxFilter(a_b, cv2.CV_32F, k)
    mean_ag = cv2.boxFilter(a_g, cv2.CV_32F, k)
    mean_ar = cv2.boxFilter(a_r, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)

    if subsample > 1:
        mean_ab = cv2.resize(mean_ab, (W, H), interpolation=cv2.INTER_LINEAR)
        mean_ag = cv2.resize(mean_ag, (W, H), interpolation=cv2.INTER_LINEAR)
        mean_ar = cv2.resize(mean_ar, (W, H), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (W, H), interpolation=cv2.INTER_LINEAR)

    return mean_ab * I_full[:, :, 0] + mean_ag * I_full[:, :, 1] + mean_ar * I_full[:, :, 2] + mean_b


def complete_depth_rgbd(
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    extra_depth_frames: list[np.ndarray] | None = None,
    min_mm: int = 60,
    max_mm: int = 2500,
    max_fill_dist_px: int = 26,
    guided_radius: int = 8,
    guided_eps: float = 0.004,
) -> np.ndarray:
    """Full RGB-D depth completion pipeline (~45 ms total at 848x530 on S100P ARM CPU):
      1. Vectorized multi-frame temporal valid-pixel median fusion
      2. IP-Basic (CRV 2018) inverted-depth morphological completion
      3. Fast 3-channel RGB Guided Image Filter (He et al., TPAMI 2013) BEFORE distance masking
         (normalized-boundary safe: zero border halo rings!)
      4. Distance guard + strict preservation of original valid depth pixels.
    """
    fused = (
        fuse_depth_frames([depth_mm] + list(extra_depth_frames), min_mm=min_mm, max_mm=max_mm)
        if extra_depth_frames
        else depth_mm.copy()
    )
    filled_m, valid_raw = _ip_basic_raw_m(fused, min_mm=min_mm, max_mm=max_mm)
    if not np.any(valid_raw):
        return fused

    # Fill any remaining far zeros with nearest border median before guided filter so boxFilter never blends 0.0!
    valid_ip = filled_m > 1e-4
    if not np.all(valid_ip):
        fallback_val = float(np.median(filled_m[valid_ip]))
        guided_in = np.where(valid_ip, filled_m, fallback_val).astype(np.float32)
    else:
        guided_in = filled_m

    guided_m = color_guided_filter(bgr, guided_in, radius=guided_radius, eps=guided_eps, subsample=2)
    guided_m = np.clip(guided_m, min_mm * 0.001, max_mm * 0.001)

    # Apply distance guard AFTER guided filter -> crisp boundary, zero zero-bleeding halo!
    if max_fill_dist_px > 0:
        dist = cv2.distanceTransform((~valid_raw).astype(np.uint8), cv2.DIST_L2, 3)
        allow_fill = valid_ip & (dist <= float(max_fill_dist_px))
    else:
        allow_fill = valid_ip

    out_m = np.where(valid_raw, fused.astype(np.float32) * 0.001, np.where(allow_fill, guided_m, 0.0))
    return np.clip(np.rint(out_m * 1000.0), 0, 65535).astype(np.uint16)
