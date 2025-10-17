"""
Phase 8: Crack type classification on best, arbitrated polygons (Phase 6.5).

Classifies each crack polygon as longitudinal, transverse, or alligator using:
- PCA principal axis for orientation
- Best-fit ribbon coverage test to decide if the polygon is well explained by a line

Inputs (per track):
- phase6_arbitrated_frames/crack_{track_id}_best_arbitrated.json
  { "track_id", "frame_id", "polygons_final_arbitrated": [ {"polygon": [[x,y],...], "class": "crack"|...}, ... ] }

Outputs (per track):
- phase8_crack_classification/crack_{track_id}_best_classification.json
- phase8_crack_classification/crack_{track_id}_best_classification.png
"""
from typing import Dict, Any, List, Tuple, Optional
import os
import math
import random

from resource_monitor import PhaseResourceTracker
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import cv2

def _process_single_track(
    filename: str,
    phase6_5_dir: str,
    frames_dir: str,
    output_dir: str,
    save_debug: bool,
) -> Optional[Tuple[int, Dict[str, Any]]]:
    try:
        track_id_str = filename.split('_')[1]
        track_id = int(track_id_str)
    except Exception as exc:
        logger.error("[Phase8] Failed to parse track id from %s: %s", filename, exc)
        return None

    path_in = os.path.join(phase6_5_dir, filename)
    try:
        track_data = load_json(path_in)
    except Exception as exc:
        logger.error("[Phase8] Failed to load %s: %s", filename, exc)
        return None

    result = classify_single_track(track_data, frames_dir, output_dir, save_debug)
    return (track_id, result) if result is not None else None

import numpy as np

import logging

logger = logging.getLogger(__name__)

from config import (
    CRACK_CLS_EIGEN_RATIO_THRESH,
    CRACK_CLS_LINE_COVERAGE_THRESH,
    CRACK_CLS_LINE_WIDTH_FRAC,
    CRACK_CLS_HORIZONTAL_DEG_THRESH,
    CRACK_CLS_MIN_POLY_AREA,
    CRACK_CLS_EIGEN_RATIO_STRICT,
    CRACK_CLS_LINE_COVERAGE_STRICT,
    CRACK_CLS_RIBBON_SIGMA,
    CRACK_CLS_RIBBON_SIGMA_STRICT,
    CRACK_CLS_MAX_RESIDUAL_FRAC,
    CRACK_CLS_MIN_LINE_LENGTH_FRAC,
    CRACK_CLS_MIN_ELONGATION,
    CRACK_SPLIT_ENABLE,
    CRACK_SPLIT_MIN_CENTER_GAP_FRAC,
    CRACK_SPLIT_MIN_PART_FRAC,
    CRACK_SPLIT_MAX_SAMPLE_PIXELS,
    CRACK_SPLIT_OVERLAP,
    CRACK_SPLIT_OVERLAP_POLICY,
    CRACK_SPLIT_SAVE_CHILD_OVERLAYS,
    CRACK_SPLIT_SUBTRACT_LINEAR,
    CRACK_SPLIT_MORPH_JOIN,
    CRACK_SPLIT_JOIN_KERNEL_PX,
    CRACK_SPLIT_BRIDGE_JOIN,
    CRACK_SPLIT_BRIDGE_WIDTH_PX,
    CRACK_SPLIT_BRIDGE_SAMPLE_STEP,
    CRACK_SPLIT_MAX_BRIDGES,
    CRACK_CLS_VERBOSE_OVERLAY,
    CRACK_CLS_DRAW_RIBBON,
    CRACK_CLS_DRAW_AXIS,
    CRACK_CLS_DRAW_METRICS,
    CRACK_CLS_OVERLAY_ALPHA,
    CRACK_CLS_AXIS_COLOR,
    CRACK_CLS_RIBBON_COLOR,
    CRACK_STRIP_COUNT,
    CRACK_STRIP_THICKNESS_PX,
    CRACK_STRIP_MAX_LENGTH_PX,
    CRACK_STRIP_HIST_BINS,
    CRACK_STRIP_USE_CLAHE,
    CRACK_STRIP_DEBUG_COLOR,
    CRACK_STRIP_WIDTH_COLOR,
    CRACK_STRIP_OVERLAY_ALPHA,
    CRACK_STRIP_MODE,
    CRACK_STRIP_STEP_PX,
    CRACK_STRIP_MAX_STRIPS,
    CRACK_STRIP_FILTER_BY_CENTER,
    CRACK_STRIP_REQUIRE_CENTER_CROSS,
    CRACK_STRIP_CENTER_TOL_PX,
    CRACK_STRIP_CENTER_TOL_FRAC,
    CRACK_STRIP_DRAW_REJECTED,
    CRACK_STRIP_REJECTED_COLOR,
    CRACK_STRIP_MIN_CROSS_FRAC,
    CRACK_STRIP_REQUIRE_INSIDE,
    CRACK_STRIP_INSIDE_STEP_PX,
    CRACK_STRIP_KEEP_SINGLE,
    CRACK_STRIP_BOUNDARY_MARGIN_PX,
    CRACK_STRIP_BOUNDARY_MARGIN_FRAC,
    CRACK_STRIP_MIN_AXIS_DIFF_DEG,
    CRACK_STRIP_MIN_AXIS_DIFF_DEG,
    ALLIGATOR_STRIP_ENABLE,
    ALLIGATOR_DT_THRESH_FRAC,
    ALLIGATOR_NMS_KERNEL,
    ALLIGATOR_MAX_STRIPS,
    ALLIGATOR_MIN_SPACING_PX,
    ALLIGATOR_MIN_GRAD,
    POLYGON_THICKNESS_FRAC,
    FONT_SCALE_BASE,
)
from schemas import load_json, save_json
from utils import should_save_debug_outputs


def _polygon_to_ndarray(poly: List[List[int]]) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        pts = pts.reshape(-1, 2)
    # ensure finite
    if not np.all(np.isfinite(pts)):
        pts = np.nan_to_num(pts, nan=0.0, posinf=0.0, neginf=0.0)
    return pts


def _polygon_area(pts: np.ndarray) -> float:
    cnt = pts.reshape((-1, 1, 2)).astype(np.float32)
    return float(abs(cv2.contourArea(cnt)))


def _centroid(pts: np.ndarray) -> Tuple[float, float]:
    # Polygon centroid via shoelace formula; falls back to mean if area ~ 0
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    n = x.size
    if n < 3:
        return float(np.mean(x)), float(np.mean(y))
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    A = 0.5 * np.sum(cross)
    if not np.isfinite(A) or abs(A) < 1e-9:
        return float(np.mean(x)), float(np.mean(y))
    cx = (1.0 / (6.0 * A)) * np.sum((x + x_next) * cross)
    cy = (1.0 / (6.0 * A)) * np.sum((y + y_next) * cross)
    return float(cx), float(cy)


def _pca_direction(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    X = pts - np.mean(pts, axis=0, keepdims=True)
    if X.shape[0] < 2:
        # degenerate
        eigvals = np.array([1.0, 1e-6], dtype=np.float64)
        v = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        angle_deg = 0.0
        return eigvals, v, angle_deg
    C = np.cov(X.T)
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    w = w[order]
    V = V[:, order]
    vx, vy = float(V[0, 0]), float(V[1, 0])
    angle_deg = float(np.degrees(math.atan2(vy, vx)))
    return w.astype(np.float64), V.astype(np.float64), angle_deg


def _band_mask(shape: Tuple[int, int], center: Tuple[float, float], angle_deg: float, length: float, width: float) -> np.ndarray:
    H, W = shape
    cx, cy = center
    rect = ((float(cx), float(cy)), (float(length), float(width)), float(angle_deg))
    box = cv2.boxPoints(rect)
    box = np.int32(box)
    M = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(M, [box], 255)
    return M


def _coverage_ratio(poly_mask: np.ndarray, band_mask: np.ndarray) -> float:
    inter = cv2.bitwise_and(poly_mask, band_mask)
    poly_pixels = float(np.count_nonzero(poly_mask))
    if poly_pixels <= 0.0:
        return 0.0
    return float(np.count_nonzero(inter)) / poly_pixels


def _angle_to_horizontal_deg(angle_deg: float) -> float:
    a = abs(angle_deg) % 180.0
    return min(a, 180.0 - a)


def _build_poly_mask(pts: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    H, W = shape
    M = np.zeros((H, W), dtype=np.uint8)
    cnt = pts.reshape((-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(M, [cnt], 255)
    return M


def _grayscale(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    if img.ndim == 2:
        gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if CRACK_STRIP_USE_CLAHE:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return gray


def _bilinear_sample(gray: np.ndarray, x: float, y: float) -> float:
    H, W = gray.shape[:2]
    if x < 0 or y < 0 or x >= W - 1 or y >= H - 1:
        xi = int(min(max(round(x), 0), W - 1))
        yi = int(min(max(round(y), 0), H - 1))
        return float(gray[yi, xi])
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    dx = x - x0
    dy = y - y0
    I00 = float(gray[y0, x0])
    I10 = float(gray[y0, x1])
    I01 = float(gray[y1, x0])
    I11 = float(gray[y1, x1])
    I0 = I00 * (1 - dx) + I10 * dx
    I1 = I01 * (1 - dx) + I11 * dx
    return I0 * (1 - dy) + I1 * dy


def _strip_profile(gray: np.ndarray, center: Tuple[float, float], v: np.ndarray, n: np.ndarray,
                   length_px: int, thickness_px: int) -> Tuple[np.ndarray, np.ndarray, Tuple[Tuple[float, float], Tuple[float, float]]]:
    # s along perpendicular n, t along axis v
    L = int(max(2, length_px))
    T = int(max(1, thickness_px))
    # Use odd number of samples for symmetry
    S = L if L % 2 == 1 else L + 1
    half = (S - 1) // 2
    s_vals = np.arange(-half, half + 1, dtype=np.float64)
    t_half = (T - 1) / 2.0
    # Average across thickness
    prof = np.zeros_like(s_vals, dtype=np.float64)
    for i, s in enumerate(s_vals):
        acc = 0.0
        cnt = 0
        for tt in np.linspace(-t_half, t_half, num=T):
            x = center[0] + s * n[0] + tt * v[0]
            y = center[1] + s * n[1] + tt * v[1]
            acc += _bilinear_sample(gray, x, y)
            cnt += 1
        prof[i] = acc / max(1, cnt)
    # Endpoints of the full strip in image coords
    p1 = (center[0] - half * n[0], center[1] - half * n[1])
    p2 = (center[0] + half * n[0], center[1] + half * n[1])
    return prof, s_vals, (p1, p2)


def _otsu_threshold_1d(values: np.ndarray) -> float:
    vals = np.clip(values.astype(np.float32), 0, 255).astype(np.uint8)
    thresh, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(thresh)


def _width_from_profile(values: np.ndarray, s_vals: np.ndarray, thr: float) -> Tuple[float, float, float]:
    # Use band around the darkest point
    if values.size == 0:
        return 0.0, 0.0, 0.0
    idx_min = int(np.argmin(values))
    left = idx_min
    right = idx_min
    while left - 1 >= 0 and values[left - 1] <= thr:
        left -= 1
    while right + 1 < values.size and values[right + 1] <= thr:
        right += 1
    width_px = float(abs(s_vals[right] - s_vals[left]))
    return width_px, float(s_vals[left]), float(s_vals[right])


def _dt_skeleton_points(M: np.ndarray,
                        dt_thresh_frac: float,
                        nms_kernel: int,
                        max_points: int,
                        min_spacing_px: int) -> List[Tuple[float, float]]:
    # Distance transform
    dt = cv2.distanceTransform((M > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    dt_max = float(dt.max()) if dt.size else 0.0
    if dt_max <= 0:
        return []
    # Non-maximum suppression via dilation
    k = int(max(3, nms_kernel | 1))  # ensure odd
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    dil = cv2.dilate(dt, kernel)
    mask_local_max = (dt == dil)
    mask_thresh = (dt >= (float(dt_thresh_frac) * dt_max))
    peaks = np.where(mask_local_max & mask_thresh)
    pts = list(zip(peaks[1].tolist(), peaks[0].tolist()))  # (x,y)
    # Sort by DT descending
    pts.sort(key=lambda p: dt[p[1], p[0]], reverse=True)
    selected: List[Tuple[float, float]] = []
    min_d2 = float(min_spacing_px) ** 2
    for (x, y) in pts:
        ok = True
        for (sx, sy) in selected:
            dx = sx - x
            dy = sy - y
            if (dx * dx + dy * dy) < min_d2:
                ok = False
                break
        if ok:
            selected.append((float(x), float(y)))
        if len(selected) >= int(max_points):
            break
    return selected


def _measure_alligator_strips_and_draw(
    img: np.ndarray,
    pts: np.ndarray,
    overlay_debug: np.ndarray,
    color_width: Tuple[int, int, int],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    H, W = img.shape[:2]
    M = _build_poly_mask(pts, (H, W))
    gray = _grayscale(img)
    if gray is None:
        return {}, []
    # Global PCA axis for comparison
    ev_g, evecs_g, _ = _pca_direction(pts)
    axis_dir = evecs_g[:, 0]
    axis_dir = axis_dir / (np.linalg.norm(axis_dir) + 1e-9)

    centers = _dt_skeleton_points(
        M,
        dt_thresh_frac=float(ALLIGATOR_DT_THRESH_FRAC),
        nms_kernel=int(ALLIGATOR_NMS_KERNEL),
        max_points=int(ALLIGATOR_MAX_STRIPS),
        min_spacing_px=int(ALLIGATOR_MIN_SPACING_PX),
    )
    if not centers:
        return {}, []

    # Precompute DT gradient to get normals
    dt = cv2.distanceTransform((M > 0).astype(np.uint8), cv2.DIST_L2, 3).astype(np.float32)
    gx = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=3)

    strips: List[Dict[str, Any]] = []
    for (cx, cy) in centers:
        ix = int(np.clip(round(cx), 0, W - 1))
        iy = int(np.clip(round(cy), 0, H - 1))
        nx = float(gx[iy, ix])
        ny = float(gy[iy, ix])
        n_norm = math.hypot(nx, ny)
        if not np.isfinite(n_norm) or n_norm < float(ALLIGATOR_MIN_GRAD):
            continue
        n = np.array([nx, ny], dtype=np.float64) / n_norm
        v = np.array([-n[1], n[0]], dtype=np.float64)

        # March along +/- n to boundary to determine inside half-length
        def march(dir_vec: np.ndarray) -> int:
            s = 0
            while True:
                x = cx + (s + 1) * dir_vec[0]
                y = cy + (s + 1) * dir_vec[1]
                xi = int(np.clip(round(x), 0, W - 1))
                yi = int(np.clip(round(y), 0, H - 1))
                if M[yi, xi] == 0:
                    break
                s += 1
                if s > max(H, W):
                    break
            return s

        sL = march(-n)
        sR = march(+n)
        half = int(max(1, min(sL, sR)))
        if half < 1:
            continue

        # Build symmetric strip length and run profile sampling
        length_px = int(2 * half)
        prof, s_vals, (p1, p2) = _strip_profile(gray, (cx, cy), v, n, length_px, CRACK_STRIP_THICKNESS_PX)

        # Restrict to inside polygon samples
        xs_all = cx + s_vals * n[0]
        ys_all = cy + s_vals * n[1]
        xi_all = np.clip(np.round(xs_all).astype(np.int64), 0, W - 1)
        yi_all = np.clip(np.round(ys_all).astype(np.int64), 0, H - 1)
        inside_mask = (M[yi_all, xi_all] > 0)
        s_in = s_vals[inside_mask]
        prof_in = prof[inside_mask]
        if s_in.size == 0:
            continue

        # Otsu on inside samples; keep darkest contiguous segments
        hist_counts, bin_edges = np.histogram(prof_in, bins=int(CRACK_STRIP_HIST_BINS), range=(0, 255))
        thr = _otsu_threshold_1d(prof_in)
        dark_mask = (prof_in <= thr)
        segments: List[Tuple[float, float]] = []
        if np.any(dark_mask):
            idx = np.where(dark_mask)[0]
            start = idx[0]
            prev = idx[0]
            for k in idx[1:]:
                if k == prev + 1:
                    prev = k
                else:
                    segments.append((s_in[start], s_in[prev]))
                    start = k
                    prev = k
            segments.append((s_in[start], s_in[prev]))

        if not segments:
            continue

        # Apply same keeper rules: prefer s=0 crossing; discard near-boundary segments; choose single segment
        keepers = segments
        if any((min(a, b) <= 0.0 <= max(a, b)) for (a, b) in segments):
            keepers = [(a, b) for (a, b) in segments if (min(a, b) <= 0.0 <= max(a, b))]

        s_min = float(np.min(s_in))
        s_max = float(np.max(s_in))
        span = max(1e-6, s_max - s_min)
        margin = max(float(CRACK_STRIP_BOUNDARY_MARGIN_PX), float(CRACK_STRIP_BOUNDARY_MARGIN_FRAC) * span)
        interior = []
        for (a, b) in keepers:
            lo = min(a, b)
            hi = max(a, b)
            if (lo <= s_min + margin) or (hi >= s_max - margin):
                continue
            interior.append((a, b))
        if interior:
            keepers = interior
        if not keepers:
            continue
        chosen = max(keepers, key=lambda seg: abs(seg[1] - seg[0]))

        # Draw chosen segment (filter out near-parallel to global PCA axis or its horizontal reflection)
        sA, sB = chosen
        qA = (cx + sA * n[0], cy + sA * n[1])
        qB = (cx + sB * n[0], cy + sB * n[1])
        strip_dir = n / (np.linalg.norm(n) + 1e-9)
        # Compare against axis and its reflection across the horizontal axis
        axis_reflect = np.array([axis_dir[0], -axis_dir[1]], dtype=np.float64)
        axis_reflect = axis_reflect / (np.linalg.norm(axis_reflect) + 1e-9)
        cos1 = float(abs(strip_dir[0] * axis_dir[0] + strip_dir[1] * axis_dir[1]))
        cos2 = float(abs(strip_dir[0] * axis_reflect[0] + strip_dir[1] * axis_reflect[1]))
        ang1 = float(np.degrees(np.arccos(np.clip(cos1, -1.0, 1.0))))
        ang2 = float(np.degrees(np.arccos(np.clip(cos2, -1.0, 1.0))))
        if (ang1 < float(CRACK_STRIP_MIN_AXIS_DIFF_DEG)) or (ang2 < float(CRACK_STRIP_MIN_AXIS_DIFF_DEG)):
            continue
        qA_i = (int(round(qA[0])), int(round(qA[1])))
        qB_i = (int(round(qB[0])), int(round(qB[1])))
        layer = overlay_debug.copy()
        cv2.line(layer, qA_i, qB_i, color_width, 2, cv2.LINE_AA)
        overlay_debug[:] = cv2.addWeighted(layer, float(CRACK_STRIP_OVERLAY_ALPHA), overlay_debug, 1.0 - float(CRACK_STRIP_OVERLAY_ALPHA), 0)

        strips.append({
            'center_xy': [round(cx, 2), round(cy, 2)],
            'angle_deg': None,  # local normal, not a fixed angle
            'hist_bins': bin_edges.astype(float).round(2).tolist(),
            'hist_counts': [int(x) for x in hist_counts.tolist()],
            'threshold': round(thr, 2),
            'width_px': round(float(abs(sB - sA)), 2),
            'segment_xy': [[round(float(qA[0]), 2), round(float(qA[1]), 2)],
                           [round(float(qB[0]), 2), round(float(qB[1]), 2)]],
            'segments_xy': [
                [[round(float(cx + a * n[0]), 2), round(float(cy + a * n[1]), 2)],
                 [round(float(cx + b * n[0]), 2), round(float(cy + b * n[1]), 2)]]
            ],
        })

    if not strips:
        return {}, []

    widths = np.array([s['width_px'] for s in strips], dtype=np.float64)
    summary = {
        'median_px': round(float(np.median(widths)), 2),
        'p10_px': round(float(np.percentile(widths, 10)), 2),
        'p90_px': round(float(np.percentile(widths, 90)), 2),
        'count': int(widths.size),
    }
    return summary, strips


def _measure_alligator_outline_strips_and_draw(
    img: np.ndarray,
    pts: np.ndarray,
    overlay_debug: np.ndarray,
    color_width: Tuple[int, int, int],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Measure widths for alligator cracks by casting strips perpendicular to the polygon outline.

    For a subset of boundary points, compute local tangent from +/- ~5 px along the contour,
    take the inward normal, and build a symmetric strip whose endpoints reach the opposite
    side of the polygon. Sample intensity across the strip, Otsu-threshold the interior
    to find the darkest contiguous run, and draw the resulting red width segment.
    Strips too parallel to either PCA axis (PC1 or PC2) or their horizontal reflections
    are rejected.
    """
    H, W = img.shape[:2]
    M = _build_poly_mask(pts, (H, W))
    gray = _grayscale(img)
    if gray is None or np.count_nonzero(M) <= 0:
        return {}, []

    # PCA axes for orientation filtering
    ev_g, evecs_g, _ = _pca_direction(pts)
    axis1 = evecs_g[:, 0]
    axis1 = axis1 / (np.linalg.norm(axis1) + 1e-9)
    axis2 = evecs_g[:, 1]
    axis2 = axis2 / (np.linalg.norm(axis2) + 1e-9)

    # Extract dense boundary contour
    contours, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {}, []
    # pick the largest by arc length
    best_cnt = max(contours, key=lambda c: float(cv2.arcLength(c, True)))
    C = best_cnt.reshape(-1, 2).astype(np.float64)
    N = int(C.shape[0])
    if N < 5:
        return {}, []

    # Sampling params
    step = int(max(1, ALLIGATOR_MIN_SPACING_PX))
    k_tangent = 5  # ~5 px along contour for local tangent
    indices = list(range(0, N, step))
    # Limit number of strips
    if len(indices) > int(ALLIGATOR_MAX_STRIPS):
        stride = max(1, len(indices) // int(ALLIGATOR_MAX_STRIPS))
        indices = indices[::stride]

    strips: List[Dict[str, Any]] = []
    for i in indices:
        p = C[i]
        p_prev = C[(i - k_tangent) % N]
        p_next = C[(i + k_tangent) % N]
        t = p_next - p_prev
        tn = float(np.linalg.norm(t))
        if not np.isfinite(tn) or tn < 1e-6:
            continue
        t = t / tn
        n = np.array([-t[1], t[0]], dtype=np.float64)

        # Pick inward normal direction
        test = p + n  # 1 px step
        xi = int(np.clip(round(test[0]), 0, W - 1))
        yi = int(np.clip(round(test[1]), 0, H - 1))
        if M[yi, xi] <= 0:
            n = -n

        # March from boundary point p along +n to far boundary
        def march_to_boundary(start: np.ndarray, dir_vec: np.ndarray) -> Tuple[np.ndarray, int]:
            s = 0
            last_inside = start.copy()
            while True:
                s += 1
                x = start[0] + s * dir_vec[0]
                y = start[1] + s * dir_vec[1]
                xi = int(np.clip(round(x), 0, W - 1))
                yi = int(np.clip(round(y), 0, H - 1))
                if M[yi, xi] <= 0:
                    break
                last_inside[0] = x
                last_inside[1] = y
                if s > max(H, W):
                    break
            return last_inside, s

        p_far, s_far = march_to_boundary(p, n)
        total_len = float(np.hypot(*(p_far - p)))
        if total_len < 3.0:  # too thin to be reliable
            continue

        # Center strip at midpoint between near and far boundary points
        center = 0.5 * (p + p_far)
        length_px = int(round(total_len))
        # Sample strip: v along tangent, n across width
        prof, s_vals, _ = _strip_profile(gray, (float(center[0]), float(center[1])), t, n, length_px, CRACK_STRIP_THICKNESS_PX)

        # Restrict samples to inside polygon
        xs_all = center[0] + s_vals * n[0]
        ys_all = center[1] + s_vals * n[1]
        xi_all = np.clip(np.round(xs_all).astype(np.int64), 0, W - 1)
        yi_all = np.clip(np.round(ys_all).astype(np.int64), 0, H - 1)
        inside_mask = (M[yi_all, xi_all] > 0)
        s_in = s_vals[inside_mask]
        prof_in = prof[inside_mask]
        if s_in.size == 0:
            continue

        # Threshold darkest interior
        hist_counts, bin_edges = np.histogram(prof_in, bins=int(CRACK_STRIP_HIST_BINS), range=(0, 255))
        thr = _otsu_threshold_1d(prof_in)
        dark_mask = (prof_in <= thr)
        segments: List[Tuple[float, float]] = []
        if np.any(dark_mask):
            idx = np.where(dark_mask)[0]
            start = idx[0]
            prev = idx[0]
            for k in idx[1:]:
                if k == prev + 1:
                    prev = k
                else:
                    segments.append((s_in[start], s_in[prev]))
                    start = k
                    prev = k
            segments.append((s_in[start], s_in[prev]))
        if not segments:
            continue

        # Prefer s=0 crossing, then interior-only segments
        keepers = segments
        if any((min(a, b) <= 0.0 <= max(a, b)) for (a, b) in segments):
            keepers = [(a, b) for (a, b) in segments if (min(a, b) <= 0.0 <= max(a, b))]

        s_min = float(np.min(s_in))
        s_max = float(np.max(s_in))
        span = max(1e-6, s_max - s_min)
        margin = max(float(CRACK_STRIP_BOUNDARY_MARGIN_PX), float(CRACK_STRIP_BOUNDARY_MARGIN_FRAC) * span)
        interior = []
        for (a, b) in keepers:
            lo = min(a, b)
            hi = max(a, b)
            if (lo <= s_min + margin) or (hi >= s_max - margin):
                continue
            interior.append((a, b))
        if interior:
            keepers = interior
        if not keepers:
            continue
        chosen = max(keepers, key=lambda seg: abs(seg[1] - seg[0]))

        # Orientation filtering vs PC1/PC2 and their horizontal reflections
        strip_dir = n / (np.linalg.norm(n) + 1e-9)
        axes = []
        for a in (axis1, axis2):
            a = a / (np.linalg.norm(a) + 1e-9)
            axes.append(a)
            aref = np.array([a[0], -a[1]], dtype=np.float64)
            aref = aref / (np.linalg.norm(aref) + 1e-9)
            axes.append(aref)
        too_parallel = False
        for a in axes:
            cosv = float(abs(strip_dir[0] * a[0] + strip_dir[1] * a[1]))
            ang = float(np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0))))
            if ang < float(CRACK_STRIP_MIN_AXIS_DIFF_DEG):
                too_parallel = True
                break
        if too_parallel:
            continue

        # Save candidate width segment (we draw after post-filtering)
        sA, sB = chosen
        qA = (center[0] + sA * n[0], center[1] + sA * n[1])
        qB = (center[0] + sB * n[0], center[1] + sB * n[1])

        strips.append({
            'center_xy': [round(float(center[0]), 2), round(float(center[1]), 2)],
            'angle_deg': None,  # local normal
            'hist_bins': bin_edges.astype(float).round(2).tolist(),
            'hist_counts': [int(x) for x in hist_counts.tolist()],
            'threshold': round(thr, 2),
            'width_px': round(float(abs(sB - sA)), 2),
            'segment_xy': [[round(float(qA[0]), 2), round(float(qA[1]), 2)],
                           [round(float(qB[0]), 2), round(float(qB[1]), 2)]],
            'segments_xy': [
                [[round(float(center[0] + sA * n[0]), 2), round(float(center[1] + sA * n[1]), 2)],
                 [round(float(center[0] + sB * n[0]), 2), round(float(center[1] + sB * n[1]), 2)]]
            ],
        })

    if not strips:
        return {}, []

    # Post-filtering of candidates
    # 1) Remove top 10% longest and bottom 10% shortest by measured width
    n_total = len(strips)
    if n_total >= 10:
        k = int(math.floor(0.10 * n_total))
        if k > 0:
            order = np.argsort([s['width_px'] for s in strips]).tolist()
            keep_mask = np.ones(n_total, dtype=bool)
            for idx in order[:k]:
                keep_mask[idx] = False
            for idx in order[-k:]:
                keep_mask[idx] = False
            strips = [s for i, s in enumerate(strips) if keep_mask[i]]

    if not strips:
        return {}, []

    # 2) Overlap suppression on remaining strips
    # Define segment distance and overlap predicate
    def _pt_seg_dist(px, py, ax, ay, bx, by) -> float:
        apx = px - ax
        apy = py - ay
        abx = bx - ax
        aby = by - ay
        ab2 = abx * abx + aby * aby
        if ab2 <= 1e-12:
            return math.hypot(apx, apy)
        t = (apx * abx + apy * aby) / ab2
        t = max(0.0, min(1.0, t))
        qx = ax + t * abx
        qy = ay + t * aby
        return math.hypot(px - qx, py - qy)

    def _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy) -> bool:
        def orient(x1, y1, x2, y2, x3, y3):
            return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
        def on_seg(x1, y1, x2, y2, x3, y3):
            return (min(x1, x2) - 1e-9 <= x3 <= max(x1, x2) + 1e-9 and
                    min(y1, y2) - 1e-9 <= y3 <= max(y1, y2) + 1e-9)
        o1 = orient(ax, ay, bx, by, cx, cy)
        o2 = orient(ax, ay, bx, by, dx, dy)
        o3 = orient(cx, cy, dx, dy, ax, ay)
        o4 = orient(cx, cy, dx, dy, bx, by)
        if (o1 == 0 and on_seg(ax, ay, bx, by, cx, cy)) or \
           (o2 == 0 and on_seg(ax, ay, bx, by, dx, dy)) or \
           (o3 == 0 and on_seg(cx, cy, dx, dy, ax, ay)) or \
           (o4 == 0 and on_seg(cx, cy, dx, dy, bx, by)):
            return True
        return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)

    def _seg_distance(a, b, c, d) -> float:
        ax, ay = a
        bx, by = b
        cx, cy = c
        dx, dy = d
        if _segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
            return 0.0
        d1 = _pt_seg_dist(ax, ay, cx, cy, dx, dy)
        d2 = _pt_seg_dist(bx, by, cx, cy, dx, dy)
        d3 = _pt_seg_dist(cx, cy, ax, ay, bx, by)
        d4 = _pt_seg_dist(dx, dy, ax, ay, bx, by)
        return min(d1, d2, d3, d4)

    ov_thresh = float(max(2, int(ALLIGATOR_MIN_SPACING_PX)))
    m = len(strips)
    if m >= 2:
        # Build adjacency and degree counts
        adj = [[False] * m for _ in range(m)]
        deg = [0] * m
        for i in range(m):
            ai, bi = strips[i]['segment_xy']
            a = (float(ai[0]), float(ai[1]))
            b = (float(bi[0]), float(bi[1]))
            for j in range(i + 1, m):
                aj, bj = strips[j]['segment_xy']
                c = (float(aj[0]), float(aj[1]))
                d = (float(bj[0]), float(bj[1]))
                if _seg_distance(a, b, c, d) <= ov_thresh:
                    adj[i][j] = adj[j][i] = True
                    deg[i] += 1
                    deg[j] += 1

        # Find connected components
        visited = [False] * m
        components = []
        for i in range(m):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp = [i]
            while stack:
                u = stack.pop()
                for v in range(m):
                    if adj[u][v] and not visited[v]:
                        visited[v] = True
                        stack.append(v)
                        comp.append(v)
            components.append(comp)

        keep_idx = set(range(m))
        for comp in components:
            if len(comp) <= 1:
                continue
            dmax = max(deg[i] for i in comp)
            if dmax > 1:
                # Keep only those with max overlap count in this component
                for i in comp:
                    if deg[i] < dmax and i in keep_idx:
                        keep_idx.remove(i)
            else:
                # Pair-case overlaps (deg=1 edges). For each edge, drop longer one.
                # Build list of edges in this component
                to_drop = set()
                seen_pairs = set()
                for i in comp:
                    for j in comp:
                        if i < j and adj[i][j] and (deg[i] == 1 and deg[j] == 1):
                            if (i, j) in seen_pairs:
                                continue
                            seen_pairs.add((i, j))
                            wi = float(strips[i]['width_px'])
                            wj = float(strips[j]['width_px'])
                            drop = i if wi >= wj else j
                            to_drop.add(drop)
                for d_idx in to_drop:
                    if d_idx in keep_idx:
                        keep_idx.remove(d_idx)

        if keep_idx and len(keep_idx) < m:
            strips = [s for k, s in enumerate(strips) if k in keep_idx]

    if not strips:
        return {}, []

    # Draw survivors
    for s in strips:
        a, b = s['segment_xy']
        qA_i = (int(round(float(a[0]))), int(round(float(a[1]))))
        qB_i = (int(round(float(b[0]))), int(round(float(b[1]))))
        layer = overlay_debug.copy()
        cv2.line(layer, qA_i, qB_i, color_width, 2, cv2.LINE_AA)
        overlay_debug[:] = cv2.addWeighted(layer, float(CRACK_STRIP_OVERLAY_ALPHA), overlay_debug, 1.0 - float(CRACK_STRIP_OVERLAY_ALPHA), 0)

    widths = np.array([s['width_px'] for s in strips], dtype=np.float64)
    summary = {
        'median_px': round(float(np.median(widths)), 2),
        'p10_px': round(float(np.percentile(widths, 10)), 2),
        'p90_px': round(float(np.percentile(widths, 90)), 2),
        'count': int(widths.size),
    }
    return summary, strips


def _measure_strips_and_draw(
    img: np.ndarray,
    pts: np.ndarray,
    metrics: Dict[str, Any],
    overlay_debug: np.ndarray,
    color_strip: Tuple[int, int, int],
    color_width: Tuple[int, int, int],
    count: int = CRACK_STRIP_COUNT,
    thickness_px: int = CRACK_STRIP_THICKNESS_PX,
    length_px: int = CRACK_STRIP_MAX_LENGTH_PX,
    hist_bins: int = CRACK_STRIP_HIST_BINS,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    H, W = img.shape[:2]
    gray = _grayscale(img)
    if gray is None:
        return {}, []

    # Basis vectors
    v = np.asarray(metrics.get('dir_v') or [1.0, 0.0], dtype=np.float64)
    v = v / (np.linalg.norm(v) + 1e-9)
    n = np.array([-v[1], v[0]], dtype=np.float64)

    cx, cy = _centroid(pts)
    M = _build_poly_mask(pts, (H, W))
    ys, xs = np.nonzero(M)
    if xs.size == 0:
        return {}, []
    P = np.stack([xs.astype(np.float64) - cx, ys.astype(np.float64) - cy], axis=1)
    proj = np.dot(P, v)
    t_min = float(np.min(proj))
    t_max = float(np.max(proj))
    if not np.isfinite(t_min) or not np.isfinite(t_max) or t_max <= t_min:
        return {}, []

    # Build t positions
    t_positions: List[float] = []
    if CRACK_STRIP_MODE == "dense":
        step = max(1, int(CRACK_STRIP_STEP_PX))
        # create int steps in axis pixels
        start = int(math.ceil(t_min))
        end = int(math.floor(t_max))
        for t in range(start, end + 1, step):
            cx_t = cx + t * v[0]
            cy_t = cy + t * v[1]
            xi = int(round(cx_t))
            yi = int(round(cy_t))
            if 0 <= xi < W and 0 <= yi < H and M[yi, xi] > 0:
                t_positions.append(float(t))
        if len(t_positions) > CRACK_STRIP_MAX_STRIPS:
            # downsample uniformly
            stride = max(1, len(t_positions) // CRACK_STRIP_MAX_STRIPS)
            t_positions = t_positions[::stride]
    else:
        rng = random.Random(int(cx * 73856093) ^ int(cy * 19349663))  # deterministic per polygon
        for _ in range(int(count)):
            t_positions.append(rng.uniform(t_min, t_max))

    strips: List[Dict[str, Any]] = []
    half_strip = (int(max(2, length_px)) - 1) / 2.0
    for t in t_positions:
        center = (cx + t * v[0], cy + t * v[1])
        prof, s_vals, (p1, p2) = _strip_profile(gray, center, v, n, length_px, thickness_px)
        # Compute inside mask along strip
        xs_all = center[0] + s_vals * n[0]
        ys_all = center[1] + s_vals * n[1]
        xi_all = np.clip(np.round(xs_all).astype(np.int64), 0, W - 1)
        yi_all = np.clip(np.round(ys_all).astype(np.int64), 0, H - 1)
        inside_mask = (M[yi_all, xi_all] > 0)
        # Restrict to inside polygon samples
        s_in = s_vals[inside_mask]
        prof_in = prof[inside_mask]
        if s_in.size == 0:
            continue
        # Threshold darkest parts
        hist_counts, bin_edges = np.histogram(prof_in, bins=int(hist_bins), range=(0, 255))
        thr = _otsu_threshold_1d(prof_in)
        dark_mask = (prof_in <= thr)
        # Find contiguous dark segments
        segments = []
        if np.any(dark_mask):
            idx = np.where(dark_mask)[0]
            # split idx into runs
            start = idx[0]
            prev = idx[0]
            for k in idx[1:]:
                if k == prev + 1:
                    prev = k
                else:
                    segments.append((s_in[start], s_in[prev]))
                    start = k
                    prev = k
            segments.append((s_in[start], s_in[prev]))

        # If any dark segment touches the PCA line (s=0), prefer only those
        keepers = segments
        if any((min(sA, sB) <= 0.0 <= max(sA, sB)) for (sA, sB) in segments):
            keepers = [(sA, sB) for (sA, sB) in segments if (min(sA, sB) <= 0.0 <= max(sA, sB))]

        # Discard segments that touch polygon boundary along the strip (keep interior only)
        s_min = float(np.min(s_in))
        s_max = float(np.max(s_in))
        span = max(1e-6, s_max - s_min)
        margin = max(float(CRACK_STRIP_BOUNDARY_MARGIN_PX), float(CRACK_STRIP_BOUNDARY_MARGIN_FRAC) * span)
        interior = []
        for (sA, sB) in keepers:
            lo = min(sA, sB)
            hi = max(sA, sB)
            if (lo <= s_min + margin) or (hi >= s_max - margin):
                continue
            interior.append((sA, sB))
        if interior:
            keepers = interior

        # Reduce to a single segment if requested: choose one that touches s=0 if present, else longest
        chosen = None
        if keepers:
            center_touch = [(sA, sB) for (sA, sB) in keepers if (min(sA, sB) <= 0.0 <= max(sA, sB))]
            cand = center_touch if center_touch else keepers
            # choose by max length
            chosen = max(cand, key=lambda seg: abs(seg[1] - seg[0]))

        # Draw chosen dark segment in red
        longest_seg = None
        if chosen is not None:
            sA, sB = chosen
            # Angle guardrail against near-parallel to PCA axis or its horizontal reflection
            strip_dir = n / (np.linalg.norm(n) + 1e-9)
            axis_dir = v / (np.linalg.norm(v) + 1e-9)
            axis_reflect = np.array([axis_dir[0], -axis_dir[1]], dtype=np.float64)
            axis_reflect = axis_reflect / (np.linalg.norm(axis_reflect) + 1e-9)
            cos1 = float(abs(strip_dir[0] * axis_dir[0] + strip_dir[1] * axis_dir[1]))
            cos2 = float(abs(strip_dir[0] * axis_reflect[0] + strip_dir[1] * axis_reflect[1]))
            ang1 = float(np.degrees(np.arccos(np.clip(cos1, -1.0, 1.0))))
            ang2 = float(np.degrees(np.arccos(np.clip(cos2, -1.0, 1.0))))
            if (ang1 >= float(CRACK_STRIP_MIN_AXIS_DIFF_DEG)) and (ang2 >= float(CRACK_STRIP_MIN_AXIS_DIFF_DEG)):
                qA = (center[0] + sA * n[0], center[1] + sA * n[1])
                qB = (center[0] + sB * n[0], center[1] + sB * n[1])
                qA_i = (int(round(qA[0])), int(round(qA[1])))
                qB_i = (int(round(qB[0])), int(round(qB[1])))
                layer = overlay_debug.copy()
                cv2.line(layer, qA_i, qB_i, color_width, 2, cv2.LINE_AA)
                overlay_debug[:] = cv2.addWeighted(layer, float(CRACK_STRIP_OVERLAY_ALPHA), overlay_debug, 1.0 - float(CRACK_STRIP_OVERLAY_ALPHA), 0)
                longest_seg = (qA, qB)

        # Keep strip entry if any dark segment exists
        if longest_seg is not None:
            # For JSON, record all segments and longest summary width
            segments_xy = [
                [[round(float(center[0] + chosen[0] * n[0]), 2), round(float(center[1] + chosen[0] * n[1]), 2)],
                 [round(float(center[0] + chosen[1] * n[0]), 2), round(float(center[1] + chosen[1] * n[1]), 2)]]
            ]
            strips.append({
                'center_xy': [round(center[0], 2), round(center[1], 2)],
                'angle_deg': round(float(metrics.get('angle_deg', 0.0)) + 90.0, 2),  # perpendicular
                'hist_bins': bin_edges.astype(float).round(2).tolist(),
                'hist_counts': [int(x) for x in hist_counts.tolist()],
                'threshold': round(thr, 2),
                'width_px': round(float(abs(chosen[1] - chosen[0])), 2),
                'segment_xy': [[round(float(longest_seg[0][0]), 2), round(float(longest_seg[0][1]), 2)],
                               [round(float(longest_seg[1][0]), 2), round(float(longest_seg[1][1]), 2)]],
                'segments_xy': segments_xy,
            })

    widths = np.array([s['width_px'] for s in strips], dtype=np.float64)
    if widths.size == 0:
        return {}, strips
    summary = {
        'median_px': round(float(np.median(widths)), 2),
        'p10_px': round(float(np.percentile(widths, 10)), 2),
        'p90_px': round(float(np.percentile(widths, 90)), 2),
        'count': int(widths.size),
    }
    return summary, strips


def _kmeans_1d(values: np.ndarray, max_iter: int = 20) -> Tuple[float, float, float]:
    """Simple 1D k-means (k=2). Returns centers (c1<=c2) and threshold t=(c1+c2)/2."""
    v = values.astype(np.float64).reshape(-1)
    if v.size < 2:
        m = float(np.mean(v)) if v.size else 0.0
        return m, m, m
    c1 = float(np.percentile(v, 25))
    c2 = float(np.percentile(v, 75))
    if c1 == c2:
        c1 -= 1.0
        c2 += 1.0
    for _ in range(max_iter):
        t = 0.5 * (c1 + c2)
        m1 = v[v <= t]
        m2 = v[v > t]
        if m1.size == 0 or m2.size == 0:
            break
        n1 = float(np.mean(m1))
        n2 = float(np.mean(m2))
        if abs(n1 - c1) < 1e-6 and abs(n2 - c2) < 1e-6:
            c1, c2 = n1, n2
            break
        c1, c2 = n1, n2
    if c1 > c2:
        c1, c2 = c2, c1
    t = 0.5 * (c1 + c2)
    return c1, c2, t


def _attempt_split_polygon(pts: np.ndarray, image_shape: Tuple[int, int]) -> List[np.ndarray]:
    """Try to split a polygon into two along PC1 using 1D k-means thresholding on mask pixels.
    Returns [child_pts,...] if split passes heuristics; otherwise [pts]."""
    H, W = image_shape
    parent_mask = _build_poly_mask(pts, (H, W))
    parent_area = float(np.count_nonzero(parent_mask))
    if parent_area <= 0:
        return [pts]

    # PCA on outline for direction
    eigvals, eigvecs, _ = _pca_direction(pts)
    if not np.all(np.isfinite(eigvals)) or not np.all(np.isfinite(eigvecs)):
        return [pts]
    cx, cy = _centroid(pts)
    v = eigvecs[:, 0]
    vnorm = float(np.linalg.norm(v))
    if not np.isfinite(vnorm) or vnorm < 1e-9:
        return [pts]
    v = v / vnorm

    # Sample mask pixels (subsample if huge)
    ys, xs = np.nonzero(parent_mask)
    if xs.size == 0:
        return [pts]
    idx = np.arange(xs.size)
    if xs.size > CRACK_SPLIT_MAX_SAMPLE_PIXELS:
        step = int(np.ceil(xs.size / CRACK_SPLIT_MAX_SAMPLE_PIXELS))
        idx = idx[::step]
    xs_s = xs[idx].astype(np.float64)
    ys_s = ys[idx].astype(np.float64)
    P = np.stack([xs_s - cx, ys_s - cy], axis=1)
    proj = np.dot(P, v)

    # 1D k-means split
    c1, c2, t = _kmeans_1d(proj)
    L = float(np.max(proj) - np.min(proj)) if proj.size else 0.0
    if L <= 0:
        return [pts]
    gap = float(abs(c2 - c1))
    if gap < (CRACK_SPLIT_MIN_CENTER_GAP_FRAC * max(L, 1e-6)):
        return [pts]

    # Assign all mask pixels by threshold and reconstruct child masks
    # Compute projections for full set
    P_full = np.stack([xs.astype(np.float64) - cx, ys.astype(np.float64) - cy], axis=1)
    proj_full = np.dot(P_full, v)
    assign_full = proj_full > t
    M1 = np.zeros_like(parent_mask)
    M2 = np.zeros_like(parent_mask)
    # child 1
    m1_idx = np.where(~assign_full)[0]
    M1[ys[m1_idx], xs[m1_idx]] = 255
    # child 2
    m2_idx = np.where(assign_full)[0]
    M2[ys[m2_idx], xs[m2_idx]] = 255

    # Extract largest external contour for each child mask
    def largest_contour_to_poly(Mc: np.ndarray) -> Tuple[np.ndarray, float]:
        if np.count_nonzero(Mc) <= 0:
            return np.zeros((0, 2), dtype=np.float64), 0.0
        contours, _ = cv2.findContours(Mc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best = None
        best_area = 0.0
        for cnt in contours:
            a = float(cv2.contourArea(cnt))
            if a > best_area:
                best = cnt
                best_area = a
        if best is None or best_area <= 0.0:
            return np.zeros((0, 2), dtype=np.float64), 0.0
        poly = best.reshape(-1, 2).astype(np.float64)
        return poly, best_area

    child1_poly, a1 = largest_contour_to_poly(M1)
    child2_poly, a2 = largest_contour_to_poly(M2)
    if a1 <= 0 or a2 <= 0:
        return [pts]
    # Area fraction gate
    if (a1 / parent_area) < CRACK_SPLIT_MIN_PART_FRAC or (a2 / parent_area) < CRACK_SPLIT_MIN_PART_FRAC:
        return [pts]

    # Optional ribbon-based expansion that can create overlap
    if CRACK_SPLIT_OVERLAP:
        # Build child PCA and ribbons
        def child_ribbon_mask(child_poly: np.ndarray) -> Tuple[np.ndarray, float]:
            ev, evecs, ang = _pca_direction(child_poly)
            lam1_c = float(max(ev[0], 1e-9))
            lam2_c = float(max(ev[1], 1e-9))
            ratio_c = lam1_c / lam2_c if lam2_c > 0 else float('inf')
            ccx, ccy = _centroid(child_poly)
            length_c = float(2.0 * max(H, W))
            # Use non-strict ribbon width based on global params
            width_from_frac = float(CRACK_CLS_LINE_WIDTH_FRAC * min(H, W))
            width_from_pca = float(CRACK_CLS_RIBBON_SIGMA * math.sqrt(max(lam2_c, 1e-9)))
            width_c = max(width_from_frac, width_from_pca, 2.0)
            rect_c = ((float(ccx), float(ccy)), (float(length_c), float(width_c)), float(ang))
            box_c = cv2.boxPoints(rect_c)
            Bc = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(Bc, [np.int32(box_c)], 255)
            return Bc, ratio_c

        B1, r1 = child_ribbon_mask(child1_poly)
        B2, r2 = child_ribbon_mask(child2_poly)
        parent_mask_u8 = (parent_mask > 0).astype(np.uint8) * 255
        add1 = cv2.bitwise_and(parent_mask_u8, B1)
        add2 = cv2.bitwise_and(parent_mask_u8, B2)
        M1_exp = cv2.bitwise_or(M1, add1)
        M2_exp = cv2.bitwise_or(M2, add2)

        # Resolve overlap region if policy asks to assign to higher lambda
        if CRACK_SPLIT_OVERLAP_POLICY == 'assign_higher_lambda':
            overlap = cv2.bitwise_and(M1_exp, M2_exp)
            if np.count_nonzero(overlap) > 0:
                if r1 >= r2:
                    # Remove overlap from child2
                    M2_exp = cv2.bitwise_and(M2_exp, cv2.bitwise_not(overlap))
                else:
                    M1_exp = cv2.bitwise_and(M1_exp, cv2.bitwise_not(overlap))
        else:
            M1_exp = M1_exp
            M2_exp = M2_exp

        # Re-extract largest contours after expansion
        child1_poly, a1 = largest_contour_to_poly(M1_exp)
        child2_poly, a2 = largest_contour_to_poly(M2_exp)
        if a1 <= 0 or a2 <= 0:
            return [pts]

    return [child1_poly, child2_poly]


def _classify_polygon(
    pts: np.ndarray,
    image_shape: Tuple[int, int],
) -> Tuple[str, Dict[str, Any]]:
    H, W = image_shape
    area = _polygon_area(pts)
    if area < CRACK_CLS_MIN_POLY_AREA:
        return "alligator", {
            "angle_deg": 0.0,
            "elongation_ratio": 1.0,
            "line_coverage": 0.0,
        }

    eigvals, eigvecs, angle_deg = _pca_direction(pts)
    # guard NaN/Inf
    if not np.all(np.isfinite(eigvals)) or not np.all(np.isfinite(eigvecs)):
        return "alligator", {
            "angle_deg": 0.0,
            "elongation_ratio": 1.0,
            "line_coverage": 0.0,
        }
    lam1 = float(max(eigvals[0], 1e-9))
    lam2 = float(max(eigvals[1], 1e-9))
    ratio = lam1 / lam2 if lam2 > 0 else float("inf")
    ratio_ok = bool(ratio >= CRACK_CLS_MIN_ELONGATION)

    cx, cy = _centroid(pts)
    # Compute residuals to principal-axis line through centroid
    v = eigvecs[:, 0]
    vnorm = float(np.linalg.norm(v))
    if not np.isfinite(vnorm) or vnorm < 1e-12:
        v = np.array([1.0, 0.0], dtype=np.float64)
        vnorm = 1.0
    v = v / vnorm
    n = np.array([-v[1], v[0]], dtype=np.float64)
    P = pts - np.array([cx, cy], dtype=np.float64)
    proj_along = np.dot(P, v)
    L = float(np.max(proj_along) - np.min(proj_along)) if proj_along.size > 0 else 0.0
    d_perp = np.abs(np.dot(P, n))
    rmse_perp = float(np.sqrt(np.mean(d_perp ** 2)))
    min_len = float(max(1.0, CRACK_CLS_MIN_LINE_LENGTH_FRAC * min(H, W)))
    denom = max(L, min_len)
    residual_ratio = float(rmse_perp / denom)
    length = float(2.0 * max(H, W))
    # Ribbon width combines absolute fraction of frame and local minor-axis spread
    angle_h = _angle_to_horizontal_deg(angle_deg)
    sigma_k = CRACK_CLS_RIBBON_SIGMA if angle_h <= CRACK_CLS_HORIZONTAL_DEG_THRESH else CRACK_CLS_RIBBON_SIGMA_STRICT
    width_from_frac = float(CRACK_CLS_LINE_WIDTH_FRAC * min(H, W))
    width_from_pca = float(sigma_k * math.sqrt(max(lam2, 1e-6)))
    ribbon_width = max(width_from_frac, width_from_pca, 2.0)

    poly_mask = _build_poly_mask(pts, (H, W))
    # Build band mask and box points for visualization
    rect = ((float(cx), float(cy)), (float(length), float(ribbon_width)), float(angle_deg))
    box = cv2.boxPoints(rect)
    band_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(band_mask, [np.int32(box)], 255)
    coverage = _coverage_ratio(poly_mask, band_mask)

    # Residual guardrail: residual must be small relative to line length
    residual_ok = residual_ratio <= CRACK_CLS_MAX_RESIDUAL_FRAC

    # Orientation-aware gating: keep transverse as-is, make longitudinal stricter
    if angle_h <= CRACK_CLS_HORIZONTAL_DEG_THRESH:
        is_linear = residual_ok and ratio_ok and ((coverage >= CRACK_CLS_LINE_COVERAGE_THRESH) or (ratio >= CRACK_CLS_EIGEN_RATIO_THRESH))
    else:
        is_linear = residual_ok and ratio_ok and (coverage >= CRACK_CLS_LINE_COVERAGE_STRICT) and (ratio >= CRACK_CLS_EIGEN_RATIO_STRICT)
    if not is_linear:
        return "alligator", {
            "angle_deg": angle_deg,
            "elongation_ratio": ratio,
            "line_coverage": coverage,
            "residual_ratio": residual_ratio,
            "residual_rmse_px": rmse_perp,
            "line_length_px": L,
            "dir_v": [float(v[0]), float(v[1])],
            "ribbon_box": box.tolist(),
        }

    angle_h = _angle_to_horizontal_deg(angle_deg)
    if angle_h <= CRACK_CLS_HORIZONTAL_DEG_THRESH:
        ctype = "transverse"
    else:
        ctype = "longitudinal"

    # Compute principal-axis segment inside polygon for length estimates
    axis_seg_xy = None
    axis_len_px = None
    try:
        # Use projections of polygon points to get a t-range along axis; sample integer steps
        t_min = float(np.min(proj_along)) if proj_along.size else -0.0
        t_max = float(np.max(proj_along)) if proj_along.size else 0.0
        t0 = int(math.floor(t_min))
        t1 = int(math.ceil(t_max))
        if t1 >= t0:
            inside_flags = []
            ts = []
            for t in range(t0, t1 + 1):
                x = cx + t * v[0]
                y = cy + t * v[1]
                xi = int(np.clip(round(x), 0, W - 1))
                yi = int(np.clip(round(y), 0, H - 1))
                ts.append(t)
                inside_flags.append(bool(poly_mask[yi, xi] > 0))
            # Find contiguous inside run; prefer the one containing t=0 else the longest
            best = None
            best_len = -1
            current_start = None
            for i, flag in enumerate(inside_flags + [False]):  # sentinel
                if flag and current_start is None:
                    current_start = i
                if (not flag or i == len(inside_flags)) and current_start is not None:
                    start_i = current_start
                    end_i = i - 1
                    current_start = None
                    seg_t0 = ts[start_i]
                    seg_t1 = ts[end_i]
                    length_i = abs(seg_t1 - seg_t0)
                    # Prefer segment containing 0
                    contains_zero = (seg_t0 <= 0 <= seg_t1) or (seg_t1 <= 0 <= seg_t0)
                    score = (1 if contains_zero else 0, length_i)
                    if score > (1 if (best and best[2]) else 0, best_len):
                        best = (seg_t0, seg_t1, contains_zero)
                        best_len = length_i
            if best is not None:
                seg_t0, seg_t1, _ = best
                q0 = (cx + seg_t0 * v[0], cy + seg_t0 * v[1])
                q1 = (cx + seg_t1 * v[0], cy + seg_t1 * v[1])
                axis_seg_xy = [[round(float(q0[0]), 2), round(float(q0[1]), 2)],
                               [round(float(q1[0]), 2), round(float(q1[1]), 2)]]
                axis_len_px = float(math.hypot(q1[0] - q0[0], q1[1] - q0[1]))
    except Exception:
        axis_seg_xy = None
        axis_len_px = None

    return ctype, {
        "angle_deg": angle_deg,
        "elongation_ratio": ratio,
        "line_coverage": coverage,
        "residual_ratio": residual_ratio,
        "residual_rmse_px": rmse_perp,
        "line_length_px": L,
        "dir_v": [float(v[0]), float(v[1])],
        "ribbon_box": box.tolist(),
        "axis_segment_xy": axis_seg_xy,
        "axis_length_px": round(axis_len_px, 2) if axis_len_px is not None else None,
    }




def _process_track_classification(
    json_path: str,
    frames_dir: str,
    output_dir: str,
    save_debug: bool,
) -> Optional[Dict[str, Any]]:
    try:
        data = load_json(json_path)
    except Exception:
        return None

    track_id = int(data.get("track_id", -1))
    frame_id = int(data.get("frame_id", -1))
    entries = data.get("polygons_final_arbitrated", [])
    if track_id < 0 or frame_id < 0 or not entries:
        return None

    frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
    img = cv2.imread(frame_path)
    if img is None:
        return None
    H, W = img.shape[:2]

    overlay = img.copy()
    overlay_debug = overlay.copy()
    thickness = max(2, int(POLYGON_THICKNESS_FRAC * min(H, W)))
    font_scale = float(max(0.3, FONT_SCALE_BASE * (min(H, W) / 600.0)))

    results: List[Dict[str, Any]] = []
    all_child_overlays: List[str] = []
    totals_local: Dict[str, int] = {"longitudinal": 0, "transverse": 0, "alligator": 0}

    for src_idx, entry in enumerate(entries):
        if str(entry.get("class", "")).lower() != "crack":
            continue
        poly = entry.get("polygon") or []
        if not poly:
            continue
        pts = _polygon_to_ndarray(poly)

        ctype0, metrics0 = _classify_polygon(pts, (H, W))

        use_children = False
        child_set: List[Dict[str, Any]] = []

        if CRACK_SPLIT_ENABLE:
            children = _attempt_split_polygon(pts, (H, W))
            if len(children) == 2:
                ctype1, metrics1 = _classify_polygon(children[0], (H, W))
                ctype2, metrics2 = _classify_polygon(children[1], (H, W))
                if ctype1 != ctype2:
                    if CRACK_SPLIT_SUBTRACT_LINEAR and ((ctype1 in ("transverse", "longitudinal")) ^ (ctype2 in ("transverse", "longitudinal"))):
                        if ctype1 in ("transverse", "longitudinal"):
                            poly_L, ctype_L, metrics_L = children[0], ctype1, metrics1
                            poly_O, ctype_O, metrics_O = children[1], ctype2, metrics2
                        else:
                            poly_L, ctype_L, metrics_L = children[1], ctype2, metrics2
                            poly_O, ctype_O, metrics_O = children[0], ctype1, metrics1
                        mask_L = _build_poly_mask(poly_L, (H, W))
                        mask_O = _build_poly_mask(poly_O, (H, W))
                        mask_O_clean = cv2.bitwise_and(mask_O, cv2.bitwise_not(mask_L))
                        if CRACK_SPLIT_MORPH_JOIN and CRACK_SPLIT_JOIN_KERNEL_PX > 0:
                            kernel_size = max(1, int(CRACK_SPLIT_JOIN_KERNEL_PX))
                            if kernel_size % 2 == 0:
                                kernel_size += 1
                            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
                            mask_O_clean = cv2.morphologyEx(mask_O_clean, cv2.MORPH_CLOSE, kernel)
                        contours, _ = cv2.findContours(mask_O_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        poly_O_join = None
                        best_area = 0.0
                        if len(contours) == 1:
                            best = contours[0]
                            best_area = float(cv2.contourArea(best))
                            if best_area > 0.0:
                                poly_O_join = best.reshape(-1, 2).astype(np.float64)
                        elif len(contours) > 1:
                            if CRACK_SPLIT_BRIDGE_JOIN and CRACK_SPLIT_MAX_BRIDGES > 0:
                                bridges = 0
                                while bridges < CRACK_SPLIT_MAX_BRIDGES:
                                    contours, _ = cv2.findContours(mask_O_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                    if len(contours) <= 1:
                                        break
                                    samples: List[np.ndarray] = []
                                    for cnt in contours:
                                        pts_c = cnt.reshape(-1, 2)
                                        step = max(1, int(CRACK_SPLIT_BRIDGE_SAMPLE_STEP))
                                        samples.append(pts_c[::step])
                                    min_d2 = float("inf")
                                    pa = None
                                    pb = None
                                    for i in range(len(samples)):
                                        Ai = samples[i]
                                        for j in range(i + 1, len(samples)):
                                            Bj = samples[j]
                                            for k in range(Ai.shape[0]):
                                                a = Ai[k]
                                                d2s = np.sum((Bj - a) ** 2, axis=1)
                                                idx = int(np.argmin(d2s)) if d2s.size else 0
                                                d2 = float(d2s[idx]) if d2s.size else float("inf")
                                                if d2 < min_d2:
                                                    min_d2 = d2
                                                    pa = a
                                                    pb = Bj[idx] if Bj.size else None
                                    if pa is None or pb is None or not np.isfinite(min_d2):
                                        break
                                    cv2.line(
                                        mask_O_clean,
                                        (int(pa[0]), int(pa[1])),
                                        (int(pb[0]), int(pb[1])),
                                        255,
                                        thickness=max(1, int(CRACK_SPLIT_BRIDGE_WIDTH_PX)),
                                    )
                                    bridges += 1
                                contours, _ = cv2.findContours(mask_O_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                            best = None
                            best_area = 0.0
                            for cnt in contours:
                                area = float(cv2.contourArea(cnt))
                                if area > best_area:
                                    best = cnt
                                    best_area = area
                            if best is not None and best_area > 0.0:
                                poly_O_join = best.reshape(-1, 2).astype(np.float64)
                        child_set = []
                        child_set.append({
                            'pts': poly_L,
                            'ctype': ctype_L,
                            'metrics': metrics_L,
                            'child_index': 1,
                            'role': 'linear',
                            'split_group_id': src_idx,
                        })
                        if poly_O_join is not None and best_area >= CRACK_CLS_MIN_POLY_AREA:
                            ctype_O2, metrics_O2 = _classify_polygon(poly_O_join, (H, W))
                            child_set.append({
                                'pts': poly_O_join,
                                'ctype': ctype_O2,
                                'metrics': metrics_O2,
                                'child_index': 2,
                                'role': 'leftover',
                                'split_group_id': src_idx,
                            })
                            use_children = True
                        else:
                            use_children = False
                    else:
                        use_children = True
                        child_set = [
                            {
                                'pts': children[0],
                                'ctype': ctype1,
                                'metrics': metrics1,
                                'child_index': 1,
                                'role': 'split_part',
                                'split_group_id': src_idx,
                            },
                            {
                                'pts': children[1],
                                'ctype': ctype2,
                                'metrics': metrics2,
                                'child_index': 2,
                                'role': 'split_part',
                                'split_group_id': src_idx,
                            },
                        ]
        if not child_set:
            child_set = [{
                'pts': pts,
                'ctype': ctype0,
                'metrics': metrics0,
                'child_index': None,
                'role': 'original',
                'split_group_id': None,
            }]

        for idx_child, child in enumerate(child_set):
            pts_sub = np.asarray(child['pts'], dtype=np.float64)
            ctype = child['ctype']
            metrics = child['metrics']

            cx, cy = _centroid(pts_sub)
            color = (0, 200, 0) if ctype == "longitudinal" else (0, 140, 255) if ctype == "transverse" else (0, 0, 255)
            side = "left" if (cx < W * 0.5) else "right"
            tx = int(min(max(cx + 5, 5), W - 5))
            ty = int(min(max(cy, 5), H - 5))

            cv2.polylines(overlay, [pts_sub.reshape(-1, 1, 2).astype(np.int32)], True, color, thickness, cv2.LINE_AA)

            child_overlay_path = None
            if use_children and CRACK_SPLIT_SAVE_CHILD_OVERLAYS and save_debug:
                child_img = overlay.copy()
                cv2.polylines(child_img, [pts_sub.reshape(-1, 1, 2).astype(np.int32)], True, color, max(1, thickness), cv2.LINE_AA)
                label = f"{ctype} #{idx_child+1}"
                cv2.putText(child_img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness // 2), cv2.LINE_AA)
                child_overlay_path = os.path.join(
                    output_dir,
                    f"crack_{track_id:06d}_best_classification_child_{idx_child+1}.png",
                )
                cv2.imwrite(child_overlay_path, child_img)
                all_child_overlays.append(child_overlay_path)

            width_summary = None
            width_strips = None
            if ctype in ("longitudinal", "transverse"):
                try:
                    width_summary, width_strips = _measure_strips_and_draw(
                        img,
                        pts_sub,
                        metrics,
                        overlay_debug,
                        color_strip=CRACK_STRIP_DEBUG_COLOR,
                        color_width=CRACK_STRIP_WIDTH_COLOR,
                    )
                    if not width_summary:
                        width_summary = None
                    if not width_strips:
                        width_strips = None
                except Exception:
                    width_summary = None
                    width_strips = None
            elif ctype == "alligator" and ALLIGATOR_STRIP_ENABLE:
                try:
                    width_summary, width_strips = _measure_alligator_outline_strips_and_draw(
                        img,
                        pts_sub,
                        overlay_debug,
                        CRACK_STRIP_WIDTH_COLOR,
                    )
                    if not width_summary:
                        width_summary = None
                    if not width_strips:
                        width_strips = None
                except Exception:
                    width_summary = None
                    width_strips = None

            if CRACK_CLS_VERBOSE_OVERLAY:
                if CRACK_CLS_DRAW_RIBBON and ("ribbon_box" in metrics):
                    ribbon_pts = np.int32(np.asarray(metrics["ribbon_box"]))
                    layer = overlay_debug.copy()
                    cv2.fillPoly(layer, [ribbon_pts], CRACK_CLS_RIBBON_COLOR)
                    overlay_debug = cv2.addWeighted(layer, CRACK_CLS_OVERLAY_ALPHA, overlay_debug, 1.0 - CRACK_CLS_OVERLAY_ALPHA, 0)
                    cv2.polylines(overlay_debug, [ribbon_pts], isClosed=True, color=CRACK_CLS_RIBBON_COLOR, thickness=max(1, thickness // 2))

                if CRACK_CLS_DRAW_AXIS and ("dir_v" in metrics):
                    dv = np.asarray(metrics["dir_v"], dtype=np.float64)
                    dv = dv / (np.linalg.norm(dv) + 1e-9)
                    half = max(H, W)
                    p1 = (int(cx - dv[0] * half), int(cy - dv[1] * half))
                    p2 = (int(cx + dv[0] * half), int(cy + dv[1] * half))
                    cv2.line(overlay_debug, p1, p2, CRACK_CLS_AXIS_COLOR, max(1, thickness // 2), cv2.LINE_AA)

                if CRACK_CLS_DRAW_METRICS:
                    lines = [
                        f"{ctype} ({metrics['angle_deg']:.0f}°)",
                        f"cov={metrics['line_coverage']:.2f}  resid={metrics.get('residual_ratio',0.0):.2f}",
                        f"lambda={metrics['elongation_ratio']:.1f}  L={metrics.get('line_length_px',0.0):.0f}px",
                    ]
                    y0 = int(min(H - 5, cy + 5))
                    for i, line in enumerate(lines):
                        y = y0 + i * int(16 * font_scale + 8)
                        cv2.putText(overlay_debug, line, (tx, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness // 2), cv2.LINE_AA)

            result_entry: Dict[str, Any] = {
                "polygon": pts_sub.astype(float).round(2).tolist(),
                "type": ctype,
                "angle_deg": round(float(metrics["angle_deg"]), 2),
                "elongation_ratio": round(float(metrics["elongation_ratio"]), 3),
                "line_coverage": round(float(metrics["line_coverage"]), 3),
                "residual_ratio": round(float(metrics.get("residual_ratio", 0.0)), 3),
                "residual_rmse_px": round(float(metrics.get("residual_rmse_px", 0.0)), 2),
                "line_length_px": round(float(metrics.get("line_length_px", 0.0)), 2),
                "centroid": [round(float(cx), 2), round(float(cy), 2)],
                "side": side,
                "source_index": src_idx,
                "origin": child.get('role') if use_children else 'original',
            }
            if ctype in ("longitudinal", "transverse"):
                if metrics.get("axis_segment_xy") is not None:
                    result_entry["axis_segment_xy"] = metrics.get("axis_segment_xy")
                if metrics.get("axis_length_px") is not None:
                    result_entry["axis_length_px"] = metrics.get("axis_length_px")
            if child.get('split_group_id') is not None:
                result_entry["split_group_id"] = int(child.get('split_group_id'))
            if child.get('child_index') is not None:
                result_entry["split_child_index"] = int(child.get('child_index'))
            if child_overlay_path is not None:
                result_entry["overlay_path"] = child_overlay_path
            if width_summary is not None:
                result_entry["width_summary"] = width_summary
            if width_strips is not None:
                result_entry["strip_profiles"] = width_strips

            results.append(result_entry)
            totals_local[ctype] = totals_local.get(ctype, 0) + 1

    summary = {
        "longitudinal": int(sum(1 for r in results if r["type"] == "longitudinal")),
        "transverse": int(sum(1 for r in results if r["type"] == "transverse")),
        "alligator": int(sum(1 for r in results if r["type"] == "alligator")),
    }

    totals_local.setdefault("longitudinal", 0)
    totals_local.setdefault("transverse", 0)
    totals_local.setdefault("alligator", 0)

    out_json_path = os.path.join(output_dir, f"crack_{track_id:06d}_best_classification.json")

    if not results:
        out_json = {
            "track_id": track_id,
            "frame_id": frame_id,
            "polygons": [],
            "summary": summary,
        }
        save_json(out_json, out_json_path)
        return {
            "track_id": track_id,
            "processed": True,
            "overlay_written": False,
            "totals": totals_local,
            "summary": summary,
        }

    out_img_path = os.path.join(output_dir, f"crack_{track_id:06d}_best_classification.png")
    cv2.imwrite(out_img_path, overlay)
    out_debug_path = None
    if CRACK_CLS_VERBOSE_OVERLAY and save_debug:
        out_debug_path = os.path.join(output_dir, f"crack_{track_id:06d}_best_classification_debug.png")
        cv2.imwrite(out_debug_path, overlay_debug)

    out_json = {
        "track_id": track_id,
        "frame_id": frame_id,
        "polygons": results,
        "summary": summary,
        "overlay_path": out_img_path,
        "overlay_debug_path": out_debug_path,
    }
    if all_child_overlays:
        out_json["child_overlays"] = all_child_overlays
    save_json(out_json, out_json_path)

    return {
        "track_id": track_id,
        "processed": True,
        "overlay_written": True,
        "totals": totals_local,
        "summary": summary,
    }


def classify_cracks_phase8(
    phase6_5_dir: str = "phase6_arbitrated_frames",
    frames_dir: str = "video_frames",
    output_dir: str = "phase8_crack_classification",
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    with PhaseResourceTracker("phase8", logger) as tracker:
        os.makedirs(output_dir, exist_ok=True)

        if not os.path.exists(phase6_5_dir):
            return {"status": "no_input", "reason": f"missing_dir:{phase6_5_dir}"}

        track_files = sorted([
            f for f in os.listdir(phase6_5_dir)
            if f.startswith("crack_") and f.endswith("_best_arbitrated.json")
        ])

        if not track_files:
            return {"status": "no_input", "reason": "no_arbitrated_json"}

        results: Dict[int, Dict[str, Any]] = {}
        save_debug = should_save_debug_outputs()

        if num_workers is None:
            cpu_count = os.cpu_count() or 1
            throttled = max(1, cpu_count - 2)
            max_workers = min(len(track_files), throttled)
            logger.info(
                "[Phase8] Using %d workers (cpu_count=%d, throttle=1/3)",
                max_workers,
                cpu_count,
            )
        else:
            max_workers = max(1, num_workers)

        if max_workers <= 1:
            for idx, fname in enumerate(track_files, 1):
                result = _process_single_track(fname, phase6_5_dir, frames_dir, output_dir, save_debug)
                if result is not None:
                    track_id, data = result
                    results[track_id] = data
                if idx % 10 == 0:
                    tracker.record()
        else:
            pending = {fname: fname for fname in track_files}
            fallback_due_to_pool = False

            try:
                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(_process_single_track, fname, phase6_5_dir, frames_dir, output_dir, save_debug): fname
                        for fname in track_files
                    }
                    for processed_idx, future in enumerate(as_completed(futures), 1):
                        fname = futures[future]
                        try:
                            result = future.result()
                            if result is not None:
                                track_id, data = result
                                results[track_id] = data
                            pending.pop(fname, None)
                        except Exception as exc:  # noqa: BLE001
                            logger.error("[Phase8] Worker failed for %s: %s", fname, exc)
                            pending.pop(fname, None)
                            try:
                                result = _process_single_track(fname, phase6_5_dir, frames_dir, output_dir, save_debug)
                                if result is not None:
                                    track_id, data = result
                                    results[track_id] = data
                            except Exception as inline_exc:  # noqa: BLE001
                                logger.error("[Phase8] Inline retry failed for %s: %s", fname, inline_exc)
                        if processed_idx % 10 == 0:
                            tracker.record()
            except BrokenProcessPool as exc:
                logger.warning("[Phase8] Process pool unusable: %s", exc)
                fallback_due_to_pool = True

            if fallback_due_to_pool and pending:
                logger.warning("[Phase8] Falling back to inline processing for %d tracks", len(pending))
                for idx, fname in enumerate(list(pending.keys()), 1):
                    try:
                        result = _process_single_track(fname, phase6_5_dir, frames_dir, output_dir, save_debug)
                        if result is not None:
                            track_id, data = result
                            results[track_id] = data
                    except Exception as inline_exc:  # noqa: BLE001
                        logger.error("[Phase8] Inline fallback failed for %s: %s", fname, inline_exc)
                    if idx % 10 == 0:
                        tracker.record()

        tracker.record()
        return {
            "status": "completed",
            "output_dir": output_dir,
            "tracks_processed": len(results)
        }
