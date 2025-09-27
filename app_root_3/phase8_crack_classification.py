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
from typing import Dict, Any, List, Tuple
import os
import math

import cv2
import numpy as np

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
    POLYGON_THICKNESS_FRAC,
    FONT_SCALE_BASE,
)
from schemas import load_json, save_json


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
    return ctype, {
        "angle_deg": angle_deg,
        "elongation_ratio": ratio,
        "line_coverage": coverage,
        "residual_ratio": residual_ratio,
        "residual_rmse_px": rmse_perp,
        "line_length_px": L,
        "dir_v": [float(v[0]), float(v[1])],
        "ribbon_box": box.tolist(),
    }


def classify_cracks_phase8(
    phase6_5_dir: str = "phase6_arbitrated_frames",
    frames_dir: str = "video_frames",
    output_dir: str = "phase8_crack_classification",
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    written = 0
    totals = {"longitudinal": 0, "transverse": 0, "alligator": 0}
    processed_tracks = 0

    if not os.path.exists(phase6_5_dir):
        return {"status": "no_input", "reason": f"missing_dir:{phase6_5_dir}"}

    for name in os.listdir(phase6_5_dir):
        if not (name.startswith("crack_") and name.endswith("_best_arbitrated.json")):
            continue
        json_path = os.path.join(phase6_5_dir, name)
        try:
            data = load_json(json_path)
        except Exception:
            continue

        track_id = int(data.get("track_id", -1))
        frame_id = int(data.get("frame_id", -1))
        entries = data.get("polygons_final_arbitrated", [])
        if frame_id < 0 or not entries:
            continue

        frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
        img = cv2.imread(frame_path)
        if img is None:
            continue
        H, W = img.shape[:2]

        overlay = img.copy()
        overlay_debug = overlay.copy()
        thickness = max(2, int(POLYGON_THICKNESS_FRAC * min(H, W)))
        font_scale = float(max(0.3, FONT_SCALE_BASE * (min(H, W) / 600.0)))

        results: List[Dict[str, Any]] = []
        all_child_overlays: List[str] = []
        for src_idx, e in enumerate(entries):
            if str(e.get("class", "")).lower() != "crack":
                continue
            poly = e.get("polygon") or []
            if not poly:
                continue
            pts = _polygon_to_ndarray(poly)

            # Classify original polygon first
            ctype0, metrics0 = _classify_polygon(pts, (H, W))

            use_children = False
            # Each child item: { 'pts': np.ndarray, 'ctype': str, 'metrics': dict, 'child_index': int, 'role': str }
            child_set: List[Dict[str, Any]] = []

            if CRACK_SPLIT_ENABLE:
                children = _attempt_split_polygon(pts, (H, W))
                if len(children) == 2:
                    ctype1, m1 = _classify_polygon(children[0], (H, W))
                    ctype2, m2 = _classify_polygon(children[1], (H, W))
                    if ctype1 != ctype2:
                        # Optionally subtract linear child from the other, then reclassify the leftover and join fragments
                        if CRACK_SPLIT_SUBTRACT_LINEAR and ((ctype1 in ("transverse", "longitudinal")) ^ (ctype2 in ("transverse", "longitudinal"))):
                            # Identify linear and other
                            if ctype1 in ("transverse", "longitudinal"):
                                poly_L, ctype_L, mL = children[0], ctype1, m1
                                poly_O, ctype_O, mO = children[1], ctype2, m2
                            else:
                                poly_L, ctype_L, mL = children[1], ctype2, m2
                                poly_O, ctype_O, mO = children[0], ctype1, m1
                            # Build masks
                            M_L = _build_poly_mask(poly_L, (H, W))
                            M_O = _build_poly_mask(poly_O, (H, W))
                            # Subtract
                            M_O_clean = cv2.bitwise_and(M_O, cv2.bitwise_not(M_L))
                            # Optional morphological close to join fragments
                            if CRACK_SPLIT_MORPH_JOIN and CRACK_SPLIT_JOIN_KERNEL_PX > 0:
                                k = max(1, int(CRACK_SPLIT_JOIN_KERNEL_PX))
                                if k % 2 == 0:
                                    k += 1
                                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                                M_O_clean = cv2.morphologyEx(M_O_clean, cv2.MORPH_CLOSE, kernel)
                            # Extract largest contour as the joined leftover
                            contours, _ = cv2.findContours(M_O_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                            poly_O_join = None
                            best_area = 0.0
                            if len(contours) == 1:
                                best = contours[0]
                                best_area = float(cv2.contourArea(best))
                                if best_area > 0:
                                    poly_O_join = best.reshape(-1, 2).astype(np.float64)
                            elif len(contours) > 1:
                                # Join by thin bridges between nearest points to keep polygon tight
                                if CRACK_SPLIT_BRIDGE_JOIN and CRACK_SPLIT_MAX_BRIDGES > 0:
                                    bridges = 0
                                    while bridges < CRACK_SPLIT_MAX_BRIDGES:
                                        contours, _ = cv2.findContours(M_O_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                        if len(contours) <= 1:
                                            break
                                        # Sample points along each contour
                                        samples = []
                                        for cnt in contours:
                                            pts_c = cnt.reshape(-1, 2)
                                            step = max(1, int(CRACK_SPLIT_BRIDGE_SAMPLE_STEP))
                                            samples.append(pts_c[::step])
                                        # Find closest pair across different components
                                        min_d2 = float('inf')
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
                                                    d2 = float(d2s[idx]) if d2s.size else float('inf')
                                                    if d2 < min_d2:
                                                        min_d2 = d2
                                                        pa = a
                                                        pb = Bj[idx] if Bj.size else None
                                        if pa is None or pb is None or not np.isfinite(min_d2):
                                            break
                                        # Draw a thin bridge line
                                        cv2.line(
                                            M_O_clean,
                                            (int(pa[0]), int(pa[1])),
                                            (int(pb[0]), int(pb[1])),
                                            255,
                                            thickness=max(1, int(CRACK_SPLIT_BRIDGE_WIDTH_PX)),
                                        )
                                        bridges += 1
                                    # After bridging, extract the unified contour if connected
                                    contours, _ = cv2.findContours(M_O_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                                # Keep largest connected area after bridges (should be one component)
                                best = None
                                best_area = 0.0
                                for cnt in contours:
                                    a = float(cv2.contourArea(cnt))
                                    if a > best_area:
                                        best = cnt
                                        best_area = a
                                if best is not None and best_area > 0.0:
                                    poly_O_join = best.reshape(-1, 2).astype(np.float64)
                            child_set = []
                            # Always keep the linear child (index=1, role='linear')
                            child_set.append({
                                'pts': poly_L,
                                'ctype': ctype_L,
                                'metrics': mL,
                                'child_index': 1,
                                'role': 'linear',
                                'split_group_id': src_idx,
                            })
                            # Only keep leftover if non-empty and above area threshold
                            if poly_O_join is not None and best_area >= CRACK_CLS_MIN_POLY_AREA:
                                ctype_O2, mO2 = _classify_polygon(poly_O_join, (H, W))
                                child_set.append({
                                    'pts': poly_O_join,
                                    'ctype': ctype_O2,
                                    'metrics': mO2,
                                    'child_index': 2,
                                    'role': 'leftover',
                                    'split_group_id': src_idx,
                                })
                                use_children = True
                            else:
                                # Fallback to original polygon if leftover vanished
                                use_children = False
                        else:
                            use_children = True
                            child_set = [
                                {
                                    'pts': children[0],
                                    'ctype': ctype1,
                                    'metrics': m1,
                                    'child_index': 1,
                                    'role': 'child1',
                                    'split_group_id': src_idx,
                                },
                                {
                                    'pts': children[1],
                                    'ctype': ctype2,
                                    'metrics': m2,
                                    'child_index': 2,
                                    'role': 'child2',
                                    'split_group_id': src_idx,
                                },
                            ]

            if use_children:
                to_render = child_set
            else:
                to_render = [{
                    'pts': pts,
                    'ctype': ctype0,
                    'metrics': metrics0,
                    'child_index': None,
                    'role': 'original',
                    'split_group_id': None,
                }]

            for idx_child, child in enumerate(to_render):
                pts_sub = child['pts']
                ctype = child['ctype']
                metrics = child['metrics']
                cx, cy = _centroid(pts_sub)
                side = "left" if cx < (W * 0.5) else "right"

                # Draw overlay
                if ctype == "longitudinal":
                    color = (255, 0, 0)
                elif ctype == "transverse":
                    color = (0, 165, 255)
                else:
                    color = (255, 0, 255)

                cnt = pts_sub.reshape((-1, 1, 2)).astype(np.int32)
                cv2.polylines(overlay, [cnt], isClosed=True, color=color, thickness=thickness)
                label = f"{ctype} ({metrics['angle_deg']:.0f}°)"
                tx, ty = int(cx), int(max(0, min(H - 5, cy - 5)))
                cv2.putText(overlay, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness // 2), cv2.LINE_AA)

                # Save per-child overlay if a split was accepted
                child_overlay_path = None
                if use_children and CRACK_SPLIT_SAVE_CHILD_OVERLAYS:
                    child_img = img.copy()
                    cv2.polylines(child_img, [cnt], isClosed=True, color=color, thickness=thickness)
                    cv2.putText(child_img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness // 2), cv2.LINE_AA)
                    child_overlay_path = os.path.join(
                        output_dir,
                        f"crack_{track_id:06d}_best_classification_child_{idx_child+1}.png",
                    )
                    cv2.imwrite(child_overlay_path, child_img)
                    all_child_overlays.append(child_overlay_path)

                # Debug overlay: ribbon, axis, and metrics
                if CRACK_CLS_VERBOSE_OVERLAY:
                    # Ribbon fill (semi-transparent)
                    if CRACK_CLS_DRAW_RIBBON and ("ribbon_box" in metrics):
                        ribbon_pts = np.int32(np.asarray(metrics["ribbon_box"]))
                        layer = overlay_debug.copy()
                        cv2.fillPoly(layer, [ribbon_pts], CRACK_CLS_RIBBON_COLOR)
                        overlay_debug = cv2.addWeighted(layer, CRACK_CLS_OVERLAY_ALPHA, overlay_debug, 1.0 - CRACK_CLS_OVERLAY_ALPHA, 0)
                        cv2.polylines(overlay_debug, [ribbon_pts], isClosed=True, color=CRACK_CLS_RIBBON_COLOR, thickness=max(1, thickness // 2))

                    # Principal axis line
                    if CRACK_CLS_DRAW_AXIS and ("dir_v" in metrics):
                        dv = np.asarray(metrics["dir_v"], dtype=np.float64)
                        dv = dv / (np.linalg.norm(dv) + 1e-9)
                        half = max(H, W)
                        p1 = (int(cx - dv[0] * half), int(cy - dv[1] * half))
                        p2 = (int(cx + dv[0] * half), int(cy + dv[1] * half))
                        cv2.line(overlay_debug, p1, p2, CRACK_CLS_AXIS_COLOR, max(1, thickness // 2), cv2.LINE_AA)

                    # Metrics text
                    if CRACK_CLS_DRAW_METRICS:
                        met_lines = [
                            f"{ctype} ({metrics['angle_deg']:.0f}°)",
                            f"cov={metrics['line_coverage']:.2f}  resid={metrics.get('residual_ratio',0.0):.2f}",
                            f"lambda={metrics['elongation_ratio']:.1f}  L={metrics.get('line_length_px',0.0):.0f}px",
                        ]
                        y0 = int(min(H - 5, cy + 5))
                        for i, line in enumerate(met_lines):
                            y = y0 + i * int(16 * font_scale + 8)
                            cv2.putText(overlay_debug, line, (tx, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness // 2), cv2.LINE_AA)

                result_entry = {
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
                if child.get('split_group_id') is not None:
                    result_entry["split_group_id"] = int(child.get('split_group_id'))
                if child.get('child_index') is not None:
                    result_entry["split_child_index"] = int(child.get('child_index'))
                if child_overlay_path is not None:
                    result_entry["overlay_path"] = child_overlay_path
                results.append(result_entry)
                totals[ctype] = totals.get(ctype, 0) + 1

        if not results:
            # Still write an empty record for traceability
            out_json = {
                "track_id": track_id,
                "frame_id": frame_id,
                "polygons": [],
                "summary": {"longitudinal": 0, "transverse": 0, "alligator": 0},
            }
            save_json(out_json, os.path.join(output_dir, f"crack_{track_id:06d}_best_classification.json"))
            # skip overlay save if no crack polygons
            processed_tracks += 1
            continue

        # Save overlay
        out_img_path = os.path.join(output_dir, f"crack_{track_id:06d}_best_classification.png")
        cv2.imwrite(out_img_path, overlay)
        out_debug_path = None
        if CRACK_CLS_VERBOSE_OVERLAY:
            out_debug_path = os.path.join(output_dir, f"crack_{track_id:06d}_best_classification_debug.png")
            cv2.imwrite(out_debug_path, overlay_debug)
        written += 1

        # Save per-track JSON
        summary = {
            "longitudinal": int(sum(1 for r in results if r["type"] == "longitudinal")),
            "transverse": int(sum(1 for r in results if r["type"] == "transverse")),
            "alligator": int(sum(1 for r in results if r["type"] == "alligator")),
        }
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
        save_json(out_json, os.path.join(output_dir, f"crack_{track_id:06d}_best_classification.json"))
        processed_tracks += 1

    return {
        "tracks_processed": processed_tracks,
        "overlays_written": written,
        "totals": totals,
        "output_dir": output_dir,
    }
