"""
Phase 8: Crack Measurement (Orientation + Type)

Classify arbitrated crack polygons as longitudinal, transversal, or alligator.
- Uses PCA on polygon points to estimate main axis and linearity.
- Classifies:
  - alligator: weak linearity/elongation
  - longitudinal: strong linearity, axis ~ vertical (relative to image)
  - transversal: strong linearity, axis ~ horizontal

Also extracts top/bottom endpoints along the main axis (image coordinates).

Homography-based metric measurements can be added later; this phase stores
the necessary orientation/axis metadata to support it.
"""
import os
import json
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import cv2

from config import (
    PHASE8_CLASSIFY_ELONGATION_THRESH,
    PHASE8_CLASSIFY_LINEARITY_RATIO_THRESH,
    PHASE8_LONGITUDINAL_ANGLE_THRESH_DEG,
    PHASE8_TRANSVERSAL_ANGLE_THRESH_DEG,
    PHASE8_MIN_POLYGON_POINTS,
    PHASE8_MEASUREMENT_ENABLE_OVERLAY,
    PHASE8_STRICT_LINEARITY_RATIO_THRESH,
    PHASE8_STRICT_LINEARITY_R2_THRESH,
    PHASE8_STRICT_ELONGATION_THRESH,
    PHASE8_RANSAC_ENABLE,
    PHASE8_EDGE_SAMPLE_STEP_PX,
    PHASE8_RESIDUAL_ORTH_THRESH_PX,
    PHASE8_MIN_INLIER_RATIO,
    PHASE8_MAX_RMSE_INLIERS_PX,
    PHASE8_MEASUREMENT_DRAW_POINTS,
    PHASE8_MEASUREMENT_POINT_RADIUS,
)
from schemas import load_json, save_json

logger = logging.getLogger(__name__)


def _sanitize_polygon_coords(polygon: List) -> np.ndarray:
    pts: List[Tuple[int, int]] = []
    for pt in polygon or []:
        try:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                x, y = pt[0], pt[1]
            elif isinstance(pt, dict) and 'x' in pt and 'y' in pt:
                x, y = pt['x'], pt['y']
            else:
                continue
            if x is None or y is None:
                continue
            xi = int(round(float(x)))
            yi = int(round(float(y)))
            pts.append((xi, yi))
        except Exception:
            continue
    return np.array(pts, dtype=np.int32)


def _principal_axis(points_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Compute PCA on 2D points.

    Returns:
      - mean (2,), unit axis e (2,), linearity_ratio (lambda1/lambda2), angle_deg (axis vs horizontal)
    """
    if points_xy.ndim != 2 or points_xy.shape[1] != 2 or len(points_xy) < 2:
        return np.zeros(2), np.array([1.0, 0.0], dtype=np.float64), 1.0, 0.0

    P = points_xy.astype(np.float64)
    mean = P.mean(axis=0)
    C = P - mean
    # SVD of centered coords (equivalent to PCA up to scale)
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    # First principal axis
    e = Vt[0]
    # Ensure unit
    e = e / (np.linalg.norm(e) + 1e-12)
    # Variance along axes proportional to S^2
    if len(S) >= 2:
        lam1 = S[0] ** 2
        lam2 = S[1] ** 2
    else:
        lam1 = S[0] ** 2 if len(S) == 1 else 1.0
        lam2 = 1e-12
    linearity_ratio = float((lam1 + 1e-12) / (lam2 + 1e-12))
    angle_deg = float(np.degrees(np.arctan2(e[1], e[0])))  # vs horizontal
    return mean, e, linearity_ratio, angle_deg


def _axis_elongation(points_xy: np.ndarray, mean: np.ndarray, axis: np.ndarray) -> float:
    """
    Compute elongation purely from polygon points along PCA axis:
      elongation = (extent along axis) / (extent along orthogonal axis)
    No use of bounding boxes.
    """
    C = points_xy.astype(np.float64) - mean
    e = axis / (np.linalg.norm(axis) + 1e-12)
    # Orthogonal axis
    n = np.array([-e[1], e[0]])
    t = C @ e
    u = C @ n
    L = float(t.max() - t.min()) if t.size else 0.0
    W = float(u.max() - u.min()) if u.size else 0.0
    if W <= 1e-12:
        return float('inf') if L > 0 else 1.0
    return float(L / W)


def _densify_polygon_edges(pts: np.ndarray, step_px: int = 2) -> np.ndarray:
    """Interpolate points along polygon edges approximately every step_px pixels."""
    if pts is None or len(pts) < 2:
        return pts
    step = max(1, int(step_px))
    out = []
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        L = max(1.0, np.hypot(dx, dy))
        k = max(1, int(L // step))
        for t in np.linspace(0.0, 1.0, num=k, endpoint=False):
            xi = int(round(x1 + t * dx))
            yi = int(round(y1 + t * dy))
            out.append((xi, yi))
    out.append((int(pts[-1][0]), int(pts[-1][1])))
    return np.array(out, dtype=np.int32)


def _fit_line_with_outliers(points_xy: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, float, float]:
    """
    Fit a robust line to points and compute orthogonal-distance inlier mask and RMSE.
    Returns: (axis_unit_vec e, angle_deg_horizontal, inlier_mask, rmse_inliers, inlier_ratio)
    """
    P = points_xy.astype(np.float64)
    if len(P) < 2:
        return np.array([1.0, 0.0]), 0.0, np.ones(len(P), dtype=bool), 0.0, 1.0

    # Choose regression orientation
    xr = float(P[:, 0].max() - P[:, 0].min())
    yr = float(P[:, 1].max() - P[:, 1].min())
    use_y_on_x = xr >= yr

    e = None
    if PHASE8_RANSAC_ENABLE:
        try:
            from sklearn.linear_model import LinearRegression, RANSACRegressor  # type: ignore
            if use_y_on_x:
                X = P[:, 0:1]
                y = P[:, 1]
            else:
                X = P[:, 1:2]
                y = P[:, 0]
            base = LinearRegression()
            ransac = RANSACRegressor(base, residual_threshold=PHASE8_RESIDUAL_ORTH_THRESH_PX, max_trials=100)
            ransac.fit(X, y)
            m = float(ransac.estimator_.coef_[0])
            # Direction vector from regression slope
            e = np.array([1.0, m], dtype=np.float64) if use_y_on_x else np.array([m, 1.0], dtype=np.float64)
        except Exception:
            e = None

    if e is None:
        mean, e_pca, _, _ = _principal_axis(P)
        e = e_pca

    # Normalize direction
    e = e / (np.linalg.norm(e) + 1e-12)
    # Orthogonal distance to line through mean in direction e
    meanP = P.mean(axis=0)
    nvec = np.array([-e[1], e[0]], dtype=np.float64)
    dists = np.abs((P - meanP) @ nvec)
    inlier_mask = dists <= float(PHASE8_RESIDUAL_ORTH_THRESH_PX)
    nin = max(1, int(np.count_nonzero(inlier_mask)))
    rmse_in = float(np.sqrt(np.mean((dists[inlier_mask]) ** 2))) if nin > 0 else float(np.sqrt(np.mean(dists ** 2)))
    inlier_ratio = float(nin / max(1, len(P)))

    angle_deg = float(np.degrees(np.arctan2(e[1], e[0])))
    return e, angle_deg, inlier_mask, rmse_in, inlier_ratio


def _axis_endpoints(points_xy: np.ndarray, mean: np.ndarray, axis: np.ndarray) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    C = points_xy.astype(np.float64) - mean
    t = C @ axis  # projections
    t_min = float(t.min())
    t_max = float(t.max())
    p1 = mean + t_min * axis
    p2 = mean + t_max * axis
    return (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1])))


def _classify_type(linearity_ratio: float, elongation_axis: float, axis: np.ndarray,
                   long_angle_thresh_deg: float,
                   trans_angle_thresh_deg: float,
                   rmse_inliers: float,
                   inlier_ratio: float) -> Tuple[str, float, float, float]:
    """Residual-based linearity + orientation classification.
    Returns: (label, angle_to_vertical_deg, angle_to_horizontal_deg, linearity_r2)
    """
    # Convert linearity ratio to an R^2-like metric
    r = float(max(linearity_ratio, 1e-12))
    linearity_r2 = float(r / (r + 1.0))

    # Strict line criteria: robust residuals and inlier ratio; plus PCA/elongation checks
    is_line = (
        (inlier_ratio >= float(PHASE8_MIN_INLIER_RATIO)) and
        (rmse_inliers <= float(PHASE8_MAX_RMSE_INLIERS_PX)) and
        (linearity_ratio >= PHASE8_STRICT_LINEARITY_RATIO_THRESH) and
        (linearity_r2 >= PHASE8_STRICT_LINEARITY_R2_THRESH) and
        (elongation_axis >= PHASE8_STRICT_ELONGATION_THRESH)
    )
    if not is_line:
        return 'alligator', 90.0, 90.0, linearity_r2

    # Orientation checks
    e = axis / (np.linalg.norm(axis) + 1e-12)
    v = np.array([0.0, 1.0], dtype=np.float64)  # vertical
    h = np.array([1.0, 0.0], dtype=np.float64)  # horizontal
    ang_vert = float(np.degrees(np.arccos(np.clip(abs(np.dot(e, v)), -1.0, 1.0))))
    ang_horz = float(np.degrees(np.arccos(np.clip(abs(np.dot(e, h)), -1.0, 1.0))))

    if ang_vert <= long_angle_thresh_deg:
        return 'longitudinal', ang_vert, ang_horz, linearity_r2
    if ang_horz <= trans_angle_thresh_deg:
        return 'transversal', ang_vert, ang_horz, linearity_r2
    return 'alligator', ang_vert, ang_horz, linearity_r2


def _draw_overlay(frame_bgr: np.ndarray,
                  polygon_xy: np.ndarray,
                  p1: Tuple[int, int],
                  p2: Tuple[int, int],
                  label: str,
                  pts_dense: np.ndarray = None,
                  inlier_mask: np.ndarray = None) -> np.ndarray:
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    vis = frame_bgr.copy()
    # Draw polygon
    if polygon_xy is not None and len(polygon_xy) >= 3:
        cnt = polygon_xy.reshape((-1, 1, 2))
        cv2.polylines(vis, [cnt], isClosed=True, color=(255, 255, 255), thickness=2)
    # Draw principal axis
    cv2.line(vis, p1, p2, (0, 255, 255), 3)

    # Draw inliers/outliers if requested
    try:
        if PHASE8_MEASUREMENT_DRAW_POINTS and pts_dense is not None and inlier_mask is not None:
            r = int(PHASE8_MEASUREMENT_POINT_RADIUS)
            for (x, y), ok in zip(pts_dense, inlier_mask.astype(bool)):
                color = (0, 200, 0) if ok else (0, 0, 255)
                cv2.circle(vis, (int(x), int(y)), r, color, -1)
    except Exception:
        pass
    # Label
    x = int(np.clip(min(p1[0], p2[0]), 0, vis.shape[1] - 1))
    y = int(np.clip(min(p1[1], p2[1]) - 10, 0, vis.shape[0] - 1))
    cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
    cv2.putText(vis, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return vis


def measure_cracks_orientation(
    phase6_5_dir: str = "phase6_arbitrated_frames",
    frames_dir: str = "video_frames",
    output_dir: str = "phase8_crack_measurement"
) -> Dict[str, Any]:
    logger.info("=== Phase 8: Crack Measurement (Orientation) ===")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(phase6_5_dir):
        msg = f"Phase 6.5 directory not found: {phase6_5_dir}"
        logger.error(msg)
        return {"status": "no_input_data", "message": msg, "tracks_processed": 0}

    track_files = [f for f in os.listdir(phase6_5_dir) if f.startswith('crack_') and f.endswith('_best_arbitrated.json')]
    if not track_files:
        msg = "No arbitrated crack files found"
        logger.error(msg)
        return {"status": "no_track_files", "message": msg, "tracks_processed": 0}

    processed = 0
    per_track: List[Dict[str, Any]] = []

    for tf in sorted(track_files):
        try:
            track_path = os.path.join(phase6_5_dir, tf)
            data = load_json(track_path)
        except Exception as e:
            logger.warning(f"Failed to read {tf}: {e}")
            continue

        track_id = int(data.get('track_id', -1) or -1)
        frame_id = int(data.get('frame_id', -1) or -1)
        polys = data.get('polygons_final_arbitrated') or []
        if frame_id < 0 or not polys:
            continue

        frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
        frame_bgr = cv2.imread(frame_path) if os.path.exists(frame_path) else None

        results = []
        for pidx, p in enumerate(polys):
            cls = (p.get('class') if isinstance(p, dict) else 'unknown') or 'unknown'
            if 'crack' not in str(cls).lower():
                continue

            poly = p.get('polygon') if isinstance(p, dict) else p
            pts = _sanitize_polygon_coords(poly)
            if len(pts) < PHASE8_MIN_POLYGON_POINTS:
                logger.info(f"Skipping polygon {pidx}: too few points ({len(pts)})")
                continue

            # Densify edges for more stable fit
            pts_dense = _densify_polygon_edges(pts, step_px=PHASE8_EDGE_SAMPLE_STEP_PX)
            mean, axis, linearity_ratio, angle_deg = _principal_axis(pts_dense)
            elongation = _axis_elongation(pts_dense, mean, axis)
            # Robust fit and residual metrics
            e_fit, angle_fit, inlier_mask, rmse_in, inlier_ratio = _fit_line_with_outliers(pts_dense)
            # Use fitted direction if available
            axis = e_fit
            angle_deg = angle_fit
            ep1, ep2 = _axis_endpoints(pts_dense, pts_dense.mean(axis=0), axis)
            # Identify top/bottom by y-coordinate
            top_pt = ep1 if ep1[1] <= ep2[1] else ep2
            bottom_pt = ep2 if ep2[1] > ep1[1] else ep1
            crack_type, ang_vert, ang_horz, r2 = _classify_type(
                linearity_ratio, elongation, axis,
                PHASE8_LONGITUDINAL_ANGLE_THRESH_DEG,
                PHASE8_TRANSVERSAL_ANGLE_THRESH_DEG,
                rmse_in,
                inlier_ratio,
            )

            overlay_file = None
            if PHASE8_MEASUREMENT_ENABLE_OVERLAY and frame_bgr is not None:
                try:
                    vis = _draw_overlay(frame_bgr, pts, ep1, ep2,
                                        f"{crack_type} ({angle_deg:.1f}°)",
                                        pts_dense=pts_dense,
                                        inlier_mask=inlier_mask)
                    oname = f"crack_measurement_overlay_{track_id:06d}_{pidx:02d}.png"
                    opath = os.path.join(output_dir, oname)
                    if cv2.imwrite(opath, vis):
                        overlay_file = oname
                except Exception as e:
                    logger.warning(f"Overlay failed for track {track_id} poly {pidx}: {e}")

            results.append({
                'polygon_index': int(pidx),
                'class_input': str(cls),
                'classification': crack_type,
                'angle_deg_horizontal': float(angle_deg),
                'angle_to_vertical_deg': float(ang_vert),
                'angle_to_horizontal_deg': float(ang_horz),
                'linearity_ratio': float(linearity_ratio),
                'linearity_r2': float(r2),
                'elongation_axis': float(elongation),
                'rmse_inliers_px': float(rmse_in),
                'inlier_ratio': float(inlier_ratio),
                'principal_axis_endpoints': {'p1': [int(ep1[0]), int(ep1[1])], 'p2': [int(ep2[0]), int(ep2[1])]},
                'top_point': [int(top_pt[0]), int(top_pt[1])],
                'bottom_point': [int(bottom_pt[0]), int(bottom_pt[1])],
                'overlay': overlay_file,
            })

        per_track.append({
            'track_id': int(track_id),
            'frame_id': int(frame_id),
            'polygons_classified': int(len(results)),
            'results': results,
        })
        processed += 1

        # Save per-track
        save_json(per_track[-1], os.path.join(output_dir, f"crack_measurement_{track_id:06d}.json"))

    summary = {
        'status': 'completed',
        'tracks_processed': int(processed),
        'output_dir': str(output_dir),
        'config': {
            'elongation_thresh': float(PHASE8_CLASSIFY_ELONGATION_THRESH),
            'linearity_ratio_thresh': float(PHASE8_CLASSIFY_LINEARITY_RATIO_THRESH),
            'longitudinal_angle_thresh_deg': float(PHASE8_LONGITUDINAL_ANGLE_THRESH_DEG),
            'transversal_angle_thresh_deg': float(PHASE8_TRANSVERSAL_ANGLE_THRESH_DEG),
            'strict_linearity_ratio_thresh': float(PHASE8_STRICT_LINEARITY_RATIO_THRESH),
            'strict_linearity_r2_thresh': float(PHASE8_STRICT_LINEARITY_R2_THRESH),
            'strict_elongation_thresh': float(PHASE8_STRICT_ELONGATION_THRESH),
            'residual_orth_thresh_px': float(PHASE8_RESIDUAL_ORTH_THRESH_PX),
            'min_inlier_ratio': float(PHASE8_MIN_INLIER_RATIO),
            'max_rmse_inliers_px': float(PHASE8_MAX_RMSE_INLIERS_PX),
            'min_polygon_points': int(PHASE8_MIN_POLYGON_POINTS),
            'overlay_enabled': bool(PHASE8_MEASUREMENT_ENABLE_OVERLAY),
        },
        'tracks': per_track,
    }

    save_json(summary, os.path.join(output_dir, 'crack_measurement_summary.json'))
    logger.info("=== Phase 8: Crack Measurement complete ===")
    logger.info(f"Tracks processed: {processed}")
    logger.info(f"Output: {output_dir}")
    return summary
