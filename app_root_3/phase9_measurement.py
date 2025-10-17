"""Phase 9: Pixel-to-world crack width measurement using per-paper homographies.

This implementation consumes calibration/papers.json style payloads that look like:

{
  "papers": [
      {
          "frame_id": 110,
          "image_size": [2160, 3840],
          "pixel_corners": [[x, y] * 4],
          "pixel_centroid": [x, y],
          "real_world_size_mm": [W, H],
          "homography": [[3x3 pixel->world]]
      },
      ...
  ]
}

For every strip segment produced by Phase 8 we locate the nearest paper (by centroid
in pixel space), map the segment endpoints with that paper's homography, and record
the strip width in real-world units. Each strip is also tagged with
``inside_paper`` indicating whether all sampled points for the strip fall inside
that paper's quadrilateral.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from resource_monitor import PhaseResourceTracker
from coordinate_overlay_service import apply_homography
from schemas import load_json, save_json
from utils import should_save_debug_outputs

logger = logging.getLogger(__name__)


AXIS_SEGMENT_MAX_LENGTH_PX = 120.0
BOUNDING_SEGMENT_MAX_LENGTH_PX = 40.0
ALLIGATOR_AREA_SAMPLE_PX = 10.0


@dataclass(frozen=True)
class Paper:
    index: int
    frame_id: Optional[int]
    pixel_centroid: Tuple[float, float]
    pixel_corners: Optional[np.ndarray]
    real_world_size_mm: Optional[Tuple[float, float]]
    homography: np.ndarray  # pixel -> world

    @property
    def centroid_vec(self) -> np.ndarray:
        return np.array(self.pixel_centroid, dtype=np.float64)


def _draw_strip_overlay(
    image: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    width_mm: float,
    inside: bool,
    label_index: int,
) -> None:
    """Draw a strip segment with width label and inside/outside flag."""
    color_inside = (40, 200, 40)
    color_outside = (40, 40, 220)
    color = color_inside if inside else color_outside

    pt0 = (int(round(p0[0])), int(round(p0[1])))
    pt1 = (int(round(p1[0])), int(round(p1[1])))

    cv2.line(image, pt0, pt1, color, 2, cv2.LINE_AA)

    mid_x = 0.5 * (pt0[0] + pt1[0])
    mid_y = 0.5 * (pt0[1] + pt1[1])
    dx = pt1[0] - pt0[0]
    dy = pt1[1] - pt0[1]
    seg_len = math.hypot(dx, dy) or 1.0
    nx = -dy / seg_len
    ny = dx / seg_len
    tx_vec = (dx / seg_len, dy / seg_len)
    h, w = image.shape[:2]
    offset = 24.0 + 6.0 * (label_index % 5)
    tangent_shift = (label_index % 3 - 1) * 14.0
    label_x = mid_x + nx * offset + tx_vec[0] * tangent_shift
    label_y = mid_y + ny * offset + tx_vec[1] * tangent_shift
    tx_i = int(round(max(5, min(w - 5, label_x))))
    ty_i = int(round(max(15, min(h - 5, label_y))))

    status = "inside" if inside else "outside"
    label = f"{width_mm:.1f} mm {status}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, label, (tx_i, ty_i), font, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(image, label, (tx_i, ty_i), font, 0.5, color, 1, cv2.LINE_AA)
    cv2.circle(image, (int(round(mid_x)), int(round(mid_y))), 3, color, -1, cv2.LINE_AA)


def _draw_axis_overlay(
    image: np.ndarray,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    length_mm: float,
    inside: bool,
    label_index: int,
) -> None:
    """Draw an axis chunk segment with its world length label."""
    color_inside = (40, 180, 200)
    color_outside = (180, 90, 40)
    color = color_inside if inside else color_outside

    pt0 = (int(round(p0[0])), int(round(p0[1])))
    pt1 = (int(round(p1[0])), int(round(p1[1])))

    cv2.line(image, pt0, pt1, color, 2, cv2.LINE_AA)

    mid_x = 0.5 * (pt0[0] + pt1[0])
    mid_y = 0.5 * (pt0[1] + pt1[1])
    dx = pt1[0] - pt0[0]
    dy = pt1[1] - pt0[1]
    seg_len = math.hypot(dx, dy) or 1.0
    nx = -dy / seg_len
    ny = dx / seg_len
    tx_vec = (dx / seg_len, dy / seg_len)
    h, w = image.shape[:2]
    offset = 26.0 + 6.0 * (label_index % 5)
    tangent_shift = (label_index % 3 - 1) * 14.0
    label_x = mid_x + nx * offset + tx_vec[0] * tangent_shift
    label_y = mid_y + ny * offset + tx_vec[1] * tangent_shift
    tx_i = int(round(max(5, min(w - 5, label_x))))
    ty_i = int(round(max(15, min(h - 5, label_y))))

    status = "inside" if inside else "outside"
    label = f"{length_mm:.1f} mm {status}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, label, (tx_i, ty_i), font, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(image, label, (tx_i, ty_i), font, 0.5, color, 1, cv2.LINE_AA)
    cv2.circle(image, (int(round(mid_x)), int(round(mid_y))), 3, color, -1, cv2.LINE_AA)


def _to_matrix_any(h: Any) -> np.ndarray:
    """Accept a 3x3 nested list or flat list of 9 elements and normalize."""
    arr = np.array(h, dtype=np.float64)
    if arr.size == 9:
        arr = arr.reshape(3, 3)
    if arr.shape != (3, 3):
        raise ValueError("homography must be 3x3 or flat 9 elements")
    if abs(arr[2, 2]) > 1e-12:
        arr = arr / arr[2, 2]
    return arr


def _coerce_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _rescale_homography_to_paper_size(
    homography: np.ndarray,
    pixel_corners: Optional[np.ndarray],
    real_world_size_mm: Optional[Tuple[float, float]],
    paper_index: int,
) -> np.ndarray:
    """Scale a pixel->world homography so mapped widths match supplied paper size."""

    if pixel_corners is None or real_world_size_mm is None:
        return homography

    if pixel_corners.shape[0] < 3:
        return homography

    try:
        corners_world = apply_homography(homography, pixel_corners.astype(np.float32)).astype(np.float64)
    except Exception:  # noqa: BLE001 - fall back to unscaled matrix
        logger.debug("Phase9: paper %s scale adjustment failed during homography apply", paper_index)
        return homography

    if corners_world.shape[0] < 3 or not np.all(np.isfinite(corners_world)):
        return homography

    pair_dists: List[float] = []
    count = corners_world.shape[0]
    for i in range(count):
        for j in range(i + 1, count):
            dist = float(np.linalg.norm(corners_world[i] - corners_world[j]))
            if dist > 0.0:
                pair_dists.append(dist)

    if len(pair_dists) < 4:
        return homography

    pair_dists.sort()
    # The four smallest unique distances correspond to the edge lengths of the quad
    edge_lengths = [d for d in pair_dists[:4] if d > 0.0]
    if not edge_lengths:
        return homography

    edge_lengths.sort()
    if len(edge_lengths) >= 4:
        width_est = float((edge_lengths[0] + edge_lengths[1]) * 0.5)
        height_est = float((edge_lengths[2] + edge_lengths[3]) * 0.5)
    elif len(edge_lengths) == 3:
        width_est = float((edge_lengths[0] + edge_lengths[1]) * 0.5)
        height_est = float(edge_lengths[2])
    elif len(edge_lengths) == 2:
        # Already sorted, so treat the smaller dimension as width
        width_est, height_est = (float(edge_lengths[0]), float(edge_lengths[1]))
    else:
        single = float(edge_lengths[0])
        width_est = height_est = single

    if width_est <= 1e-6 or height_est <= 1e-6:
        return homography

    real_w, real_h = real_world_size_mm
    dims_real = sorted([float(real_w), float(real_h)])
    dims_est = sorted([width_est, height_est])

    scales: List[float] = []
    for measured, actual in zip(dims_est, dims_real):
        if measured > 1e-6 and np.isfinite(measured) and np.isfinite(actual):
            scales.append(actual / measured)

    if not scales:
        return homography

    scale_avg = float(sum(scales) / len(scales))
    if not np.isfinite(scale_avg) or scale_avg <= 0.0:
        return homography

    if len(scales) == 2:
        diff = abs(scales[0] - scales[1])
        if diff / max(scale_avg, 1e-12) > 0.05:
            logger.debug(
                "Phase9: paper %s calibration scale differs for width/height (%.4f vs %.4f)",
                paper_index,
                scales[0],
                scales[1],
            )

    if abs(scale_avg - 1.0) < 1e-6:
        return homography

    correction = np.array([[scale_avg, 0.0, 0.0], [0.0, scale_avg, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return correction @ homography


def _load_papers(calib_dir: str) -> List[Paper]:
    """Load papers with pixel->world homographies from the calibration directory."""
    candidates = [
        os.path.join(calib_dir, "paper_homographies.json"),
        os.path.join(calib_dir, "papers.json"),
    ]

    payload: Optional[Dict[str, Any]] = None
    for path in candidates:
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            break
        except Exception as exc:  # noqa: BLE001 - surface error for logging
            logger.warning("Phase9: failed to load %s: %s", path, exc)

    if not isinstance(payload, dict):
        return []

    papers_raw = payload.get("papers")
    if not isinstance(papers_raw, list):
        return []

    papers: List[Paper] = []
    for idx, paper in enumerate(papers_raw):
        if not isinstance(paper, dict):
            continue
        homography = paper.get("homography")
        if homography is None:
            continue
        try:
            H_pw = _to_matrix_any(homography)
        except Exception:
            logger.debug("Phase9: skipping paper %s due to invalid homography", idx)
            continue

        centroid = paper.get("pixel_centroid") or paper.get("pixel_center") or [None, None]
        if not (isinstance(centroid, (list, tuple)) and len(centroid) == 2):
            continue
        try:
            cx = float(centroid[0])
            cy = float(centroid[1])
        except (TypeError, ValueError):
            continue

        corners = paper.get("pixel_corners")
        corners_arr: Optional[np.ndarray]
        if isinstance(corners, Iterable):
            try:
                corners_arr = np.array(list(corners), dtype=np.float32).reshape(-1, 2)
                if corners_arr.shape[0] < 3:
                    corners_arr = None
            except Exception:
                corners_arr = None
        else:
            corners_arr = None

        paper_size = paper.get("real_world_size_mm")
        if isinstance(paper_size, (list, tuple)) and len(paper_size) == 2:
            try:
                paper_size_tuple: Optional[Tuple[float, float]] = (
                    float(paper_size[0]),
                    float(paper_size[1]),
                )
            except (TypeError, ValueError):
                paper_size_tuple = None
        else:
            paper_size_tuple = None

        H_rescaled = _rescale_homography_to_paper_size(H_pw, corners_arr, paper_size_tuple, idx)

        papers.append(
            Paper(
                index=idx,
                frame_id=_coerce_int(paper.get("frameId") or paper.get("frame_id")),
                pixel_centroid=(cx, cy),
                pixel_corners=corners_arr,
                real_world_size_mm=paper_size_tuple,
                homography=H_rescaled,
            )
        )

    return papers


def _nearest_paper(papers: Sequence[Paper], point_xy: Tuple[float, float]) -> Tuple[Optional[Paper], float]:
    """Return (paper, distance_px) for the paper closest to point_xy by centroid."""
    if not papers:
        return None, float("inf")
    px = float(point_xy[0])
    py = float(point_xy[1])
    best_paper: Optional[Paper] = None
    best_d2 = float("inf")
    for paper in papers:
        cx, cy = paper.pixel_centroid
        dx = cx - px
        dy = cy - py
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_paper = paper
    return best_paper, math.sqrt(best_d2) if best_paper is not None else float("inf")


def _points_inside_paper(paper: Paper, points: Sequence[Tuple[float, float]]) -> bool:
    """Return True if every point lies inside the paper quadrilateral."""
    polygon = paper.pixel_corners
    if polygon is None or polygon.shape[0] < 3:
        return False
    inside = True
    for pt in points:
        xv = float(pt[0])
        yv = float(pt[1])
        res = cv2.pointPolygonTest(polygon, (xv, yv), False)
        if res < 0:
            inside = False
            break
    return inside


def _apply_paper_homography(paper: Paper, pts: np.ndarray) -> np.ndarray:
    mapped = apply_homography(paper.homography, pts.astype(np.float32))
    return mapped.astype(np.float64)


def _segment_to_world(paper: Paper, seg: Sequence[Sequence[float]]) -> Optional[np.ndarray]:
    try:
        pts = np.array(seg, dtype=np.float32).reshape(2, 2)
    except Exception:
        return None
    mapped = _apply_paper_homography(paper, pts)
    if mapped.shape != (2, 2):
        return None
    return mapped


def _measure_segment_multi_paper(
    papers: Sequence[Paper],
    start_xy: np.ndarray,
    end_xy: np.ndarray,
    max_chunk_px: float = AXIS_SEGMENT_MAX_LENGTH_PX,
) -> Dict[str, Any]:
    result = {
        "chunks": [],
        "total_world": 0.0,
        "inside_world": 0.0,
        "outside_world": 0.0,
        "total_px": 0.0,
    }

    if start_xy is None or end_xy is None:
        return result

    start = np.asarray(start_xy, dtype=np.float64)
    end = np.asarray(end_xy, dtype=np.float64)
    if start.shape != (2,) or end.shape != (2,):
        return result
    if not (np.all(np.isfinite(start)) and np.all(np.isfinite(end))):
        return result

    seg_len_px = float(np.linalg.norm(end - start))
    if seg_len_px <= 1e-6:
        return result

    segments = max(1, int(math.ceil(seg_len_px / max_chunk_px)))
    segments = min(segments, 400)
    direction = (end - start) / seg_len_px
    positions = np.linspace(0.0, seg_len_px, segments + 1)

    chunks: List[Dict[str, Any]] = []
    total_world = 0.0
    total_inside = 0.0
    total_outside = 0.0
    total_px = 0.0

    for seg_idx in range(segments):
        d0 = float(positions[seg_idx])
        d1 = float(positions[seg_idx + 1])
        seg_start = start + direction * d0
        seg_end = start + direction * d1
        length_px_seg = float(np.linalg.norm(seg_end - seg_start))
        if length_px_seg <= 1e-6:
            continue

        center = (seg_start + seg_end) * 0.5
        center_tuple = (float(center[0]), float(center[1]))
        paper_sel, dist_px = _nearest_paper(papers, center_tuple)
        if paper_sel is None:
            continue

        seg_start_tuple = (float(seg_start[0]), float(seg_start[1]))
        seg_end_tuple = (float(seg_end[0]), float(seg_end[1]))
        seg_world = _segment_to_world(paper_sel, [seg_start_tuple, seg_end_tuple])
        if seg_world is None:
            continue

        w_start, w_end = seg_world
        length_world = float(np.linalg.norm(w_end - w_start))
        if not np.isfinite(length_world):
            continue

        sample_points = [seg_start_tuple, seg_end_tuple, center_tuple]
        inside = _points_inside_paper(paper_sel, sample_points)
        if inside:
            total_inside += length_world
        else:
            total_outside += length_world
        total_world += length_world
        total_px += length_px_seg

        chunk_entry: Dict[str, Any] = {
            "segment_xy": [[seg_start_tuple[0], seg_start_tuple[1]], [seg_end_tuple[0], seg_end_tuple[1]]],
            "segment_world": [w_start.round(6).tolist(), w_end.round(6).tolist()],
            "length_px": round(length_px_seg, 6),
            "length_world": round(length_world, 6),
            "center_xy": [center_tuple[0], center_tuple[1]],
            "paper_index": paper_sel.index,
            "paper_frame_id": paper_sel.frame_id,
            "paper_pixel_centroid": list(paper_sel.pixel_centroid),
            "distance_to_paper_px": round(float(dist_px), 3),
            "inside_paper": inside,
            "paper_real_world_size_mm": list(paper_sel.real_world_size_mm)
            if paper_sel.real_world_size_mm is not None
            else None,
        }
        chunks.append(chunk_entry)

    result["chunks"] = chunks
    result["total_world"] = total_world
    result["inside_world"] = total_inside
    result["outside_world"] = total_outside
    result["total_px"] = total_px
    return result


def _polygon_world_area_multi_paper(
    papers: Sequence[Paper],
    polygon_pts: Sequence[Sequence[float]],
    sample_step_px: float = ALLIGATOR_AREA_SAMPLE_PX,
) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "area_world": None,
        "sample_step_px": float(sample_step_px),
        "sample_count": 0,
        "boundary_world_points": [],
        "boundary_pixel_points": [],
        "papers_used": [],
    }

    if sample_step_px <= 0.0:
        sample_step_px = ALLIGATOR_AREA_SAMPLE_PX

    try:
        pts = np.asarray(polygon_pts, dtype=np.float64).reshape(-1, 2)
    except Exception:
        return info

    if pts.shape[0] < 3:
        return info

    world_points: List[List[float]] = []
    pixel_points: List[List[float]] = []
    paper_counts: Dict[int, int] = {}

    sample_step_px = max(sample_step_px, 1.0)

    num_pts = pts.shape[0]
    for i in range(num_pts):
        p0 = pts[i]
        p1 = pts[(i + 1) % num_pts]
        seg_vec = p1 - p0
        seg_len = float(np.linalg.norm(seg_vec))
        if not np.isfinite(seg_len) or seg_len <= 1e-6:
            continue
        steps = max(1, int(math.ceil(seg_len / sample_step_px)))
        for step in range(steps + 1):
            if i > 0 and step == 0:
                continue
            if step == steps and i < num_pts - 1:
                continue
            t = float(step) / float(steps)
            sample_px = p0 + seg_vec * t
            sample_tuple = (float(sample_px[0]), float(sample_px[1]))
            paper_sel, _ = _nearest_paper(papers, sample_tuple)
            if paper_sel is None:
                continue
            try:
                mapped = apply_homography(
                    paper_sel.homography,
                    np.array([[sample_tuple[0], sample_tuple[1]]], dtype=np.float32),
                )
            except Exception:
                continue
            if mapped is None or mapped.shape[0] == 0:
                continue
            world_pt = mapped[0].astype(np.float64)
            if not np.all(np.isfinite(world_pt)):
                continue
            world_points.append(world_pt.round(6).tolist())
            pixel_points.append([sample_tuple[0], sample_tuple[1]])
            paper_counts[paper_sel.index] = paper_counts.get(paper_sel.index, 0) + 1

    if len(world_points) < 3:
        return info

    world_arr = np.asarray(world_points, dtype=np.float64)
    x = world_arr[:, 0]
    y = world_arr[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    info["area_world"] = round(area, 6)
    info["sample_count"] = len(world_points)
    info["boundary_world_points"] = world_points
    info["boundary_pixel_points"] = [[round(pt[0], 3), round(pt[1], 3)] for pt in pixel_points]
    info["papers_used"] = [
        {"paper_index": idx, "count": count}
        for idx, count in sorted(paper_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return info


def _histogram(widths: Sequence[float]) -> Optional[Dict[str, Any]]:
    arr = np.array(list(widths), dtype=np.float64)
    if arr.size == 0:
        return None
    bins = min(30, max(5, int(math.sqrt(arr.size))))
    counts, edges = np.histogram(arr, bins=bins)
    return {
        "bin_edges": [float(x) for x in edges.tolist()],
        "counts": [int(x) for x in counts.tolist()],
        "bins": int(bins),
    }


def _width_summary(widths: Sequence[float]) -> Optional[Dict[str, Any]]:
    arr = np.array(list(widths), dtype=np.float64)
    if arr.size == 0:
        return None
    return {
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "count": int(arr.size),
    }


def _write_histogram_image(
    widths: Sequence[float],
    out_path: str,
    title: str,
    units: str = "mm",
    color: Tuple[int, int, int] = (0, 165, 255),
    hist: Optional[Dict[str, Any]] = None,
) -> bool:
    if not should_save_debug_outputs():
        return False

    arr = np.array(list(widths), dtype=np.float32)
    if arr.size == 0:
        return False

    hist_data = hist or _histogram(arr)
    if not hist_data:
        return False

    counts = np.array(hist_data.get("counts") or [], dtype=np.float32)
    edges = np.array(hist_data.get("bin_edges") or [], dtype=np.float32)
    if counts.size == 0 or edges.size < 2:
        return False

    max_count = float(np.max(counts))
    if max_count <= 0.0:
        return False

    lo = float(edges[0])
    hi = float(edges[-1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return False
    span = hi - lo
    if abs(span) < 1e-6:
        span = 1e-6

    img_h, img_w = 360, 640
    margin_l, margin_r, margin_t, margin_b = 60, 30, 50, 70
    plot_w = img_w - margin_l - margin_r
    plot_h = img_h - margin_t - margin_b
    canvas = np.full((img_h, img_w, 3), 255, dtype=np.uint8)

    for i, count in enumerate(counts):
        if count <= 0:
            continue
        x0 = (float(edges[i]) - lo) / span
        x1 = (float(edges[i + 1]) - lo) / span
        px0 = int(round(margin_l + max(0.0, min(1.0, x0)) * plot_w))
        px1 = int(round(margin_l + max(0.0, min(1.0, x1)) * plot_w))
        py1 = margin_t + plot_h
        py0 = int(round(py1 - (float(count) / max_count) * plot_h))
        if px1 <= px0:
            px1 = px0 + 1
        cv2.rectangle(canvas, (px0, py0), (px1, py1), color, -1)

    cv2.rectangle(
        canvas,
        (margin_l, margin_t),
        (margin_l + plot_w, margin_t + plot_h),
        (0, 0, 0),
        1,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, title, (margin_l, margin_t - 10), font, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

    median = float(np.median(arr))
    ticks = [lo, median, hi]
    labels = ["min", "med", "max"]
    for xv, lbl in zip(ticks, labels):
        t = (xv - lo) / span
        x = int(round(margin_l + t * plot_w))
        cv2.line(canvas, (x, margin_t + plot_h), (x, margin_t + plot_h + 6), (0, 0, 0), 1)
        text = f"{xv:.1f}"
        (tw, th), _ = cv2.getTextSize(text, font, 0.5, 1)
        cv2.putText(
            canvas,
            text,
            (x - tw // 2, margin_t + plot_h + 24),
            font,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
        (lw, lh), _ = cv2.getTextSize(lbl, font, 0.4, 1)
        cv2.putText(
            canvas,
            lbl,
            (x - lw // 2, margin_t + plot_h + 40),
            font,
            0.4,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"count",
        (margin_l - 50, margin_t - 15),
        font,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        units,
        (margin_l + plot_w - 20, margin_t + plot_h + 58),
        font,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    summary = f"n={arr.size}  min={arr.min():.1f}  med={median:.1f}  max={arr.max():.1f}"
    cv2.putText(
        canvas,
        summary,
        (margin_l, margin_t + plot_h + 58),
        font,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    return bool(cv2.imwrite(out_path, canvas))


def measure_widths_phase9(
    phase8_dir: str = "phase8_crack_classification",
    papers_dir: str = "calibration",
    output_dir: str = "phase9_measurements",
    frames_dir: str = "video_frames",
) -> Dict[str, Any]:
    with PhaseResourceTracker("phase9", logger) as tracker:
        os.makedirs(output_dir, exist_ok=True)

        summary = {
            "tracks_processed": 0,
            "strips_measured": 0,
            "output_dir": output_dir,
        }

        if not os.path.exists(phase8_dir):
            logger.warning("[Phase9] Classification directory missing: %s", phase8_dir)
            return summary | {"status": "no_phase8"}

        papers_path = os.path.join(papers_dir, "papers.json")
        if not os.path.exists(papers_path):
            logger.warning("[Phase9] Papers metadata missing: %s", papers_path)
            return summary | {"status": "no_papers"}

        try:
            papers_data = load_json(papers_path)
        except Exception as exc:
            logger.error("[Phase9] Failed to load papers.json: %s", exc)
            return summary | {"status": "papers_load_error"}

        papers = _parse_papers_metadata(papers_data)
        if not papers:
            logger.warning("[Phase9] No valid papers parsed from metadata")
            return summary | {"status": "no_valid_papers"}

        tracker.record()

        classification_files = sorted([
            f for f in os.listdir(phase8_dir)
            if f.startswith("crack_") and f.endswith("_best_classification.json")
        ])

        for idx, fname in enumerate(classification_files, 1):
            track_path = os.path.join(phase8_dir, fname)
            try:
                with open(track_path, "r") as f:
                    track_data = json.load(f)
            except Exception as exc:  # noqa: BLE001
                logger.error("[Phase9] Failed to load classification %s: %s", fname, exc)
                continue

            measurement = _measure_track_strips(track_data, papers, frames_dir, output_dir)
            if measurement is None:
                continue

            summary["tracks_processed"] += 1
            summary["strips_measured"] += measurement.get("strips_measured", 0)

            out_name = fname.replace("_best_classification.json", "_measurements.json")
            save_json(measurement, os.path.join(output_dir, out_name))

            if idx % 10 == 0:
                tracker.record()

        tracker.record()
        return summary | {"status": "completed"}
