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

from coordinate_overlay_service import apply_homography
from schemas import load_json, save_json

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
    calib_dir: str = "calibration",
    output_dir: str = "phase9_measurements",
) -> Dict[str, Any]:
    """Measure crack widths in world units using per-paper homographies."""
    os.makedirs(output_dir, exist_ok=True)

    papers = _load_papers(calib_dir)
    if not papers:
        logger.warning("Phase9: no calibration papers available in %s", calib_dir)
        return {"status": "no_calibration", "output_dir": output_dir}

    units = "mm"

    tracks_processed = 0
    segments_mapped = 0
    overlays_written = 0
    histograms_written = 0

    overlays_dir = os.path.join(output_dir, "overlays")
    os.makedirs(overlays_dir, exist_ok=True)
    hist_dir = os.path.join(output_dir, "histograms")
    os.makedirs(hist_dir, exist_ok=True)

    all_track_widths: List[float] = []
    all_track_widths_inside: List[float] = []
    all_track_widths_outside: List[float] = []

    for name in sorted(os.listdir(phase8_dir)):
        if not (name.startswith("crack_") and name.endswith("_best_classification.json")):
            continue
        path = os.path.join(phase8_dir, name)
        try:
            data = load_json(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Phase9: failed to load %s: %s", path, exc)
            continue

        track_id = _coerce_int(data.get("track_id")) or -1
        frame_id = _coerce_int(data.get("frame_id")) or -1
        polygons = data.get("polygons") or []
        if not isinstance(polygons, list) or not polygons:
            continue

        out_polys: List[Dict[str, Any]] = []
        track_widths: List[float] = []
        track_widths_inside: List[float] = []
        track_widths_outside: List[float] = []

        overlay_all: Optional[np.ndarray] = None
        overlay_inside: Optional[np.ndarray] = None
        overlay_outside: Optional[np.ndarray] = None
        overlay_axis: Optional[np.ndarray] = None
        label_count_all = 0
        label_count_inside = 0
        label_count_outside = 0
        label_count_axis = 0

        frame_img_path = os.path.join("video_frames", f"frame_{int(frame_id):06d}.png")
        if os.path.exists(frame_img_path):
            try:
                base = cv2.imread(frame_img_path, cv2.IMREAD_COLOR)
                if base is not None:
                    overlay_all = base.copy()
                    overlay_inside = base.copy()
                    overlay_outside = base.copy()
                    overlay_axis = base.copy()
            except Exception:
                overlay_all = overlay_inside = overlay_outside = overlay_axis = None

        for poly in polygons:
            if not isinstance(poly, dict):
                continue
            entry: Dict[str, Any] = {
                "source_index": poly.get("source_index"),
                "type": poly.get("type"),
                "origin": poly.get("origin"),
                "split_group_id": poly.get("split_group_id"),
                "split_child_index": poly.get("split_child_index"),
                "width_summary_px": poly.get("width_summary"),
            }

            axis_seg = poly.get("axis_segment_xy")
            axis_p0: Optional[np.ndarray] = None
            axis_p1: Optional[np.ndarray] = None
            if isinstance(axis_seg, list) and len(axis_seg) == 2:
                try:
                    axis_p0 = np.array([float(axis_seg[0][0]), float(axis_seg[0][1])], dtype=np.float64)
                    axis_p1 = np.array([float(axis_seg[1][0]), float(axis_seg[1][1])], dtype=np.float64)
                except Exception:
                    axis_p0 = axis_p1 = None

            axis_segments_multi: List[Dict[str, Any]] = []
            axis_multi_total_world = 0.0
            axis_multi_total_inside = 0.0
            axis_multi_total_outside = 0.0
            axis_multi_total_px = 0.0

            if axis_p0 is not None and axis_p1 is not None:
                p0_tuple = (float(axis_p0[0]), float(axis_p0[1]))
                p1_tuple = (float(axis_p1[0]), float(axis_p1[1]))
                mid = ((p0_tuple[0] + p1_tuple[0]) * 0.5, (p0_tuple[1] + p1_tuple[1]) * 0.5)
                paper_sel, dist_px = _nearest_paper(papers, mid)
                if paper_sel is not None:
                    seg_world = _segment_to_world(paper_sel, [p0_tuple, p1_tuple])
                    if seg_world is not None:
                        w0, w1 = seg_world
                        length = float(np.linalg.norm(w1 - w0))
                        entry["axis_segment_world"] = [w0.round(6).tolist(), w1.round(6).tolist()]
                        entry["axis_length_world"] = round(length, 6)
                        entry["axis_length_px"] = poly.get("axis_length_px")
                        entry["axis_paper_provenance"] = {
                            "paper_index": paper_sel.index,
                            "paper_frame_id": paper_sel.frame_id,
                            "paper_pixel_centroid": list(paper_sel.pixel_centroid),
                            "distance_to_paper_px": round(float(dist_px), 3),
                        }

                axis_len_px_est = float(np.linalg.norm(axis_p1 - axis_p0))
                if entry.get("type") in ("transverse", "longitudinal") and axis_len_px_est > 1e-6:
                    axis_measure = _measure_segment_multi_paper(papers, axis_p0, axis_p1, AXIS_SEGMENT_MAX_LENGTH_PX)
                    axis_segments_multi = axis_measure.get("chunks", [])
                    axis_multi_total_world = axis_measure.get("total_world", 0.0)
                    axis_multi_total_inside = axis_measure.get("inside_world", 0.0)
                    axis_multi_total_outside = axis_measure.get("outside_world", 0.0)
                    axis_multi_total_px = axis_measure.get("total_px", 0.0)

            if axis_segments_multi:
                entry["axis_segments_world_multi"] = axis_segments_multi
                entry["axis_length_world_multi_total"] = round(axis_multi_total_world, 6)
                entry["axis_length_world_multi_inside"] = round(axis_multi_total_inside, 6)
                entry["axis_length_world_multi_outside"] = round(axis_multi_total_outside, 6)
                entry["axis_length_px_multi_total"] = round(axis_multi_total_px, 6)

                if overlay_axis is not None:
                    for chunk in axis_segments_multi:
                        seg_xy = chunk.get("segment_xy") or []
                        if not (isinstance(seg_xy, list) and len(seg_xy) == 2):
                            continue
                        p_start = tuple(float(v) for v in seg_xy[0])
                        p_end = tuple(float(v) for v in seg_xy[1])
                        length_world = float(chunk.get("length_world", 0.0))
                        inside_flag = bool(chunk.get("inside_paper", False))
                        _draw_axis_overlay(
                            overlay_axis,
                            p_start,
                            p_end,
                            length_world,
                            inside_flag,
                            label_count_axis,
                        )
                        label_count_axis += 1

            bounding_info: Optional[Dict[str, Any]] = None
            polygon_area_info: Optional[Dict[str, Any]] = None
            polygon_pts = poly.get("polygon")
            if entry.get("type") == "alligator" and polygon_pts:
                try:
                    pts = np.array(polygon_pts, dtype=np.float32).reshape(-1, 2)
                except Exception:
                    pts = None
                if pts is not None and pts.shape[0] >= 3:
                    centroid_px = (
                        float(np.mean(pts[:, 0])),
                        float(np.mean(pts[:, 1])),
                    )
                    paper_ref, centroid_dist = _nearest_paper(papers, centroid_px)
                    polygon_area_info = _polygon_world_area_multi_paper(papers, pts, ALLIGATOR_AREA_SAMPLE_PX)
                    rect = cv2.minAreaRect(pts)
                    box = cv2.boxPoints(rect)
                    box = np.array(box, dtype=np.float64)

                    width_measure = _measure_segment_multi_paper(
                        papers,
                        box[0],
                        box[1],
                        BOUNDING_SEGMENT_MAX_LENGTH_PX,
                    )
                    height_measure = _measure_segment_multi_paper(
                        papers,
                        box[1],
                        box[2],
                        BOUNDING_SEGMENT_MAX_LENGTH_PX,
                    )

                    center_px = (float(rect[0][0]), float(rect[0][1]))
                    center_world: Optional[List[float]] = None
                    if paper_ref is not None:
                        try:
                            mapped_center = apply_homography(
                                paper_ref.homography,
                                np.array([[center_px[0], center_px[1]]], dtype=np.float32),
                            )
                            center_world = mapped_center[0].astype(np.float64).round(6).tolist()
                        except Exception:
                            center_world = None

                    corners_info: List[Dict[str, Any]] = []
                    for corner in box:
                        corner_tuple = (float(corner[0]), float(corner[1]))
                        paper_corner, dist_corner = _nearest_paper(papers, corner_tuple)
                        corner_world = None
                        paper_index = None
                        paper_frame_id = None
                        if paper_corner is not None:
                            paper_index = paper_corner.index
                            paper_frame_id = paper_corner.frame_id
                            try:
                                mapped_corner = apply_homography(
                                    paper_corner.homography,
                                    np.array([[corner_tuple[0], corner_tuple[1]]], dtype=np.float32),
                                )
                                corner_world = mapped_corner[0].astype(np.float64).round(6).tolist()
                            except Exception:
                                corner_world = None
                        corners_info.append(
                            {
                                "pixel_xy": [corner_tuple[0], corner_tuple[1]],
                                "world_xy": corner_world,
                                "paper_index": paper_index,
                                "paper_frame_id": paper_frame_id,
                                "distance_to_paper_px": round(float(dist_corner), 3) if np.isfinite(dist_corner) else None,
                            }
                        )

                    bounding_info = {
                        "center_xy": [center_px[0], center_px[1]],
                        "center_world": center_world,
                        "size_px": [float(rect[1][0]), float(rect[1][1])],
                        "angle_deg": float(rect[2]),
                        "reference_paper_index": paper_ref.index if paper_ref is not None else None,
                        "reference_paper_frame_id": paper_ref.frame_id if paper_ref is not None else None,
                        "reference_paper_distance_px": round(float(centroid_dist), 3)
                        if paper_ref is not None and np.isfinite(centroid_dist)
                        else None,
                        "corners": corners_info,
                        "width_world_total": round(width_measure.get("total_world", 0.0), 6),
                        "width_world_inside": round(width_measure.get("inside_world", 0.0), 6),
                        "width_world_outside": round(width_measure.get("outside_world", 0.0), 6),
                        "width_px_total": round(width_measure.get("total_px", 0.0), 6),
                        "height_world_total": round(height_measure.get("total_world", 0.0), 6),
                        "height_world_inside": round(height_measure.get("inside_world", 0.0), 6),
                        "height_world_outside": round(height_measure.get("outside_world", 0.0), 6),
                        "height_px_total": round(height_measure.get("total_px", 0.0), 6),
                        "width_chunks": width_measure.get("chunks", []),
                        "height_chunks": height_measure.get("chunks", []),
                    }
                    width_world_total = width_measure.get("total_world", 0.0)
                    height_world_total = height_measure.get("total_world", 0.0)
                    if width_world_total > 0.0 and height_world_total > 0.0:
                        bounding_info["area_world"] = round(width_world_total * height_world_total, 6)

            if bounding_info is not None:
                entry["alligator_bounding_box_world"] = bounding_info
                entry["alligator_bounding_box_area_world"] = bounding_info.get("area_world")

                if overlay_axis is not None:
                    for chunk in bounding_info.get("width_chunks", []) + bounding_info.get("height_chunks", []):
                        seg_xy = chunk.get("segment_xy") or []
                        if not (isinstance(seg_xy, list) and len(seg_xy) == 2):
                            continue
                        p_start = tuple(float(v) for v in seg_xy[0])
                        p_end = tuple(float(v) for v in seg_xy[1])
                        length_world = float(chunk.get("length_world", 0.0))
                        inside_flag = bool(chunk.get("inside_paper", False))
                        _draw_axis_overlay(
                            overlay_axis,
                            p_start,
                            p_end,
                            length_world,
                            inside_flag,
                            label_count_axis,
                        )
                        label_count_axis += 1

            if polygon_area_info and polygon_area_info.get("area_world") is not None:
                entry["alligator_polygon_area_world"] = polygon_area_info.get("area_world")
                entry["alligator_polygon_area_world_details"] = polygon_area_info

            strips = poly.get("strip_profiles") or []
            world_strips: List[Dict[str, Any]] = []
            for strip in strips:
                segs = strip.get("segments_xy") or ([strip.get("segment_xy")] if strip.get("segment_xy") else [])
                for seg in segs:
                    if not (isinstance(seg, list) and len(seg) == 2):
                        continue
                    try:
                        pL = (float(seg[0][0]), float(seg[0][1]))
                        pR = (float(seg[1][0]), float(seg[1][1]))
                    except Exception:
                        continue

                    if isinstance(strip.get("center_xy"), (list, tuple)) and len(strip["center_xy"]) == 2:
                        cx = float(strip["center_xy"][0])
                        cy = float(strip["center_xy"][1])
                    else:
                        cx = 0.5 * (pL[0] + pR[0])
                        cy = 0.5 * (pL[1] + pR[1])
                    paper_sel, dist_px = _nearest_paper(papers, (cx, cy))
                    if paper_sel is None:
                        continue

                    seg_world = _segment_to_world(paper_sel, [pL, pR])
                    if seg_world is None:
                        continue

                    wL, wR = seg_world
                    width_world = float(np.linalg.norm(wR - wL))
                    track_widths.append(width_world)
                    segments_mapped += 1

                    sample_points = [pL, pR, (cx, cy)]
                    inside = _points_inside_paper(paper_sel, sample_points)
                    if inside:
                        track_widths_inside.append(width_world)
                        all_track_widths_inside.append(width_world)
                    else:
                        track_widths_outside.append(width_world)
                        all_track_widths_outside.append(width_world)

                    world_entry = {
                        "segment_world": [wL.round(6).tolist(), wR.round(6).tolist()],
                        "width_world": round(width_world, 6),
                        "width_px": strip.get("width_px"),
                        "segment_xy": [[pL[0], pL[1]], [pR[0], pR[1]]],
                        "center_xy_orig": strip.get("center_xy"),
                        "threshold": strip.get("threshold"),
                        "paper_index": paper_sel.index,
                        "paper_frame_id": paper_sel.frame_id,
                        "paper_pixel_centroid": list(paper_sel.pixel_centroid),
                        "distance_to_paper_px": round(float(dist_px), 3),
                        "inside_paper": inside,
                        "pixel_corners": (
                            paper_sel.pixel_corners.tolist() if paper_sel.pixel_corners is not None else None
                        ),
                    }
                    world_strips.append(world_entry)

                    if overlay_all is not None:
                        _draw_strip_overlay(overlay_all, pL, pR, width_world, inside, label_count_all)
                        label_count_all += 1
                        if inside and overlay_inside is not None:
                            _draw_strip_overlay(
                                overlay_inside,
                                pL,
                                pR,
                                width_world,
                                inside,
                                label_count_inside,
                            )
                            label_count_inside += 1
                        if not inside and overlay_outside is not None:
                            _draw_strip_overlay(
                                overlay_outside,
                                pL,
                                pR,
                                width_world,
                                inside,
                                label_count_outside,
                            )
                            label_count_outside += 1

            entry["strip_profiles_world"] = world_strips
            out_polys.append(entry)

        if not out_polys:
            continue

        all_track_widths.extend(track_widths)
        track_hist = _histogram(track_widths)
        track_hist_inside = _histogram(track_widths_inside)
        track_hist_outside = _histogram(track_widths_outside)

        track_summary = _width_summary(track_widths)
        if track_summary is not None:
            for key, value in track_summary.items():
                track_summary[key] = round(float(value), 6)

        hist_paths: Dict[str, Optional[str]] = {}
        if track_hist is not None:
            hist_path_all = os.path.join(
                hist_dir, f"crack_{int(track_id):06d}_widths_all.png"
            )
            if _write_histogram_image(
                track_widths,
                hist_path_all,
                f"crack_{int(track_id):06d} widths (all)",
                units,
                hist=track_hist,
            ):
                track_hist["image_path"] = hist_path_all
                histograms_written += 1
                hist_paths["all"] = hist_path_all
        if track_hist_inside is not None:
            hist_path_in = os.path.join(
                hist_dir, f"crack_{int(track_id):06d}_widths_inside.png"
            )
            if _write_histogram_image(
                track_widths_inside,
                hist_path_in,
                f"crack_{int(track_id):06d} widths (inside)",
                units,
                color=(40, 160, 40),
                hist=track_hist_inside,
            ):
                track_hist_inside["image_path"] = hist_path_in
                histograms_written += 1
                hist_paths["inside"] = hist_path_in
        if track_hist_outside is not None:
            hist_path_out = os.path.join(
                hist_dir, f"crack_{int(track_id):06d}_widths_outside.png"
            )
            if _write_histogram_image(
                track_widths_outside,
                hist_path_out,
                f"crack_{int(track_id):06d} widths (outside)",
                units,
                color=(40, 40, 220),
                hist=track_hist_outside,
            ):
                track_hist_outside["image_path"] = hist_path_out
                histograms_written += 1
                hist_paths["outside"] = hist_path_out

        overlay_paths: Dict[str, Optional[str]] = {"all": None, "inside": None, "outside": None, "axis": None}
        if overlay_all is not None:
            overlay_path_all = os.path.join(
                overlays_dir, f"crack_{int(track_id):06d}_frame_{int(frame_id):06d}.png"
            )
            try:
                cv2.imwrite(overlay_path_all, overlay_all)
                overlays_written += 1
                overlay_paths["all"] = overlay_path_all
            except Exception:
                pass
        if overlay_inside is not None and label_count_inside > 0:
            overlay_path_in = os.path.join(
                overlays_dir, f"crack_{int(track_id):06d}_frame_{int(frame_id):06d}_inside.png"
            )
            try:
                cv2.imwrite(overlay_path_in, overlay_inside)
                overlays_written += 1
                overlay_paths["inside"] = overlay_path_in
            except Exception:
                pass
        if overlay_outside is not None and label_count_outside > 0:
            overlay_path_out = os.path.join(
                overlays_dir, f"crack_{int(track_id):06d}_frame_{int(frame_id):06d}_outside.png"
            )
            try:
                cv2.imwrite(overlay_path_out, overlay_outside)
                overlays_written += 1
                overlay_paths["outside"] = overlay_path_out
            except Exception:
                pass
        if overlay_axis is not None and label_count_axis > 0:
            overlay_path_axis = os.path.join(
                overlays_dir, f"crack_{int(track_id):06d}_frame_{int(frame_id):06d}_axis.png"
            )
            try:
                cv2.imwrite(overlay_path_axis, overlay_axis)
                overlays_written += 1
                overlay_paths["axis"] = overlay_path_axis
            except Exception:
                pass

        out_doc = {
            "track_id": track_id,
            "frame_id": frame_id,
            "units": units,
            "polygons": out_polys,
            "width_histogram_world": track_hist,
            "width_histogram_world_inside": track_hist_inside,
            "width_histogram_world_outside": track_hist_outside,
            "width_summary_track_world": track_summary,
            "undistortion": {"used": False, "expects_undistorted": False, "profile_tag": None},
            "mapping": {"mode": "per_paper"},
            "overlays": overlay_paths,
            "histograms": hist_paths,
        }

        out_path = os.path.join(output_dir, f"crack_{int(track_id):06d}_widths.json")
        save_json(out_doc, out_path)
        tracks_processed += 1

    overall_hist = _histogram(all_track_widths)
    overall_hist_inside = _histogram(all_track_widths_inside)
    overall_hist_outside = _histogram(all_track_widths_outside)
    overall_hist_images: Dict[str, Optional[str]] = {}

    if overall_hist is not None:
        overall_path_all = os.path.join(hist_dir, "overall_widths_all.png")
        if _write_histogram_image(
            all_track_widths,
            overall_path_all,
            "All strips widths (all)",
            units,
            hist=overall_hist,
        ):
            overall_hist["image_path"] = overall_path_all
            histograms_written += 1
            overall_hist_images["all"] = overall_path_all
    if overall_hist_inside is not None:
        overall_path_in = os.path.join(hist_dir, "overall_widths_inside.png")
        if _write_histogram_image(
            all_track_widths_inside,
            overall_path_in,
            "All strips widths (inside)",
            units,
            color=(40, 160, 40),
            hist=overall_hist_inside,
        ):
            overall_hist_inside["image_path"] = overall_path_in
            histograms_written += 1
            overall_hist_images["inside"] = overall_path_in
    if overall_hist_outside is not None:
        overall_path_out = os.path.join(hist_dir, "overall_widths_outside.png")
        if _write_histogram_image(
            all_track_widths_outside,
            overall_path_out,
            "All strips widths (outside)",
            units,
            color=(40, 40, 220),
            hist=overall_hist_outside,
        ):
            overall_hist_outside["image_path"] = overall_path_out
            histograms_written += 1
            overall_hist_images["outside"] = overall_path_out

    result = {
        "tracks_processed": tracks_processed,
        "segments_mapped": segments_mapped,
        "units": units,
        "output_dir": output_dir,
        "overlays_written": overlays_written,
        "histograms_written": histograms_written,
        "status": "ok" if tracks_processed > 0 else "no_tracks",
        "overall_histogram_world": overall_hist,
        "overall_histogram_world_inside": overall_hist_inside,
        "overall_histogram_world_outside": overall_hist_outside,
        "overall_histogram_images": overall_hist_images,
    }
    return result
