"""Modular crack tracking pipeline.

This module exposes building blocks that implement the crack-tracking plan:

1. Keypoint extraction/matching is handled externally; we only consume the matches.
2. Frame-level crack detection with YOLO tiling and polygon merging.
3. Cross-frame association using keypoint evidence, motion forecasting, and gap bridging.
4. Track representation + scoring helpers for best-frame selection.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import networkx as nx
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

# --- Logging --------------------------------------------------------------

logger = logging.getLogger("crack-tracker.merge")

# --- Data classes ---------------------------------------------------------

@dataclass
class CrackDetection:
    frame_index: int
    polygon: List[Tuple[float, float]]
    confidence: float
    area: float
    bbox: Tuple[int, int, int, int]
    keypoint_indices: List[int] = field(default_factory=list)
    keypoint_points: List[Tuple[float, float]] = field(default_factory=list)
    keypoint_descriptors: Optional[np.ndarray] = None

    def centroid(self) -> Tuple[float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        if not xs or not ys:
            return 0.0, 0.0
        return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


@dataclass
class CrackTrackSpan:
    frame: int
    polygon: List[Tuple[float, float]]
    confidence: float
    area: float
    bbox: Tuple[int, int, int, int]
    keypoint_indices: List[int]
    keypoint_count: int
    keypoint_points: List[Tuple[float, float]]
    keypoint_descriptors: Optional[np.ndarray]
    score: float = 0.0
    confidence_value: float = 0.0
    size_value: float = 0.0
    edge_value: float = 0.0
    shape_value: float = 0.0
    inferred: bool = False
    is_best: bool = False


@dataclass
class CrackTrack:
    crack_id: int
    spans: List[CrackTrackSpan] = field(default_factory=list)
    active: bool = True
    missed_frames: int = 0
    last_motion: Tuple[float, float] = (0.0, 0.0)

    def last_span(self) -> Optional[CrackTrackSpan]:
        return self.spans[-1] if self.spans else None

    def add_span(self, span: CrackTrackSpan) -> None:
        last = self.last_span()
        if last is not None:
            dx = (span.bbox[0] + span.bbox[2] / 2) - (last.bbox[0] + last.bbox[2] / 2)
            dy = (span.bbox[1] + span.bbox[3] / 2) - (last.bbox[1] + last.bbox[3] / 2)
            self.last_motion = (dx, dy)
        self.spans.append(span)
        self.missed_frames = 0
        self.active = True

    def mark_missing(self) -> None:
        self.missed_frames += 1
        if self.missed_frames > 1:
            self.active = False


@dataclass
class TrackMergeMetrics:
    match_count: int
    match_ratio: float
    iou_value: float
    score: float
    translation: Tuple[float, float]


@dataclass
class BridgeVisualizationStep:
    frame: int
    predicted_polygon: List[Tuple[float, float]]
    actual_polygon: Optional[List[Tuple[float, float]]] = None
    note: str = ""


@dataclass
class FrameKeypointData:
    keypoints: List[cv2.KeyPoint]
    descriptors: Optional[np.ndarray]
    frame_shape: Tuple[int, int]


# --- Frame-level detection ------------------------------------------------

DEFAULT_TILE_SIZE = 1024
DEFAULT_OVERLAP = 0.5
DEFAULT_CONF = 0.5
MIN_POLY_AREA = 50.0


def tiles_for_frame(frame_shape: Tuple[int, int], tile_size: int, overlap: float) -> Iterable[Tuple[int, int, int, int]]:
    height, width = frame_shape
    stride = int(tile_size * (1 - overlap))
    stride = max(1, stride)
    ys = list(range(0, max(1, height - tile_size + 1), stride))
    xs = list(range(0, max(1, width - tile_size + 1), stride))
    if ys[-1] != max(0, height - tile_size):
        ys.append(max(0, height - tile_size))
    if xs[-1] != max(0, width - tile_size):
        xs.append(max(0, width - tile_size))
    for y in ys:
        for x in xs:
            yield (x, y, min(x + tile_size, width), min(y + tile_size, height))


def polygon_union_merge(polygons: Sequence[Sequence[Tuple[float, float]]], frame_shape: Tuple[int, int]) -> List[List[Tuple[float, float]]]:
    if not polygons:
        return []

    mask = np.zeros(frame_shape, dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32)
        if pts.shape[0] >= 3:
            cv2.fillPoly(mask, [pts], 1)

    num_labels, labels = cv2.connectedComponents(mask)
    merged: List[List[Tuple[float, float]]] = []
    for label in range(1, num_labels):
        component = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < MIN_POLY_AREA:
            continue
        merged.append(contour.squeeze(axis=1).astype(float).tolist())
    return merged


def detect_cracks_frame(
    frame: np.ndarray,
    detector: YOLO,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    conf_thresh: float = DEFAULT_CONF,
) -> List[Tuple[List[Tuple[float, float]], float]]:
    """Run tiled YOLO inference and merge polygons for a frame.

    Returns tuples of (polygon, confidence).
    """
    height, width = frame.shape[:2]
    frame_area = float(height * width)
    combined_mask = np.zeros((height, width), dtype=np.uint8)
    confidence_sums = np.zeros((height, width), dtype=np.float32)
    confidence_counts = np.zeros((height, width), dtype=np.float32)

    for x0, y0, x1, y1 in tiles_for_frame((height, width), tile_size, overlap):
        tile = frame[y0:y1, x0:x1]
        results = detector.predict(tile, conf=conf_thresh, verbose=False)
        if not results:
            continue
        result = results[0]
        if result.masks is None:
            continue
        mask_count = len(result.masks.data)
        tile_confs = (
            result.boxes.conf.cpu().numpy().tolist()
            if result.boxes is not None and result.boxes.conf is not None
            else [1.0] * mask_count
        )
        for idx in range(mask_count):
            mask_data = result.masks.data[idx].cpu().numpy()
            if mask_data.ndim == 3:
                mask_data = mask_data[0]
            mask_resized = cv2.resize(
                mask_data,
                (max(1, x1 - x0), max(1, y1 - y0)),
                interpolation=cv2.INTER_LINEAR,
            )
            mask_resized = np.clip(mask_resized, 0.0, 1.0).astype(np.float32)
            mask_binary = (mask_resized >= 0.5).astype(np.uint8)
            if not np.any(mask_binary):
                continue
            tile_conf = float(tile_confs[idx] if idx < len(tile_confs) else conf_thresh)
            combined_mask[y0:y1, x0:x1] = np.maximum(
                combined_mask[y0:y1, x0:x1],
                mask_binary,
            )
            confidence_sums[y0:y1, x0:x1] += mask_resized * tile_conf
            confidence_counts[y0:y1, x0:x1] += mask_resized

    if not np.any(combined_mask):
        return []

    kernel = np.ones((3, 3), np.uint8)
    mask_clean = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

    num_labels, labels = cv2.connectedComponents(mask_clean)
    polygons: List[List[Tuple[float, float]]] = []
    confidences: List[float] = []
    areas: List[float] = []

    for label in range(1, num_labels):
        component_mask = labels == label
        if not np.any(component_mask):
            continue
        component_uint8 = component_mask.astype(np.uint8)
        contours, _ = cv2.findContours(component_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if contour.shape[0] < 3:
            continue
        contour_pts = contour.squeeze(axis=1)
        if contour_pts.ndim != 2 or contour_pts.shape[0] < 3:
            continue
        polygon_shape = Polygon(contour_pts)
        if polygon_shape.is_empty or not polygon_shape.is_valid:
            continue
        polygon_shape = polygon_shape.simplify(0.5, preserve_topology=True)
        if polygon_shape.is_empty or not polygon_shape.is_valid:
            continue
        if polygon_shape.area < MIN_POLY_AREA:
            continue
        if not hasattr(polygon_shape, "exterior") or polygon_shape.exterior is None:
            continue
        coords = list(polygon_shape.exterior.coords)
        if len(coords) < 4:
            continue
        polygon = [(float(x), float(y)) for x, y in coords[:-1]]
        if len(polygon) < 3:
            continue
        area_value = float(polygon_shape.area)
        areas.append(area_value)
        weight_sum = float(confidence_counts[component_mask].sum())
        if weight_sum > 1e-6:
            conf_value = float(confidence_sums[component_mask].sum() / weight_sum)
        else:
            conf_value = float(conf_thresh)
        polygons.append(polygon)
        confidences.append(conf_value)

    if not polygons:
        return []

    max_area = max(areas)
    area_threshold = 0.1 * max_area if max_area > 0 else 0.0
    cutoff_y = height * 0.4
    filtered: List[Tuple[List[Tuple[float, float]], float]] = []
    for polygon, confidence, area in zip(polygons, confidences, areas):
        if not polygon:
            continue
        max_y = max(pt[1] for pt in polygon)
        if max_y < cutoff_y:
            continue
        if area_threshold > 0 and area < area_threshold:
            logger.debug(
                "Filtered polygon with area %.1f below 10%% of max area %.1f",
                area,
                max_area,
            )
            continue
        filtered.append((polygon, confidence))

    return filtered


# --- Keypoint association helpers ----------------------------------------


def assign_keypoints_to_polygons(
    keypoints: Sequence[cv2.KeyPoint],
    polygons: Sequence[Sequence[Tuple[float, float]]],
    frame_shape: Optional[Tuple[int, int]] = None,
    fallback_margin_ratio: float = 0.02,
) -> List[List[int]]:
    """Return indices of keypoints that fall inside each polygon.

    When no keypoints fall strictly inside a polygon, optionally include keypoints
    within ``fallback_margin`` pixels of the boundary to aid extrapolation.
    """
    if not polygons or not keypoints:
        return [[] for _ in polygons]

    fallback_margin = 0.0
    if frame_shape is not None and fallback_margin_ratio > 0:
        fallback_margin = max(0.0, fallback_margin_ratio * float(frame_shape[1]))
    kp_points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    assignments: List[List[int]] = [[] for _ in polygons]

    for poly_idx, polygon in enumerate(polygons):
        pts = np.array(polygon, dtype=np.float32)
        if pts.shape[0] < 3:
            continue
        inside: List[int] = []
        near: List[int] = []
        for kp_idx, (x, y) in enumerate(kp_points):
            dist = cv2.pointPolygonTest(pts, (float(x), float(y)), True)
            if dist >= 0:
                inside.append(int(kp_idx))
            elif fallback_margin > 0 and dist >= -fallback_margin * 0.5:
                near.append(int(kp_idx))
        combined: List[int] = []
        if inside:
            combined.extend(inside)
        if near:
            for idx in near:
                if idx not in combined:
                    combined.append(int(idx))
        if combined:
            assignments[poly_idx] = combined
        else:
            assignments[poly_idx] = []
    return assignments


# --- Association logic ---------------------------------------------------

KP_MATCH_MIN = 3
KP_MATCH_RATIO = 0.2
PREDICT_IOU_THRESH = 0.2
KEYPOINT_WEIGHT_SCALE = 10.0
IOU_WEIGHT_SCALE = 5.0
PERSPECTIVE_STRENGTH = 0.6
MERGE_TRANSLATION_TOLERANCE_RATIO = 0.015
MERGE_TRANSLATION_TOLERANCE_MIN = 15.0
MERGE_SOURCE_SPANS = 6
MERGE_TARGET_SPANS = 6


def _bbox_from_polygon(poly: Sequence[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    pts = np.array(poly, dtype=np.float32)
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
    return int(x), int(y), int(w), int(h)


def _normalize_bbox_for_perspective(
    bbox: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int],
    strength: float,
) -> Tuple[float, float, float, float]:
    height, _ = frame_shape
    if height <= 0:
        return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    x, y, w, h = bbox
    yc = y + h / 2.0
    y_norm = np.clip(yc / height, 0.0, 1.0)
    scale = 1.0 - strength * (y_norm - 0.5)
    scale = max(0.25, scale)

    new_w = max(1.0, w * scale)
    new_h = max(1.0, h * scale)
    xc = x + w / 2.0
    yc = y + h / 2.0
    new_x = xc - new_w / 2.0
    new_y = yc - new_h / 2.0
    return new_x, new_y, new_w, new_h


def _bbox_iou(
    b1: Tuple[int, int, int, int],
    b2: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int],
    perspective_strength: float,
) -> float:
    x1, y1, w1, h1 = _normalize_bbox_for_perspective(b1, frame_shape, perspective_strength)
    x2, y2, w2, h2 = _normalize_bbox_for_perspective(b2, frame_shape, perspective_strength)
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter <= 0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def build_keypoint_vote_table(
    prev_detections: Sequence[CrackDetection],
    curr_detections: Sequence[CrackDetection],
    kp_matches: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], Tuple[int, float]]:
    """Return vote counts and ratios between detections across frames."""
    vote_table: Dict[Tuple[int, int], Tuple[int, float]] = {}
    if not prev_detections or not curr_detections or not kp_matches:
        return vote_table

    # Build lookup from kp index to detection index
    prev_lookup: Dict[int, int] = {}
    for det_idx, detection in enumerate(prev_detections):
        for kp_idx in detection.keypoint_indices:
            prev_lookup[kp_idx] = det_idx

    curr_lookup: Dict[int, int] = {}
    for det_idx, detection in enumerate(curr_detections):
        for kp_idx in detection.keypoint_indices:
            curr_lookup[kp_idx] = det_idx

    votes: Dict[Tuple[int, int], int] = {}
    ratios: Dict[Tuple[int, int], float] = {}

    prev_counts = {idx: len(det.keypoint_indices) for idx, det in enumerate(prev_detections)}

    for prev_kp, curr_kp in kp_matches:
        if prev_kp not in prev_lookup or curr_kp not in curr_lookup:
            continue
        pair = (prev_lookup[prev_kp], curr_lookup[curr_kp])
        votes[pair] = votes.get(pair, 0) + 1

    for pair, count in votes.items():
        prev_det_idx, _ = pair
        prev_count = prev_counts.get(prev_det_idx, 0)
        ratio = (count / prev_count) if prev_count > 0 else 0.0
        ratios[pair] = ratio
        vote_table[pair] = (count, ratio)

    return vote_table


def associate_detections(
    prev_tracks: Dict[int, CrackTrack],
    curr_detections: List[CrackDetection],
    kp_matches: Sequence[Tuple[int, int]],
    frame_shape: Tuple[int, int],
) -> Tuple[Dict[int, int], List[int], List[int]]:
    """Associate current detections with existing tracks.

    Returns mapping of detection index -> track_id, list of new detection indices,
    and list of tracks that remain unmatched.
    """
    if not curr_detections:
        return {}, list(range(len(curr_detections))), list(prev_tracks.keys())

    prev_entries: List[Tuple[int, CrackTrackSpan]] = []
    candidate_track_ids: List[int] = []
    for track_id, track in prev_tracks.items():
        span = track.last_span()
        if span is None:
            continue
        candidate_track_ids.append(track_id)
        detection = build_crack_detection(
            frame_index=span.frame,
            polygon=span.polygon,
            confidence=span.confidence,
            keypoint_indices=span.keypoint_indices,
            keypoint_points=span.keypoint_points,
            keypoint_descriptors=span.keypoint_descriptors,
        )
        prev_entries.append((track_id, span, detection))

    vote_table = build_keypoint_vote_table(
        [entry[2] for entry in prev_entries],
        curr_detections,
        kp_matches,
    )

    detection_ids = list(range(len(curr_detections)))
    graph = nx.Graph()

    for track_idx, (track_id, span, _) in enumerate(prev_entries):
        track_node = f"t_{track_id}"
        graph.add_node(track_node)
        prev_det_index = track_idx
        track = prev_tracks.get(track_id)
        if track is None:
            continue
        for det_idx in detection_ids:
            det_node = f"d_{det_idx}"
            detection = curr_detections[det_idx]
            pair_key = (prev_det_index, det_idx)
            vote_info = vote_table.get(pair_key)
            weight = 0.0
            vote_contrib = 0.0
            has_vote_support = False
            if vote_info:
                count, ratio = vote_info
                if count >= KP_MATCH_MIN and ratio >= KP_MATCH_RATIO:
                    vote_contrib = KEYPOINT_WEIGHT_SCALE * ratio + count
                    has_vote_support = True

            last_span = span
            dx, dy = track.last_motion
            predicted_bbox = (
                int(last_span.bbox[0] + dx),
                int(last_span.bbox[1] + dy),
                int(last_span.bbox[2]),
                int(last_span.bbox[3]),
            )
            predicted_iou = _bbox_iou(
                predicted_bbox,
                detection.bbox,
                frame_shape,
                PERSPECTIVE_STRENGTH,
            )
            last_box_iou = _bbox_iou(
                last_span.bbox,
                detection.bbox,
                frame_shape,
                PERSPECTIVE_STRENGTH,
            )

            if has_vote_support:
                iou_value = predicted_iou
                iou_contrib = IOU_WEIGHT_SCALE * iou_value if iou_value >= PREDICT_IOU_THRESH else 0.0
            else:
                iou_value = max(predicted_iou, last_box_iou)
                iou_contrib = IOU_WEIGHT_SCALE * iou_value if iou_value > 0 else 0.0

            weight = vote_contrib + iou_contrib
            if weight > 0.0:
                graph.add_edge(track_node, det_node, weight=weight)

    matching = nx.algorithms.matching.max_weight_matching(graph, maxcardinality=True)
    association: Dict[int, int] = {}
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()

    for u, v in matching:
        if u.startswith("t_"):
            track_node, det_node = u, v
        else:
            track_node, det_node = v, u
        track_id = int(track_node.split("_", 1)[1])
        det_id = int(det_node.split("_", 1)[1])
        association[det_id] = track_id
        matched_tracks.add(track_id)
        matched_detections.add(det_id)

    new_detections = [idx for idx in detection_ids if idx not in matched_detections]
    unmatched_tracks = [track_id for track_id in candidate_track_ids if track_id not in matched_tracks]

    return association, new_detections, unmatched_tracks


# --- Track merging -------------------------------------------------------


def _estimate_translation(
    prev_points: Sequence[Tuple[float, float]],
    next_points: Sequence[Tuple[float, float]],
    matches: Sequence[Tuple[int, int]],
) -> Tuple[float, float]:
    if not matches:
        return 0.0, 0.0

    deltas: List[Tuple[float, float]] = []
    for prev_idx, next_idx in matches:
        if prev_idx >= len(prev_points) or next_idx >= len(next_points):
            continue
        px, py = prev_points[prev_idx]
        nx, ny = next_points[next_idx]
        deltas.append((nx - px, ny - py))

    if not deltas:
        return 0.0, 0.0

    arr = np.array(deltas, dtype=np.float32)
    dx = float(np.median(arr[:, 0]))
    dy = float(np.median(arr[:, 1]))
    return dx, dy


def _translation_tolerance(frame_shape: Tuple[int, int]) -> float:
    height = frame_shape[0] if frame_shape else 0
    tolerance = MERGE_TRANSLATION_TOLERANCE_RATIO * float(height)
    if tolerance < MERGE_TRANSLATION_TOLERANCE_MIN:
        return float(MERGE_TRANSLATION_TOLERANCE_MIN)
    tol = float(tolerance)
    logger.debug(
        "Translation tolerance for frame %sx%s set to %.2f px",
        frame_shape[1] if frame_shape else 0,
        frame_shape[0] if frame_shape else 0,
        tol,
    )
    return tol


def _filter_consistent_matches(
    prev_points: Sequence[Tuple[float, float]],
    next_points: Sequence[Tuple[float, float]],
    matches: Sequence[Tuple[int, int]],
    tolerance: float,
) -> List[Tuple[int, int]]:
    if not matches:
        return []

    vectors: List[Tuple[float, float]] = []
    valid_pairs: List[Tuple[int, int]] = []
    for prev_idx, next_idx in matches:
        if prev_idx >= len(prev_points) or next_idx >= len(next_points):
            continue
        px, py = prev_points[prev_idx]
        nx, ny = next_points[next_idx]
        vectors.append((nx - px, ny - py))
        valid_pairs.append((prev_idx, next_idx))

    if not vectors:
        return []

    vec_array = np.array(vectors, dtype=np.float32)
    med_dx, med_dy = np.median(vec_array, axis=0)

    filtered: List[Tuple[int, int]] = []
    removed = 0
    for (prev_idx, next_idx), (dx, dy) in zip(valid_pairs, vectors):
        delta = float(np.hypot(dx - med_dx, dy - med_dy))
        if delta <= tolerance:
            filtered.append((prev_idx, next_idx))
        else:
            removed += 1

    if removed:
        logger.debug(
            "Filtered %d inconsistent matches (tolerance=%.1f)",
            removed,
            tolerance,
        )

    return filtered


def _match_descriptors(
    matcher: cv2.FlannBasedMatcher,
    prev: Optional[np.ndarray],
    curr: Optional[np.ndarray],
) -> List[Tuple[int, int]]:
    if prev is None or curr is None or len(prev) == 0 or len(curr) == 0:
        return []
    if len(curr) < 2:
        return []
    matches = matcher.knnMatch(prev, curr, k=2)
    good: List[Tuple[int, int]] = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append((m.queryIdx, m.trainIdx))
    return good


def _gather_span_history(
    spans: Sequence[CrackTrackSpan],
    count: int,
    from_end: bool,
) -> Tuple[Optional[np.ndarray], List[Tuple[float, float]]]:
    if not spans:
        return None, []

    if count <= 0 or count >= len(spans):
        selected = list(spans)
    elif from_end:
        selected = list(spans[-count:])
    else:
        selected = list(spans[:count])

    descriptors: List[np.ndarray] = []
    points: List[Tuple[float, float]] = []
    for span in selected:
        if span.keypoint_descriptors is None or len(span.keypoint_descriptors) == 0:
            continue
        descriptors.append(span.keypoint_descriptors)
        points.extend((float(x), float(y)) for x, y in span.keypoint_points)

    if not descriptors:
        return None, []

    stacked = np.vstack(descriptors)
    return stacked, points


def _evaluate_track_merge(
    source: CrackTrack,
    target: CrackTrack,
    matcher: cv2.FlannBasedMatcher,
    frame_shape: Tuple[int, int],
) -> Optional[TrackMergeMetrics]:
    if not source.spans or not target.spans:
        return None

    last_span = source.last_span()
    first_span = target.spans[0]

    if last_span is None or first_span is None:
        return None
    if first_span.frame <= last_span.frame:
        return None

    prev_desc, prev_points = _gather_span_history(source.spans, MERGE_SOURCE_SPANS, True)
    next_desc, next_points = _gather_span_history(target.spans, MERGE_TARGET_SPANS, False)
    if prev_desc is None or next_desc is None:
        logger.debug(
            "Skip merge candidate %s->%s: missing descriptor history",
            source.crack_id,
            target.crack_id,
        )
        return None

    matches = _match_descriptors(matcher, prev_desc, next_desc)
    if not matches:
        logger.debug(
            "Skip merge candidate %s->%s: no descriptor matches",
            source.crack_id,
            target.crack_id,
        )
        return None

    tolerance = _translation_tolerance(frame_shape)
    matches = _filter_consistent_matches(
        prev_points,
        next_points,
        matches,
        tolerance,
    )
    if not matches:
        logger.debug(
            "Skip merge candidate %s->%s: matches inconsistent after filtering",
            source.crack_id,
            target.crack_id,
        )
        return None

    match_count = len(matches)
    match_ratio = match_count / max(1, len(prev_desc))
    if match_count < KP_MATCH_MIN or match_ratio < KP_MATCH_RATIO:
        logger.debug(
            "Skip merge candidate %s->%s: insufficient matches (count=%d, ratio=%.3f)",
            source.crack_id,
            target.crack_id,
            match_count,
            match_ratio,
        )
        return None

    dx, dy = _estimate_translation(prev_points, next_points, matches)
    predicted_bbox = (
        int(round(last_span.bbox[0] + dx)),
        int(round(last_span.bbox[1] + dy)),
        int(last_span.bbox[2]),
        int(last_span.bbox[3]),
    )

    predicted_iou = _bbox_iou(
        predicted_bbox,
        first_span.bbox,
        frame_shape,
        PERSPECTIVE_STRENGTH,
    )
    last_box_iou = _bbox_iou(
        last_span.bbox,
        first_span.bbox,
        frame_shape,
        PERSPECTIVE_STRENGTH,
    )
    iou_value = max(predicted_iou, last_box_iou)
    if iou_value < PREDICT_IOU_THRESH:
        logger.debug(
            "Skip merge candidate %s->%s: low IoU %.3f",
            source.crack_id,
            target.crack_id,
            iou_value,
        )
        return None

    vote_contrib = KEYPOINT_WEIGHT_SCALE * match_ratio + match_count
    iou_contrib = IOU_WEIGHT_SCALE * iou_value
    score = vote_contrib + iou_contrib

    logger.debug(
        "Merge candidate %s->%s accepted: matches=%d ratio=%.3f iou=%.3f score=%.2f",
        source.crack_id,
        target.crack_id,
        match_count,
        match_ratio,
        iou_value,
        score,
    )

    return TrackMergeMetrics(
        match_count=match_count,
        match_ratio=float(match_ratio),
        iou_value=float(iou_value),
        score=float(score),
        translation=(dx, dy),
    )


def infer_missing_span(
    track: CrackTrack,
    frame_index: int,
    frame_shape: Tuple[int, int],
    kp_matches: Sequence[Tuple[int, int]],
    current_keypoints: Sequence[cv2.KeyPoint],
    current_descriptors: Optional[np.ndarray],
) -> Optional[CrackTrackSpan]:
    last_span = track.last_span()
    if last_span is None:
        logger.debug("Skip inference for track %s: no last span", track.crack_id)
        return None

    if not kp_matches:
        logger.debug(
            "Skip inference for track %s frame %s: no keypoint matches",
            track.crack_id,
            frame_index,
        )
        return None

    index_lookup: Dict[int, int] = {
        idx: pos for pos, idx in enumerate(last_span.keypoint_indices)
    }
    if not index_lookup:
        logger.debug(
            "Skip inference for track %s frame %s: last span missing keypoint indices",
            track.crack_id,
            frame_index,
        )
        return None

    prev_points: List[Tuple[float, float]] = []
    next_points: List[Tuple[float, float]] = []
    next_indices: List[int] = []
    next_descriptors: List[Optional[np.ndarray]] = []
    local_matches: List[Tuple[int, int]] = []

    for prev_idx, curr_idx in kp_matches:
        pos = index_lookup.get(prev_idx)
        if pos is None or curr_idx >= len(current_keypoints):
            continue
        prev_points.append(last_span.keypoint_points[pos])
        pt = current_keypoints[curr_idx].pt
        next_points.append((float(pt[0]), float(pt[1])) )
        next_indices.append(int(curr_idx))
        if (
            current_descriptors is not None
            and curr_idx < len(current_descriptors)
        ):
            next_descriptors.append(current_descriptors[curr_idx])
        else:
            next_descriptors.append(None)
        local_idx = len(prev_points) - 1
        local_matches.append((local_idx, local_idx))

    if not prev_points:
        logger.debug(
            "Skip inference for track %s frame %s: no overlapping keypoints",
            track.crack_id,
            frame_index,
        )
        return None

    if len(local_matches) < KP_MATCH_MIN:
        logger.debug(
            "Skip inference for track %s frame %s: only %d raw matches",
            track.crack_id,
            frame_index,
            len(local_matches),
        )
        return None

    tolerance = _translation_tolerance(frame_shape)
    filtered_matches = _filter_consistent_matches(
        prev_points,
        next_points,
        local_matches,
        tolerance,
    )
    if len(filtered_matches) < KP_MATCH_MIN:
        logger.debug(
            "Skip inference for track %s frame %s: only %d matches after filtering",
            track.crack_id,
            frame_index,
            len(filtered_matches),
        )
        return None

    keep_indices = [pair[0] for pair in filtered_matches]
    prev_filtered = [prev_points[i] for i in keep_indices]
    next_filtered = [next_points[i] for i in keep_indices]
    next_indices_filtered = [next_indices[i] for i in keep_indices]

    if not prev_filtered or not next_filtered:
        logger.debug(
            "Skip inference for track %s frame %s: filtered keypoint sets empty",
            track.crack_id,
            frame_index,
        )
        return None

    translation_matches = [(i, i) for i in range(len(prev_filtered))]
    dx, dy = _estimate_translation(prev_filtered, next_filtered, translation_matches)

    predicted_polygon = [
        (float(x + dx), float(y + dy)) for x, y in last_span.polygon
    ]
    bbox = bbox_from_polygon(predicted_polygon)
    area = polygon_area(predicted_polygon)

    filtered_descriptor_rows: List[np.ndarray] = []
    for i in keep_indices:
        desc = next_descriptors[i]
        if desc is not None:
            filtered_descriptor_rows.append(desc)
    filtered_descriptors = (
        np.vstack(filtered_descriptor_rows)
        if filtered_descriptor_rows
        else None
    )

    span = CrackTrackSpan(
        frame=frame_index,
        polygon=predicted_polygon,
        confidence=max(0.0, last_span.confidence * 0.95),
        area=area,
        bbox=bbox,
        keypoint_indices=next_indices_filtered,
        keypoint_count=len(next_indices_filtered),
        keypoint_points=next_filtered,
        keypoint_descriptors=filtered_descriptors,
        score=0.0,
        confidence_value=0.0,
        size_value=0.0,
        edge_value=0.0,
        shape_value=0.0,
        inferred=True,
    )

    logger.debug(
        "Inferred span for track %s at frame %s using %d matches",
        track.crack_id,
        frame_index,
        span.keypoint_count,
    )

    return span


def merge_split_tracks(
    tracks: Dict[int, CrackTrack],
    frame_shape: Tuple[int, int],
    matcher: cv2.FlannBasedMatcher,
    frame_keypoints: Dict[int, FrameKeypointData],
    run_dir: Path,
) -> Dict[int, int]:
    """Merge tracks that likely describe the same crack across frame gaps.

    Returns mapping of merged_track_id -> surviving_track_id.
    """

    merged_into: Dict[int, int] = {}
    if not tracks:
        return merged_into

    changed = True
    while changed:
        changed = False
        sorted_ids = sorted(
            tracks.keys(),
            key=lambda tid: (
                tracks[tid].spans[0].frame if tracks[tid].spans else float("inf"),
                tid,
            ),
        )

        for source_id in sorted_ids:
            if source_id not in tracks:
                continue
            source_track = tracks[source_id]
            last_span = source_track.last_span()
            if last_span is None:
                continue

            logger.debug(
                "Evaluating merge options for track %s (last frame %s)",
                source_id,
                last_span.frame,
            )

            best_candidate: Optional[Tuple[int, TrackMergeMetrics]] = None
            best_bridge_spans: Optional[List[CrackTrackSpan]] = None

            for target_id in sorted_ids:
                if target_id == source_id or target_id not in tracks:
                    continue
                target_track = tracks[target_id]
                first_span = target_track.spans[0] if target_track.spans else None
                if first_span is None:
                    continue
                if first_span.frame <= last_span.frame:
                    continue

                metrics = _evaluate_track_merge(source_track, target_track, matcher, frame_shape)
                if metrics is None:
                    continue

                bridge_spans, vis_steps, failure_reason = _generate_bridge_spans(
                    source_track,
                    target_track,
                    frame_keypoints,
                    matcher,
                )

                _render_bridge_visuals(
                    run_dir,
                    source_id,
                    target_id,
                    vis_steps,
                    bridge_spans is not None,
                    failure_reason,
                )

                if bridge_spans is None:
                    continue

                if best_candidate is None or metrics.score > best_candidate[1].score:
                    best_candidate = (target_id, metrics)
                    best_bridge_spans = bridge_spans

            if best_candidate is None:
                logger.debug("No merge candidate selected for track %s", source_id)
                continue

            target_id, metrics = best_candidate
            if target_id not in tracks:
                continue

            target_track = tracks[target_id]
            if best_bridge_spans is None:
                logger.debug(
                    "Bridge forecast unavailable for tracks %s and %s",
                    source_id,
                    target_id,
                )
                continue
            for span in best_bridge_spans:
                source_track.add_span(span)
                logger.debug(
                    "Bridge span inserted for track %s at frame %s",
                    source_id,
                    span.frame,
                )

            for span in sorted(target_track.spans, key=lambda s: s.frame):
                source_track.add_span(span)
            source_track.active = target_track.active
            source_track.missed_frames = target_track.missed_frames

            merged_into[target_id] = source_id
            del tracks[target_id]
            changed = True
            logger.info(
                "Merged track %s into %s | matches=%d ratio=%.3f iou=%.3f score=%.2f",
                target_id,
                source_id,
                metrics.match_count,
                metrics.match_ratio,
                metrics.iou_value,
                metrics.score,
            )
            break

    return merged_into


def _generate_bridge_spans(
    source_track: CrackTrack,
    target_track: CrackTrack,
    frame_keypoints: Dict[int, FrameKeypointData],
    matcher: cv2.FlannBasedMatcher,
) -> Tuple[Optional[List[CrackTrackSpan]], List[BridgeVisualizationStep], Optional[str]]:
    last_span = source_track.last_span()
    first_span = target_track.spans[0] if target_track.spans else None
    if last_span is None or first_span is None:
        return [], [], None

    start_frame = last_span.frame
    end_frame = first_span.frame
    gap_frames = end_frame - start_frame - 1
    if gap_frames <= 0:
        step = BridgeVisualizationStep(
            frame=end_frame,
            predicted_polygon=[(float(x), float(y)) for x, y in first_span.polygon],
            actual_polygon=[(float(x), float(y)) for x, y in first_span.polygon],
            note="adjacent",
        )
        return [], [step], None

    total_steps = gap_frames + 1
    start_conf = float(last_span.confidence)
    end_conf = float(first_span.confidence)
    conf_step = (end_conf - start_conf) / float(total_steps)

    current_polygon = [(float(x), float(y)) for x, y in last_span.polygon]
    prev_indices = list(last_span.keypoint_indices)
    current_confidence = start_conf
    bridge_spans: List[CrackTrackSpan] = []
    vis_steps: List[BridgeVisualizationStep] = []

    for step in range(1, total_steps + 1):
        frame_curr = start_frame + step - 1
        frame_next = start_frame + step

        data_curr = frame_keypoints.get(frame_curr)
        data_next = frame_keypoints.get(frame_next)
        if data_curr is None or data_next is None:
            reason = f"missing keypoint data for frame {frame_curr}->{frame_next}"
            return None, vis_steps, reason

        keypoints_curr = data_curr.keypoints
        descriptors_curr = data_curr.descriptors
        keypoints_next = data_next.keypoints
        descriptors_next = data_next.descriptors
        if (
            descriptors_curr is None
            or descriptors_next is None
            or len(keypoints_curr) == 0
            or len(keypoints_next) == 0
        ):
            reason = f"missing descriptors for frame {frame_curr}->{frame_next}"
            return None, vis_steps, reason

        if prev_indices:
            indices_curr = [idx for idx in prev_indices if idx < len(keypoints_curr)]
        else:
            indices_curr = assign_keypoints_to_polygons(
                keypoints_curr,
                [current_polygon],
                data_curr.frame_shape,
            )[0]

        if not indices_curr:
            reason = f"no supporting keypoints in frame {frame_curr}"
            return None, vis_steps, reason

        descriptors_subset = descriptors_curr[indices_curr]
        if descriptors_subset.size == 0:
            reason = f"empty descriptor subset for frame {frame_curr}"
            return None, vis_steps, reason

        raw_matches = matcher.knnMatch(descriptors_subset, descriptors_next, k=2)
        good_matches: List[cv2.DMatch] = []
        for pair in raw_matches:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        if len(good_matches) < KP_MATCH_MIN:
            reason = (
                f"matches < {KP_MATCH_MIN} between frames {frame_curr}->{frame_next}"
            )
            return None, vis_steps, reason

        prev_points: List[Tuple[float, float]] = []
        next_points: List[Tuple[float, float]] = []
        match_pairs: List[Tuple[int, int]] = []
        next_indices_candidates: List[int] = []
        for idx, match in enumerate(good_matches):
            query_idx = indices_curr[match.queryIdx]
            train_idx = match.trainIdx
            if query_idx >= len(keypoints_curr) or train_idx >= len(keypoints_next):
                continue
            prev_points.append(tuple(float(v) for v in keypoints_curr[query_idx].pt))
            next_points.append(tuple(float(v) for v in keypoints_next[train_idx].pt))
            match_pairs.append((idx, idx))
            next_indices_candidates.append(train_idx)

        if len(prev_points) < KP_MATCH_MIN:
            reason = (
                f"insufficient point pairs after pruning frames {frame_curr}->{frame_next}"
            )
            return None, vis_steps, reason

        tolerance = _translation_tolerance(data_curr.frame_shape)
        filtered_matches = _filter_consistent_matches(
            prev_points,
            next_points,
            match_pairs,
            tolerance,
        )
        if len(filtered_matches) < KP_MATCH_MIN:
            reason = (
                f"matches inconsistent after filtering frames {frame_curr}->{frame_next}"
            )
            return None, vis_steps, reason

        keep_indices = [pair[0] for pair in filtered_matches]
        prev_filtered = [prev_points[i] for i in keep_indices]
        next_filtered = [next_points[i] for i in keep_indices]
        next_indices_filtered = [next_indices_candidates[i] for i in keep_indices]

        translation_matches = [(i, i) for i in range(len(prev_filtered))]
        dx, dy = _estimate_translation(prev_filtered, next_filtered, translation_matches)

        current_polygon = [
            (float(x + dx), float(y + dy)) for x, y in current_polygon
        ]
        current_confidence = start_conf + conf_step * step

        if frame_next < end_frame:
            if next_indices_filtered:
                descriptor_rows = (
                    descriptors_next[next_indices_filtered].copy()
                    if descriptors_next is not None
                    else None
                )
            else:
                descriptor_rows = None

            detection = build_crack_detection(
                frame_next,
                current_polygon,
                current_confidence,
                next_indices_filtered,
                next_filtered,
                keypoint_descriptors=descriptor_rows,
            )
            score, conf_val, size_val, edge_val, shape_val = compute_detection_score(
                detection,
                data_next.frame_shape,
            )
            span = CrackTrackSpan(
                frame=frame_next,
                polygon=detection.polygon,
                confidence=detection.confidence,
                area=detection.area,
                bbox=detection.bbox,
                keypoint_indices=detection.keypoint_indices,
                keypoint_count=len(detection.keypoint_indices),
                keypoint_points=detection.keypoint_points,
                keypoint_descriptors=detection.keypoint_descriptors,
                score=score,
                confidence_value=conf_val,
                size_value=size_val,
                edge_value=edge_val,
                shape_value=shape_val,
                inferred=True,
            )
            bridge_spans.append(span)
            prev_indices = next_indices_filtered
            vis_steps.append(
                BridgeVisualizationStep(
                    frame=frame_next,
                    predicted_polygon=[(float(x), float(y)) for x, y in detection.polygon],
                    note="forecast",
                )
            )
        else:
            predicted_iou = _polygon_iou(current_polygon, first_span.polygon)
            vis_steps.append(
                BridgeVisualizationStep(
                    frame=frame_next,
                    predicted_polygon=[(float(x), float(y)) for x, y in current_polygon],
                    actual_polygon=[(float(x), float(y)) for x, y in first_span.polygon],
                    note="final_match" if predicted_iou >= PREDICT_IOU_THRESH else "final_mismatch",
                )
            )
            if predicted_iou < PREDICT_IOU_THRESH:
                reason = (
                    f"predicted IoU {predicted_iou:.3f} below threshold {PREDICT_IOU_THRESH:.3f}"
                )
                return None, vis_steps, reason

    return bridge_spans, vis_steps, None


def _render_bridge_visuals(
    run_dir: Path,
    source_id: int,
    target_id: int,
    steps: Sequence[BridgeVisualizationStep],
    success: bool,
    reason: Optional[str],
) -> None:
    if not steps:
        return

    bridges_root = run_dir / "bridge_visuals"
    bridges_root.mkdir(parents=True, exist_ok=True)
    attempt_dir = bridges_root / f"{source_id:04d}_to_{target_id:04d}"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    summary_text = "SUCCESS" if success else "FAILED"
    if reason:
        summary_text = f"{summary_text}: {reason}"

    for idx, step in enumerate(steps):
        frame_path = run_dir / f"frame_{step.frame:04d}.png"
        if not frame_path.exists():
            continue
        image = cv2.imread(str(frame_path))
        if image is None:
            continue

        if step.predicted_polygon:
            pts_pred = np.array(
                [[int(round(x)), int(round(y))] for x, y in step.predicted_polygon],
                dtype=np.int32,
            )
            cv2.polylines(image, [pts_pred], True, (0, 255, 255), 2, cv2.LINE_AA)

        if step.actual_polygon:
            pts_actual = np.array(
                [[int(round(x)), int(round(y))] for x, y in step.actual_polygon],
                dtype=np.int32,
            )
            cv2.polylines(image, [pts_actual], True, (0, 255, 0), 2, cv2.LINE_AA)

        header = f"{source_id}->{target_id} frame {step.frame}"
        note_text = step.note or ""
        cv2.putText(
            image,
            header,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            header,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if note_text:
            cv2.putText(
                image,
                note_text,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                note_text,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            image,
            summary_text,
            (20, image.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            summary_text,
            (20, image.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        out_path = attempt_dir / f"step_{idx:02d}_frame_{step.frame:04d}.png"
        cv2.imwrite(str(out_path), image)


# --- Scoring --------------------------------------------------------------


def _polygon_iou(
    polygon_a: Sequence[Tuple[float, float]],
    polygon_b: Sequence[Tuple[float, float]],
) -> float:
    shape_a = Polygon(polygon_a)
    shape_b = Polygon(polygon_b)
    if shape_a.is_empty or shape_b.is_empty:
        return 0.0
    intersection = shape_a.intersection(shape_b).area
    if intersection <= 0:
        return 0.0
    union = shape_a.area + shape_b.area - intersection
    return float(intersection / union) if union > 0 else 0.0


EDGE_MARGIN_W = 0.2
SHAPE_WEIGHT = 0.05


def compactness_score(polygon: Sequence[Tuple[float, float]]) -> float:
    poly = Polygon(polygon)
    if poly.is_empty or poly.length <= 0:
        return 0.0
    area = poly.area
    perimeter = poly.length
    value = 4.0 * np.pi * area / (perimeter * perimeter)
    return float(max(0.0, min(1.0, value)))


def edge_margin_score(bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, int]) -> float:
    height, width = frame_shape
    x, y, w, h = bbox
    margin = min(x, y, width - (x + w), height - (y + h))
    margin = max(0, margin)
    norm = min(height, width)
    if norm <= 0:
        return 0.0
    value = margin / norm
    return float(max(0.0, min(1.0, value)))


def compute_detection_score(
    detection: CrackDetection,
    frame_shape: Tuple[int, int],
    confidence_weight: float = 0.4,
    area_weight: float = 0.4,
    edge_weight: float = 0.2,
) -> Tuple[float, float, float, float]:
    height, width = frame_shape
    frame_area = float(height * width)
    area_norm = detection.area / frame_area if frame_area > 0 else 0.0
    edge_score = edge_margin_score(detection.bbox, (height, width))
    shape_score = compactness_score(detection.polygon)

    score = (
        confidence_weight * detection.confidence
        + area_weight * area_norm
        + edge_weight * edge_score
        + SHAPE_WEIGHT * shape_score
    )
    return (
        float(score),
        float(detection.confidence),
        float(area_norm),
        float(edge_score),
        float(shape_score),
    )


def select_best_frame(track: CrackTrack, frame_shape: Tuple[int, int]) -> Optional[CrackTrackSpan]:
    if not track.spans:
        return None
    candidates = [span for span in track.spans if not span.inferred]
    if not candidates:
        candidates = track.spans
    best_span = max(candidates, key=lambda span: span.score)
    for span in track.spans:
        span.is_best = span is best_span
    return best_span


# --- Utility --------------------------------------------------------------

def bbox_from_polygon(polygon: Sequence[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    return _bbox_from_polygon(polygon)


def polygon_area(polygon: Sequence[Tuple[float, float]]) -> float:
    poly = Polygon(polygon)
    return float(poly.area) if not poly.is_empty else 0.0


def build_crack_detection(
    frame_index: int,
    polygon: Sequence[Tuple[float, float]],
    confidence: float,
    keypoint_indices: Sequence[int],
    keypoint_points: Optional[Sequence[Tuple[float, float]]],
    keypoint_descriptors: Optional[np.ndarray] = None,
) -> CrackDetection:
    bbox = bbox_from_polygon(polygon)
    area = polygon_area(polygon)
    return CrackDetection(
        frame_index=frame_index,
        polygon=[(float(x), float(y)) for x, y in polygon],
        confidence=float(confidence),
        area=area,
        bbox=bbox,
        keypoint_indices=list(keypoint_indices),
        keypoint_points=[(float(x), float(y)) for x, y in keypoint_points] if keypoint_points else [],
        keypoint_descriptors=keypoint_descriptors.copy() if keypoint_descriptors is not None else None,
    )
