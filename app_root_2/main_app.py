from __future__ import annotations

import asyncio
import logging
import math
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.params import Query
from ultralytics import YOLO

try:  # pragma: no cover - allow running as module or script
    from .crack_pipeline import (
        CrackDetection,
        CrackTrack,
        CrackTrackSpan,
        FrameKeypointData,
        assign_keypoints_to_polygons,
        associate_detections,
        build_crack_detection,
        compute_detection_score,
        deduplicate_tracks_final,
        detect_cracks_frame,
        infer_missing_span,
        merge_split_tracks,
        select_best_frame,
    )
except ImportError:  # pragma: no cover
    from crack_pipeline import (
        CrackDetection,
        CrackTrack,
        CrackTrackSpan,
        FrameKeypointData,
        assign_keypoints_to_polygons,
        associate_detections,
        build_crack_detection,
        compute_detection_score,
        deduplicate_tracks_final,
        detect_cracks_frame,
        infer_missing_span,
        merge_split_tracks,
        select_best_frame,
    )

APP_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = APP_ROOT / "output_frames"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

MODEL_WEIGHTS = "best-16-500-epoch.pt"
YOLO_TILE_SIZE = 1024
YOLO_OVERLAP = 0.5
YOLO_CONFIDENCE = 0.5
KEYPOINT_LIMIT_RATIO_BASE = 6
KEYPOINT_LIMIT_RATIO_MAX = 8.0
KEYPOINT_LIMIT_RATIO_EDGE_BOOST = 2.0
KEYPOINT_LIMIT_RATIO_LOW_BOOST = 1.5
MIN_KEYPOINTS_PER_BUCKET = 4
MIN_KEYPOINTS_PER_BUCKET_LOW_TEXTURE = 5
MAX_MIN_KEYPOINTS_PER_BUCKET = 2000
GRID_ROWS = 5
GRID_COLS = 5
GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
BLUE = (255, 0, 0)


@dataclass
class VideoRenderOptions:
    slow_factor: float = 10.0
    filename: str = "highlighted_slow.mp4"
    selected_ids: Set[int] = field(default_factory=set)
    mode: str = "selected"


@dataclass
class PersistentTrackData:
    track_id: int
    last_position: Tuple[float, float]
    representative_descriptors: Optional[np.ndarray]
    last_seen_frame: int
    confidence_score: float
    last_polygon: List[Tuple[float, float]]
    motion_vector: Tuple[float, float] = (0.0, 0.0)


@dataclass
class WindowState:
    persistent_tracks: Dict[int, PersistentTrackData] = field(default_factory=dict)
    next_track_id: int = 0
    global_frame_offset: int = 0
    all_frame_summaries: List[Dict[str, object]] = field(default_factory=list)
    all_crack_data: Dict[int, Dict[str, object]] = field(default_factory=dict)
    global_best_paths: Dict[int, Tuple[float, Path]] = field(default_factory=dict)
    global_track_dirs: Dict[int, Path] = field(default_factory=dict)
    frame_span_map: Dict[int, List[Tuple[int, object]]] = field(default_factory=dict)

app = FastAPI(title="Crack Tracking Service", version="2.0.0")

logger = logging.getLogger("crack-tracker")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.DEBUG)
logging.getLogger("crack-tracker.merge").setLevel(logging.DEBUG)


def _create_sift() -> cv2.SIFT:
    try:
        return cv2.SIFT_create()
    except AttributeError as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="SIFT detector unavailable") from exc


def _create_matcher() -> cv2.FlannBasedMatcher:
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=64)
    return cv2.FlannBasedMatcher(index_params, search_params)


def _accentuate_crack_features(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Boost contrast of crack-like textures and return an accompanying mask."""
    kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    blackhat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel_large)
    gradient = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel_small)
    laplacian = cv2.Laplacian(image, cv2.CV_16S, ksize=3)
    laplacian = cv2.convertScaleAbs(laplacian)

    boosted = cv2.addWeighted(image, 0.65, blackhat, 0.9, 0)
    boosted = cv2.addWeighted(boosted, 1.0, gradient, 0.45, 0)
    boosted = cv2.addWeighted(boosted, 1.0, laplacian, 0.35, 0)
    boosted = cv2.GaussianBlur(boosted, (3, 3), 0)
    boosted = cv2.normalize(boosted, None, 0, 255, cv2.NORM_MINMAX)

    texture_seed = cv2.add(blackhat, laplacian)
    _, texture_mask = cv2.threshold(
        texture_seed,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    texture_mask = cv2.morphologyEx(texture_mask, cv2.MORPH_DILATE, kernel_small, iterations=1)

    return boosted.astype(np.uint8), texture_mask


def _preprocess_frame(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    boosted, texture_mask = _accentuate_crack_features(enhanced)

    edges = cv2.Canny(boosted, 40, 120)
    mask = cv2.bitwise_or(edges, texture_mask)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return boosted, mask


def _select_balanced_indices(keypoints: List[cv2.KeyPoint], limit: int, min_per_bucket: int, frame_shape: Tuple[int, int]) -> List[int]:
    if not keypoints:
        return []
    if limit and len(keypoints) <= limit:
        return list(range(len(keypoints)))

    height, width = frame_shape
    cell_h = max(1, height // GRID_ROWS)
    cell_w = max(1, width // GRID_COLS)
    buckets: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    for idx, kp in enumerate(keypoints):
        x, y = kp.pt
        col = int(x // cell_w) if cell_w else 0
        row = int(y // cell_h) if cell_h else 0
        col = max(0, min(GRID_COLS - 1, col))
        row = max(0, min(GRID_ROWS - 1, row))
        buckets.setdefault((row, col), []).append((idx, kp.response))

    for key in buckets:
        buckets[key].sort(key=lambda pair: pair[1], reverse=True)

    selected: List[int] = []
    min_per_bucket = max(1, min_per_bucket)
    for cell in [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]:
        for idx, _ in buckets.get(cell, [])[:min_per_bucket]:
            selected.append(idx)
            if limit and len(selected) >= limit:
                return selected[:limit]

    leftovers: List[Tuple[int, float]] = []
    for pairs in buckets.values():
        leftovers.extend(pairs)
    leftovers.sort(key=lambda pair: pair[1], reverse=True)
    for idx, _ in leftovers:
        if idx in selected:
            continue
        selected.append(idx)
        if limit and len(selected) >= limit:
            break

    return selected[:limit] if limit else selected


def _estimate_texture_level(image: np.ndarray) -> float:
    # Use Sobel magnitude as a proxy for texture richness
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobelx, sobely)
    return float(np.mean(magnitude))


def _keypoint_limit(frame_shape: Tuple[int, int], image: np.ndarray) -> Tuple[int, int, float]:
    if not frame_shape:
        return 0, MIN_KEYPOINTS_PER_BUCKET, 0.0
    max_dim = max(frame_shape)
    if max_dim <= 0:
        return 0, MIN_KEYPOINTS_PER_BUCKET, 0.0

    base_ratio = KEYPOINT_LIMIT_RATIO_BASE
    texture_level = _estimate_texture_level(image)
    bucket_min = MIN_KEYPOINTS_PER_BUCKET

    if texture_level < 5.0:
        base_ratio *= KEYPOINT_LIMIT_RATIO_LOW_BOOST
        bucket_min = MIN_KEYPOINTS_PER_BUCKET_LOW_TEXTURE
    elif texture_level > 20.0:
        base_ratio *= KEYPOINT_LIMIT_RATIO_EDGE_BOOST

    base_ratio = min(base_ratio, KEYPOINT_LIMIT_RATIO_MAX)
    limit = int(math.ceil(base_ratio * float(max_dim)))
    return limit, bucket_min, texture_level


def _detect_keypoints(
    sift: cv2.SIFT,
    image: np.ndarray,
    mask: Optional[np.ndarray],
    min_per_bucket: int,
) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
    keypoints, descriptors = sift.detectAndCompute(image, mask)
    if not keypoints:
        return [], descriptors
    limit, dynamic_min_per_bucket, texture_level = _keypoint_limit(image.shape[:2], image)
    min_per_bucket = max(min_per_bucket, dynamic_min_per_bucket)
    logger.debug(
        "Keypoint target for frame %sx%s set to %s (min bucket %s, texture %.2f)",
        image.shape[1],
        image.shape[0],
        limit,
        min_per_bucket,
        texture_level,
    )
    indices = _select_balanced_indices(keypoints, limit, min_per_bucket, image.shape[:2])
    keypoints = [keypoints[int(i)] for i in indices]
    if descriptors is not None and len(indices) > 0:
        descriptors = descriptors[indices]
    return keypoints, descriptors


def _match_keypoints(match_engine: cv2.FlannBasedMatcher, prev: Optional[np.ndarray], curr: Optional[np.ndarray]) -> List[Tuple[int, int]]:
    if prev is None or curr is None or len(prev) == 0 or len(curr) == 0:
        return []
    matches = match_engine.knnMatch(prev, curr, k=2)
    good: List[Tuple[int, int]] = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append((m.queryIdx, m.trainIdx))
    return good


def _draw_keypoints(frame: np.ndarray, keypoints: List[cv2.KeyPoint]) -> None:
    for kp in keypoints:
        x, y = kp.pt
        cv2.circle(frame, (int(round(x)), int(round(y))), 2, CYAN, -1)


def _draw_raw_detections(frame: np.ndarray, detections_raw: List[Tuple[List[Tuple[float, float]], float]]) -> None:
    """Draw raw YOLO detections in a lighter color to show what was detected before tracking."""
    for polygon, confidence in detections_raw:
        if len(polygon) < 3:
            continue
        pts = np.array(polygon, dtype=np.int32)
        # Use a light gray/purple color for raw detections
        raw_color = (180, 180, 180)  # Light gray
        cv2.polylines(frame, [pts], isClosed=True, color=raw_color, thickness=1)

        # Add a small confidence label
        if polygon:
            cx = int(sum(p[0] for p in polygon) / len(polygon))
            cy = int(sum(p[1] for p in polygon) / len(polygon))
            cv2.putText(
                frame,
                f"{confidence:.2f}",
                (cx - 15, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                raw_color,
                1,
                cv2.LINE_AA,
            )


def _draw_polygon(
    frame: np.ndarray,
    polygon: List[Tuple[float, float]],
    color: Tuple[int, int, int] = GREEN,
    label: Optional[str] = None,
) -> None:
    if len(polygon) < 3:
        return
    pts = np.array(polygon, dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, dst=frame)
    if label:
        margin = 10
        cv2.putText(
            frame,
            label,
            (margin, 30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )


def _draw_forecast_polygon(frame: np.ndarray, polygon: Sequence[Tuple[float, float]]) -> None:
    if polygon is None:
        return
    pts = np.array(polygon, dtype=np.int32)
    if pts.shape[0] < 3:
        return
    cv2.polylines(frame, [pts], isClosed=True, color=YELLOW, thickness=1, lineType=cv2.LINE_AA)
    cx, cy = _polygon_centroid(polygon)
    cv2.putText(
        frame,
        "forecast",
        (max(0, cx - 40), max(15, cy - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        YELLOW,
        1,
        cv2.LINE_AA,
    )


def _ensure_output_dir() -> Path:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"run_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "best_frames").mkdir(exist_ok=True)
    return run_dir


def _polygon_centroid(polygon: Sequence[Tuple[float, float]]) -> Tuple[int, int]:
    if not polygon:
        return 0, 0
    pts = np.array(polygon, dtype=np.float32)
    cx, cy = pts.mean(axis=0)
    return int(round(cx)), int(round(cy))


def _draw_span_highlight(
    frame: np.ndarray,
    span: CrackTrackSpan,
    track_id: int,
    color: Tuple[int, int, int],
) -> None:
    pts = np.array(span.polygon, dtype=np.int32)
    if pts.shape[0] < 3:
        return
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

    cx, cy = _polygon_centroid(span.polygon)
    label = f"#{track_id}"
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 1.0
    thickness = 3
    (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, thickness)
    x = int(max(0, min(frame.shape[1] - text_w, cx - text_w / 2)))
    y = int(max(text_h, min(frame.shape[0] - baseline, cy + text_h / 2)))
    cv2.putText(frame, label, (x, y), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, label, (x, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _render_best_frame_overlay(
    frame: np.ndarray,
    spans: Sequence[Tuple[int, CrackTrackSpan]],
) -> None:
    if not spans:
        return
    for track_id, span in spans:
        color = GREEN if span.is_best else BLUE
        _draw_span_highlight(frame, span, track_id, color)


def _render_selected_overlay(
    frame: np.ndarray,
    spans: Sequence[Tuple[int, CrackTrackSpan]],
    selected_ids: Set[int],
) -> None:
    if not spans:
        return
    for track_id, span in spans:
        color = GREEN if track_id in selected_ids else BLUE
        _draw_span_highlight(frame, span, track_id, color)


def _export_track_video(
    source_video: Path,
    run_dir: Path,
    frame_span_map: Dict[int, List[Tuple[int, CrackTrackSpan]]],
    options: VideoRenderOptions,
    base_fps: float,
    frame_shape: Optional[Tuple[int, int]],
    frames_processed: int,
) -> Optional[Path]:
    logger.debug("Video export called: %d spans, shape=%s, frames=%d",
                len(frame_span_map), frame_shape, frames_processed)
    if not frame_span_map or frame_shape is None or frames_processed <= 0:
        logger.warning("Video export failed: spans=%d, shape=%s, frames=%d",
                      len(frame_span_map) if frame_span_map else 0, frame_shape, frames_processed)
        return None

    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        logger.warning("Unable to reopen video for rendering: %s", source_video)
        return None

    output_fps = max(base_fps / max(options.slow_factor, 1.0), 1.0)
    output_path = run_dir / options.filename
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        output_fps,
        (frame_shape[1], frame_shape[0]),
    )
    if not writer.isOpened():
        logger.warning("Failed to initialize highlight writer at %s", output_path)
        writer.release()
        cap.release()
        return None

    frame_idx = 0
    try:
        while frame_idx < frames_processed:
            ok, frame = cap.read()
            if not ok:
                break
            spans = frame_span_map.get(frame_idx, [])
            if spans:
                if options.mode == "best":
                    _render_best_frame_overlay(frame, spans)
                else:
                    _render_selected_overlay(frame, spans, options.selected_ids)
            writer.write(frame)
            frame_idx += 1
    finally:
        writer.release()
        cap.release()

    if frame_idx == 0:
        return None
    return output_path


YOLO_MODEL: Optional[YOLO] = None


def _get_yolo() -> YOLO:
    global YOLO_MODEL
    if YOLO_MODEL is None:
        model_path = APP_ROOT / MODEL_WEIGHTS
        if not model_path.exists():
            raise HTTPException(status_code=500, detail=f"Model weights missing: {MODEL_WEIGHTS}")
        YOLO_MODEL = YOLO(str(model_path))
    return YOLO_MODEL


def _save_best_frame(
    run_dir: Path,
    frame: np.ndarray,
    track_id: int,
    polygon: List[Tuple[float, float]],
    score: float,
    conf_val: float,
    size_val: float,
    edge_val: float,
    shape_val: float,
) -> Path:
    best_dir = run_dir / "best_frames"
    path = best_dir / f"best_crack_{track_id:04d}.png"
    vis = frame.copy()
    label = (
        f"ID {track_id} | score {score:.2f} "
        f"(conf {conf_val:.2f}, size {size_val:.2f}, edge {edge_val:.2f}, shape {shape_val:.2f})"
    )
    _draw_polygon(vis, polygon, YELLOW, label=label)
    cv2.imwrite(str(path), vis)
    return path


def _save_track_frame(
    base_frame: np.ndarray,
    detection: CrackDetection,
    track_id: int,
    score: float,
    conf_val: float,
    size_val: float,
    edge_val: float,
    shape_val: float,
    output_path: Path,
    forecast_polygon: Optional[Sequence[Tuple[float, float]]] = None,
    polygon_color: Tuple[int, int, int] = GREEN,
    label_prefix: str = "",
) -> None:
    vis = base_frame.copy()
    label_core = (
        f"ID {track_id} | score {score:.2f} "
        f"(conf {conf_val:.2f}, size {size_val:.2f}, edge {edge_val:.2f}, shape {shape_val:.2f})"
    )
    label = f"{label_prefix}{label_core}" if label_prefix else label_core
    _draw_polygon(vis, detection.polygon, polygon_color, label=label)
    for (x, y) in detection.keypoint_points:
        cv2.circle(vis, (int(round(x)), int(round(y))), 3, CYAN, -1)
    if forecast_polygon is not None:
        _draw_forecast_polygon(vis, forecast_polygon)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), vis)


def _extract_window_frames(cap: cv2.VideoCapture, window_size: int, frame_limit: Optional[int] = None) -> List[np.ndarray]:
    """Extract a window of frames from video capture."""
    frames = []
    for _ in range(window_size):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    return frames


def _associate_with_persistent_tracks(
    detections: List[CrackDetection],
    persistent_tracks: Dict[int, PersistentTrackData],
    keypoints: List[cv2.KeyPoint],
    matcher: cv2.FlannBasedMatcher,
    frame_shape: Tuple[int, int],
    current_global_frame: int,
) -> Tuple[Dict[int, int], List[int]]:
    """Associate detections with persistent tracks from previous windows."""
    associations: Dict[int, int] = {}
    unassigned_detections = list(range(len(detections)))

    for det_idx, detection in enumerate(detections):
        det_center = detection.centroid()
        best_track_id = None
        best_score = 0.0

        for track_id, persistent_track in persistent_tracks.items():
            # Check if track is too old (conservative 15-frame threshold)
            if current_global_frame - persistent_track.last_seen_frame > 15:
                continue

            # Spatial proximity check
            dist = math.sqrt(
                (det_center[0] - persistent_track.last_position[0]) ** 2 +
                (det_center[1] - persistent_track.last_position[1]) ** 2
            )
            max_dist = min(frame_shape) * 0.1  # 10% of smaller dimension

            if dist > max_dist:
                continue

            # Descriptor matching if available
            score = 0.5  # Base score for spatial proximity
            if (persistent_track.representative_descriptors is not None and
                detection.keypoint_descriptors is not None and
                len(detection.keypoint_descriptors) > 0):
                try:
                    matches = matcher.knnMatch(
                        persistent_track.representative_descriptors,
                        detection.keypoint_descriptors,
                        k=2
                    )
                    good_matches = 0
                    total_matches = 0
                    for match_pair in matches:
                        if len(match_pair) >= 2:
                            m, n = match_pair
                            total_matches += 1
                            if m.distance < 0.75 * n.distance:
                                good_matches += 1

                    if total_matches > 0:
                        descriptor_score = good_matches / total_matches
                        score = 0.3 * score + 0.7 * descriptor_score
                except:
                    pass  # Fall back to spatial matching only

            if score > best_score and score > 0.3:  # Minimum threshold
                best_score = score
                best_track_id = track_id

        if best_track_id is not None:
            associations[det_idx] = best_track_id
            if det_idx in unassigned_detections:
                unassigned_detections.remove(det_idx)

    return associations, unassigned_detections


def _process_window(
    frames: List[np.ndarray],
    window_state: WindowState,
    run_dir: Path,
    min_per_bucket: int,
    video_options: Optional[VideoRenderOptions] = None,
) -> Tuple[List[Dict[str, object]], Dict[int, CrackTrack], Dict[int, Tuple[float, Path]], Dict[int, Path], Dict[int, List[Tuple[int, object]]], Dict[int, int]]:
    """Process a window of frames through the complete pipeline."""
    if not frames:
        return [], {}, {}, {}, {}, {}

    sift = _create_sift()
    matcher = _create_matcher()
    yolo = _get_yolo()

    tracks: Dict[int, CrackTrack] = {}
    next_track_id = window_state.next_track_id
    frame_summaries: List[Dict[str, object]] = []
    best_paths: Dict[int, Tuple[float, Path]] = {}
    track_dirs: Dict[int, Path] = {}
    tracks_root = run_dir / "tracks"
    frame_keypoint_data: Dict[int, FrameKeypointData] = {}
    frame_span_map: Dict[int, List[Tuple[int, CrackTrackSpan]]] = defaultdict(list)
    collect_spans = video_options is not None

    prev_keypoints: List[cv2.KeyPoint] = []
    prev_descriptors: Optional[np.ndarray] = None
    frame_shape_last: Optional[Tuple[int, int]] = None

    # Process each frame in the window
    for local_frame_idx, frame in enumerate(frames):
        global_frame_idx = window_state.global_frame_offset + local_frame_idx

        processed, mask = _preprocess_frame(frame)
        keypoints, descriptors = _detect_keypoints(sift, processed, mask, min_per_bucket)
        frame_shape_last = frame.shape[:2]

        matches = _match_keypoints(matcher, prev_descriptors, descriptors)
        keypoint_pairs = [
            (prev_idx, curr_idx)
            for prev_idx, curr_idx in matches
            if prev_idx < len(prev_keypoints) and curr_idx < len(keypoints)
        ]

        detections_raw = detect_cracks_frame(
            frame,
            yolo,
            tile_size=YOLO_TILE_SIZE,
            overlap=YOLO_OVERLAP,
            conf_thresh=YOLO_CONFIDENCE,
        )
        polygons = [poly for poly, _ in detections_raw]
        kp_assignments = assign_keypoints_to_polygons(keypoints, polygons, frame.shape[:2])

        frame_keypoint_data[global_frame_idx] = FrameKeypointData(
            keypoints=keypoints.copy(),
            descriptors=descriptors.copy() if descriptors is not None else None,
            frame_shape=frame.shape[:2],
        )

        detections: List[CrackDetection] = []
        for (polygon, conf), kp_indices in zip(detections_raw, kp_assignments):
            kp_points = [tuple(keypoints[idx].pt) for idx in kp_indices]
            kp_descriptors = (
                descriptors[kp_indices].copy() if descriptors is not None and kp_indices else None
            )
            det = build_crack_detection(
                global_frame_idx,
                polygon,
                conf,
                kp_indices,
                kp_points,
                keypoint_descriptors=kp_descriptors,
            )
            detections.append(det)

        # First, try to associate with persistent tracks from previous windows
        persistent_associations, unassigned_from_persistent = _associate_with_persistent_tracks(
            detections,
            window_state.persistent_tracks,
            keypoints,
            matcher,
            frame.shape[:2],
            global_frame_idx,
        )

        # Convert persistent track associations to actual tracks
        for det_idx, persistent_track_id in persistent_associations.items():
            if persistent_track_id not in tracks:
                # Create a new track with the persistent ID
                tracks[persistent_track_id] = CrackTrack(crack_id=persistent_track_id)
                # Remove from persistent tracks since it's now active
                window_state.persistent_tracks.pop(persistent_track_id, None)

        # Now run normal association on remaining detections with active tracks
        active_tracks = {tid: track for tid, track in tracks.items() if track.active or track.missed_frames == 1}
        remaining_detections = [detections[i] for i in unassigned_from_persistent]

        debug_dir = run_dir / "track_association_debug"
        debug_dir.mkdir(exist_ok=True)

        association, new_indices, unmatched_tracks = associate_detections(
            active_tracks,
            remaining_detections,
            keypoint_pairs,
            frame.shape[:2],
            debug_dir,
        )

        # Merge persistent associations with regular associations
        final_association = persistent_associations.copy()
        for det_idx, track_id in association.items():
            original_det_idx = unassigned_from_persistent[det_idx]
            final_association[original_det_idx] = track_id

        # Adjust new_indices to refer to original detection indices
        final_new_indices = [unassigned_from_persistent[i] for i in new_indices]

        annotated = frame.copy()
        _draw_keypoints(annotated, keypoints)
        _draw_raw_detections(annotated, detections_raw)
        frame_track_entries: List[Dict[str, object]] = []

        # Process matched detections
        for det_idx, track_id in final_association.items():
            detection = detections[det_idx]
            track = tracks[track_id]
            score, conf_val, size_val, edge_val, shape_val = compute_detection_score(detection, frame.shape[:2])
            span = CrackTrackSpan(
                frame=global_frame_idx,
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
            )
            track.add_span(span)

            # Update/create best frame
            if track_id not in best_paths or score > best_paths[track_id][0]:
                best_paths[track_id] = (
                    score,
                    _save_best_frame(
                        run_dir,
                        frame,
                        track_id,
                        detection.polygon,
                        score,
                        conf_val,
                        size_val,
                        edge_val,
                        shape_val,
                    ),
                )

            # Save track frame
            track_dir = track_dirs.setdefault(track_id, tracks_root / f"crack_{track_id:04d}")
            track_frame_path = track_dir / f"frame_{global_frame_idx:04d}.png"
            dx, dy = track.last_motion
            forecast_polygon: Optional[List[Tuple[float, float]]] = None
            if not math.isclose(dx, 0.0, abs_tol=1e-3) or not math.isclose(dy, 0.0, abs_tol=1e-3):
                forecast_polygon = [
                    (float(x + dx), float(y + dy))
                    for x, y in detection.polygon
                ]

            _save_track_frame(
                frame,
                detection,
                track_id,
                score,
                conf_val,
                size_val,
                edge_val,
                shape_val,
                track_frame_path,
                forecast_polygon,
            )

            if collect_spans:
                frame_span_map[global_frame_idx].append((track_id, span))

            frame_track_entries.append({
                "crack_id": track_id,
                "score": score,
                "components": {
                    "confidence": conf_val,
                    "size": size_val,
                    "edge": edge_val,
                    "shape": shape_val,
                },
                "track_frame_image": str(track_frame_path.relative_to(APP_ROOT)),
            })

        # Handle unmatched tracks (gap filling)
        for track_id in unmatched_tracks:
            track = tracks[track_id]
            inferred = infer_missing_span(
                track,
                global_frame_idx,
                frame.shape[:2],
                keypoint_pairs,
                keypoints,
                descriptors,
            )
            if inferred is not None:
                track.add_span(inferred)
                # Save inferred frame visualization
                inferred_detection = build_crack_detection(
                    global_frame_idx,
                    inferred.polygon,
                    inferred.confidence,
                    inferred.keypoint_indices,
                    inferred.keypoint_points,
                    inferred.keypoint_descriptors,
                )
                inf_score, inf_conf, inf_size, inf_edge, inf_shape = compute_detection_score(
                    inferred_detection,
                    frame.shape[:2],
                )
                track_dir = track_dirs.setdefault(track_id, tracks_root / f"crack_{track_id:04d}")
                track_frame_path = track_dir / f"frame_{global_frame_idx:04d}.png"
                _save_track_frame(
                    frame,
                    inferred_detection,
                    track_id,
                    inf_score,
                    inf_conf,
                    inf_size,
                    inf_edge,
                    inf_shape,
                    track_frame_path,
                    None,
                    polygon_color=YELLOW,
                    label_prefix="[inferred] ",
                )
                if collect_spans:
                    frame_span_map[global_frame_idx].append((track_id, inferred))
                frame_track_entries.append({
                    "crack_id": track_id,
                    "score": inf_score,
                    "components": {
                        "confidence": inf_conf,
                        "size": inf_size,
                        "edge": inf_edge,
                        "shape": inf_shape,
                    },
                    "track_frame_image": str(track_frame_path.relative_to(APP_ROOT)),
                    "inferred": True,
                })
                continue
            track.mark_missing()

        # Create new tracks for unassigned detections
        for det_idx in final_new_indices:
            detection = detections[det_idx]
            track_id = next_track_id
            next_track_id += 1
            track = CrackTrack(crack_id=track_id)
            score, conf_val, size_val, edge_val, shape_val = compute_detection_score(detection, frame.shape[:2])
            span = CrackTrackSpan(
                frame=global_frame_idx,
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
            )
            track.add_span(span)
            tracks[track_id] = track

            best_paths[track_id] = (
                score,
                _save_best_frame(
                    run_dir,
                    frame,
                    track_id,
                    detection.polygon,
                    score,
                    conf_val,
                    size_val,
                    edge_val,
                    shape_val,
                ),
            )

            track_dir = track_dirs.setdefault(track_id, tracks_root / f"crack_{track_id:04d}")
            track_frame_path = track_dir / f"frame_{global_frame_idx:04d}.png"
            _save_track_frame(
                frame,
                detection,
                track_id,
                score,
                conf_val,
                size_val,
                edge_val,
                shape_val,
                track_frame_path,
                None,
            )

            if collect_spans:
                frame_span_map[global_frame_idx].append((track_id, span))

            frame_track_entries.append({
                "crack_id": track_id,
                "score": score,
                "components": {
                    "confidence": conf_val,
                    "size": size_val,
                    "edge": edge_val,
                    "shape": shape_val,
                },
                "track_frame_image": str(track_frame_path.relative_to(APP_ROOT)),
            })

        # Save annotated frame
        annotated_path = run_dir / f"frame_{global_frame_idx:04d}.png"
        cv2.imwrite(str(annotated_path), annotated)

        frame_summaries.append({
            "frame": global_frame_idx,
            "tracks": frame_track_entries,
            "image_path": str(annotated_path.relative_to(APP_ROOT)),
        })

        prev_keypoints = keypoints
        prev_descriptors = descriptors

    # Update window state for next iteration
    window_state.next_track_id = next_track_id
    window_state.global_frame_offset += len(frames)

    # Run post-processing on the window and track all merges
    window_merge_map: Dict[int, int] = {}

    if tracks and frame_shape_last:
        # Merge split tracks
        gap_bridging_debug_dir = run_dir / "gap_bridging_debug"
        gap_bridging_debug_dir.mkdir(exist_ok=True)

        merge_map = merge_split_tracks(
            tracks,
            frame_shape_last,
            matcher,
            frame_keypoint_data,
            run_dir,
            gap_bridging_debug_dir,
        )

        # Apply merge map and track merges
        if merge_map:
            window_merge_map.update(merge_map)
            for merged_id, target_id in merge_map.items():
                if merged_id in tracks and target_id in tracks:
                    # Move spans from merged track to target track
                    target_track = tracks[target_id]
                    merged_track = tracks[merged_id]
                    for span in merged_track.spans:
                        target_track.add_span(span)

                    # Update best paths
                    merged_best = best_paths.pop(merged_id, None)
                    if merged_best and (target_id not in best_paths or merged_best[0] > best_paths[target_id][0]):
                        best_paths[target_id] = merged_best

                    # Clean up
                    del tracks[merged_id]

        # Final deduplication and track which tracks are removed
        tracks_before_dedup = set(tracks.keys())
        tracks = deduplicate_tracks_final(
            tracks,
            frame_shape_last,
            run_dir=run_dir,
            frame_span_map=frame_span_map if collect_spans else None
        )
        tracks_after_dedup = set(tracks.keys())

        # Track deduplication removals (we don't know the specific merge targets,
        # so we'll mark them as "removed" in consolidation)
        removed_by_dedup = tracks_before_dedup - tracks_after_dedup
        for removed_id in removed_by_dedup:
            window_merge_map[removed_id] = -1  # Special marker for dedup removal

    return frame_summaries, tracks, best_paths, track_dirs, frame_span_map, window_merge_map


def _update_persistent_tracks(
    window_state: WindowState,
    tracks: Dict[int, CrackTrack],
    current_global_frame: int,
) -> None:
    """Update persistent track data for tracks that continue beyond this window."""
    for track_id, track in tracks.items():
        if track.spans:
            latest_span = track.spans[-1]
            # Convert descriptors to representative set (use first few for memory efficiency)
            representative_descriptors = None
            if latest_span.keypoint_descriptors is not None and len(latest_span.keypoint_descriptors) > 0:
                # Take first 10 descriptors as representatives
                max_descriptors = min(10, len(latest_span.keypoint_descriptors))
                representative_descriptors = latest_span.keypoint_descriptors[:max_descriptors].copy()

            window_state.persistent_tracks[track_id] = PersistentTrackData(
                track_id=track_id,
                last_position=latest_span.polygon[0] if latest_span.polygon else (0.0, 0.0),
                representative_descriptors=representative_descriptors,
                last_seen_frame=current_global_frame,
                confidence_score=latest_span.score,
                last_polygon=latest_span.polygon,
                motion_vector=track.last_motion,
            )


def _consolidate_window_results(
    window_state: WindowState,
    frame_summaries: List[Dict[str, object]],
    tracks: Dict[int, CrackTrack],
    best_paths: Dict[int, Tuple[float, Path]],
    track_dirs: Dict[int, Path],
    frame_span_map: Optional[Dict[int, List[Tuple[int, object]]]] = None,
    merge_map: Optional[Dict[int, int]] = None,
) -> None:
    """Consolidate results from current window into global state."""
    # First, handle merged tracks by cleaning up old entries
    if merge_map:
        for merged_id, target_id in merge_map.items():
            if target_id == -1:
                # Special case: track was removed by deduplication
                if merged_id in window_state.all_crack_data:
                    logger.debug("Removing deduplicated track %d from global state", merged_id)
                    del window_state.all_crack_data[merged_id]
                if merged_id in window_state.global_best_paths:
                    del window_state.global_best_paths[merged_id]
                if merged_id in window_state.global_track_dirs:
                    del window_state.global_track_dirs[merged_id]
            else:
                # Track was merged into another track
                if merged_id in window_state.all_crack_data:
                    logger.debug("Removing merged track %d from global state (merged into %d)", merged_id, target_id)
                    del window_state.all_crack_data[merged_id]
                if merged_id in window_state.global_best_paths:
                    # Transfer best path if target doesn't have one or this one is better
                    merged_best = window_state.global_best_paths.pop(merged_id)
                    if target_id not in window_state.global_best_paths or merged_best[0] > window_state.global_best_paths[target_id][0]:
                        window_state.global_best_paths[target_id] = merged_best
                if merged_id in window_state.global_track_dirs:
                    del window_state.global_track_dirs[merged_id]

    # Add frame summaries
    window_state.all_frame_summaries.extend(frame_summaries)

    # Update crack data
    for track_id, track in tracks.items():
        if track_id not in window_state.all_crack_data:
            window_state.all_crack_data[track_id] = {
                "crack_id": track_id,
                "spans": [],
                "active": track.active,
            }

        # Add spans from this track
        for span in track.spans:
            span_data = {
                "frame": span.frame,
                "conf": span.confidence,
                "area": span.area,
                "bbox": list(map(float, span.bbox)),
                "keypoints": span.keypoint_count,
                "score": span.score,
                "components": {
                    "confidence": span.confidence_value,
                    "size": span.size_value,
                    "edge": span.edge_value,
                },
                "inferred": span.inferred,
                "best": span.is_best,
            }
            window_state.all_crack_data[track_id]["spans"].append(span_data)

        window_state.all_crack_data[track_id]["active"] = track.active

    # Update best paths (keep the best across all windows)
    for track_id, (score, path) in best_paths.items():
        if track_id not in window_state.global_best_paths or score > window_state.global_best_paths[track_id][0]:
            window_state.global_best_paths[track_id] = (score, path)

    # Update track directories
    window_state.global_track_dirs.update(track_dirs)

    # Update frame span map if needed
    if frame_span_map:
        window_state.frame_span_map.update(frame_span_map)


def _process_video(
    video_path: Path,
    frame_limit: Optional[int],
    min_per_bucket: int,
    video_options: Optional[VideoRenderOptions] = None,
) -> Dict[str, object]:
    """Process video using 30-frame sliding windows with complete pipeline per window."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Unable to open uploaded video")

    run_dir = _ensure_output_dir()
    base_fps = cap.get(cv2.CAP_PROP_FPS)
    if not base_fps or base_fps <= 0:
        base_fps = 30.0

    # Initialize sliding window state
    window_state = WindowState()
    window_size = 30
    frames_processed = 0
    frame_shape_last: Optional[Tuple[int, int]] = None

    try:
        while True:
            # Extract window of frames
            frames = _extract_window_frames(cap, window_size, frame_limit)
            if not frames:
                break

            # Update frame limit tracking
            current_frame_count = len(frames)
            if frame_limit is not None and frames_processed + current_frame_count > frame_limit:
                # Trim frames to respect frame limit
                frames = frames[:frame_limit - frames_processed]
                current_frame_count = len(frames)

            if not frames:
                break

            logger.debug("Processing window: frames %d-%d (%d frames)",
                        frames_processed, frames_processed + current_frame_count - 1, current_frame_count)

            # Process this window through complete pipeline
            frame_summaries, tracks, best_paths, track_dirs, window_frame_span_map, window_merge_map = _process_window(
                frames,
                window_state,
                run_dir,
                min_per_bucket,
                video_options,
            )

            # Update frame shape tracking
            if frames:
                frame_shape_last = frames[0].shape[:2]

            # Consolidate results into global state
            _consolidate_window_results(
                window_state,
                frame_summaries,
                tracks,
                best_paths,
                track_dirs,
                window_frame_span_map if video_options is not None else None,
                window_merge_map,
            )

            # Update persistent track data for next window
            current_global_frame = window_state.global_frame_offset - 1  # Last frame of current window
            _update_persistent_tracks(window_state, tracks, current_global_frame)

            # Clean up old persistent tracks (conservative 15-frame threshold)
            tracks_to_remove = []
            for track_id, persistent_track in window_state.persistent_tracks.items():
                if current_global_frame - persistent_track.last_seen_frame > 15:
                    tracks_to_remove.append(track_id)

            for track_id in tracks_to_remove:
                del window_state.persistent_tracks[track_id]
                logger.debug("Removed persistent track %d (not seen for >15 frames)", track_id)

            frames_processed += current_frame_count

            # Check if we've hit frame limit
            if frame_limit is not None and frames_processed >= frame_limit:
                break

    finally:
        cap.release()

    if frames_processed == 0:
        raise HTTPException(status_code=400, detail="Uploaded video contained no readable frames")

    # Generate final crack payload from consolidated data
    crack_payload: List[Dict[str, object]] = []
    for track_id, crack_data in sorted(window_state.all_crack_data.items(), key=lambda item: item[0]):
        # Sort spans by frame number
        crack_data["spans"].sort(key=lambda span: span["frame"])

        # Find best span
        best_span_data = None
        best_score = -1.0
        for span in crack_data["spans"]:
            if span["score"] > best_score:
                best_score = span["score"]
                best_span_data = span

        # Get best frame path and track directory
        best_path = window_state.global_best_paths.get(track_id, (None, None))[1]
        track_dir = window_state.global_track_dirs.get(track_id)

        crack_payload.append({
            "crack_id": track_id,
            "frames": crack_data["spans"],
            "best": {
                "frame": best_span_data["frame"] if best_span_data else None,
                "score": best_span_data["score"] if best_span_data else None,
                "components": best_span_data["components"] if best_span_data else {
                    "confidence": None, "size": None, "edge": None
                },
                "image_path": str(best_path.relative_to(APP_ROOT)) if best_path else None,
            },
            "active": crack_data["active"],
            "track_folder": str(track_dir.relative_to(APP_ROOT)) if track_dir else None,
        })

    # Generate highlight video if requested
    highlight_video_path: Optional[Path] = None
    if video_options is not None:
        logger.info("Generating highlight video: %d frame spans available", len(window_state.frame_span_map))
        if window_state.frame_span_map:
            highlight_video_path = _export_track_video(
                video_path,
                run_dir,
                window_state.frame_span_map,
                video_options,
                base_fps,
                frame_shape_last,
                frames_processed,
            )
            if highlight_video_path:
                logger.info("Highlight video generated: %s", highlight_video_path)
            else:
                logger.warning("Highlight video generation failed")
        else:
            logger.warning("No frame span data available for video generation")

    # Return results in same format as original
    result: Dict[str, object] = {
        "frames_processed": frames_processed,
        "output_dir": str(run_dir.relative_to(APP_ROOT)),
        "frames": window_state.all_frame_summaries,
        "cracks": crack_payload,
    }
    if highlight_video_path is not None:
        result["highlight_video"] = str(highlight_video_path.relative_to(APP_ROOT))

    logger.info("Sliding window processing complete: %d frames, %d tracks",
               frames_processed, len(crack_payload))
    return result


@app.post("/track")
async def track_video(
    file: UploadFile = File(..., description="Video containing cracks"),
    frame_limit: Optional[int] = Query(None, ge=1, description="Optional cap on processed frames"),
    min_per_bucket: int = Query(
        MIN_KEYPOINTS_PER_BUCKET,
        ge=1,
        le=MAX_MIN_KEYPOINTS_PER_BUCKET,
        description="Minimum SIFT keypoints per spatial bucket",
    ),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Upload must include a filename")

    suffix = Path(file.filename).suffix or ".mp4"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
            temp_path = Path(tmp.name)
    finally:
        await file.close()

    try:
        result = await asyncio.to_thread(_process_video, temp_path, frame_limit, min_per_bucket)
    finally:
        temp_path.unlink(missing_ok=True)

    logger.info("Processed %d frames", result["frames_processed"])
    return result


@app.post("/track/highlight")
async def track_video_with_highlight(
    file: UploadFile = File(..., description="Video containing cracks"),
    selected_cracks: Optional[List[int]] = Query(
        None,
        description="Track IDs to highlight in green; others remain blue",
    ),
    slow_factor: float = Query(
        10.0,
        ge=1.0,
        description="Slowdown factor applied to the output video",
    ),
    frame_limit: Optional[int] = Query(
        None,
        ge=1,
        description="Optional cap on processed frames",
    ),
    min_per_bucket: int = Query(
        MIN_KEYPOINTS_PER_BUCKET,
        ge=1,
        le=MAX_MIN_KEYPOINTS_PER_BUCKET,
        description="Minimum SIFT keypoints per spatial bucket",
    ),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Upload must include a filename")

    suffix = Path(file.filename).suffix or ".mp4"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
            temp_path = Path(tmp.name)
    finally:
        await file.close()

    try:
        options = VideoRenderOptions(
            slow_factor=slow_factor,
            filename="highlighted_slow.mp4",
            selected_ids=set(selected_cracks or []),
            mode="selected",
        )
        result = await asyncio.to_thread(
            _process_video,
            temp_path,
            frame_limit,
            min_per_bucket,
            options,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    logger.info(
        "Processed %d frames with highlight video %s",
        result["frames_processed"],
        result.get("highlight_video"),
    )
    return result


@app.post("/track/best-highlight")
async def track_video_best_highlight(
    file: UploadFile = File(..., description="Video containing cracks"),
    slow_factor: float = Query(
        10.0,
        ge=1.0,
        description="Slowdown factor applied to the output video",
    ),
    frame_limit: Optional[int] = Query(
        None,
        ge=1,
        description="Optional cap on processed frames",
    ),
    min_per_bucket: int = Query(
        MIN_KEYPOINTS_PER_BUCKET,
        ge=1,
        le=MAX_MIN_KEYPOINTS_PER_BUCKET,
        description="Minimum SIFT keypoints per spatial bucket",
    ),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Upload must include a filename")

    suffix = Path(file.filename).suffix or ".mp4"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
            temp_path = Path(tmp.name)
    finally:
        await file.close()

    try:
        options = VideoRenderOptions(
            slow_factor=slow_factor,
            filename="best_highlight_slow.mp4",
            mode="best",
        )
        result = await asyncio.to_thread(
            _process_video,
            temp_path,
            frame_limit,
            min_per_bucket,
            options,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    logger.info(
        "Processed %d frames with best-highlight video %s",
        result["frames_processed"],
        result.get("highlight_video"),
    )
    return result
