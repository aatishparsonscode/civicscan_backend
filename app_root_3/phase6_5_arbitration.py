"""
Phase 6.5: Cross-class arbitration on best frames (winner-per-polygon).

For each track's best frame, we project all different-class tracks onto that frame,
identify overlapping components, compare confidence (track-level best avg_conf), and
subtract the overlap from the lower-confidence class. Non-overlap remains unchanged.

Outputs
- For each track: crack_{id}_best_final_arbitrated.png and crack_{id}_best_arbitrated.json
- JSON includes polygons_final_arbitrated (with class) for that best frame.
"""
import os
import logging
from typing import Dict, Any, List, Tuple, Set, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import cv2

from resource_monitor import PhaseResourceTracker
import numpy as np

from config import (
    ENABLE_CROSS_CLASS_ARBITRATION,
    ARBITRATION_MAX_BEST_FRAME_GAP,
    ARBITRATION_MIN_OVERLAP_PIXELS,
    ARBITRATION_TIE_BREAK,
)
from schemas import load_json, save_json
from phase5_track_merging import TrackMerger
from utils import should_save_debug_outputs

logger = logging.getLogger(__name__)


def _load_best_jsons(phase6_dir: str) -> Dict[int, Dict[str, Any]]:
    """Load Phase 6 best.json per track into a dict: track_id -> data."""
    mapping = {}
    for name in os.listdir(phase6_dir):
        if name.startswith("crack_") and name.endswith("_best.json"):
            try:
                tid = int(name.split("_")[1])
            except Exception:
                continue
            path = os.path.join(phase6_dir, name)
            try:
                mapping[tid] = load_json(path)
            except Exception:
                continue
    return mapping


def _index_track_metadata(tracks_dir: str) -> Dict[int, Dict[str, Any]]:
    """Index track ids to metadata needed during arbitration (path, class label)."""
    res: Dict[int, Dict[str, Any]] = {}
    if not os.path.exists(tracks_dir):
        return res
    for d in os.listdir(tracks_dir):
        if not d.startswith("crack_"):
            continue
        try:
            tid = int(d.split("_")[1])
        except Exception:
            continue
        track_json_path = os.path.join(tracks_dir, d, "track.json")
        if not os.path.exists(track_json_path):
            continue
        cls = "unknown"
        try:
            data = load_json(track_json_path)
            cls = data.get("class_label", "unknown")
        except Exception:
            # If parsing fails, still keep the path for later attempts in workers.
            pass
        res[tid] = {
            "path": track_json_path,
            "class_label": cls,
        }
    return res


def _mask_from_polygons(polys: List[List[Tuple[int, int]]], shape: Tuple[int, int]) -> np.ndarray:
    H, W = shape
    M = np.zeros((H, W), dtype=np.uint8)
    for poly in polys:
        if not poly:
            continue
        pts = np.array(poly, dtype=np.int32)
        cv2.fillPoly(M, [pts], 255)
    return M


def _extract_polygons_from_mask(M: np.ndarray) -> List[List[Tuple[int, int]]]:
    if M is None or M.size == 0:
        return []
    contours, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for cnt in contours:
        if cv2.contourArea(cnt) <= 0:
            continue
        poly = [(int(pt[0][0]), int(pt[0][1])) for pt in cnt]
        polys.append(poly)
    return polys


_TRACK_JSON_CACHE: Dict[int, Dict[str, Any]] = {}
_WORKER_META: Dict[int, Dict[str, Any]] = {}
_WORKER_TRACK_INDEX: Dict[int, Dict[str, Any]] = {}


def _arbitration_worker_init(meta: Dict[int, Dict[str, Any]], track_index: Dict[int, Dict[str, Any]]) -> None:
    """Initializer used by worker processes to cache shared metadata."""
    global _WORKER_META, _WORKER_TRACK_INDEX, _TRACK_JSON_CACHE
    _WORKER_META = meta
    _WORKER_TRACK_INDEX = track_index
    _TRACK_JSON_CACHE = {}


def _load_track_data_for_worker(track_id: int, track_index: Dict[int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Lazily load and cache track.json contents for the current worker process."""
    cached = _TRACK_JSON_CACHE.get(track_id)
    if cached is not None:
        return cached

    meta = track_index.get(track_id)
    if not meta:
        return None
    path = meta.get("path")
    if not path or not os.path.exists(path):
        return None
    try:
        data = load_json(path)
    except Exception:
        return None
    _TRACK_JSON_CACHE[track_id] = data
    return data


def _load_best_final_polygons(track_id: int, phase6_dir: str) -> List[List[Tuple[int, int]]]:
    """Load final polygons for arbitration, falling back to combined polygons if needed."""
    final_path = os.path.join(phase6_dir, f"crack_{track_id:06d}_best_final.json")
    if os.path.exists(final_path):
        try:
            data = load_json(final_path)
            return data.get("polygons") or []
        except Exception:
            pass

    best_path = os.path.join(phase6_dir, f"crack_{track_id:06d}_best.json")
    if os.path.exists(best_path):
        try:
            data = load_json(best_path)
            best_aug = data.get("best_augmented") or {}
            return best_aug.get("polygons_combined") or []
        except Exception:
            return []
    return []


def _arbitrate_single_track(
    a_id: int,
    meta: Optional[Dict[int, Dict[str, Any]]],
    track_index: Optional[Dict[int, Dict[str, Any]]],
    phase6_dir: str,
    frames_dir: str,
    output_dir: str,
    save_debug: bool,
) -> Optional[int]:
    """Perform arbitration for a single track against all competitors."""
    if meta is None:
        meta = _WORKER_META
    if track_index is None:
        track_index = _WORKER_TRACK_INDEX

    a_meta = meta.get(a_id)
    if not a_meta:
        return None

    a_fid = int(a_meta.get("frame_id", -1))
    if a_fid < 0:
        return None
    clsA = a_meta.get("class_label", "unknown")
    confA = float(a_meta.get("avg_conf", 0.0))

    a_polys = _load_best_final_polygons(a_id, phase6_dir)
    if not a_polys:
        return None

    frame_path = os.path.join(frames_dir, f"frame_{a_fid:06d}.png")
    img = cv2.imread(frame_path)
    if img is None:
        return None
    H, W = img.shape[:2]

    M_A = _mask_from_polygons(a_polys, (H, W))
    if not int(np.count_nonzero(M_A)):
        return None
    M_A_adj = M_A.copy()

    merger = TrackMerger(enable_visualizations=False)
    dense_flow_dir = os.path.join("keypoint_traces", "dense_flow")
    if os.path.exists(dense_flow_dir):
        merger.dense_flow_dir = dense_flow_dir

    for b_id in sorted(meta.keys()):
        if b_id == a_id:
            continue
        b_meta = meta.get(b_id)
        if not b_meta:
            continue

        fB = int(b_meta.get("frame_id", -1))
        clsB = b_meta.get("class_label", "unknown")
        confB = float(b_meta.get("avg_conf", 0.0))

        if clsA == clsB:
            continue
        if fB < 0:
            continue
        if abs(a_fid - fB) > ARBITRATION_MAX_BEST_FRAME_GAP:
            continue

        track_data = _load_track_data_for_worker(b_id, track_index)
        if not track_data:
            continue

        agg = merger.aggregate_track_to_reference(track_data, b_id, a_fid, frames_dir, (H, W))
        union_pixels: Set[Tuple[int, int]] = agg.get("pixels", set())
        if not union_pixels:
            continue

        MB = np.zeros((H, W), dtype=np.uint8)
        for (x, y) in union_pixels:
            if 0 <= x < W and 0 <= y < H:
                MB[y, x] = 255

        overlap = cv2.bitwise_and(M_A_adj, MB)
        if int(np.count_nonzero(overlap)) < ARBITRATION_MIN_OVERLAP_PIXELS:
            continue

        winner = None
        if (clsA == "pothole") and (clsB != "pothole"):
            winner = "A"
        elif (clsB == "pothole") and (clsA != "pothole"):
            winner = "B"
        else:
            if confB > confA:
                winner = "B"
            elif confA > confB:
                winner = "A"
            else:
                if ARBITRATION_TIE_BREAK == "prefer_crack":
                    winner = "A" if clsA == "crack" else "B"
                elif ARBITRATION_TIE_BREAK == "prefer_pothole":
                    winner = "A" if clsA == "pothole" else "B"
                else:
                    a_area = int(np.count_nonzero(M_A_adj))
                    b_area = int(np.count_nonzero(MB))
                    winner = "A" if a_area >= b_area else "B"

        if winner == "B":
            M_A_adj = cv2.bitwise_and(M_A_adj, cv2.bitwise_not(overlap))

    polys_final = _extract_polygons_from_mask(M_A_adj)
    out_json = {
        "track_id": a_id,
        "frame_id": a_fid,
        "polygons_final_arbitrated": [{"polygon": p, "class": clsA} for p in polys_final],
    }
    save_json(out_json, os.path.join(output_dir, f"crack_{a_id:06d}_best_arbitrated.json"))

    if save_debug and img is not None:
        overlay = img.copy()
        color = (0, 200, 0) if clsA == "crack" else (0, 165, 255)
        for poly in polys_final:
            pts = np.array(poly, dtype=np.int32)
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=max(2, W // 2000))
        out_img = os.path.join(output_dir, f"crack_{a_id:06d}_best_final_arbitrated.png")
        cv2.imwrite(out_img, overlay)

    return a_id


def arbitrate_best_frames(
    phase6_dir: str = "phase6_best_frames",
    tracks_dir: str = "tracks_post_merge_2",
    frames_dir: str = "video_frames",
    output_dir: str = "phase6_arbitrated_frames",
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    with PhaseResourceTracker("phase6_5", logger) as tracker:
        if not ENABLE_CROSS_CLASS_ARBITRATION:
            logger.info("[Phase6.5] Cross-class arbitration disabled in configuration")
            return {"arbitration": "disabled"}

        os.makedirs(output_dir, exist_ok=True)

        best_map = _load_best_jsons(phase6_dir)
        if not best_map:
            logger.warning("[Phase6.5] No best frame metadata found; nothing to arbitrate")
            return {"arbitration": "no_best_frames_found"}

        track_index = _index_track_metadata(tracks_dir)
        if not track_index:
            logger.warning("[Phase6.5] No track metadata found; nothing to arbitrate")
            return {"arbitration": "no_tracks_found"}

        meta: Dict[int, Dict[str, Any]] = {}
        for tid, data in best_map.items():
            best = data.get("best") or {}
            fid = int(best.get("frame_id", -1)) if best else -1
            avg_conf = float(best.get("avg_conf", 0.0)) if best else 0.0
            cls = track_index.get(tid, {}).get("class_label", "unknown")
            meta[tid] = {
                "frame_id": fid,
                "class_label": cls,
                "avg_conf": avg_conf,
            }

        save_debug = should_save_debug_outputs()
        tids = sorted(meta.keys())
        if not tids:
            logger.warning("[Phase6.5] No tracks available after metadata indexing")
            return {"arbitration": "no_tracks_found"}

        written = 0

        if num_workers is None:
            cpu_count = os.cpu_count() or 1
            throttled = max(1, cpu_count - 2)
            max_workers = min(len(tids), throttled)
            logger.info(
                "[Phase6.5] Using %d workers (cpu_count=%d, throttle=1/3)",
                max_workers,
                cpu_count,
            )
        else:
            max_workers = max(1, num_workers)

        if max_workers <= 1:
            for idx, tid in enumerate(tids, 1):
                result = _arbitrate_single_track(tid, meta, track_index, phase6_dir, frames_dir, output_dir, save_debug)
                if result is not None:
                    written += 1
                if idx % 10 == 0:
                    tracker.record()
        else:
            pending_tids = {tid: tid for tid in tids}
            fallback_due_to_pool = False

            try:
                with ProcessPoolExecutor(
                    max_workers=max_workers,
                    initializer=_arbitration_worker_init,
                    initargs=(meta, track_index),
                ) as executor:
                    futures = {
                        executor.submit(_arbitrate_single_track, tid, None, None, phase6_dir, frames_dir, output_dir, save_debug): tid
                        for tid in tids
                    }
                    for processed_idx, future in enumerate(as_completed(futures), 1):
                        tid = futures[future]
                        try:
                            res = future.result()
                            if res is not None:
                                written += 1
                            pending_tids.pop(tid, None)
                        except Exception as exc:  # noqa: BLE001
                            logger.error("[Phase6.5] Worker failed for track %s: %s", tid, exc)
                            if isinstance(exc, BrokenProcessPool):
                                fallback_due_to_pool = True
                                break
                            pending_tids.pop(tid, None)
                            try:
                                res = _arbitrate_single_track(
                                    tid, meta, track_index, phase6_dir, frames_dir, output_dir, save_debug
                                )
                                if res is not None:
                                    written += 1
                            except Exception as inline_exc:  # noqa: BLE001
                                logger.error("[Phase6.5] Inline retry failed for track %s: %s", tid, inline_exc)
                        if processed_idx % 10 == 0:
                            tracker.record()
            except BrokenProcessPool as exc:
                logger.warning("[Phase6.5] Process pool unusable: %s", exc)
                fallback_due_to_pool = True

            if fallback_due_to_pool and pending_tids:
                logger.warning(
                    "[Phase6.5] Falling back to inline processing for %d tracks",
                    len(pending_tids),
                )
                for idx, tid in enumerate(list(pending_tids.keys()), 1):
                    try:
                        res = _arbitrate_single_track(tid, meta, track_index, phase6_dir, frames_dir, output_dir, save_debug)
                        if res is not None:
                            written += 1
                    except Exception as inline_exc:  # noqa: BLE001
                        logger.error("[Phase6.5] Inline fallback failed for track %s: %s", tid, inline_exc)
                    if idx % 10 == 0:
                        tracker.record()

        tracker.record()
        return {"written": written, "output_dir": output_dir}
