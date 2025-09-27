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
import json
from typing import Dict, Any, List, Tuple, Set

import cv2
import numpy as np

from config import (
    ENABLE_CROSS_CLASS_ARBITRATION,
    ARBITRATION_MAX_BEST_FRAME_GAP,
    ARBITRATION_MIN_OVERLAP_PIXELS,
    ARBITRATION_TIE_BREAK,
)
from schemas import load_json, save_json
from phase5_track_merging import TrackMerger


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


def _load_track_jsons(tracks_dir: str) -> Dict[int, Dict[str, Any]]:
    """Load track.json (Phase 4/5 outputs) per track id."""
    res = {}
    if not os.path.exists(tracks_dir):
        return res
    for d in os.listdir(tracks_dir):
        if not d.startswith("crack_"):
            continue
        try:
            tid = int(d.split("_")[1])
        except Exception:
            continue
        tj = os.path.join(tracks_dir, d, "track.json")
        if os.path.exists(tj):
            try:
                res[tid] = load_json(tj)
            except Exception:
                continue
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


def arbitrate_best_frames(
    phase6_dir: str = "phase6_best_frames",
    tracks_dir: str = "tracks_post_merge_2",
    frames_dir: str = "video_frames",
    output_dir: str = "phase6_arbitrated_frames",
) -> Dict[str, Any]:
    if not ENABLE_CROSS_CLASS_ARBITRATION:
        return {"arbitration": "disabled"}

    os.makedirs(output_dir, exist_ok=True)

    best_map = _load_best_jsons(phase6_dir)
    if not best_map:
        return {"arbitration": "no_best_frames_found"}

    tracks_map = _load_track_jsons(tracks_dir)
    merger = TrackMerger(enable_visualizations=False)
    # If dense flow dir from Phase 3.5 exists in cwd jobs, TrackMerger may pick it up when called internally

    # Build quick index: track_id -> (best_fid, class_label, avg_conf)
    meta = {}
    for tid, data in best_map.items():
        best = data.get('best') or {}
        fid = int(best.get('frame_id', -1)) if best else -1
        avg_conf = float(best.get('avg_conf', 0.0)) if best else 0.0
        # class_label from corresponding track.json, fallback unknown
        tjson = tracks_map.get(tid, {})
        cls = tjson.get('class_label', 'unknown')
        meta[tid] = (fid, cls, avg_conf)

    # Helper to get best_final polygons for a track on its best frame
    def load_best_final_polys(tid: int) -> Tuple[int, List[List[Tuple[int, int]]], str, float]:
        # try standalone final json
        final_path = os.path.join(phase6_dir, f"crack_{tid:06d}_best_final.json")
        polys = []
        fid, cls, avg_conf = meta.get(tid, (-1, 'unknown', 0.0))
        if os.path.exists(final_path):
            try:
                data = load_json(final_path)
                polys = data.get('polygons') or []
                return fid, polys, cls, avg_conf
            except Exception:
                pass
        # fallback to embedded best.json polygons (combined)
        data = best_map.get(tid, {})
        polys = (data.get('best_augmented') or {}).get('polygons_combined') or []
        return fid, polys, cls, avg_conf

    # Prepare a convenience function to project a track union to a ref
    def project_track_union_to_ref(track_id: int, ref_fid: int, image_shape: Tuple[int, int]) -> Set[Tuple[int, int]]:
        tjson = tracks_map.get(track_id)
        if not tjson:
            return set()
        agg = merger.aggregate_track_to_reference(tjson, track_id, ref_fid, frames_dir, image_shape)
        return agg.get('pixels', set())

    written = 0
    tids = sorted(best_map.keys())
    # For each A, arbitrate against all different-class B within best-frame gap
    for i, a_id in enumerate(tids):
        fA, clsA, confA = meta.get(a_id, (-1, 'unknown', 0.0))
        if fA < 0:
            continue
        a_fid, a_polys, clsA, confA = load_best_final_polys(a_id)
        if a_fid < 0 or not a_polys:
            continue

        # Load base frame to get image shape
        frame_path = os.path.join(frames_dir, f"frame_{a_fid:06d}.png")
        img = cv2.imread(frame_path)
        if img is None:
            continue
        H, W = img.shape[:2]

        # Build A mask once
        M_A = _mask_from_polygons(a_polys, (H, W))

        # Start from original A mask, and subtract winners from collisions
        M_A_adj = M_A.copy()

        for b_id in tids:
            if b_id == a_id:
                continue
            fB, clsB, confB = meta.get(b_id, (-1, 'unknown', 0.0))
            if clsA == clsB:
                continue
            if fB < 0:
                continue
            if abs(fA - fB) > ARBITRATION_MAX_BEST_FRAME_GAP:
                continue

            # Project B union to A's best frame
            M_B_union_pixels = project_track_union_to_ref(b_id, a_fid, (H, W))
            if not M_B_union_pixels:
                continue
            # Convert pixels to mask
            MB = np.zeros((H, W), dtype=np.uint8)
            for (x, y) in M_B_union_pixels:
                if 0 <= x < W and 0 <= y < H:
                    MB[y, x] = 255

            # Overlap
            O = cv2.bitwise_and(M_A_adj, MB)
            if int(np.count_nonzero(O)) < ARBITRATION_MIN_OVERLAP_PIXELS:
                continue

            # Winner-per-polygon policy:
            # 1) If pothole present, pothole wins regardless of confidence.
            #    (If A is pothole -> winner='A'; if B is pothole -> winner='B')
            # 2) Otherwise fall back to confidence-based split; tie uses configured policy.
            winner = None
            if (clsA == 'pothole') and (clsB != 'pothole'):
                winner = 'A'
            elif (clsB == 'pothole') and (clsA != 'pothole'):
                winner = 'B'
            else:
                if confB > confA:
                    winner = 'B'
                elif confA > confB:
                    winner = 'A'
                else:
                    if ARBITRATION_TIE_BREAK == 'prefer_crack':
                        winner = 'A' if clsA == 'crack' else 'B'
                    elif ARBITRATION_TIE_BREAK == 'prefer_pothole':
                        winner = 'A' if clsA == 'pothole' else 'B'
                    else:
                        # larger_area tie-break: compare current masks
                        a_area = int(np.count_nonzero(M_A_adj))
                        b_area = int(np.count_nonzero(MB))
                        winner = 'A' if a_area >= b_area else 'B'

            if winner == 'B':
                # subtract overlap from A
                M_A_adj = cv2.bitwise_and(M_A_adj, cv2.bitwise_not(O))

        # Extract final arbitrated polygons for A on its best frame
        polys_final = _extract_polygons_from_mask(M_A_adj)

        # Save JSON per track
        out_json = {
            'track_id': a_id,
            'frame_id': a_fid,
            'polygons_final_arbitrated': [{'polygon': p, 'class': clsA} for p in polys_final],
        }
        save_json(out_json, os.path.join(output_dir, f"crack_{a_id:06d}_best_arbitrated.json"))

        # Save overlay image
        overlay = img.copy()
        color = (0, 200, 0) if clsA == 'crack' else (0, 165, 255)
        for poly in polys_final:
            pts = np.array(poly, dtype=np.int32)
            cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=max(2, W//2000))
        out_img = os.path.join(output_dir, f"crack_{a_id:06d}_best_final_arbitrated.png")
        cv2.imwrite(out_img, overlay)
        written += 1

    return {"written": written, "output_dir": output_dir}
