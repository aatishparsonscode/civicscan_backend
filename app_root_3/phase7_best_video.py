"""
Phase 7: Create a slow-motion video that follows the full frame order.

Behavior:
- Iterate all frames in `video_frames` order.
- If a frame is a "best frame" for any track (Phase 6), overlay the final polygons
  (best_final.polygons) for all tracks that selected this frame.
- Otherwise, use the raw frame image as-is.
- Slow motion: repeat each frame PHASE7_SLOWDOWN_FACTOR times at original video FPS.
  If original FPS is not readable, default to 30.
"""
import os
import glob
import cv2
import numpy as np
import json
from typing import Dict, Any, List, Tuple

from config import PHASE7_SLOWDOWN_FACTOR, PHASE7_OUTPUT_NAME


def _find_input_video_file(cwd: str = ".") -> str:
    for ext in ("mp4", "mov", "avi", "webm", "mkv"):
        p = os.path.join(cwd, f"input_video.{ext}")
        if os.path.exists(p):
            return p
    # Fallback: first video-like file in cwd
    for ext in ("mp4", "mov", "avi", "webm", "mkv"):
        cand = glob.glob(os.path.join(cwd, f"*.{ext}"))
        if cand:
            return cand[0]
    return ""


def _read_original_fps() -> float:
    video_path = _find_input_video_file()
    if not video_path:
        return 30.0
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 30.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps and fps > 0 else 30.0


def _load_best_overlays(phase6_dir: str) -> Dict[int, List[List[Tuple[int, int]]]]:
    """Load best_final polygons per frame_id across all tracks.

    Returns mapping: frame_id -> [polygons], where each polygons is a list of (x,y).
    """
    overlays: Dict[int, List[List[Tuple[int, int]]]] = {}
    for jpath in sorted(glob.glob(os.path.join(phase6_dir, "crack_*_best.json"))):
        try:
            with open(jpath, 'r') as f:
                data = json.load(f)
        except Exception:
            continue
        best_final = data.get('best_final') or {}
        frame_id = int(best_final.get('frame_id', -1))
        if frame_id < 0:
            continue
        polys = best_final.get('polygons') or []
        if not polys:
            # Fallback to combined polygons if final not present
            best_aug = data.get('best_augmented') or {}
            polys = best_aug.get('polygons_combined') or []
        if not polys:
            continue
        # Normalize to int tuples
        norm_polys: List[List[Tuple[int, int]]] = []
        for poly in polys:
            try:
                norm_polys.append([(int(p[0]), int(p[1])) for p in poly])
            except Exception:
                continue
        if not norm_polys:
            continue
        overlays.setdefault(frame_id, []).extend(norm_polys)
    return overlays


def _overlay_polygons(image, polys: List[List[Tuple[int, int]]], color=(0, 200, 0)):
    if image is None or not polys:
        return image
    out = image.copy()
    h, w = out.shape[:2]
    for poly in polys:
        if not poly:
            continue
        # Draw the polygon exactly as provided (no convex hull, no fill, thin outline)
        try:
            pts = np.array(poly, dtype=np.int32)
            cv2.polylines(out, [pts], isClosed=True, color=color, thickness=1)
        except Exception:
            continue
    return out


def make_best_frames_video(
    phase6_dir: str = "phase6_best_frames",
    frames_dir: str = "video_frames",
    output_dir: str = "phase7_best_video",
    slowdown_factor: int = None,
    output_name: str = None,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)

    if slowdown_factor is None:
        slowdown_factor = PHASE7_SLOWDOWN_FACTOR
    if output_name is None:
        output_name = PHASE7_OUTPUT_NAME

    # Load overlays per frame from Phase 6
    frame_overlays = _load_best_overlays(phase6_dir)

    # List all frames in order
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    if not frame_files:
        return {"written": 0, "video_path": os.path.join(output_dir, output_name), "message": "No frames in video_frames"}

    # Determine size
    first_img = cv2.imread(frame_files[0])
    if first_img is None:
        return {"written": 0, "video_path": os.path.join(output_dir, output_name), "message": "Failed to load first image"}
    height, width = first_img.shape[:2]

    # Determine FPS and writer
    fps = _read_original_fps()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = os.path.join(output_dir, output_name)
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    frames_written = 0
    for img_path in frame_files:
        # Parse frame id
        try:
            basename = os.path.basename(img_path)
            fid = int(basename.replace("frame_", "").replace(".png", ""))
        except Exception:
            fid = -1

        img = cv2.imread(img_path)
        if img is None:
            continue
        if img.shape[1] != width or img.shape[0] != height:
            img = cv2.resize(img, (width, height))
        # If this frame has overlays, render them
        if fid in frame_overlays and frame_overlays[fid]:
            img = _overlay_polygons(img, frame_overlays[fid], color=(0, 200, 0))
        # Slow motion: repeat image slowdown_factor times
        for _ in range(max(1, int(slowdown_factor))):
            writer.write(img)
            frames_written += 1

    writer.release()

    return {
        "video_path": out_path,
        "fps": fps,
        "frames_written": frames_written,
        "frames_in_video": len(frame_files),
        "frames_with_overlays": len(frame_overlays)
    }
