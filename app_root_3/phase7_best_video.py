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
import logging
from typing import Dict, Any, List, Tuple

from resource_monitor import PhaseResourceTracker
from config import PHASE7_SLOWDOWN_FACTOR, PHASE7_OUTPUT_NAME

logger = logging.getLogger(__name__)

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


def _load_best_overlays(phase6_dir: str) -> Dict[int, List[Dict[str, Any]]]:
    """Load arbitrated polygons with classes per frame_id only.

    Returns mapping: frame_id -> [ { 'polygon': [(x,y),...], 'class': str } ]
    """
    overlays: Dict[int, List[Dict[str, Any]]] = {}
    class_counts: Dict[str, int] = {}
    arbitrated_dir = phase6_dir.replace('phase6_best_frames', 'phase6_arbitrated_frames')

    arb_files = sorted(glob.glob(os.path.join(arbitrated_dir, "crack_*_best_arbitrated.json")))
    print(f"[Phase 7] Loading overlays from {arbitrated_dir}")
    print(f"[Phase 7] Found {len(arb_files)} arbitrated files")

    for jpath in arb_files:
        try:
            with open(jpath, 'r') as f:
                data = json.load(f)
        except Exception:
            continue
        frame_id = int(data.get('frame_id', -1))
        track_id = int(data.get('track_id', -1)) if 'track_id' in data else -1
        if frame_id < 0:
            continue
        arr = data.get('polygons_final_arbitrated') or []
        items: List[Dict[str, Any]] = []
        for obj in arr:
            poly = obj.get('polygon')
            cls = obj.get('class', 'unknown')
            if poly:
                try:
                    norm = [(int(p[0]), int(p[1])) for p in poly]
                except Exception:
                    continue
                items.append({'polygon': norm, 'class': cls, 'track_id': track_id})
                class_counts[cls] = class_counts.get(cls, 0) + 1
        if items:
            overlays.setdefault(frame_id, []).extend(items)
            print(f"[Phase 7] Frame {frame_id}: loaded {len(items)} polygons from {os.path.basename(jpath)}")

    print(f"[Phase 7] Total overlays loaded: {sum(len(v) for v in overlays.values())} across {len(overlays)} frames")
    print(f"[Phase 7] Class counts: {dict(sorted(class_counts.items()))}")
    return overlays


def _overlay_polygons(image, items: List[Dict[str, Any]]):
    if image is None or not items:
        return image
    out = image.copy()
    h, w = out.shape[:2]
    # First draw all polygon outlines (no per-polygon labels)
    for item in items:
        poly = item.get('polygon')
        cls = (item.get('class') or 'unknown')
        if not poly:
            continue
        # Choose color by class
        if cls == 'crack':
            color = (0, 200, 0)
        elif cls == 'pothole':
            color = (0, 165, 255)
        elif cls == 'sealed_crack':
            color = (255, 0, 0)
        else:
            color = (200, 200, 200)

        # Draw the polygon exactly as provided (no convex hull, no fill), thin but visible outline
        try:
            pts = np.array(poly, dtype=np.int32)
            thickness = max(2, min(h, w) // 2000)
            cv2.polylines(out, [pts], isClosed=True, color=color, thickness=thickness)
        except Exception:
            continue

    # Now compute one label position per track and draw a single label for the track
    tracks: Dict[int, Dict[str, Any]] = {}
    for item in items:
        tid = int(item.get('track_id', -1))
        cls = (item.get('class') or 'unknown')
        poly = item.get('polygon') or []
        if not poly:
            continue
        cx = float(np.mean([p[0] for p in poly]))
        cy = float(np.mean([p[1] for p in poly]))
        if tid not in tracks:
            tracks[tid] = {"class": cls, "sum_x": cx, "sum_y": cy, "count": 1}
        else:
            # keep first class, average centroid across polygons
            tracks[tid]["sum_x"] += cx
            tracks[tid]["sum_y"] += cy
            tracks[tid]["count"] += 1

    font_scale = max(0.8, min(h, w) / 1200)
    text_thickness = max(2, int(font_scale * 2))
    padding = 6

    for tid, info in tracks.items():
        cls = info.get("class", "unknown")
        cx = int(round(info["sum_x"] / max(1, info["count"])))
        cy = int(round(info["sum_y"] / max(1, info["count"])))

        # Label text: just the class for the entire track
        text = f"{cls}"
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
        lx = min(max(padding, cx - text_w // 2), w - text_w - padding)
        ly = min(max(text_h + padding, cy - 10), h - padding)

        # Choose color by class
        if cls == 'crack':
            color = (0, 200, 0)
        elif cls == 'pothole':
            color = (0, 165, 255)
        elif cls == 'sealed_crack':
            color = (255, 0, 0)
        else:
            color = (200, 200, 200)

        overlay = out.copy()
        rect_x1 = max(0, lx - padding)
        rect_y1 = max(0, ly - text_h - padding)
        rect_x2 = min(w, lx + text_w + padding)
        rect_y2 = min(h, ly + baseline + padding)
        cv2.rectangle(overlay, (rect_x1, rect_y1), (rect_x2, rect_y2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)
        cv2.putText(out, text, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), text_thickness + 2)
        cv2.putText(out, text, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, text_thickness)
    return out


def make_best_frames_video(
    phase6_dir: str = "phase6_best_frames",
    frames_dir: str = "video_frames",
    output_dir: str = "phase7_best_video",
    slowdown_factor: int = None,
    output_name: str = None,
) -> Dict[str, Any]:
    with PhaseResourceTracker("phase7", logger) as tracker:
        os.makedirs(output_dir, exist_ok=True)

        if slowdown_factor is None:
            slowdown_factor = PHASE7_SLOWDOWN_FACTOR
        if output_name is None:
            output_name = PHASE7_OUTPUT_NAME

        # Load overlays per frame from Phase 6
        frame_overlays = _load_best_overlays(phase6_dir)
        tracker.record()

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
        for idx, img_path in enumerate(frame_files, 1):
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
            # If this frame has arbitrated overlays, render them; otherwise keep raw frame
            if fid in frame_overlays and frame_overlays[fid]:
                img = _overlay_polygons(img, frame_overlays[fid])
            # Slow motion: repeat image slowdown_factor times
            for _ in range(max(1, int(slowdown_factor))):
                writer.write(img)
                frames_written += 1

            if idx % 100 == 0:
                tracker.record()

        writer.release()
        tracker.record()

        return {
            "video_path": out_path,
            "fps": fps,
            "frames_written": frames_written,
            "frames_in_video": len(frame_files),
            "frames_with_overlays": len(frame_overlays)
        }
