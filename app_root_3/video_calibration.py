"""
Video camera intrinsics estimation via checkerboard detections across frames.

Workflow
- Sample frames from the input video.
- Detect checkerboard inner corners per successful frame.
- Run cv2.calibrateCamera to estimate K (camera matrix) and distortion.

Requires the video to contain a visible checkerboard in multiple frames.
If rows/cols are not provided, we attempt auto-detection on early frames.
"""
from typing import Dict, Any, List, Optional, Tuple
import os
import cv2
import numpy as np
import logging

from checkerboard_calibration import detect_checkerboard_auto, _try_find_checkerboard

logger = logging.getLogger(__name__)


def _build_object_points(rows: int, cols: int, square_size: float) -> np.ndarray:
    objp = np.zeros((rows * cols, 3), np.float32)
    # x along cols, y along rows
    grid_x, grid_y = np.meshgrid(np.arange(cols, dtype=np.float32), np.arange(rows, dtype=np.float32))
    objp[:, 0] = grid_x.flatten() * square_size
    objp[:, 1] = grid_y.flatten() * square_size
    return objp


def calibrate_intrinsics_from_video(
    video_path: str,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    square_size: float = 1.0,
    max_frames: int = 50,
    step: Optional[int] = None,
    min_detections: int = 8,
) -> Dict[str, Any]:
    """Estimate intrinsics (camera matrix, distortion) from a checkerboard in a video.

    Args:
        video_path: Path to input video file
        rows: Inner-corner rows of the checkerboard (optional; auto if None)
        cols: Inner-corner cols of the checkerboard (optional; auto if None)
        square_size: Real-world size per square (arbitrary unit)
        max_frames: Maximum frames to sample from the video
        step: Optional fixed step between sampled frames; computed if None
        min_detections: Minimum successful frames required for calibration

    Returns:
        Dict with calibration results: camera_matrix, dist_coeffs, rms, image_size,
        frames_processed, frames_with_corners, rows, cols
    """
    if not os.path.exists(video_path):
        raise ValueError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    logger.info("[intrinsics] video opened frames=%s size=%sx%s", total, w, h)

    # Decide sampling step
    if step is None or step <= 0:
        step = max(1, total // max(1, min(max_frames, total or 1)))
    logger.info("[intrinsics] sampling step=%s (max_frames=%s)", step, max_frames)

    # First pass to auto-detect pattern size if needed
    rr, cc = rows, cols
    if rr is None or cc is None:
        logger.info("[intrinsics] rows/cols not provided; trying auto-detect on early frames")
        # Try the first ~min(50, total) sampled frames
        attempts = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for f in range(0, total, step):
            if attempts >= 50:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            try:
                corners, (r_auto, c_auto) = detect_checkerboard_auto(gray)
                rr, cc = r_auto, c_auto
                logger.info("[intrinsics] auto-detected pattern rows=%s cols=%s at frame=%s", rr, cc, f)
                break
            except Exception:
                pass
            attempts += 1
        if rr is None or cc is None:
            raise ValueError("Failed to auto-detect checkerboard size; specify rows and cols")

    # Collect points across frames
    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    success_frames: List[int] = []
    objp = _build_object_points(rr, cc, square_size)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    samples = 0
    for f in range(0, total if total > 0 else max_frames * step, step):
        if samples >= max_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        corners = _try_find_checkerboard(gray, cols=cc, rows=rr)
        if corners is None:
            continue

        # Ensure contiguous shape for calibrateCamera
        imgpoints.append(corners.reshape(-1, 1, 2))
        objpoints.append(objp.copy().reshape(-1, 1, 3))
        success_frames.append(f)
        samples += 1

    cap.release()

    if len(imgpoints) < max(min_detections, 3):
        raise ValueError(f"Insufficient detections for calibration: {len(imgpoints)} (need >= {min_detections})")

    image_size = (w, h)
    logger.info("[intrinsics] running calibrateCamera with %s views", len(imgpoints))
    # Calibrate
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objectPoints=objpoints,
        imagePoints=imgpoints,
        imageSize=image_size,
        cameraMatrix=None,
        distCoeffs=None,
        flags=0
    )

    # Average reprojection error per point
    total_err = 0.0
    total_points = 0
    for i in range(len(objpoints)):
        imgproj, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        err = cv2.norm(imgpoints[i], imgproj, cv2.NORM_L2)
        n = len(imgpoints[i])
        total_err += err * err
        total_points += n
    mean_err = float(np.sqrt(total_err / max(total_points, 1))) if total_points > 0 else float(rms)

    logger.info("[intrinsics] calibration done rms=%.4f mean_reproj_err=%.4f", rms, mean_err)

    return {
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.reshape(-1).tolist(),
        "rms": float(rms),
        "mean_reproj_error": mean_err,
        "image_size": {"width": w, "height": h},
        "frames_processed": int(total),
        "frames_with_corners": len(success_frames),
        "sampled_frames": success_frames,
        "rows": rr,
        "cols": cc,
        "square_size": float(square_size),
    }

