"""
Best-effort extraction/estimation of camera intrinsics from MOV metadata.

Notes
- MOV/QuickTime streams often lack full calibration. We try to recover:
  * focal length (mm), 35mm-equivalent focal length, lens model, make/model
  * field of view (if present)
  * frame size (pixels)
- From these, we estimate fx, fy (pixels) with assumptions:
  * If horizontal FOV is available: fx = (W/2) / tan(FOVx/2)
  * Else if 35mm-equivalent focal length is available: fx ≈ W * (f35 / 36mm)
    (rough; assumes 36mm film width)
  * Else if focal length (mm) and sensor width (mm) are available: fx = W * f_mm / sensor_w_mm
  * fy set using aspect ratio (square pixels → fy ≈ fx * H/W)
  * principal point at image center; zero skew
  * distortion coefficients unknown → zeros

We parse metadata using (best-effort):
- ffprobe (if available)
- pymediainfo (if installed)
"""
from typing import Any, Dict, Optional, Tuple
import subprocess
import json
import shutil
import os
import logging
import math

import cv2

logger = logging.getLogger(__name__)


def _ffprobe_json(path: str) -> Optional[Dict[str, Any]]:
    if not shutil.which("ffprobe"):
        return None
    try:
        cmd = [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_format", "-show_streams",
            "-show_entries", "stream_tags:format_tags",
            path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        return json.loads(out.decode("utf-8", errors="ignore"))
    except Exception as e:
        logger.debug("[mov_intrinsics] ffprobe failed: %s", e)
        return None


def _pymediainfo_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        from pymediainfo import MediaInfo  # type: ignore
    except Exception:
        return None
    try:
        mi = MediaInfo.parse(path)
        return mi.to_data()
    except Exception as e:
        logger.debug("[mov_intrinsics] pymediainfo failed: %s", e)
        return None


def _get_frame_size(path: str) -> Tuple[int, int]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return (0, 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return (w, h)


def _first_numeric(tags: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if k in tags:
            try:
                v = tags[k]
                if isinstance(v, (int, float)):
                    return float(v)
                if isinstance(v, str):
                    # Strip trailing units like " mm" or " deg"
                    s = v.strip().lower().replace("mm", "").replace("deg", "")
                    return float(s)
            except Exception:
                continue
    return None


def _lowercase_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        out[str(k).lower()] = v
    return out


def _collect_all_tags(meta: Dict[str, Any]) -> Dict[str, Any]:
    tags: Dict[str, Any] = {}
    try:
        for s in meta.get("streams", []) or []:
            t = s.get("tags") or {}
            for k, v in (t.items() if isinstance(t, dict) else []):
                tags[str(k).lower()] = v
    except Exception:
        pass
    try:
        t = (meta.get("format") or {}).get("tags") or {}
        for k, v in (t.items() if isinstance(t, dict) else []):
            tags[str(k).lower()] = v
    except Exception:
        pass
    return tags


def _collect_all_tags_mediainfo(mi: Dict[str, Any]) -> Dict[str, Any]:
    tags: Dict[str, Any] = {}
    for track in mi.get("tracks", []) or []:
        for k, v in (track.items() if isinstance(track, dict) else []):
            if isinstance(v, (str, int, float)):
                tags[str(k).lower()] = v
    return tags


def estimate_intrinsics_from_metadata(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise ValueError(f"File not found: {path}")

    W, H = _get_frame_size(path)
    logger.info("[mov_intrinsics] frame size W=%s H=%s", W, H)

    ff = _ffprobe_json(path) or {}
    mi = _pymediainfo_json(path) or {}

    tags: Dict[str, Any] = {}
    tags.update(_collect_all_tags(ff) if ff else {})
    tags.update(_collect_all_tags_mediainfo(mi) if mi else {})
    tags = _lowercase_dict(tags)

    # Try to find useful fields
    fov_deg = _first_numeric(tags, "fov", "fieldofview", "com.apple.quicktime.camera.fieldofview")
    f_mm = _first_numeric(tags, "focallength", "com.apple.quicktime.camera.focal-length")
    f35 = _first_numeric(tags, "focallengthin35mmfilm", "focallength(35mm)")
    sensor_w_mm = _first_numeric(tags, "sensorwidth", "camerasensorsizewidth", "camerasizewidth")
    sensor_h_mm = _first_numeric(tags, "sensorheight", "camerasensorsizeheight", "camerasizeheight")

    make = tags.get("com.apple.quicktime.make") or tags.get("make")
    model = tags.get("com.apple.quicktime.model") or tags.get("model")
    lens = tags.get("com.apple.quicktime.lens-model") or tags.get("lensmodel")

    used = "unknown"
    fx = fy = None

    if W > 0 and H > 0:
        if fov_deg is not None and fov_deg > 0:
            # Assume horizontal FOV
            fx = (W / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
            fy = fx * (H / W)
            used = "hfov"
        elif f35 is not None and f35 > 0:
            # Rough: use 36mm film width
            fx = W * (f35 / 36.0)
            fy = fx * (H / W)
            used = "f35_equiv"
        elif f_mm is not None and sensor_w_mm is not None and sensor_w_mm > 0:
            fx = W * (f_mm / sensor_w_mm)
            fy = fx * (H / W)
            used = "f_mm_sensor_mm"

    # Fallbacks
    if fx is None or fy is None:
        fx = fy = None

    cx = W / 2.0 if W > 0 else None
    cy = H / 2.0 if H > 0 else None

    K = None
    if fx and fy and cx is not None and cy is not None:
        K = [
            [float(fx), 0.0, float(cx)],
            [0.0, float(fy), float(cy)],
            [0.0, 0.0, 1.0],
        ]

    dist = [0.0, 0.0, 0.0, 0.0, 0.0]

    return {
        "image_size": {"width": W, "height": H},
        "camera_matrix": K,
        "dist_coeffs": dist,  # unknown; MOV rarely stores them
        "source": used,
        "extracted": {
            "make": make,
            "model": model,
            "lens_model": lens,
            "fov_deg": fov_deg,
            "focal_length_mm": f_mm,
            "focal_length_35mm": f35,
            "sensor_width_mm": sensor_w_mm,
            "sensor_height_mm": sensor_h_mm,
        },
        "notes": (
            "Estimated intrinsics from container metadata. Principal point assumed at image center, "
            "square pixels, zero skew. Distortion parameters are not available in MOV metadata."
        ),
    }

