"""
Checkerboard-based coordinate system overlay utilities.

Given an input image, detect a checkerboard, estimate a homography from
checkerboard inner-corner coordinates (world) to image pixels, and draw a
world-coordinate grid (with labels) over the entire image.

Notes
- Pattern size means inner corners (cols, rows) as in OpenCV.
- World coordinates are in units of square_size. Origin is the first
  inner-corner in the returned ordering (typically top-left).
"""
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _try_find_checkerboard(
    gray: np.ndarray,
    cols: int,
    rows: int,
    refine: bool = True,
) -> Optional[np.ndarray]:
    """Try to find a checkerboard of given (cols, rows) inner corners.

    Returns corners as (N, 1, 2) float32 if found, else None.
    """
    pattern_size = (cols, rows)
    corners = None

    # Prefer the SB detector if available (more robust)
    if hasattr(cv2, "findChessboardCornersSB"):
        ret, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=0)
        if ret and corners is not None and len(corners) == cols * rows:
            return corners.astype(np.float32)

    # Fallback to classic detector
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ret or corners is None or len(corners) != cols * rows:
        return None

    # Optional sub-pixel refinement
    if refine:
        term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.001)
        cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), term)

    return corners.astype(np.float32)


def detect_checkerboard_auto(
    gray: np.ndarray,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Detect checkerboard corners.

    If rows/cols are provided, use those. Otherwise sweep typical inner-corner
    sizes to find a plausible pattern.

    Returns: (corners, (rows, cols))
    Raises ValueError if not found.
    """
    if rows and cols:
        corners = _try_find_checkerboard(gray, cols, rows)
        if corners is None:
            raise ValueError(f"Checkerboard not found for inner corners rows={rows}, cols={cols}")
        return corners, (rows, cols)

    # Auto-scan common sizes (inner corners)
    candidates: List[Tuple[int, int]] = []
    for rr in range(5, 13):  # rows: 5..12
        for cc in range(5, 13):  # cols: 5..12
            candidates.append((rr, cc))

    # Try larger patterns first for stability
    candidates.sort(key=lambda rc: rc[0] * rc[1], reverse=True)

    for rr, cc in candidates:
        corners = _try_find_checkerboard(gray, cc, rr)
        if corners is not None:
            return corners, (rr, cc)

    raise ValueError("Checkerboard pattern not found (auto)")


def compute_homography(
    corners: np.ndarray,
    rows: int,
    cols: int,
    square_size: float = 1.0,
) -> np.ndarray:
    """Compute homography H mapping world (x,y) -> image (u,v).

    corners: (N, 1, 2) float32, row-major order across the checkerboard.
    Object/world points are arranged with origin at (0,0) at the first corner
    (index 0), x increasing along columns, y increasing along rows.
    """
    assert len(corners) == rows * cols
    img_pts = corners.reshape(-1, 2).astype(np.float32)

    obj_pts: List[Tuple[float, float]] = []
    for r in range(rows):
        for c in range(cols):
            obj_pts.append((c * square_size, r * square_size))

    obj_pts = np.array(obj_pts, dtype=np.float32)
    H, _ = cv2.findHomography(obj_pts, img_pts, method=0)
    if H is None:
        raise ValueError("Failed to compute homography from checkerboard corners")
    return H.astype(np.float64)


def _map_world_to_img(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map Nx2 world points to image using homography H."""
    pts_h = np.hstack([pts.astype(np.float64), np.ones((len(pts), 1), dtype=np.float64)])
    mapped = pts_h @ H.T
    w = np.maximum(mapped[:, 2], 1e-9)
    return (mapped[:, :2] / w[:, None]).astype(np.float32)


def _map_img_to_world(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map Nx2 image points to world using inverse homography."""
    H_inv = np.linalg.inv(H)
    return _map_world_to_img(H_inv, pts)


def _grid_step_for_span(span: float, max_lines: int = 50, base_step: float = 1.0) -> float:
    if span <= 0:
        return base_step
    step = base_step
    while (span / step) > max_lines:
        step *= 2.0
    return step


def draw_coordinate_overlay(
    image: np.ndarray,
    H: np.ndarray,
    square_size: float = 1.0,
    grid_step: Optional[float] = None,
    show_corners: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw world-coordinate grid and labels over the image.

    - Compute world bbox covering the entire image via inverse homography on
      image corners.
    - Draw vertical lines x = k and horizontal lines y = k across the image,
      where k are integer multiples of grid_step (defaults to square_size).
    - Highlight axes (x=0 and y=0) in distinct colors.
    - Optionally render detected corners for debugging.
    """
    h, w = image.shape[:2]

    # Map image corners to world to estimate extents
    img_corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    world_corners = _map_img_to_world(H, img_corners)
    min_w = np.min(world_corners[:, 0])
    max_w = np.max(world_corners[:, 0])
    min_h = np.min(world_corners[:, 1])
    max_h = np.max(world_corners[:, 1])

    # Pick grid step
    base = max(square_size, 1e-6)
    if grid_step is None or grid_step <= 0:
        step_x = _grid_step_for_span(max_w - min_w, 60, base)
        step_y = _grid_step_for_span(max_h - min_h, 60, base)
    else:
        step_x = step_y = grid_step

    overlay = image.copy()

    # Draw vertical grid lines x = k
    start_x = np.floor(min_w / step_x) * step_x
    end_x = np.ceil(max_w / step_x) * step_x
    x_vals = np.arange(start_x, end_x + 0.5 * step_x, step_x)

    # Draw horizontal grid lines y = k
    start_y = np.floor(min_h / step_y) * step_y
    end_y = np.ceil(max_h / step_y) * step_y
    y_vals = np.arange(start_y, end_y + 0.5 * step_y, step_y)

    # Axis colors
    axis_color_x = (0, 0, 255)  # Red for x=0
    axis_color_y = (0, 255, 0)  # Green for y=0
    grid_color = (200, 200, 200)

    def _safe_line(img, p1, p2, color, thickness=1):
        try:
            cv2.line(img, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), color, thickness)
        except Exception:
            pass

    # Draw vertical lines
    for xv in x_vals:
        pts = _map_world_to_img(H, np.array([[xv, start_y], [xv, end_y]], dtype=np.float32))
        color = axis_color_x if abs(xv) < 1e-6 else grid_color
        thickness = 2 if abs(xv) < 1e-6 else 1
        _safe_line(overlay, pts[0], pts[1], color, thickness)

        # Label near top if inside
        label_pt = pts[0]
        if 0 <= label_pt[0] < w and 0 <= label_pt[1] < h:
            try:
                cv2.putText(overlay, f"x={xv:.2f}", (int(label_pt[0]) + 5, max(15, int(label_pt[1]) + 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            except Exception:
                pass

    # Draw horizontal lines
    for yv in y_vals:
        pts = _map_world_to_img(H, np.array([[start_x, yv], [end_x, yv]], dtype=np.float32))
        color = axis_color_y if abs(yv) < 1e-6 else grid_color
        thickness = 2 if abs(yv) < 1e-6 else 1
        _safe_line(overlay, pts[0], pts[1], color, thickness)

        # Label near left if inside
        label_pt = pts[0]
        if 0 <= label_pt[0] < w and 0 <= label_pt[1] < h:
            try:
                cv2.putText(overlay, f"y={yv:.2f}", (int(label_pt[0]) + 5, int(label_pt[1]) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            except Exception:
                pass

    # Optionally draw detected corners
    if show_corners is not None and len(show_corners) > 0:
        for c in show_corners.reshape(-1, 2):
            x, y = int(round(c[0])), int(round(c[1]))
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(overlay, (x, y), 3, (255, 0, 0), -1)

    return overlay


def create_checkerboard_overlay(
    image_bgr: np.ndarray,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    square_size: float = 1.0,
    grid_step: Optional[float] = None,
) -> Tuple[np.ndarray, dict]:
    """High-level API: detect checkerboard and return overlay image and metadata.

    Returns (overlay_image_bgr, metadata_dict).
    metadata contains: rows, cols, square_size, homography (3x3 list),
    grid_step, image_size.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image data")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    corners, (rr, cc) = detect_checkerboard_auto(gray, rows=rows, cols=cols)
    H = compute_homography(corners, rr, cc, square_size=square_size)

    overlay = draw_coordinate_overlay(
        image=image_bgr,
        H=H,
        square_size=square_size,
        grid_step=grid_step,
        show_corners=corners,
    )

    meta = {
        "rows": rr,
        "cols": cc,
        "square_size": float(square_size),
        "grid_step": float(grid_step) if grid_step else None,
        "homography": H.tolist(),
        "image_size": {"width": int(image_bgr.shape[1]), "height": int(image_bgr.shape[0])},
    }

    return overlay, meta

