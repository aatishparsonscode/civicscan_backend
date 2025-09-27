"""
Paper-based scale calibration using a plain sheet (e.g., A4) — no inner border required.

Functions:
- detect_paper_corners: find largest quadrilateral matching expected aspect.
- order_corners: TL, TR, BR, BL ordering.
- compute_scale_from_corners: compute px/in along width/height and average.
- create_paper_scale: high-level API that returns overlay and metadata.
"""
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
import math
import logging

logger = logging.getLogger(__name__)


def _peri(poly: np.ndarray) -> float:
    return float(cv2.arcLength(poly, True))


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL.
    pts: (4,2) float32/float64
    """
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_paper_corners(
    image_bgr: np.ndarray,
    min_thresh: int = 180,
    blur_ksize: int = 5,
) -> Optional[np.ndarray]:
    """
    Detect the largest bright quadrilateral (paper) in the image.

    Args:
        image_bgr: Input image.
        min_thresh: Minimum brightness for paper pixels (0–255).
        blur_ksize: Kernel size for blur before thresholding.

    Returns:
        4x2 float32 array of corners ordered TL, TR, BR, BL, or None if not found.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if blur_ksize and blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # Step 1: threshold bright pixels
    mask = cv2.inRange(gray, min_thresh, 255)

    # Step 2: clean mask
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Step 3: find contours
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    # Step 4: take largest contour
    cnt = max(cnts, key=cv2.contourArea)

    # Step 5: approximate polygon
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, epsilon, True)

    if len(approx) < 4:
        return None

    # If more than 4 points, take convex hull and re-approx
    hull = cv2.convexHull(approx)
    epsilon = 0.02 * cv2.arcLength(hull, True)
    approx = cv2.approxPolyDP(hull, epsilon, True)

    if len(approx) != 4:
        return None

    corners = order_corners(approx.reshape(-1, 2))
    return corners



def _propose_rois_color(
    image_bgr: np.ndarray,
    paper_w_in: float,
    paper_h_in: float,
    max_dim: int = 1200,
    s_max: int = 40,
    v_min: int = 200,
    lab_delta: int = 15,
    lab_l_min: int = 200,
    min_area_frac_ds: float = 5e-4,
    aspect_tol: float = 0.4,
    pad_frac: float = 0.08,
) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray, np.ndarray, np.ndarray]:
    """Color/brightness driven ROI proposals (in original image coords).

    Strategy: downscale, threshold for near-white low-saturation regions, morph, find
    convex quads with A4-like aspect. Return padded bounding boxes in original coords.
    """
    H, W = image_bgr.shape[:2]
    scale = 1.0
    max_side = max(H, W)
    if max_side > max_dim:
        scale = max_dim / float(max_side)
    ds_w, ds_h = int(round(W * scale)), int(round(H * scale))
    img_ds = cv2.resize(image_bgr, (ds_w, ds_h)) if scale < 1.0 else image_bgr.copy()

    hsv = cv2.cvtColor(img_ds, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask_hsv = cv2.inRange(s, 0, max(0, min(255, s_max))) & cv2.inRange(v, max(0, v_min), 255)

    lab = cv2.cvtColor(img_ds, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    a_centered = cv2.absdiff(a, np.full_like(a, 128))
    b_centered = cv2.absdiff(b, np.full_like(b, 128))
    mask_lab = (cv2.inRange(a_centered, 0, lab_delta) &
                cv2.inRange(b_centered, 0, lab_delta) &
                cv2.inRange(L, lab_l_min, 255))

    mask = cv2.bitwise_and(mask_hsv, mask_lab)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    logger.info("[paper][roi] ds_contours=%d scale=%.3f", len(cnts) if cnts is not None else 0, scale)
    proposals: List[Tuple[int, int, int, int]] = []
    if not cnts:
        return proposals, mask, img_ds, img_ds

    target_aspect = paper_w_in / max(paper_h_in, 1e-6)
    inv_aspect = 1.0 / max(target_aspect, 1e-6)
    ds_area = ds_w * ds_h

    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area_frac_ds * ds_area:
            continue
        eps = 0.02 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(-1, 2).astype(np.float32)
        pts_ord = order_corners(pts)
        w_px = np.linalg.norm(pts_ord[1] - pts_ord[0])
        h_px = np.linalg.norm(pts_ord[2] - pts_ord[1])
        if w_px <= 0 or h_px <= 0:
            continue
        asp = w_px / h_px
        ok = (abs(asp - target_aspect) / target_aspect <= aspect_tol or
              abs(asp - inv_aspect) / inv_aspect <= aspect_tol)
        logger.debug("[paper][roi] quad area_ds=%.1f asp=%.3f ok=%s", area, asp, ok)
        if not ok:
            continue
        x, y, w, h = cv2.boundingRect(approx)
        # pad in ds space
        pad = int(round(max(w, h) * pad_frac))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(ds_w - 1, x + w + pad)
        y1 = min(ds_h - 1, y + h + pad)
        # map to original
        inv = 1.0 / scale
        rx0 = int(round(x0 * inv))
        ry0 = int(round(y0 * inv))
        rx1 = int(round(x1 * inv))
        ry1 = int(round(y1 * inv))
        proposals.append((rx0, ry0, rx1, ry1))

    # sort by area descending
    proposals.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    logger.info("[paper][roi] proposals=%d", len(proposals))
    # Build overlay in downscaled space
    overlay_ds = img_ds.copy()
    for (rx0, ry0, rx1, ry1) in proposals[:30]:
        x0 = int(round(rx0 * scale))
        y0 = int(round(ry0 * scale))
        x1 = int(round(rx1 * scale))
        y1 = int(round(ry1 * scale))
        cv2.rectangle(overlay_ds, (x0, y0), (x1, y1), (0, 255, 255), 2)
    return proposals, mask, overlay_ds, img_ds


def compute_scale_from_corners(
    corners: np.ndarray,
    paper_w_in: float,
    paper_h_in: float,
) -> Tuple[float, float, float, float, float]:
    """Return (w_px, h_px, px_per_in_w, px_per_in_h, px_per_in_avg)."""
    tl, tr, br, bl = corners
    w_px = float(np.linalg.norm(tr - tl))
    h_px = float(np.linalg.norm(br - tr))
    px_per_in_w = w_px / max(paper_w_in, 1e-6)
    px_per_in_h = h_px / max(paper_h_in, 1e-6)
    px_per_in = (px_per_in_w + px_per_in_h) / 2.0
    return w_px, h_px, px_per_in_w, px_per_in_h, px_per_in


def _compute_homography_to_rect(corners: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return H


def _draw_overlay(image: np.ndarray, corners: np.ndarray, px_per_in: float, paper_w_in: float, paper_h_in: float) -> np.ndarray:
    vis = image.copy()
    color = (0, 255, 0)
    thickness = max(2, image.shape[1] // 1000)
    pts = corners.astype(np.int32)
    cv2.polylines(vis, [pts], True, color, thickness)
    # Corner circles
    for p in pts:
        cv2.circle(vis, (int(p[0]), int(p[1])), max(4, thickness + 1), (0, 0, 255), -1)
    txt = f"px/in ~ {px_per_in:.2f} | paper {paper_w_in:.2f}x{paper_h_in:.2f} in"
    cv2.putText(vis, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    cv2.putText(vis, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return vis


def create_paper_scale(
    image_bgr: np.ndarray,
    paper_w_in: float = 8.27,
    paper_h_in: float = 11.69,
    correct_perspective: bool = True,
    polygons: Optional[List[List[Tuple[float, float]]]] = None,
    # detection tuning
    canny1: int = 30,
    canny2: int = 100,
    blur_ksize: int = 5,
    aspect_tol: float = 0.45,
    min_area_frac: float = 0.0005,
    use_color_proposals: bool = True,
    debug_output_dir: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Detect paper, compute scale and optional homography; measure polygons if given.

    Returns (overlay_image_bgr, metadata_dict).
    """
    logger.info("[paper] create scale for paper %.2fx%.2f in", paper_w_in, paper_h_in)
    # Stage 1: color-driven proposals for very small sheets
    corners = None
    if use_color_proposals:
        rois, mask_ds, overlay_ds, img_ds = _propose_rois_color(
            image_bgr,
            paper_w_in,
            paper_h_in,
            max_dim=1200,
            s_max=40,
            v_min=200,
            lab_delta=15,
            lab_l_min=200,
            min_area_frac_ds=5e-4,
            aspect_tol=0.5,
            pad_frac=0.08,
        )
        if debug_output_dir:
            try:
                os.makedirs(debug_output_dir, exist_ok=True)
                cv2.imwrite(os.path.join(debug_output_dir, "06_roi_downscaled.png"), img_ds)
                cv2.imwrite(os.path.join(debug_output_dir, "07_roi_mask_ds.png"), mask_ds)
                cv2.imwrite(os.path.join(debug_output_dir, "08_roi_overlay_ds.png"), overlay_ds)
            except Exception:
                pass
        for (x0, y0, x1, y1) in rois:
            crop = image_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            corners_local = detect_paper_corners(
                crop,
                paper_w_in,
                paper_h_in,
                canny1=canny1,
                canny2=canny2,
                blur_ksize=blur_ksize,
                aspect_tol=aspect_tol,
                min_area_frac=0.01,  # within ROI, expect larger fraction
            )
            if corners_local is not None:
                # map back to full image
                corners = corners_local + np.array([[x0, y0]], dtype=np.float32)
                logger.info("[paper] detection succeeded within ROI (%d,%d)-(%d,%d)", x0, y0, x1, y1)
                break

    # Stage 2: fallback on full image
    if corners is None:
        corners = detect_paper_corners(
            image_bgr,
            paper_w_in,
            paper_h_in,
            canny1=canny1,
            canny2=canny2,
            blur_ksize=blur_ksize,
            aspect_tol=aspect_tol,
            min_area_frac=min_area_frac,
        )
    if corners is None:
        raise ValueError("Paper not found. Try increasing contrast, moving closer, or adjusting detection parameters.")

    w_px, h_px, px_w, px_h, px_avg = compute_scale_from_corners(corners, paper_w_in, paper_h_in)
    logger.info(
        "[paper] paper_px w=%.1f h=%.1f px/in (w=%.2f h=%.2f avg=%.2f)",
        w_px, h_px, px_w, px_h, px_avg
    )

    H = None
    warped_size = None
    if correct_perspective:
        out_w = int(round(w_px))
        out_h = int(round(h_px))
        out_w = max(out_w, 10)
        out_h = max(out_h, 10)
        H = _compute_homography_to_rect(corners, out_w, out_h)
        warped_size = [out_w, out_h]

    overlay = _draw_overlay(image_bgr, corners, px_avg, paper_w_in, paper_h_in)

    results: Dict[str, Any] = {
        "paper_width_px": w_px,
        "paper_height_px": h_px,
        "px_per_in_width": px_w,
        "px_per_in_height": px_h,
        "px_per_in": px_avg,
        "corners": corners.astype(float).tolist(),
        "homography": H.tolist() if H is not None else None,
        "warped_size": warped_size,
        "image_size": {"width": int(image_bgr.shape[1]), "height": int(image_bgr.shape[0])},
        "params": {
            "canny1": canny1,
            "canny2": canny2,
            "blur_ksize": blur_ksize,
            "aspect_tol": aspect_tol,
            "min_area_frac": min_area_frac,
            "use_color_proposals": use_color_proposals,
        }
    }

    # Optional polygon measurement (perimeter and bbox in inches)
    if polygons:
        measured = []
        for poly in polygons:
            pts = np.array(poly, dtype=np.float32)
            # Map through H if available
            if H is not None:
                pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)])
                mapped = (pts_h @ H.T)
                mapped = (mapped[:, :2] / np.maximum(mapped[:, 2:], 1e-9))
                pts_m = mapped
            else:
                pts_m = pts

            # Perimeter in px and inches
            peri_px = 0.0
            for i in range(len(pts_m)):
                a = pts_m[i]
                b = pts_m[(i + 1) % len(pts_m)]
                peri_px += float(np.linalg.norm(b - a))
            peri_in = peri_px / max(px_avg, 1e-6)

            # BBox dims
            min_x, min_y = float(np.min(pts_m[:, 0])), float(np.min(pts_m[:, 1]))
            max_x, max_y = float(np.max(pts_m[:, 0])), float(np.max(pts_m[:, 1]))
            bbox_w_px = max_x - min_x
            bbox_h_px = max_y - min_y
            bbox_w_in = bbox_w_px / max(px_avg, 1e-6)
            bbox_h_in = bbox_h_px / max(px_avg, 1e-6)

            measured.append({
                "perimeter_in": peri_in,
                "bbox_in": [bbox_w_in, bbox_h_in],
            })

        results["polygons_measured"] = measured

    return overlay, results
