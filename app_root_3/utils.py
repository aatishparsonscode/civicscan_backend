"""
Utility functions for CivicScan pipeline.
"""
import os
import cv2
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import uuid
from typing import List, Tuple, Dict, Any, Optional
import math
import logging
from config import (
    OUTPUT_DIRS, NEAR_TOL_FRAC, MORPH_KERNEL_FRAC, POLYGON_BUFFER_FRAC,
    KEYPOINT_RADIUS_FRAC, POLYGON_THICKNESS_FRAC, FONT_SCALE_BASE,
    RANSAC_REPROJ_THRESH_FRAC, NMS_RADIUS_FRAC, MIN_FEATURES_PER_CELL,
    FILTER_TYPES
)

logger = logging.getLogger(__name__)


_DEBUG_TRUE_VALUES = {"1", "true", "yes", "on"}


def _ensure_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Ensure the image is single-channel grayscale.

    Args:
        image: Input image, possibly BGR.

    Returns:
        Grayscale image.
    """
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def _normalize_kernel_tuple(ksize: Any) -> Tuple[int, int]:
    """
    Normalize an integer or tuple kernel specification to a valid odd-sized tuple.

    Args:
        ksize: Kernel size as int or tuple.

    Returns:
        Tuple[int, int] with odd dimensions (minimum 1).
    """
    if isinstance(ksize, int):
        ksize = (ksize, ksize)
    if (not isinstance(ksize, tuple)) or len(ksize) != 2:
        raise ValueError(f"Kernel size must be int or tuple of length 2, got {ksize!r}")

    kx = max(1, int(ksize[0]))
    ky = max(1, int(ksize[1]))

    if kx % 2 == 0:
        kx += 1
    if ky % 2 == 0:
        ky += 1

    return (kx, ky)


def debug_outputs_disabled() -> bool:
    """Return True when DISABLE_DEBUG_OUTPUTS env flag is enabled."""
    value = os.environ.get("DISABLE_DEBUG_OUTPUTS", "true")
    return value.strip().lower() in _DEBUG_TRUE_VALUES


def should_save_debug_outputs() -> bool:
    """Helper for guarding debug imagery writes."""
    return not debug_outputs_disabled()


def create_output_directories():
    """Create all required output directories."""
    for dir_name in OUTPUT_DIRS:
        os.makedirs(dir_name, exist_ok=True)


def get_scale_relative_value(image_shape: Tuple[int, int], fraction: float, minimum: int = 1) -> int:
    """
    Calculate scale-relative pixel value based on image dimensions.

    Args:
        image_shape: (height, width) of image
        fraction: Fraction of minimum dimension to use
        minimum: Minimum pixel value to return

    Returns:
        Scale-relative pixel value
    """
    height, width = image_shape
    min_dimension = min(height, width)
    value = int(fraction * min_dimension)
    return max(value, minimum)


def get_morphological_kernel(image_shape: Tuple[int, int]) -> Tuple[int, int]:
    """
    Get scale-relative morphological kernel size.

    Args:
        image_shape: (height, width) of image

    Returns:
        Kernel size tuple (width, height)
    """
    kernel_size = get_scale_relative_value(image_shape, MORPH_KERNEL_FRAC, minimum=3)
    # Ensure odd kernel size
    if kernel_size % 2 == 0:
        kernel_size += 1
    return (kernel_size, kernel_size)


def get_polygon_buffer_size(image_shape: Tuple[int, int]) -> float:
    """
    Get scale-relative polygon buffer size for adjacency detection.

    Args:
        image_shape: (height, width) of image

    Returns:
        Buffer size in pixels
    """
    height, width = image_shape
    min_dimension = min(height, width)
    return POLYGON_BUFFER_FRAC * min_dimension


def get_ransac_threshold(image_shape: Tuple[int, int]) -> float:
    """
    Get scale-relative RANSAC reprojection threshold.

    Args:
        image_shape: (height, width) of image

    Returns:
        RANSAC threshold in pixels
    """
    height, width = image_shape
    min_dimension = min(height, width)
    return RANSAC_REPROJ_THRESH_FRAC * min_dimension


def get_keypoint_radius(image_shape: Tuple[int, int]) -> int:
    """
    Get scale-relative keypoint circle radius.

    Args:
        image_shape: (height, width) of image

    Returns:
        Circle radius in pixels
    """
    return get_scale_relative_value(image_shape, KEYPOINT_RADIUS_FRAC, minimum=2)


def get_polygon_thickness(image_shape: Tuple[int, int]) -> int:
    """
    Get scale-relative polygon outline thickness.

    Args:
        image_shape: (height, width) of image

    Returns:
        Line thickness in pixels
    """
    return get_scale_relative_value(image_shape, POLYGON_THICKNESS_FRAC, minimum=1)


def get_font_scale(image_shape: Tuple[int, int]) -> float:
    """
    Get scale-relative font size.

    Args:
        image_shape: (height, width) of image

    Returns:
        Font scale factor
    """
    height, width = image_shape
    min_dimension = min(height, width)
    return FONT_SCALE_BASE * min_dimension / 1000


def get_nms_radius(image_shape: Tuple[int, int]) -> int:
    """
    Get scale-relative NMS radius for keypoint detection.

    Args:
        image_shape: (height, width) of image

    Returns:
        NMS radius in pixels
    """
    return get_scale_relative_value(image_shape, NMS_RADIUS_FRAC, minimum=2)


def apply_nms_to_keypoints(keypoints: List, nms_radius: int) -> List:
    """
    Apply Non-Maximum Suppression to keypoints to prevent clustering.

    Args:
        keypoints: List of cv2.KeyPoint objects
        nms_radius: Minimum distance between keypoints

    Returns:
        Filtered list of keypoints
    """
    if not keypoints:
        return []

    # Sort keypoints by response strength (strongest first)
    sorted_kps = sorted(keypoints, key=lambda kp: kp.response, reverse=True)

    filtered_kps = []
    for kp in sorted_kps:
        # Check if this keypoint is too close to any already selected keypoint
        too_close = False
        for selected_kp in filtered_kps:
            dx = kp.pt[0] - selected_kp.pt[0]
            dy = kp.pt[1] - selected_kp.pt[1]
            distance = math.sqrt(dx*dx + dy*dy)
            if distance < nms_radius:
                too_close = True
                break

        if not too_close:
            filtered_kps.append(kp)

    return filtered_kps


def ensure_spatial_distribution(image: np.ndarray, initial_keypoints: List,
                               grid_cell_frac: float = None, min_features_per_cell: int = None,
                               fill_missing: bool = True) -> List:
    """
    Ensure keypoints are spatially distributed across the image using grid cells.

    Args:
        image: Input grayscale image
        initial_keypoints: List of initially detected keypoints
        grid_cell_frac: Fraction of image dimension for grid cells (default from config)
        min_features_per_cell: Minimum features per cell (default from config)
        fill_missing: Whether to synthesize additional keypoints to satisfy the per-cell minimum

    Returns:
        List of spatially distributed keypoints
    """
    if grid_cell_frac is None:
        from config import GRID_CELL_FRAC
        grid_cell_frac = GRID_CELL_FRAC

    if min_features_per_cell is None:
        min_features_per_cell = MIN_FEATURES_PER_CELL

    H, W = image.shape
    cell_w = math.ceil(grid_cell_frac * W)
    cell_h = math.ceil(grid_cell_frac * H)

    grid_rows = math.ceil(H / cell_h)
    grid_cols = math.ceil(W / cell_w)

    # Group keypoints by grid cell
    cell_keypoints = {}
    for kp in initial_keypoints:
        cell_i = min(int(kp.pt[0] // cell_w), grid_cols - 1)
        cell_j = min(int(kp.pt[1] // cell_h), grid_rows - 1)
        key = (cell_i, cell_j)
        if key not in cell_keypoints:
            cell_keypoints[key] = []
        cell_keypoints[key].append(kp)

    # Apply NMS within each cell and ensure minimum count
    nms_radius = get_nms_radius(image.shape)
    final_keypoints = []

    for j in range(grid_rows):
        for i in range(grid_cols):
            key = (i, j)
            cell_kps = cell_keypoints.get(key, [])

            # Apply NMS within cell
            filtered_kps = apply_nms_to_keypoints(cell_kps, nms_radius)

            # If we don't have enough keypoints in this cell, try to detect more
            if fill_missing and len(filtered_kps) < min_features_per_cell:
                # Define cell region
                x_start = i * cell_w
                y_start = j * cell_h
                x_end = min((i + 1) * cell_w, W)
                y_end = min((j + 1) * cell_h, H)

                # Extract cell region
                cell_region = image[y_start:y_end, x_start:x_end]

                if cell_region.size > 0:
                    # Use goodFeaturesToTrack to find additional corners
                    needed = min_features_per_cell - len(filtered_kps)
                    corners = cv2.goodFeaturesToTrack(
                        cell_region,
                        maxCorners=needed * 2,  # Request more than needed
                        qualityLevel=0.01,
                        minDistance=nms_radius // 2
                    )

                    if corners is not None:
                        # Convert corners to keypoints and adjust coordinates
                        for corner in corners:
                            x, y = corner.ravel()
                            # Adjust coordinates back to full image space
                            full_x = x + x_start
                            full_y = y + y_start

                            # Create keypoint
                            kp = cv2.KeyPoint(full_x, full_y, size=16, response=0.5)

                            # Check if it's far enough from existing keypoints
                            too_close = False
                            for existing_kp in filtered_kps:
                                dx = full_x - existing_kp.pt[0]
                                dy = full_y - existing_kp.pt[1]
                                if math.sqrt(dx*dx + dy*dy) < nms_radius:
                                    too_close = True
                                    break

                            if not too_close:
                                filtered_kps.append(kp)
                                if len(filtered_kps) >= min_features_per_cell:
                                    break

            final_keypoints.extend(filtered_kps)

    return final_keypoints


def bbox_of_polygon(polygon: List[Tuple[float, float]]) -> List[float]:
    """Compute bounding box of polygon."""
    if not polygon:
        return [0, 0, 0, 0]

    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return [min(xs), min(ys), max(xs), max(ys)]


def rasterize_polygon(polygon: List[Tuple[float, float]], shape: Tuple[int, int]) -> np.ndarray:
    """Convert polygon to binary mask."""
    H, W = shape
    M = np.zeros((H, W), dtype=np.uint8)
    if not polygon:
        return M

    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(M, [pts], 1)
    return M


def thin_bridge_clean(M: np.ndarray, kernel_size: Tuple[int, int] = (3, 3)) -> np.ndarray:
    """Apply morphological opening then closing to remove thin bridges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    M1 = cv2.morphologyEx(M, cv2.MORPH_OPEN, kernel, iterations=1)
    M2 = cv2.morphologyEx(M1, cv2.MORPH_CLOSE, kernel, iterations=1)
    return M2


def connected_components(M: np.ndarray):
    """Get connected components from binary mask."""
    num_labels, labels = cv2.connectedComponents(M, connectivity=8)
    for label in range(1, num_labels):
        yield label, (labels == label).astype(np.uint8)


def mask_to_polygon_area(M: np.ndarray) -> Tuple[List[Tuple[int, int]], float]:
    """Convert binary mask to polygon and compute area."""
    contours, _ = cv2.findContours(M, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], 0.0

    # Select largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    polygon = [(int(point[0][0]), int(point[0][1])) for point in largest_contour]
    area = cv2.contourArea(largest_contour)
    return polygon, area


def merge_touching_polygons(polygons: List[List[Tuple[float, float]]], image_shape: Tuple[int, int] = None) -> List[Polygon]:
    """Merge polygons that touch or overlap using Shapely."""
    if not polygons:
        return []

    # Convert to Shapely polygons
    shapely_polys = []
    for poly in polygons:
        if len(poly) >= 3:
            try:
                shapely_poly = Polygon(poly).buffer(0)  # Fix any self-intersections
                if shapely_poly.is_valid and not shapely_poly.is_empty:
                    shapely_polys.append(shapely_poly)
            except:
                continue

    if not shapely_polys:
        return []

    # Build adjacency graph for touching/overlapping polygons
    n = len(shapely_polys)
    adjacency = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            poly_a = shapely_polys[i]
            poly_b = shapely_polys[j]

            # Check if they touch or overlap (including scale-relative buffer for adjacency)
            buffer_size = get_polygon_buffer_size(image_shape) if image_shape else 1.0
            if (poly_a.intersects(poly_b) or
                poly_a.buffer(buffer_size).intersects(poly_b) or
                poly_a.touches(poly_b)):
                adjacency[i].append(j)
                adjacency[j].append(i)

    # Find connected components using DFS
    visited = [False] * n
    merged_polygons = []

    def dfs(node, component):
        visited[node] = True
        component.append(node)
        for neighbor in adjacency[node]:
            if not visited[neighbor]:
                dfs(neighbor, component)

    for i in range(n):
        if not visited[i]:
            component = []
            dfs(i, component)

            # Merge all polygons in this component
            polys_to_merge = [shapely_polys[idx] for idx in component]
            merged = unary_union(polys_to_merge)

            # Handle the result (could be Polygon or MultiPolygon)
            if hasattr(merged, 'geoms'):  # MultiPolygon
                for geom in merged.geoms:
                    if isinstance(geom, Polygon) and not geom.is_empty:
                        merged_polygons.append(geom)
            elif isinstance(merged, Polygon) and not merged.is_empty:
                merged_polygons.append(merged)

    return merged_polygons


def fully_within_top_fraction(polygon: List[Tuple[float, float]], height: int, fraction: float) -> bool:
    """Check if polygon is fully contained in top fraction of image."""
    if not polygon:
        return False

    max_y = max(point[1] for point in polygon)
    return max_y <= fraction * height


def points_inside_or_near_polygon(points: List[Tuple[float, float]],
                                polygon: List[Tuple[float, float]],
                                image_shape: Tuple[int, int]) -> List[Tuple[float, float]]:
    """Find points that are inside or near a polygon."""
    if not polygon or not points:
        return []

    H, W = image_shape
    r = NEAR_TOL_FRAC * min(H, W)

    try:
        shapely_poly = Polygon(polygon).buffer(r)
        result = []
        for point in points:
            if shapely_poly.contains(Point(point)):
                result.append(point)
        return result
    except:
        return []


def warp_polygon_by_homography(polygon: List[Tuple[float, float]], H: np.ndarray) -> List[Tuple[float, float]]:
    """Warp polygon using homography matrix."""
    if not polygon:
        return []

    # Convert to homogeneous coordinates
    points = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)

    # Apply homography
    warped_points = cv2.perspectiveTransform(points, H)

    # Convert back to list of tuples
    return [(float(p[0][0]), float(p[0][1])) for p in warped_points]


def warp_polygon_by_affine(polygon: List[Tuple[float, float]], A: np.ndarray) -> List[Tuple[float, float]]:
    """Warp polygon using affine transformation matrix."""
    if not polygon:
        return []

    # Convert to numpy array
    points = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)

    # Apply affine transformation
    warped_points = cv2.transform(points, A)

    # Convert back to list of tuples
    return [(float(p[0][0]), float(p[0][1])) for p in warped_points]


def compute_polygon_iou(poly1: List[Tuple[float, float]], poly2: List[Tuple[float, float]]) -> float:
    """Compute Intersection over Union of two polygons."""
    try:
        if not poly1 or not poly2:
            return 0.0

        shapely_poly1 = Polygon(poly1).buffer(0)
        shapely_poly2 = Polygon(poly2).buffer(0)

        if not (shapely_poly1.is_valid and shapely_poly2.is_valid):
            return 0.0

        intersection = shapely_poly1.intersection(shapely_poly2)
        union = shapely_poly1.union(shapely_poly2)

        if union.area == 0:
            return 0.0

        return intersection.area / union.area
    except:
        return 0.0


def generate_uuid() -> str:
    """Generate unique identifier."""
    return str(uuid.uuid4())


def draw_polygon_overlay(image: np.ndarray, polygons: List[Dict], colors: List[Tuple[int, int, int]] = None) -> np.ndarray:
    """Draw polygons on image with optional colors and labels."""
    overlay = image.copy()
    thickness = get_polygon_thickness(image.shape[:2])
    font_scale = get_font_scale(image.shape[:2])

    if colors is None:
        # Generate random colors
        np.random.seed(42)  # For reproducible colors
        colors = [(np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
                 for _ in range(len(polygons))]

    H, W = image.shape[:2]
    for i, polygon_data in enumerate(polygons):
        polygon = polygon_data.get('polygon', [])
        if not polygon:
            continue

        color = colors[i % len(colors)]

        # Draw polygon
        pts = np.array(polygon, dtype=np.int32)
        cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=thickness)

        # Draw filled polygon with transparency
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        overlay[mask > 0] = cv2.addWeighted(overlay, 0.7,
                                          np.full_like(overlay, color), 0.3, 0)[mask > 0]

        # Add text label (include class if available) and offset for readability
        if polygon:
            cx = int(np.mean([p[0] for p in polygon]))
            cy = int(np.mean([p[1] for p in polygon]))

            score = polygon_data.get('score', 0.0)
            cls = polygon_data.get('class') or polygon_data.get('class_name') or '-'
            pid = str(polygon_data.get('id', 'N/A'))[:8]
            label = f"C:{cls} S:{score:.2f} ID:{pid}"

            # Offset label away from polygon centroid
            base_off = max(10, int(20 * font_scale))
            dx = base_off + int((i % 3) * 5 * font_scale)
            dy = base_off + int((i % 5) * 3 * font_scale)
            lx = min(max(0, cx + dx), W - 1)
            ly = min(max(0, cy - dy), H - 1)

            # Draw text with simple outline for contrast
            cv2.putText(overlay, label, (lx, ly),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness+1)
            cv2.putText(overlay, label, (lx, ly),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness-1))

    return overlay


def draw_keypoint_overlay(image: np.ndarray, keypoints_A: List[Tuple[float, float]],
                         keypoints_B: List[Tuple[float, float]], is_frame_A: bool = True) -> np.ndarray:
    """Draw keypoint matches on image."""
    overlay = image.copy()
    radius = get_keypoint_radius(image.shape[:2])
    thickness = get_polygon_thickness(image.shape[:2])

    if is_frame_A:
        # Draw points A in green, points B in orange, and vectors
        for (xA, yA), (xB, yB) in zip(keypoints_A, keypoints_B):
            cv2.circle(overlay, (int(xA), int(yA)), radius, (0, 255, 0), -1)  # Green for A
            cv2.circle(overlay, (int(xB), int(yB)), radius, (0, 165, 255), -1)  # Orange for B
            cv2.line(overlay, (int(xA), int(yA)), (int(xB), int(yB)), (0, 165, 255), thickness)
    else:
        # For frame B, just draw the corresponding points
        for (xA, yA), (xB, yB) in zip(keypoints_A, keypoints_B):
            cv2.circle(overlay, (int(xB), int(yB)), radius, (0, 255, 0), -1)  # Green for current
            cv2.circle(overlay, (int(xA), int(yA)), radius, (0, 165, 255), -1)  # Orange for previous

    return overlay


def apply_line_filter(image: np.ndarray, wavelength: float = 8, sigma: float = 2) -> np.ndarray:
    """
    Apply line-enhancing filter to emphasize crack edges.

    Args:
        image: Input grayscale image
        wavelength: Gabor wavelength in pixels (4=fine, 8=medium, 16=coarse)
        sigma: Gabor standard deviation (1.5=tight, 2=medium, 3=wide)

    Returns:
        Line-enhanced image
    """
    # Ensure input is grayscale
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(image, (3, 3), 0)

    # Create Gabor filters for different orientations to detect lines
    orientations = [0, 30, 60, 90, 120, 150]  # Degrees
    gabor_responses = []

    for angle in orientations:
        # Convert angle to radians
        theta = np.deg2rad(angle)

        # Create Gabor kernel with configurable parameters
        kernel = cv2.getGaborKernel((15, 15), sigma=sigma, theta=theta,
                                   lambd=wavelength, gamma=0.7, psi=0)

        # Apply Gabor filter using float32 for proper processing
        filtered = cv2.filter2D(blurred, cv2.CV_32F, kernel)
        # Take absolute value to handle negative responses
        filtered = np.abs(filtered)
        gabor_responses.append(filtered)

    # Combine all orientations by taking maximum response
    combined = np.maximum.reduce(gabor_responses)

    # Normalize to 0-255 range
    if combined.max() > 0:
        normalized = (combined / combined.max() * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(combined, dtype=np.uint8)

    # Apply conservative contrast enhancement
    enhanced = cv2.convertScaleAbs(normalized, alpha=1.1, beta=5)

    return enhanced


def apply_blob_filter(image: np.ndarray, scales: list = None) -> np.ndarray:
    """
    Apply blob-enhancing filter to emphasize potholes and surface defects.

    Args:
        image: Input grayscale image
        scales: List of sigma values for LoG scales ([0.5,1,2,4]=small, [1,2,4,8]=current, [2,4,8,16]=large)

    Returns:
        Blob-enhanced image
    """
    if scales is None:
        scales = [1.0, 2.0, 4.0, 8.0]

    # Apply Gaussian blur to reduce fine texture
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    # Apply Laplacian of Gaussian (LoG) for blob detection
    # Multiple scales to detect blobs of different sizes
    log_responses = []

    for sigma in scales:
        # Create LoG kernel
        kernel_size = int(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Apply Gaussian then Laplacian
        gauss = cv2.GaussianBlur(blurred, (kernel_size, kernel_size), sigma)
        laplacian = cv2.Laplacian(gauss, cv2.CV_64F)

        # Normalize and convert back to uint8
        normalized = np.abs(laplacian)
        if normalized.max() > 0:
            normalized = (normalized / normalized.max() * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(normalized, dtype=np.uint8)
        log_responses.append(normalized)

    # Combine all scales by taking maximum response
    combined = np.maximum.reduce(log_responses)

    # Apply morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    # Enhance contrast
    enhanced = cv2.convertScaleAbs(cleaned, alpha=1.2, beta=5)

    return enhanced


def apply_sharpening_filter(image: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    """
    Apply unsharp masking filter to enhance fine details and edges.

    Args:
        image: Input grayscale image
        alpha: Sharpening strength (0.3=light, 0.8=medium, 1.5=strong)

    Returns:
        Sharpened image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Create Gaussian blur
    blurred = cv2.GaussianBlur(image, (5, 5), 1.0)

    # Create unsharp mask: original - blurred
    unsharp_mask = cv2.subtract(image, blurred)

    # Add weighted unsharp mask back to original
    sharpened = cv2.addWeighted(image, 1.0, unsharp_mask, alpha, 0)

    return sharpened


def apply_clahe_filter(image: np.ndarray, clip_limit: float = 3.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization for varying lighting conditions.

    Args:
        image: Input grayscale image
        clip_limit: Contrast clipping threshold (2.0=conservative, 3.0=balanced, 5.0=aggressive)
        tile_grid_size: Size of neighborhood tiles (4x4=conservative, 8x8=balanced, 16x16=aggressive)

    Returns:
        CLAHE enhanced image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Create CLAHE object
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    # Apply CLAHE
    enhanced = clahe.apply(image)

    return enhanced


def apply_gaussian_filter(image: np.ndarray, ksize: Any = (5, 5), sigma: float = 1.0,
                          sigma_y: Optional[float] = None) -> np.ndarray:
    """
    Apply Gaussian blur with configurable kernel size and sigma.

    Args:
        image: Input image (grayscale or BGR)
        ksize: Kernel size (int or tuple)
        sigma: Sigma value for X direction
        sigma_y: Optional sigma for Y direction (defaults to sigma)

    Returns:
        Blurred image
    """
    gray = _ensure_grayscale(image)
    kernel = _normalize_kernel_tuple(ksize)
    sigma_x = float(sigma)
    sigma_y_val = float(sigma_y) if sigma_y is not None else sigma_x

    return cv2.GaussianBlur(gray, kernel, sigmaX=sigma_x, sigmaY=sigma_y_val)


def apply_sobel_filter(image: np.ndarray, dx: int = 1, dy: int = 0, ksize: int = 3,
                       scale: float = 1.0) -> np.ndarray:
    """
    Apply Sobel derivative filter.

    Args:
        image: Input image (grayscale or BGR)
        dx: Order of the derivative x
        dy: Order of the derivative y
        ksize: Kernel size (1, 3, 5, or 7)
        scale: Optional scale factor for the computed derivative

    Returns:
        Gradient magnitude image (absolute value, 8-bit)
    """
    gray = _ensure_grayscale(image)
    ksize_int = max(1, int(ksize))
    if ksize_int % 2 == 0:
        ksize_int += 1
    if ksize_int not in {1, 3, 5, 7}:
        ksize_int = 3

    grad = cv2.Sobel(gray, cv2.CV_32F, int(dx), int(dy), ksize=ksize_int, scale=scale)
    return cv2.convertScaleAbs(grad)


def apply_laplacian_filter(image: np.ndarray, ksize: int = 3, scale: float = 1.0) -> np.ndarray:
    """
    Apply Laplacian filter to highlight regions of rapid intensity change.

    Args:
        image: Input image (grayscale or BGR)
        ksize: Aperture size (must be odd and positive)
        scale: Optional scale factor applied to the computed Laplacian

    Returns:
        Laplacian response (absolute value, 8-bit)
    """
    gray = _ensure_grayscale(image)
    ksize_int = max(1, int(ksize))
    if ksize_int % 2 == 0:
        ksize_int += 1

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize_int, scale=scale)
    return cv2.convertScaleAbs(lap)


def apply_scharr_filter(image: np.ndarray, dx: int = 1, dy: int = 0, scale: float = 1.0) -> np.ndarray:
    """
    Apply Scharr operator for precise gradient estimation.

    Args:
        image: Input image (grayscale or BGR)
        dx: Order of the derivative x (0 or 1)
        dy: Order of the derivative y (0 or 1)
        scale: Optional scale factor for the computed derivative

    Returns:
        Scharr response (absolute value, 8-bit)
    """
    gray = _ensure_grayscale(image)
    scharr = cv2.Scharr(gray, cv2.CV_32F, int(dx), int(dy), scale=scale)
    return cv2.convertScaleAbs(scharr)


def apply_median_filter(image: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Apply median filter for salt-and-pepper noise suppression.

    Args:
        image: Input image (grayscale or BGR)
        ksize: Aperture linear size (odd integer greater than 1)

    Returns:
        Median filtered image
    """
    gray = _ensure_grayscale(image)
    ksize_int = max(3, int(ksize))
    if ksize_int % 2 == 0:
        ksize_int += 1

    return cv2.medianBlur(gray, ksize_int)


def apply_blackhat_filter(image: np.ndarray, kernel_size: tuple = (5, 20)) -> np.ndarray:
    """
    Apply morphological black-hat transform to detect dark linear features (open cracks).

    Args:
        image: Input grayscale image
        kernel_size: Morphological kernel size (width, height) - (3,15)=thin, (5,20)=medium, (7,25)=thick

    Returns:
        Black-hat filtered image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Create elliptical structuring element oriented for linear features
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)

    # Apply black-hat transform (closing - original)
    blackhat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)

    # Enhance contrast of detected features
    enhanced = cv2.convertScaleAbs(blackhat, alpha=1.5, beta=10)

    return enhanced


def apply_frangi_filter(image: np.ndarray, sigmas: list = None, beta1: float = 0.5, beta2: float = 15) -> np.ndarray:
    """
    Apply Frangi vesselness filter to detect tubular/vessel-like structures (cracks).

    Args:
        image: Input grayscale image
        sigmas: List of scales for multi-scale detection ([0.5,1,1.5]=fine, [1,2,3]=medium, [2,4,6]=coarse)
        beta1: Sensitivity to blob-like structures (lower = more selective for tubes)
        beta2: Sensitivity to noise (higher = less noise sensitive)

    Returns:
        Frangi filtered image
    """
    if sigmas is None:
        sigmas = [1.0, 2.0, 3.0]

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Convert to float for processing
    img_float = image.astype(np.float64)

    responses = []

    for sigma in sigmas:
        # Create proper Hessian kernels (second derivatives of Gaussian)
        kernel_size = int(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Generate coordinate grids
        x = np.arange(kernel_size) - kernel_size // 2
        y = np.arange(kernel_size) - kernel_size // 2
        X, Y = np.meshgrid(x, y)

        # Second derivatives of 2D Gaussian
        gauss = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
        gauss_norm = gauss / np.sum(gauss)

        # Proper Hessian kernels
        Kxx = gauss_norm * (X**2 / sigma**4 - 1 / sigma**2)
        Kyy = gauss_norm * (Y**2 / sigma**4 - 1 / sigma**2)
        Kxy = gauss_norm * (X * Y / sigma**4)

        # Apply Hessian filters
        Ixx = cv2.filter2D(img_float, cv2.CV_64F, Kxx)
        Iyy = cv2.filter2D(img_float, cv2.CV_64F, Kyy)
        Ixy = cv2.filter2D(img_float, cv2.CV_64F, Kxy)

        # Vectorized eigenvalue computation
        h, w = img_float.shape
        vesselness = np.zeros((h, w), dtype=np.float64)

        # Process in batches to avoid memory issues
        batch_size = 1000
        for i in range(0, h, batch_size):
            end_i = min(i + batch_size, h)

            # Get batch of Hessian matrices
            batch_Ixx = Ixx[i:end_i, :].flatten()
            batch_Iyy = Iyy[i:end_i, :].flatten()
            batch_Ixy = Ixy[i:end_i, :].flatten()

            # Create Hessian matrices for batch
            n_pixels = len(batch_Ixx)
            H_batch = np.zeros((n_pixels, 2, 2))
            H_batch[:, 0, 0] = batch_Ixx
            H_batch[:, 1, 1] = batch_Iyy
            H_batch[:, 0, 1] = batch_Ixy
            H_batch[:, 1, 0] = batch_Ixy

            # Compute eigenvalues for batch
            eigenvals = np.linalg.eigvals(H_batch)  # Shape: (n_pixels, 2)

            # Sort eigenvalues by absolute value (preserve signs)
            abs_eigenvals = np.abs(eigenvals)
            sorted_indices = np.argsort(abs_eigenvals, axis=1)

            # Get sorted eigenvalues (keeping original signs)
            lambda1 = eigenvals[np.arange(n_pixels), sorted_indices[:, 0]]  # Smaller absolute value
            lambda2 = eigenvals[np.arange(n_pixels), sorted_indices[:, 1]]  # Larger absolute value

            # Frangi vesselness measure (vectorized)
            # Only consider dark structures (lambda2 < 0)
            valid_pixels = lambda2 < -1e-6

            if np.any(valid_pixels):
                l1_valid = lambda1[valid_pixels]
                l2_valid = lambda2[valid_pixels]

                # Compute Rb and S for valid pixels
                Rb = np.abs(l1_valid / l2_valid)
                S = np.sqrt(l1_valid**2 + l2_valid**2)

                # Frangi response
                frangi_response = np.exp(-Rb**2 / (2 * beta1**2)) * (1 - np.exp(-S**2 / (2 * beta2**2)))

                # Store results
                batch_vesselness = np.zeros(n_pixels)
                batch_vesselness[valid_pixels] = frangi_response

                # Reshape and store in output
                vesselness[i:end_i, :] = batch_vesselness.reshape(end_i - i, w)

        responses.append(vesselness)

    # Take maximum response across scales
    final_response = np.maximum.reduce(responses)

    # Apply threshold to remove noise
    threshold = 0.01 * final_response.max() if final_response.max() > 0 else 0
    final_response[final_response < threshold] = 0

    # Normalize to 0-255 range
    if final_response.max() > 0:
        normalized = (final_response / final_response.max() * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(final_response, dtype=np.uint8)

    return normalized


def apply_ridge_filter(image: np.ndarray, sigma: float = 2.0, ridge_width: int = 4) -> np.ndarray:
    """
    Apply ridge detection filter using second-order Gaussian derivatives.

    Args:
        image: Input grayscale image
        sigma: Standard deviation of Gaussian (1.0=thin, 2.0=medium, 3.0=thick)
        ridge_width: Expected ridge width in pixels (2=thin, 4=medium, 6=thick)

    Returns:
        Ridge filtered image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    img_float = image.astype(np.float64)

    # Create second derivative of Gaussian kernels
    kernel_size = int(6 * sigma + 1)
    if kernel_size % 2 == 0:
        kernel_size += 1

    # Generate coordinate grids
    x = np.arange(kernel_size) - kernel_size // 2
    y = np.arange(kernel_size) - kernel_size // 2
    X, Y = np.meshgrid(x, y)

    # Second derivatives of 2D Gaussian (properly normalized)
    gauss = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    gauss_norm = gauss / np.sum(gauss)

    # Hessian kernels
    Kxx = gauss_norm * (X**2 / sigma**4 - 1 / sigma**2)
    Kyy = gauss_norm * (Y**2 / sigma**4 - 1 / sigma**2)
    Kxy = gauss_norm * (X * Y / sigma**4)

    # Apply directional second derivatives
    Ixx = cv2.filter2D(img_float, cv2.CV_64F, Kxx)
    Iyy = cv2.filter2D(img_float, cv2.CV_64F, Kyy)
    Ixy = cv2.filter2D(img_float, cv2.CV_64F, Kxy)

    # Vectorized ridge detection
    h, w = img_float.shape

    # Create Hessian matrices for all pixels at once
    H = np.zeros((h, w, 2, 2))
    H[:, :, 0, 0] = Ixx
    H[:, :, 1, 1] = Iyy
    H[:, :, 0, 1] = Ixy
    H[:, :, 1, 0] = Ixy

    # Reshape for batch eigenvalue computation
    H_batch = H.reshape(-1, 2, 2)
    eigenvals = np.linalg.eigvals(H_batch)

    # Sort eigenvalues (λ1 ≤ λ2)
    eigenvals_sorted = np.sort(eigenvals, axis=1)
    lambda1 = eigenvals_sorted[:, 0]  # Smaller eigenvalue
    lambda2 = eigenvals_sorted[:, 1]  # Larger eigenvalue

    # Ridge detection: strong negative second derivative perpendicular to ridge
    # Ridge condition: λ1 << 0 and |λ1| >> |λ2|
    ridge_strength = np.zeros_like(lambda1)

    # Conditions for ridge detection
    negative_curvature = lambda1 < -0.001  # Strong negative curvature
    ridge_like = np.abs(lambda1) > 2 * np.abs(lambda2)  # λ1 dominates λ2

    valid_ridges = negative_curvature & ridge_like
    ridge_strength[valid_ridges] = np.abs(lambda1[valid_ridges])

    # Reshape back to image dimensions
    ridge_response = ridge_strength.reshape(h, w)

    # Apply non-maximum suppression along ridge direction
    # Get the principal eigenvector (direction perpendicular to ridge)
    eigenvecs = np.linalg.eigh(H_batch)[1]
    ridge_direction = eigenvecs[:, :, 0].reshape(h, w, 2)  # Eigenvector for λ1

    # Simple ridge strengthening based on local maxima
    ridge_enhanced = ridge_response.copy()

    # Apply threshold to remove weak responses
    threshold = 0.1 * ridge_response.max() if ridge_response.max() > 0 else 0
    ridge_enhanced[ridge_enhanced < threshold] = 0

    # Normalize to 0-255 range
    if ridge_enhanced.max() > 0:
        normalized = (ridge_enhanced / ridge_enhanced.max() * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(ridge_enhanced, dtype=np.uint8)

    return normalized


def apply_coherence_filter(image: np.ndarray, sigma: float = 1.0, rho: float = 2.0) -> np.ndarray:
    """
    Apply coherence enhancement filter to improve linear structure continuity.

    Args:
        image: Input grayscale image
        sigma: Enhancement strength parameter (1.0=conservative, 2.0=aggressive)
        rho: Integration scale parameter (2.0=conservative, 4.0=aggressive)

    Returns:
        Coherence enhanced image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    img_float = image.astype(np.float64)

    # Compute gradients using Gaussian derivatives for better accuracy
    kernel_size = 5
    Ix = cv2.Sobel(img_float, cv2.CV_64F, 1, 0, ksize=kernel_size)
    Iy = cv2.Sobel(img_float, cv2.CV_64F, 0, 1, ksize=kernel_size)

    # Structure tensor elements
    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy

    # Gaussian smoothing of structure tensor with integration scale
    blur_kernel_size = int(6 * rho + 1)
    if blur_kernel_size % 2 == 0:
        blur_kernel_size += 1

    Sxx = cv2.GaussianBlur(Ixx, (blur_kernel_size, blur_kernel_size), rho)
    Syy = cv2.GaussianBlur(Iyy, (blur_kernel_size, blur_kernel_size), rho)
    Sxy = cv2.GaussianBlur(Ixy, (blur_kernel_size, blur_kernel_size), rho)

    # Vectorized coherence computation
    h, w = img_float.shape

    # Create structure tensor matrices for all pixels
    S = np.zeros((h, w, 2, 2))
    S[:, :, 0, 0] = Sxx
    S[:, :, 1, 1] = Syy
    S[:, :, 0, 1] = Sxy
    S[:, :, 1, 0] = Sxy

    # Reshape for batch eigenvalue computation
    S_batch = S.reshape(-1, 2, 2)
    eigenvals = np.linalg.eigvals(S_batch)

    # Sort eigenvalues in descending order
    eigenvals_sorted = -np.sort(-eigenvals, axis=1)  # Sort descending
    lambda1 = eigenvals_sorted[:, 0]  # Larger eigenvalue
    lambda2 = eigenvals_sorted[:, 1]  # Smaller eigenvalue

    # Compute coherence measure: (λ1 - λ2) / (λ1 + λ2)
    lambda_sum = lambda1 + lambda2
    coherence_flat = np.zeros_like(lambda1)

    # Avoid division by zero
    valid_pixels = lambda_sum > 1e-10
    coherence_flat[valid_pixels] = (lambda1[valid_pixels] - lambda2[valid_pixels]) / lambda_sum[valid_pixels]

    # Reshape back to image dimensions
    coherence = coherence_flat.reshape(h, w)

    # Compute structure orientation for directional enhancement
    # Principal eigenvector direction (dominant gradient direction)
    eigenvecs = np.linalg.eigh(S_batch)[1]
    principal_direction = eigenvecs[:, :, 1].reshape(h, w, 2)  # Eigenvector for λ1

    # Apply coherence-weighted enhancement
    # Enhance along the principal direction (linear structures)
    enhancement_factor = sigma * coherence

    # Apply directional enhancement
    enhanced = img_float.copy()

    # Simple coherence-based enhancement
    high_coherence = coherence > 0.3  # Threshold for linear structures
    enhanced[high_coherence] = img_float[high_coherence] + \
                               enhancement_factor[high_coherence] * img_float[high_coherence]

    # Apply additional edge enhancement for high coherence regions
    # Compute gradient magnitude
    grad_mag = np.sqrt(Ix**2 + Iy**2)
    grad_enhanced = grad_mag * coherence

    # Combine original image with gradient enhancement
    final_enhanced = enhanced + 0.3 * grad_enhanced

    # Normalize to 0-255 range
    final_enhanced = np.clip(final_enhanced, 0, 255)
    return final_enhanced.astype(np.uint8)


def apply_tophat_filter(image: np.ndarray, kernel_size: tuple = (7, 21)) -> np.ndarray:
    """
    Apply white top-hat morphological transform to detect bright linear features.

    Args:
        image: Input grayscale image
        kernel_size: Morphological kernel size (width, height) - (3,9)=small, (7,21)=large

    Returns:
        White top-hat filtered image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Create elliptical structuring element
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)

    # Apply white top-hat transform (original - opening)
    opening = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
    tophat = cv2.subtract(image, opening)

    # Enhance contrast of detected features
    enhanced = cv2.convertScaleAbs(tophat, alpha=2.0, beta=10)

    return enhanced


def _cuda_convert_scale_abs(gpu_mat: "cv2.cuda_GpuMat", stream: Optional["cv2.cuda_Stream"] = None) -> "cv2.cuda_GpuMat":
    """
    Convert a CUDA matrix to 8-bit magnitude using convertScaleAbs when available.

    Falls back to CPU conversion when the CUDA helper is not compiled in.
    """
    if not hasattr(cv2, "cuda"):
        raise RuntimeError("CUDA not available for convertScaleAbs operation")

    convert_fn = getattr(cv2.cuda, "convertScaleAbs", None)
    if convert_fn is not None:
        dst = cv2.cuda_GpuMat()
        convert_fn(gpu_mat, dst, stream=stream)
        return dst

    # Fallback: download to CPU, convert, and upload again
    cpu_mat = gpu_mat.download()
    converted = cv2.convertScaleAbs(cpu_mat)
    dst = cv2.cuda_GpuMat()
    dst.upload(converted)
    return dst


def apply_image_filter_variant_gpu(image_gpu: "cv2.cuda_GpuMat", base_filter: str, variant: str,
                                   params: dict, stream: Optional["cv2.cuda_Stream"] = None) -> Optional["cv2.cuda_GpuMat"]:
    """GPU-accelerated variant of :func:`apply_image_filter_variant` for simple filters.

    Only a subset of filters have CUDA equivalents; unsupported filters return ``None``
    so callers can fall back to the CPU implementation.
    """
    if not hasattr(cv2, "cuda"):
        return None

    if base_filter == "original":
        return image_gpu.clone()

    if base_filter == "clahe":
        create_clahe = getattr(cv2.cuda, "createCLAHE", None)
        if create_clahe is None:
            return None
        try:
            clip_limit = float(params.get("clip_limit", 3.0))
            tile_grid_size = params.get("tile_grid_size", (8, 8))
            if not isinstance(tile_grid_size, tuple) or len(tile_grid_size) != 2:
                tile_grid_size = (8, 8)
            clahe = create_clahe(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            result = cv2.cuda_GpuMat()
            clahe.apply(image_gpu, result, stream)
            return result
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU CLAHE filter failed, falling back to CPU: %s", exc)
            return None

    if base_filter in {"blackhat", "tophat"}:
        try:
            operation = cv2.MORPH_BLACKHAT if base_filter == "blackhat" else cv2.MORPH_TOPHAT
            kernel_size = params.get("kernel_size", (5, 20))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
            morph = cv2.cuda.createMorphologyFilter(operation, image_gpu.type(), kernel)
            dst = cv2.cuda_GpuMat()
            morph.apply(image_gpu, dst, stream)
            return dst
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU %s filter failed, falling back to CPU: %s", base_filter, exc)
            return None

    if base_filter == "gaussian":
        create_gaussian = getattr(cv2.cuda, "createGaussianFilter", None)
        if create_gaussian is None:
            return None
        try:
            kernel = _normalize_kernel_tuple(params.get("ksize", (5, 5)))
            sigma = float(params.get("sigma", 1.0))
            sigma_y = float(params.get("sigma_y", sigma))
            gaussian = create_gaussian(image_gpu.type(), image_gpu.type(), kernel, sigma, sigma_y)
            dst = cv2.cuda_GpuMat()
            gaussian.apply(image_gpu, dst, stream)
            return dst
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU gaussian filter failed, falling back to CPU: %s", exc)
            return None

    if base_filter == "sobel":
        create_sobel = getattr(cv2.cuda, "createSobelFilter", None)
        if create_sobel is None:
            return None
        try:
            dx = int(params.get("dx", 1))
            dy = int(params.get("dy", 0))
            ksize = int(params.get("ksize", 3))
            if ksize % 2 == 0:
                ksize += 1
            if ksize not in {1, 3, 5, 7}:
                ksize = 3
            sobel = create_sobel(image_gpu.type(), cv2.CV_32F, dx, dy, ksize)
            grad = cv2.cuda_GpuMat()
            sobel.apply(image_gpu, grad, stream)
            return _cuda_convert_scale_abs(grad, stream)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU sobel filter failed, falling back to CPU: %s", exc)
            return None

    if base_filter == "laplacian":
        create_laplacian = getattr(cv2.cuda, "createLaplacianFilter", None)
        if create_laplacian is None:
            return None
        try:
            ksize = int(params.get("ksize", 3))
            if ksize % 2 == 0:
                ksize += 1
            if ksize <= 0:
                ksize = 3
            laplace_input = image_gpu
            if image_gpu.type() != cv2.CV_32F:
                # CUDA Laplacian requires src and dst types to match; operate in float for precision.
                laplace_input = image_gpu.convertTo(cv2.CV_32F)
            lap = create_laplacian(laplace_input.type(), laplace_input.type(), ksize)
            laplace = cv2.cuda_GpuMat()
            lap.apply(laplace_input, laplace, stream)
            return _cuda_convert_scale_abs(laplace, stream)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU laplacian filter failed, falling back to CPU: %s", exc)
            return None

    if base_filter == "scharr":
        create_scharr = getattr(cv2.cuda, "createScharrFilter", None)
        if create_scharr is None:
            return None
        try:
            dx = int(params.get("dx", 1))
            dy = int(params.get("dy", 0))
            scharr = create_scharr(image_gpu.type(), cv2.CV_32F, dx, dy)
            grad = cv2.cuda_GpuMat()
            scharr.apply(image_gpu, grad, stream)
            return _cuda_convert_scale_abs(grad, stream)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU scharr filter failed, falling back to CPU: %s", exc)
            return None

    if base_filter == "median":
        create_median = getattr(cv2.cuda, "createMedianFilter", None)
        if create_median is None:
            return None
        try:
            ksize = max(3, int(params.get("ksize", 3)))
            if ksize % 2 == 0:
                ksize += 1
            median = create_median(image_gpu.type(), ksize)
            dst = cv2.cuda_GpuMat()
            median.apply(image_gpu, dst, stream)
            return dst
        except Exception as exc:  # noqa: BLE001
            logger.warning("GPU median filter failed, falling back to CPU: %s", exc)
            return None

    return None


def apply_image_filter_variant(image: np.ndarray, base_filter: str, variant: str, params: dict) -> np.ndarray:
    """
    Apply specified filter variant to image with parameters.

    Args:
        image: Input grayscale image
        base_filter: Base filter type ("original", "lines", "blobs", "sharpening", "clahe",
            "gaussian", "sobel", "laplacian", "scharr", "median", "blackhat")
        variant: Variant name ("current", "tight", "wide", etc.)
        params: Dictionary of filter parameters

    Returns:
        Filtered image
    """
    if base_filter == "original":
        return image
    elif base_filter == "lines":
        return apply_line_filter(image, **params)
    elif base_filter == "blobs":
        return apply_blob_filter(image, **params)
    elif base_filter == "sharpening":
        return apply_sharpening_filter(image, **params)
    elif base_filter == "clahe":
        return apply_clahe_filter(image, **params)
    elif base_filter == "gaussian":
        return apply_gaussian_filter(image, **params)
    elif base_filter == "sobel":
        return apply_sobel_filter(image, **params)
    elif base_filter == "laplacian":
        return apply_laplacian_filter(image, **params)
    elif base_filter == "scharr":
        return apply_scharr_filter(image, **params)
    elif base_filter == "median":
        return apply_median_filter(image, **params)
    elif base_filter == "blackhat":
        return apply_blackhat_filter(image, **params)
    elif base_filter == "frangi":
        return apply_frangi_filter(image, **params)
    elif base_filter == "ridge":
        return apply_ridge_filter(image, **params)
    elif base_filter == "coherence":
        return apply_coherence_filter(image, **params)
    elif base_filter == "tophat":
        return apply_tophat_filter(image, **params)
    else:
        raise ValueError(f"Unknown filter type: {base_filter}")


def apply_image_filter(image: np.ndarray, filter_type: str) -> np.ndarray:
    """
    Apply specified filter to image (backward compatibility function).

    Args:
        image: Input grayscale image
        filter_type: Type of filter ("original", "lines", "blobs")

    Returns:
        Filtered image
    """
    if filter_type == "original":
        return image
    elif filter_type == "lines":
        return apply_line_filter(image)
    elif filter_type == "blobs":
        return apply_blob_filter(image)
    else:
        raise ValueError(f"Unknown filter type: {filter_type}")


def get_filter_variant_suffix(base_filter: str, variant: str) -> str:
    """
    Get filename suffix for filter variant.

    Args:
        base_filter: Base filter type
        variant: Variant name

    Returns:
        Suffix string for filenames
    """
    if base_filter == "original":
        return ""
    else:
        return f"_{base_filter}_{variant}"


def get_filter_suffix(filter_type: str) -> str:
    """
    Get filename suffix for filter type (backward compatibility).

    Args:
        filter_type: Type of filter

    Returns:
        Suffix string for filenames
    """
    if filter_type == "original":
        return ""
    else:
        return f"_{filter_type}"
