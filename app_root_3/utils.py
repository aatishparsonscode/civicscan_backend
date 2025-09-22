"""
Utility functions for CivicScan pipeline.
"""
import os
import cv2
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import uuid
from typing import List, Tuple, Dict, Any
import math
from config import (
    OUTPUT_DIRS, NEAR_TOL_FRAC, MORPH_KERNEL_FRAC, POLYGON_BUFFER_FRAC,
    KEYPOINT_RADIUS_FRAC, POLYGON_THICKNESS_FRAC, FONT_SCALE_BASE,
    RANSAC_REPROJ_THRESH_FRAC, NMS_RADIUS_FRAC, MIN_FEATURES_PER_CELL,
    FILTER_TYPES
)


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
                               grid_cell_frac: float = None, min_features_per_cell: int = None) -> List:
    """
    Ensure keypoints are spatially distributed across the image using grid cells.

    Args:
        image: Input grayscale image
        initial_keypoints: List of initially detected keypoints
        grid_cell_frac: Fraction of image dimension for grid cells (default from config)
        min_features_per_cell: Minimum features per cell (default from config)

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
            if len(filtered_kps) < min_features_per_cell:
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

        # Add text label
        if polygon:
            centroid_x = int(np.mean([p[0] for p in polygon]))
            centroid_y = int(np.mean([p[1] for p in polygon]))

            score = polygon_data.get('score', 0.0)
            label = f"ID:{polygon_data.get('id', 'N/A')[:8]} S:{score:.2f}"

            cv2.putText(overlay, label, (centroid_x, centroid_y),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
            cv2.putText(overlay, label, (centroid_x, centroid_y),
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


def apply_line_filter(image: np.ndarray) -> np.ndarray:
    """
    Apply line-enhancing filter to emphasize crack edges.

    Args:
        image: Input grayscale image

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

        # Create Gabor kernel with more conservative parameters
        kernel = cv2.getGaborKernel((15, 15), sigma=2, theta=theta,
                                   lambd=8, gamma=0.7, psi=0)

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


def apply_blob_filter(image: np.ndarray) -> np.ndarray:
    """
    Apply blob-enhancing filter to emphasize potholes and surface defects.

    Args:
        image: Input grayscale image

    Returns:
        Blob-enhanced image
    """
    # Apply Gaussian blur to reduce fine texture
    blurred = cv2.GaussianBlur(image, (5, 5), 0)

    # Apply Laplacian of Gaussian (LoG) for blob detection
    # Multiple scales to detect blobs of different sizes
    scales = [1.0, 2.0, 4.0, 8.0]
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
        normalized = (normalized / normalized.max() * 255).astype(np.uint8)
        log_responses.append(normalized)

    # Combine all scales by taking maximum response
    combined = np.maximum.reduce(log_responses)

    # Apply morphological operations to clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    # Enhance contrast
    enhanced = cv2.convertScaleAbs(cleaned, alpha=1.2, beta=5)

    return enhanced


def apply_image_filter(image: np.ndarray, filter_type: str) -> np.ndarray:
    """
    Apply specified filter to image.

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


def get_filter_suffix(filter_type: str) -> str:
    """
    Get filename suffix for filter type.

    Args:
        filter_type: Type of filter

    Returns:
        Suffix string for filenames
    """
    if filter_type == "original":
        return ""
    else:
        return f"_{filter_type}"