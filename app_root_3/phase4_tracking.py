"""
Phase 4: Cross-frame crack tracking with persistent IDs.
"""
import cv2
import numpy as np
import os
from typing import List, Dict, Any, Tuple, Set, Optional
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from shapely.geometry import Polygon, Point

from config import (
    NEAR_TOL_FRAC, MATCHING_ALPHA, MATCHING_BETA,
    MIN_SHARED_PIXELS_PERCENTAGE, MIN_FRAME_AREA_PERCENTAGE,
    TRACK_COLOR_ALPHA, OVERLAP_HIGHLIGHT_COLOR, GHOST_POLYGON_ALPHA,
    SHOW_PIXEL_VECTORS, VECTOR_SUBSAMPLE_RATE, TIMELINE_HEIGHT
)
from schemas import (
    TrackFrame, TrackProvenance, CrackTrack, load_json, save_json
)
from utils import (
    points_inside_or_near_polygon, warp_polygon_by_homography,
    warp_polygon_by_affine, compute_polygon_iou, bbox_of_polygon,
    draw_polygon_overlay, should_save_debug_outputs
)
from resource_monitor import PhaseResourceTracker

logger = logging.getLogger(__name__)


class CrackTracker:
    """Track cracks across frames using pixel-based polygon association."""

    def __init__(self):
        self.tracks: Dict[int, Dict[int, List[Dict]]] = {}  # crack_id -> {frame_id -> [polygons]}
        self.next_crack_id = 0
        self.crack_owner: Dict[Tuple[int, str], int] = {}  # (frame_id, polygon_id) -> crack_id
        # Track class label (strict class consistency)
        self.track_class: Dict[int, str] = {}

        # Memory optimization: caching and reuse
        self.dense_flow_cache: Dict[Tuple[int, int], Dict] = {}  # (frame_A, frame_B) -> flow_data
        self.polygon_pixel_cache: Dict[str, Set[Tuple[int, int]]] = {}  # polygon_hash -> pixels

    def load_dense_flow_cached(self, frame_A_id: int, frame_B_id: int,
                              dense_flow_dir: str) -> Optional[Dict]:
        """
        Load dense flow data with caching to prevent redundant disk reads.

        Args:
            frame_A_id: Source frame ID
            frame_B_id: Target frame ID
            dense_flow_dir: Directory containing dense flow files

        Returns:
            Dense flow data dictionary or None if not found
        """
        cache_key = (frame_A_id, frame_B_id)

        # Check cache first
        if cache_key in self.dense_flow_cache:
            return self.dense_flow_cache[cache_key]

        # Load from disk
        dense_flow_file = f"flow_{frame_A_id:06d}_{frame_B_id:06d}.npy"
        dense_flow_path = os.path.join(dense_flow_dir, dense_flow_file)

        if os.path.exists(dense_flow_path):
            dense_flow_array = np.load(dense_flow_path)
            flow_data = {
                'flow_array': dense_flow_array,
                'image_height': dense_flow_array.shape[0],
                'image_width': dense_flow_array.shape[1]
            }

            # Cache for future use
            self.dense_flow_cache[cache_key] = flow_data
            logger.debug(f"Cached dense flow: {dense_flow_file} (shape: {dense_flow_array.shape})")
            return flow_data
        else:
            # Cache the failure to avoid repeated disk checks
            self.dense_flow_cache[cache_key] = None
            logger.warning(f"Dense flow data not found: {dense_flow_file}")
            return None

    def cleanup_old_cache(self, current_frame_id: int, keep_window: int = 5):
        """
        Clean up old cached data to prevent memory accumulation.

        Args:
            current_frame_id: Current frame being processed
            keep_window: Number of recent frames to keep in cache
        """
        # Remove dense flow cache entries older than keep_window
        keys_to_remove = [
            key for key in self.dense_flow_cache.keys()
            if key and key[1] < current_frame_id - keep_window
        ]

        for key in keys_to_remove:
            if key in self.dense_flow_cache:
                del self.dense_flow_cache[key]

        # Clean polygon pixel cache periodically (keep most recent polygons)
        if len(self.polygon_pixel_cache) > 1000:  # Arbitrary limit
            # Keep only half the cache entries
            items = list(self.polygon_pixel_cache.items())
            self.polygon_pixel_cache = dict(items[-500:])

        if keys_to_remove:
            logger.debug(f"Cleaned {len(keys_to_remove)} old cache entries for frame {current_frame_id}")

    def extract_polygon_pixels(self, polygon: List[Tuple[float, float]],
                              image_shape: Tuple[int, int]) -> Set[Tuple[int, int]]:
        """
        Extract all pixel coordinates within a polygon using optimized bounding box approach.

        Args:
            polygon: List of (x, y) coordinates defining the polygon
            image_shape: (height, width) of the image

        Returns:
            Set of (x, y) pixel coordinates within the polygon
        """
        if len(polygon) < 3:
            return set()

        height, width = image_shape
        poly_array = np.array(polygon, dtype=np.float32)

        # Get bounding box to minimize mask size
        min_x, min_y = np.min(poly_array, axis=0)
        max_x, max_y = np.max(poly_array, axis=0)

        # Ensure bounding box is within image bounds
        min_x = max(0, int(np.floor(min_x)))
        min_y = max(0, int(np.floor(min_y)))
        max_x = min(width - 1, int(np.ceil(max_x)))
        max_y = min(height - 1, int(np.ceil(max_y)))

        # Calculate bounding box dimensions
        bbox_width = max_x - min_x + 1
        bbox_height = max_y - min_y + 1

        if bbox_width <= 0 or bbox_height <= 0:
            return set()

        # Create small mask only for bounding box (massive memory savings)
        bbox_mask = np.zeros((bbox_height, bbox_width), dtype=np.uint8)

        # Adjust polygon coordinates to bounding box space
        adjusted_poly = poly_array - [min_x, min_y]
        adjusted_poly_int = adjusted_poly.astype(np.int32)

        # Fill polygon in small mask
        cv2.fillPoly(bbox_mask, [adjusted_poly_int], 255)

        # Get pixel coordinates where mask is non-zero
        y_coords, x_coords = np.where(bbox_mask > 0)

        # Convert back to global image coordinates
        global_x_coords = x_coords + min_x
        global_y_coords = y_coords + min_y
        pixels = set(zip(global_x_coords, global_y_coords))

        return pixels

    def map_pixels_via_dense_flow(self, pixels: Set[Tuple[int, int]],
                                 dense_flow_data: Dict) -> Set[Tuple[int, int]]:
        """
        Map pixels from frame A to frame B using dense flow data (vectorized).

        Args:
            pixels: Set of (x, y) pixel coordinates from frame A
            dense_flow_data: Dense flow field data (numpy array format)

        Returns:
            Set of mapped (x, y) pixel coordinates in frame B
        """
        if not dense_flow_data or 'flow_array' not in dense_flow_data:
            return set()

        flow_array = dense_flow_data['flow_array']
        image_height = dense_flow_data['image_height']
        image_width = dense_flow_data['image_width']

        if not pixels:
            return set()

        # Convert pixel coordinates to numpy arrays for vectorized operations
        pixel_coords = np.array(list(pixels), dtype=np.int32)
        x_coords = pixel_coords[:, 0]
        y_coords = pixel_coords[:, 1]

        # Vectorized bounds checking for input coordinates
        valid_input_mask = (
            (x_coords >= 0) & (x_coords < image_width) &
            (y_coords >= 0) & (y_coords < image_height)
        )

        if not np.any(valid_input_mask):
            return set()

        # Filter to valid coordinates
        valid_x = x_coords[valid_input_mask]
        valid_y = y_coords[valid_input_mask]

        # Vectorized flow vector lookup
        flow_vectors = flow_array[valid_y, valid_x]  # Shape: (N, 2)

        # Vectorized flow application
        new_x = valid_x + flow_vectors[:, 0].astype(np.int32)
        new_y = valid_y + flow_vectors[:, 1].astype(np.int32)

        # Vectorized bounds checking for output coordinates
        valid_output_mask = (
            (new_x >= 0) & (new_x < image_width) &
            (new_y >= 0) & (new_y < image_height)
        )

        # Filter to valid mapped coordinates
        final_x = new_x[valid_output_mask]
        final_y = new_y[valid_output_mask]

        # Convert back to set format
        mapped_pixels = set(zip(final_x, final_y))
        return mapped_pixels

    def compute_pixel_overlap(self, pixels_A: Set[Tuple[int, int]],
                             pixels_B: Set[Tuple[int, int]],
                             image_shape: Tuple[int, int]) -> Tuple[float, float]:
        """
        Compute pixel overlap between two sets of pixels using optimized operations.

        Args:
            pixels_A: Pixels from polygon A (or mapped from A)
            pixels_B: Pixels from polygon B
            image_shape: (height, width) of the image

        Returns:
            Tuple of (percentage of A pixels in B, percentage of frame area)
        """
        if not pixels_A or not pixels_B:
            return 0.0, 0.0

        # For small pixel sets, use fast set intersection
        if len(pixels_A) < 1000 and len(pixels_B) < 1000:
            overlap_pixels = pixels_A.intersection(pixels_B)
            overlap_count = len(overlap_pixels)
        else:
            # For large pixel sets, use NumPy boolean arrays for better performance
            overlap_count = self._compute_overlap_vectorized(pixels_A, pixels_B, image_shape)

        # Calculate percentage of A pixels that overlap with B
        pixels_A_count = len(pixels_A)
        percentage_of_A = (overlap_count / pixels_A_count) * 100.0 if pixels_A_count > 0 else 0.0

        # Calculate percentage of frame area
        height, width = image_shape
        total_frame_pixels = height * width
        percentage_of_frame = (overlap_count / total_frame_pixels) * 100.0 if total_frame_pixels > 0 else 0.0

        return percentage_of_A, percentage_of_frame

    def _compute_overlap_vectorized(self, pixels_A: Set[Tuple[int, int]],
                                   pixels_B: Set[Tuple[int, int]],
                                   image_shape: Tuple[int, int]) -> int:
        """
        Compute pixel overlap using efficient array operations without full-size masks.

        Args:
            pixels_A: First set of pixels
            pixels_B: Second set of pixels
            image_shape: (height, width) of the image

        Returns:
            Number of overlapping pixels
        """
        # Convert to sorted numpy arrays for efficient intersection
        # Use int64 to safely encode (x,y) coordinates as single integers
        _, width = image_shape

        # Encode (x,y) as single integers: y * width + x
        coords_A = np.array([y * width + x for x, y in pixels_A], dtype=np.int64)
        coords_B = np.array([y * width + x for x, y in pixels_B], dtype=np.int64)

        # Sort arrays for efficient intersection
        coords_A_sorted = np.sort(coords_A)
        coords_B_sorted = np.sort(coords_B)

        # Find intersection using NumPy's intersect1d (much faster than Python sets for large arrays)
        intersection = np.intersect1d(coords_A_sorted, coords_B_sorted, assume_unique=True)

        return len(intersection)

    def _predict_polygon_with_dense_flow(
        self,
        polygon: List[Tuple[float, float]],
        image_shape: Tuple[int, int],
        dense_flow_data: Optional[Dict]
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Predict polygon position in the next frame using dense flow mapping.

        Args:
            polygon: Polygon coordinates in the current frame
            image_shape: (height, width) of the image
            dense_flow_data: Dense flow information for the frame pair

        Returns:
            List of (x, y) coordinates for the predicted polygon or ``None`` if unavailable
        """
        if dense_flow_data is None:
            return None

        pixels = self.extract_polygon_pixels(polygon, image_shape)
        if not pixels:
            return None

        mapped_pixels = self.map_pixels_via_dense_flow(pixels, dense_flow_data)
        if not mapped_pixels:
            return None

        height, width = image_shape
        mask = np.zeros((height, width), dtype=np.uint8)
        for x, y in mapped_pixels:
            if 0 <= x < width and 0 <= y < height:
                mask[y, x] = 255

        if not np.any(mask):
            return None

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) < 1.0:
            return None

        epsilon = max(1.0, 0.01 * cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, epsilon, True)
        predicted_polygon = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]

        return predicted_polygon if predicted_polygon else None

    def initialize_from_frame(self, frame_id: int, polygons: List[Dict]):
        """
        Initialize tracks from the first frame.

        Args:
            frame_id: First frame ID
            polygons: List of polygon dictionaries
        """
        logger.info(f"Initializing {len(polygons)} tracks from frame {frame_id}")

        for polygon_data in polygons:
            crack_id = self.next_crack_id
            self.next_crack_id += 1

            self.tracks[crack_id] = {frame_id: [polygon_data]}
            self.crack_owner[(frame_id, polygon_data['id'])] = crack_id
            # Initialize track class
            cls = polygon_data.get('class') or polygon_data.get('class_name') or 'unknown'
            self.track_class[crack_id] = cls

    def map_keypoints_to_frame(self, keypoints: List[Tuple[float, float]],
                              transform_matrix: np.ndarray,
                              transform_type: str) -> List[Tuple[float, float]]:
        """
        Map keypoints from frame A to frame B using transformation.

        Args:
            keypoints: List of (x, y) coordinates
            transform_matrix: Transformation matrix
            transform_type: "HOMOGRAPHY" or "AFFINE"

        Returns:
            List of mapped (x, y) coordinates
        """
        if not keypoints or transform_matrix is None:
            return []

        if transform_type == "HOMOGRAPHY":
            return self._map_by_homography(keypoints, transform_matrix)
        elif transform_type == "AFFINE":
            return self._map_by_affine(keypoints, transform_matrix)
        else:
            return keypoints  # No transformation

    def _map_by_homography(self, points: List[Tuple[float, float]], H: np.ndarray) -> List[Tuple[float, float]]:
        """Map points using homography."""
        if len(points) == 0:
            return []

        # Convert to homogeneous coordinates
        points_array = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

        # Apply homography
        mapped_points = cv2.perspectiveTransform(points_array, H)

        # Convert back to list of tuples
        return [(float(p[0][0]), float(p[0][1])) for p in mapped_points]

    def _map_by_affine(self, points: List[Tuple[float, float]], A: np.ndarray) -> List[Tuple[float, float]]:
        """Map points using affine transformation."""
        if len(points) == 0:
            return []

        # Convert to numpy array
        points_array = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

        # Apply affine transformation
        mapped_points = cv2.transform(points_array, A)

        # Convert back to list of tuples
        return [(float(p[0][0]), float(p[0][1])) for p in mapped_points]

    def _build_associations_for_polygon(
        self,
        frame_A_id: int,
        poly_A: Dict,
        polygons_B: List[Dict],
        polygon_B_pixels: Dict[str, Set[Tuple[int, int]]],
        image_shape: Tuple[int, int],
        dense_flow_data: Optional[Dict]
    ) -> List[Tuple[int, str, float, float, float, int, int, int]]:
        """Compute association candidates for a single polygon in frame A."""
        associations: List[Tuple[int, str, float, float, float, int, int, int]] = []

        crack_id = self.crack_owner.get((frame_A_id, poly_A['id']))
        if crack_id is None:
            return associations

        class_A = poly_A.get('class') or poly_A.get('class_name') or 'unknown'
        track_cls = self.track_class.get(crack_id, class_A)
        if track_cls != class_A:
            return associations

        pixels_A = self.extract_polygon_pixels(poly_A['polygon'], image_shape)
        if not pixels_A:
            return associations

        if dense_flow_data:
            mapped_pixels_A = self.map_pixels_via_dense_flow(pixels_A, dense_flow_data)
        else:
            mapped_pixels_A = pixels_A

        if not mapped_pixels_A:
            return associations

        for poly_B in polygons_B:
            class_B = poly_B.get('class') or poly_B.get('class_name') or 'unknown'
            if class_A != class_B:
                continue

            pixels_B = polygon_B_pixels.get(poly_B['id'])
            if not pixels_B:
                continue

            percentage_of_A, percentage_of_frame = self.compute_pixel_overlap(
                mapped_pixels_A, pixels_B, image_shape
            )

            if percentage_of_A > 0 or percentage_of_frame > 0:
                overlap_pixels = mapped_pixels_A.intersection(pixels_B)
                overlap_count = len(overlap_pixels)
                source_pixel_count = len(mapped_pixels_A)
                target_pixel_count = len(pixels_B)
                score = percentage_of_A + percentage_of_frame * 1000

                associations.append(
                    (
                        crack_id,
                        poly_B['id'],
                        score,
                        percentage_of_A,
                        percentage_of_frame,
                        overlap_count,
                        source_pixel_count,
                        target_pixel_count,
                    )
                )

        return associations

    def find_keypoints_near_polygon(self, keypoint_pairs: List[Dict],
                                   polygon: List[Tuple[float, float]],
                                   image_shape: Tuple[int, int],
                                   frame_side: str = 'A') -> List[Tuple[float, float]]:
        """
        Find keypoints that are inside or near a polygon.

        Args:
            keypoint_pairs: List of keypoint match dictionaries
            polygon: Polygon coordinates
            image_shape: (height, width) of image
            frame_side: 'A' or 'B' to specify which frame's keypoints to use

        Returns:
            List of keypoints near the polygon
        """
        keypoints = []
        for match in keypoint_pairs:
            if frame_side == 'A':
                kp = (match['kp_A']['x'], match['kp_A']['y'])
            else:
                kp = (match['kp_B']['x'], match['kp_B']['y'])
            keypoints.append(kp)

        return points_inside_or_near_polygon(keypoints, polygon, image_shape)

    def compute_matching_score(self, polygon_A: List[Tuple[float, float]],
                              polygon_B: List[Tuple[float, float]],
                              mapped_keypoints: List[Tuple[float, float]],
                              image_shape: Tuple[int, int],
                              transform_matrix: np.ndarray,
                              transform_type: str) -> float:
        """
        Compute matching score between two polygons.

        Args:
            polygon_A: Source polygon
            polygon_B: Target polygon
            mapped_keypoints: Keypoints mapped from A to B
            image_shape: Image dimensions
            transform_matrix: Transformation matrix
            transform_type: Type of transformation

        Returns:
            Matching score
        """
        # Count mapped keypoints that fall in or near polygon B
        keypoints_in_B = points_inside_or_near_polygon(mapped_keypoints, polygon_B, image_shape)
        keypoint_count = len(keypoints_in_B)

        # Compute IoU between warped polygon A and polygon B
        if transform_matrix is not None:
            if transform_type == "HOMOGRAPHY":
                warped_poly_A = warp_polygon_by_homography(polygon_A, transform_matrix)
            elif transform_type == "AFFINE":
                warped_poly_A = warp_polygon_by_affine(polygon_A, transform_matrix)
            else:
                warped_poly_A = polygon_A
        else:
            warped_poly_A = polygon_A

        iou = compute_polygon_iou(warped_poly_A, polygon_B)

        # Combined score
        score = MATCHING_ALPHA * keypoint_count + MATCHING_BETA * iou

        return score

    def match_polygons_via_pixels(self, frame_A_id: int, frame_B_id: int,
                                 polygons_A: List[Dict], polygons_B: List[Dict],
                                 image_shape: Tuple[int, int],
                                 dense_flow_data: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Match polygons from frame A to frame B using pixel-based association.

        Args:
            frame_A_id: Source frame ID
            frame_B_id: Target frame ID
            polygons_A: Polygons from frame A
            polygons_B: Polygons from frame B
            image_shape: Image dimensions
            dense_flow_data: Optional dense flow data for pixel mapping

        Returns:
            Matching statistics
        """
        # Pre-extract pixels for all polygons in frame B
        polygon_B_pixels = {}
        for poly_B in polygons_B:
            polygon_B_coords = poly_B['polygon']
            pixels_B = self.extract_polygon_pixels(polygon_B_coords, image_shape)
            polygon_B_pixels[poly_B['id']] = pixels_B

        associations: List[Tuple[int, str, float, float, float, int, int, int]] = []

        if polygons_A:
            thread_env = os.environ.get("CIVICSCAN_PHASE4_THREADS")
            if thread_env:
                try:
                    requested_threads = int(thread_env)
                except ValueError:
                    requested_threads = 0
                max_workers = max(1, requested_threads)
            else:
                cpu_default = os.cpu_count() or 1
                max_workers = max(1, min(len(polygons_A), cpu_default))

            max_workers = min(max_workers, len(polygons_A)) if polygons_A else 1

            if max_workers <= 1:
                for poly_A in polygons_A:
                    associations.extend(
                        self._build_associations_for_polygon(
                            frame_A_id,
                            poly_A,
                            polygons_B,
                            polygon_B_pixels,
                            image_shape,
                            dense_flow_data,
                        )
                    )
            else:
                logger.debug(
                    "Using %d threads for pixel overlap matching on frame %d→%d",
                    max_workers,
                    frame_A_id,
                    frame_B_id,
                )

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_map = {
                        executor.submit(
                            self._build_associations_for_polygon,
                            frame_A_id,
                            poly_A,
                            polygons_B,
                            polygon_B_pixels,
                            image_shape,
                            dense_flow_data,
                        ): poly_A.get('id', 'unknown')
                        for poly_A in polygons_A
                    }

                    for future in as_completed(future_map):
                        poly_id = future_map[future]
                        try:
                            associations.extend(future.result())
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Pixel overlap worker failed for frame %d polygon %s: %s",
                                frame_A_id,
                                poly_id,
                                exc,
                            )

        # Sort associations by score (highest first)
        associations.sort(key=lambda x: x[2], reverse=True)

        # Track assignments to support many-to-one and one-to-many
        crack_assignments = defaultdict(list)  # crack_id -> list of polygon_B_ids
        polygon_assignments = defaultdict(list)  # polygon_B_id -> list of crack_ids

        assignments = []

        for association in associations:
            crack_id, poly_B_id, score, perc_A, perc_frame, overlap_count, source_count, target_count = association
            # Always allow the assignment (supports many-to-one and one-to-many)
            # Store detailed overlap information for analysis
            assignment_details = {
                'crack_id': crack_id,
                'poly_B_id': poly_B_id,
                'score': score,
                'percentage_of_A': perc_A,
                'percentage_of_frame': perc_frame,
                'overlap_pixel_count': overlap_count,
                'source_pixel_count': source_count,
                'target_pixel_count': target_count
            }
            assignments.append(assignment_details)
            crack_assignments[crack_id].append(poly_B_id)
            polygon_assignments[poly_B_id].append(crack_id)

        # Update tracks with assignments
        for assignment in assignments:
            crack_id = assignment['crack_id']
            poly_B_id = assignment['poly_B_id']
            score = assignment['score']
            # Find the polygon data
            poly_B_data = None
            for poly in polygons_B:
                if poly['id'] == poly_B_id:
                    poly_B_data = poly
                    break

            if poly_B_data:
                # Handle many-to-one: if polygon B is associated with multiple cracks,
                # merge them under the lowest crack ID
                associated_cracks = polygon_assignments[poly_B_id]
                if len(associated_cracks) > 1:
                    # Strict class: only cracks with same class as poly_B
                    class_B = poly_B_data.get('class') or poly_B_data.get('class_name') or 'unknown'
                    consistent = [cid for cid in associated_cracks if self.track_class.get(cid, class_B) == class_B]
                    if consistent:
                        target_crack_id = min(consistent)
                    else:
                        target_crack_id = None

                    for source_crack_id in (consistent if consistent else []):
                        if source_crack_id != target_crack_id:
                            # Merge source_crack_id into target_crack_id
                            if source_crack_id in self.tracks:
                                for merge_frame_id, merge_polygons in self.tracks[source_crack_id].items():
                                    if target_crack_id not in self.tracks:
                                        self.tracks[target_crack_id] = {}
                                    if merge_frame_id not in self.tracks[target_crack_id]:
                                        self.tracks[target_crack_id][merge_frame_id] = []
                                    self.tracks[target_crack_id][merge_frame_id].extend(merge_polygons)

                                    # Update ownership
                                    for merge_poly in merge_polygons:
                                        self.crack_owner[(merge_frame_id, merge_poly['id'])] = target_crack_id

                                # Remove the merged track
                                del self.tracks[source_crack_id]
                                # Cleanup class map
                                if source_crack_id in self.track_class:
                                    del self.track_class[source_crack_id]

                    if target_crack_id is not None:
                        crack_id = target_crack_id
                        self.track_class[target_crack_id] = class_B
                    else:
                        # No class-consistent merge; require class match to add B to existing crack
                        if self.track_class.get(crack_id) != (poly_B_data.get('class') or poly_B_data.get('class_name') or 'unknown'):
                            continue

                # Add to existing track
                if crack_id not in self.tracks:
                    self.tracks[crack_id] = {}
                if frame_B_id not in self.tracks[crack_id]:
                    self.tracks[crack_id][frame_B_id] = []

                self.tracks[crack_id][frame_B_id].append(poly_B_data)
                self.crack_owner[(frame_B_id, poly_B_id)] = crack_id
                # Ensure class is set for crack_id
                clsB = poly_B_data.get('class') or poly_B_data.get('class_name') or 'unknown'
                if crack_id not in self.track_class:
                    self.track_class[crack_id] = clsB

        # Create new tracks for unassigned polygons in frame B
        assigned_polygon_B_ids = set(assignment['poly_B_id'] for assignment in assignments)
        new_tracks = 0

        for poly_B in polygons_B:
            if poly_B['id'] not in assigned_polygon_B_ids:
                crack_id = self.next_crack_id
                self.next_crack_id += 1

                self.tracks[crack_id] = {frame_B_id: [poly_B]}
                self.crack_owner[(frame_B_id, poly_B['id'])] = crack_id
                # Set class for new track
                clsB = poly_B.get('class') or poly_B.get('class_name') or 'unknown'
                self.track_class[crack_id] = clsB
                new_tracks += 1

        # Calculate statistics
        one_to_many_count = sum(1 for crack_assignments_list in crack_assignments.values() if len(crack_assignments_list) > 1)
        many_to_one_count = sum(1 for polygon_assignments_list in polygon_assignments.values() if len(polygon_assignments_list) > 1)

        # Calculate overlap statistics for stats
        overlap_stats = {}
        if assignments:
            overlap_counts = [a['overlap_pixel_count'] for a in assignments]
            overlap_percentages = [a['percentage_of_A'] for a in assignments]
            overlap_stats = {
                "avg_overlap_pixels": sum(overlap_counts) / len(overlap_counts),
                "max_overlap_pixels": max(overlap_counts),
                "min_overlap_pixels": min(overlap_counts),
                "avg_overlap_percentage": sum(overlap_percentages) / len(overlap_percentages),
                "max_overlap_percentage": max(overlap_percentages),
                "min_overlap_percentage": min(overlap_percentages),
                "total_associations_considered": len(associations)
            }

        stats = {
            "frame_pair": [frame_A_id, frame_B_id],
            "polygons_A": len(polygons_A),
            "polygons_B": len(polygons_B),
            "assignments": len(assignments),
            "new_tracks": new_tracks,
            "one_to_many": one_to_many_count,
            "many_to_one": many_to_one_count,
            "used_dense_flow": dense_flow_data is not None,
            "overlap_statistics": overlap_stats,
            "threshold_removal": "removed_min_thresholds_record_all_overlaps"
        }

        # Log detailed overlap statistics
        if overlap_stats:
            logger.info(f"Pixel-based matching ({frame_A_id},{frame_B_id}): "
                       f"{len(assignments)} assignments, {new_tracks} new tracks, "
                       f"{one_to_many_count} one-to-many, {many_to_one_count} many-to-one")
            logger.info(f"Overlap stats: avg={overlap_stats['avg_overlap_pixels']:.1f} pixels "
                       f"({overlap_stats['avg_overlap_percentage']:.2f}%), "
                       f"max={overlap_stats['max_overlap_pixels']} pixels "
                       f"({overlap_stats['max_overlap_percentage']:.2f}%), "
                       f"considered {overlap_stats['total_associations_considered']} total associations")
        else:
            logger.info(f"Pixel-based matching ({frame_A_id},{frame_B_id}): "
                       f"0 assignments, {new_tracks} new tracks")

        return stats

    def filter_associations_by_overlap(self, associations: List[Tuple],
                                     strategy: str = "highest_percentage") -> List[Tuple]:
        """
        Filter associations based on overlap quality for post-processing analysis.

        Args:
            associations: List of association tuples with overlap data
            strategy: Filtering strategy - "highest_percentage", "highest_absolute", "all"

        Returns:
            Filtered list of associations
        """
        if not associations or strategy == "all":
            return associations

        if strategy == "highest_percentage":
            # Group by crack_id and keep only highest percentage overlap for each
            crack_best = {}
            for assoc in associations:
                crack_id, poly_B_id, score, perc_A, perc_frame, overlap_count, source_count, target_count = assoc
                if crack_id not in crack_best or perc_A > crack_best[crack_id][3]:
                    crack_best[crack_id] = assoc
            return list(crack_best.values())

        elif strategy == "highest_absolute":
            # Group by crack_id and keep only highest absolute overlap count for each
            crack_best = {}
            for assoc in associations:
                crack_id, poly_B_id, score, perc_A, perc_frame, overlap_count, source_count, target_count = assoc
                if crack_id not in crack_best or overlap_count > crack_best[crack_id][5]:
                    crack_best[crack_id] = assoc
            return list(crack_best.values())

        return associations

    def visualize_pixel_overlap(self, image: np.ndarray,
                               pixels_A: Set[Tuple[int, int]],
                               pixels_B: Set[Tuple[int, int]],
                               mapped_pixels_A: Set[Tuple[int, int]]) -> np.ndarray:
        """
        Create visualization showing pixel overlap between polygons.

        Args:
            image: Base image
            pixels_A: Original pixels from polygon A
            pixels_B: Pixels from polygon B
            mapped_pixels_A: Mapped pixels from A (via dense flow)

        Returns:
            Overlay image showing pixel overlaps
        """
        overlay = image.copy()

        # Calculate overlaps
        overlap_pixels = mapped_pixels_A.intersection(pixels_B)

        # Create colored overlays for different pixel sets
        for x, y in pixels_A:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                # Original polygon A pixels in blue
                overlay[y, x] = (255, 0, 0)  # Blue

        for x, y in pixels_B:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                # Polygon B pixels in green
                overlay[y, x] = (0, 255, 0)  # Green

        for x, y in mapped_pixels_A:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                # Mapped A pixels in yellow
                overlay[y, x] = (0, 255, 255)  # Yellow

        for x, y in overlap_pixels:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                # Overlapping pixels in bright cyan
                overlay[y, x] = OVERLAP_HIGHLIGHT_COLOR  # Bright cyan

        # Blend with original image
        result = cv2.addWeighted(image, 1.0 - TRACK_COLOR_ALPHA, overlay, TRACK_COLOR_ALPHA, 0)

        return result

    def create_overlap_detail_overlay(self, image: np.ndarray,
                                     polygon_A: List[Tuple[float, float]],
                                     polygon_B: List[Tuple[float, float]],
                                     mapped_pixels_A: Set[Tuple[int, int]],
                                     overlap_stats: Tuple[float, float],
                                     crack_id: int,
                                     frame_A_id: int,
                                     frame_B_id: int,
                                     dense_flow_vectors: List[Tuple] = None) -> np.ndarray:
        """
        Create detailed overlap visualization with statistics and flow vectors.

        Args:
            image: Base frame image
            polygon_A: Previous frame polygon coordinates
            polygon_B: Current frame polygon coordinates
            mapped_pixels_A: Mapped pixels from A to B
            overlap_stats: (percentage_of_A, percentage_of_frame)
            crack_id: Track crack ID
            frame_A_id: Previous frame ID
            frame_B_id: Current frame ID
            dense_flow_vectors: Optional flow vectors to display

        Returns:
            Detailed overlay image
        """
        overlay = image.copy()
        height, width = image.shape[:2]

        # Extract pixel sets
        pixels_A = self.extract_polygon_pixels(polygon_A, (height, width))
        pixels_B = self.extract_polygon_pixels(polygon_B, (height, width))

        # Create pixel overlap visualization
        pixel_overlay = self.visualize_pixel_overlap(image, pixels_A, pixels_B, mapped_pixels_A)

        # Draw polygon outlines
        thickness = max(2, width // 1000)

        # Draw previous frame polygon as ghost (outlined)
        if polygon_A:
            pts_A = np.array(polygon_A, dtype=np.int32)
            cv2.polylines(pixel_overlay, [pts_A], isClosed=True,
                         color=(128, 128, 128), thickness=thickness, lineType=cv2.LINE_AA)

        # Draw current frame polygon as solid outline
        if polygon_B:
            pts_B = np.array(polygon_B, dtype=np.int32)
            cv2.polylines(pixel_overlay, [pts_B], isClosed=True,
                         color=(255, 255, 255), thickness=thickness, lineType=cv2.LINE_AA)

        # Draw dense flow vectors if available
        if dense_flow_vectors and SHOW_PIXEL_VECTORS:
            # Subsample vectors for clarity
            step = max(1, int(1.0 / VECTOR_SUBSAMPLE_RATE))
            subsampled_vectors = dense_flow_vectors[::step]

            for vector_data in subsampled_vectors:
                if len(vector_data) >= 4:
                    x1, y1, dx, dy = vector_data[:4]
                    x2, y2 = int(x1 + dx), int(y1 + dy)
                    x1, y1 = int(x1), int(y1)

                    if (0 <= x1 < width and 0 <= y1 < height and
                        0 <= x2 < width and 0 <= y2 < height):
                        cv2.arrowedLine(pixel_overlay, (x1, y1), (x2, y2),
                                       color=(255, 0, 255), thickness=1, tipLength=0.3)

        # Add text statistics
        font_scale = max(0.5, width / 2000)
        font_thickness = max(1, width // 1000)

        # Background for text
        text_bg_height = 120
        text_bg = np.zeros((text_bg_height, width, 3), dtype=np.uint8)
        text_bg[:] = (0, 0, 0)  # Black background

        # Add text information
        percentage_A, percentage_frame = overlap_stats
        texts = [
            f"Crack {crack_id:06d}: Frame {frame_A_id} -> {frame_B_id}",
            f"Overlap: {percentage_A:.1f}% of source polygon",
            f"Frame coverage: {percentage_frame:.4f}% of total frame",
            f"Pixels A: {len(pixels_A)}, B: {len(pixels_B)}, Overlap: {len(mapped_pixels_A.intersection(pixels_B))}"
        ]

        for i, text in enumerate(texts):
            y_pos = 25 + i * 25
            cv2.putText(text_bg, text, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)

        # Combine image with text overlay
        result = np.vstack([pixel_overlay, text_bg])

        return result

    def create_track_timeline(self, crack_id: int, frames_dir: str = "video_frames") -> np.ndarray:
        """
        Create timeline visualization showing crack evolution across all frames.

        Args:
            crack_id: Track ID to visualize
            frames_dir: Directory containing frame images

        Returns:
            Timeline image showing crack evolution
        """
        if crack_id not in self.tracks:
            return np.array([])

        frame_data = self.tracks[crack_id]
        frame_ids = sorted(frame_data.keys())

        if not frame_ids:
            return np.array([])

        # Load first frame to get dimensions
        first_frame_path = os.path.join(frames_dir, f"frame_{frame_ids[0]:06d}.png")
        first_image = cv2.imread(first_frame_path)
        if first_image is None:
            return np.array([])

        height, width = first_image.shape[:2]
        timeline_width = width
        timeline_height = TIMELINE_HEIGHT * len(frame_ids)

        # Create timeline canvas
        timeline = np.zeros((timeline_height, timeline_width, 3), dtype=np.uint8)

        # Generate consistent color for this crack
        np.random.seed(crack_id)
        crack_color = (np.random.randint(50, 255), np.random.randint(50, 255), np.random.randint(50, 255))

        for i, frame_id in enumerate(frame_ids):
            y_start = i * TIMELINE_HEIGHT
            y_end = y_start + TIMELINE_HEIGHT

            # Load and resize frame
            frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
            frame_image = cv2.imread(frame_path)
            if frame_image is None:
                continue

            # Resize frame to fit timeline
            resized_frame = cv2.resize(frame_image, (timeline_width, TIMELINE_HEIGHT))
            timeline[y_start:y_end, :] = resized_frame

            # Draw crack polygons on this frame slice
            polygons_in_frame = frame_data[frame_id]
            for poly_data in polygons_in_frame:
                polygon = poly_data['polygon']
                if polygon:
                    # Scale polygon coordinates to timeline dimensions
                    scaled_polygon = []
                    for x, y in polygon:
                        scaled_x = int(x * timeline_width / width)
                        scaled_y = int(y * TIMELINE_HEIGHT / height) + y_start
                        scaled_polygon.append((scaled_x, scaled_y))

                    # Draw polygon
                    pts = np.array(scaled_polygon, dtype=np.int32)
                    cv2.fillPoly(timeline, [pts], crack_color)
                    cv2.polylines(timeline, [pts], isClosed=True,
                                 color=(255, 255, 255), thickness=2)

            # Add frame label
            cv2.putText(timeline, f"Frame {frame_id}", (10, y_start + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return timeline

    def generate_multi_track_overlays(self, frames_dir: str = "video_frames",
                                     output_dir: str = "tracks") -> None:
        """
        Generate frame overlays showing all tracks on each frame.

        Args:
            frames_dir: Directory containing frame images
            output_dir: Output directory for overlays
        """
        if not should_save_debug_outputs():
            return

        # Get all frame IDs across all tracks
        all_frame_ids = set()
        for frame_data in self.tracks.values():
            all_frame_ids.update(frame_data.keys())

        frame_ids = sorted(all_frame_ids)

        # Create output directory for multi-track overlays
        multi_track_dir = os.path.join(output_dir, "frame_overlays")
        os.makedirs(multi_track_dir, exist_ok=True)

        # Generate consistent colors for each crack
        crack_colors = {}
        np.random.seed(42)  # For reproducible colors
        for crack_id in self.tracks.keys():
            crack_colors[crack_id] = (
                np.random.randint(50, 255),
                np.random.randint(50, 255),
                np.random.randint(50, 255)
            )

        for frame_id in frame_ids:
            # Load frame image
            frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
            if not os.path.exists(frame_path):
                continue

            image = cv2.imread(frame_path)
            if image is None:
                continue

            overlay = image.copy()

            # Collect all polygons in this frame
            frame_polygons = []
            for crack_id, frame_data in self.tracks.items():
                if frame_id in frame_data:
                    for poly_data in frame_data[frame_id]:
                        frame_polygons.append({
                            'id': f"crack_{crack_id:06d}",
                            'polygon': poly_data['polygon'],
                            'score': poly_data.get('score', 0.0),
                            'class': poly_data.get('class') or poly_data.get('class_name'),
                            'crack_id': crack_id,
                            'color': crack_colors[crack_id]
                        })

            # Draw all polygons with their track colors
            thickness = max(2, image.shape[1] // 1000)
            font_scale = max(0.5, image.shape[1] / 2000)

            for poly_info in frame_polygons:
                polygon = poly_info['polygon']
                color = poly_info['color']
                crack_id = poly_info['crack_id']

                if not polygon:
                    continue

                # Draw filled polygon with transparency
                pts = np.array(polygon, dtype=np.int32)
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                overlay[mask > 0] = cv2.addWeighted(
                    overlay, 1.0 - TRACK_COLOR_ALPHA,
                    np.full_like(overlay, color), TRACK_COLOR_ALPHA, 0
                )[mask > 0]

                # Draw polygon outline
                cv2.polylines(overlay, [pts], isClosed=True,
                             color=(255, 255, 255), thickness=thickness)

                # Add crack ID label
                centroid_x = int(np.mean([p[0] for p in polygon]))
                centroid_y = int(np.mean([p[1] for p in polygon]))

                label = f"C{crack_id:03d}"
                cv2.putText(overlay, label, (centroid_x, centroid_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
                cv2.putText(overlay, label, (centroid_x, centroid_y),
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness-1))

            # Add frame info
            text = f"Frame {frame_id:06d} | {len(frame_polygons)} tracks"
            cv2.putText(overlay, text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
            cv2.putText(overlay, text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), max(1, thickness-1))

            # Save multi-track overlay
            overlay_path = os.path.join(multi_track_dir, f"frame_{frame_id:06d}_all_tracks.png")
            cv2.imwrite(overlay_path, overlay)

        logger.info(f"Generated {len(frame_ids)} multi-track overlay images")

    def draw_track_relationships(self, output_dir: str = "tracks") -> np.ndarray:
        """
        Create diagram showing track relationships (splits and merges) over time.

        Args:
            output_dir: Output directory for relationship diagram

        Returns:
            Relationship diagram image
        """
        if not should_save_debug_outputs():
            return np.array([])

        if not self.tracks:
            return np.array([])

        # Analyze track relationships
        all_frame_ids = set()
        for frame_data in self.tracks.values():
            all_frame_ids.update(frame_data.keys())

        frame_ids = sorted(all_frame_ids)
        num_frames = len(frame_ids)
        num_tracks = len(self.tracks)

        # Create diagram canvas
        canvas_width = max(1200, num_frames * 100)
        canvas_height = max(800, num_tracks * 60)
        canvas = np.ones((canvas_height, canvas_width, 3), dtype=np.uint8) * 255

        # Generate colors for tracks
        colors = {}
        np.random.seed(42)
        for crack_id in sorted(self.tracks.keys()):
            colors[crack_id] = (
                np.random.randint(50, 255),
                np.random.randint(50, 255),
                np.random.randint(50, 255)
            )

        # Draw timeline
        for i, frame_id in enumerate(frame_ids):
            x = 100 + i * (canvas_width - 200) // num_frames
            cv2.line(canvas, (x, 50), (x, canvas_height - 50), (0, 0, 0), 2)
            cv2.putText(canvas, f"F{frame_id}", (x - 15, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Draw track lifelines
        y_positions = {}
        for i, crack_id in enumerate(sorted(self.tracks.keys())):
            y = 80 + i * (canvas_height - 160) // num_tracks
            y_positions[crack_id] = y

            # Draw track line
            frame_data = self.tracks[crack_id]
            track_frames = sorted(frame_data.keys())

            if len(track_frames) > 1:
                start_x = 100 + frame_ids.index(track_frames[0]) * (canvas_width - 200) // num_frames
                end_x = 100 + frame_ids.index(track_frames[-1]) * (canvas_width - 200) // num_frames
                cv2.line(canvas, (start_x, y), (end_x, y), colors[crack_id], 4)

            # Draw track points at each frame
            for frame_id in track_frames:
                x = 100 + frame_ids.index(frame_id) * (canvas_width - 200) // num_frames
                cv2.circle(canvas, (x, y), 8, colors[crack_id], -1)
                cv2.circle(canvas, (x, y), 8, (0, 0, 0), 2)

            # Add track label
            cv2.putText(canvas, f"Track {crack_id:03d}", (10, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # Add title
        cv2.putText(canvas, "Crack Track Relationships Over Time", (canvas_width // 2 - 200, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

        return canvas

    def create_tracking_summary(self, output_dir: str = "tracks",
                               frames_dir: str = "video_frames") -> Dict[str, Any]:
        """
        Create comprehensive tracking summary with statistics and visualizations.

        Args:
            output_dir: Output directory for summary files
            frames_dir: Directory containing frame images

        Returns:
            Summary statistics dictionary
        """
        summary_dir = os.path.join(output_dir, "summary")
        os.makedirs(summary_dir, exist_ok=True)

        # Calculate tracking statistics
        total_tracks = len(self.tracks)
        total_frames = 0
        track_lengths = []
        splits_detected = 0
        merges_detected = 0

        all_frame_ids = set()
        for crack_id, frame_data in self.tracks.items():
            frame_ids = sorted(frame_data.keys())
            track_lengths.append(len(frame_ids))
            all_frame_ids.update(frame_ids)

            # Count splits (one track in frame N becomes multiple in frame N+1)
            for i in range(len(frame_ids) - 1):
                current_frame = frame_ids[i]
                next_frame = frame_ids[i + 1]
                current_polygons = len(frame_data[current_frame])
                next_polygons = len(frame_data.get(next_frame, []))
                if next_polygons > current_polygons:
                    splits_detected += (next_polygons - current_polygons)

        total_frames = len(all_frame_ids)

        save_debug = should_save_debug_outputs()

        if save_debug:
            relationship_diagram = self.draw_track_relationships(output_dir)
            if relationship_diagram.size > 0:
                relationship_path = os.path.join(summary_dir, "track_relationships.png")
                cv2.imwrite(relationship_path, relationship_diagram)

            for crack_id in self.tracks.keys():
                timeline = self.create_track_timeline(crack_id, frames_dir)
                if timeline.size > 0:
                    timeline_path = os.path.join(summary_dir, f"timeline_crack_{crack_id:06d}.png")
                    cv2.imwrite(timeline_path, timeline)

        # Create summary statistics
        summary_stats = {
            "total_tracks": total_tracks,
            "total_frames": total_frames,
            "average_track_length": np.mean(track_lengths) if track_lengths else 0,
            "longest_track": max(track_lengths) if track_lengths else 0,
            "shortest_track": min(track_lengths) if track_lengths else 0,
            "splits_detected": splits_detected,
            "merges_detected": merges_detected,
            "tracking_method": "pixel_overlap+dense_flow",
            "tracks_by_length": {
                "1_frame": sum(1 for length in track_lengths if length == 1),
                "2-5_frames": sum(1 for length in track_lengths if 2 <= length <= 5),
                "6-10_frames": sum(1 for length in track_lengths if 6 <= length <= 10),
                "10+_frames": sum(1 for length in track_lengths if length > 10)
            }
        }

        # Save summary statistics
        summary_path = os.path.join(summary_dir, "tracking_statistics.json")
        save_json(summary_stats, summary_path)

        logger.info(f"Created tracking summary: {total_tracks} tracks across {total_frames} frames")
        logger.info(f"Average track length: {summary_stats['average_track_length']:.1f} frames")

        return summary_stats

    def export_tracks(self, output_dir: str = "tracks"):
        """
        Export all tracks to JSON files.

        Args:
            output_dir: Output directory for track files
        """
        os.makedirs(output_dir, exist_ok=True)

        for crack_id, frame_data in self.tracks.items():
            # Create track directory
            track_dir = os.path.join(output_dir, f"crack_{crack_id:06d}")
            os.makedirs(track_dir, exist_ok=True)

            # Build track frames
            track_frames = []
            frame_ids = sorted(frame_data.keys())

            for frame_id in frame_ids:
                polygons_in_frame = frame_data[frame_id]

                # Combine all polygons for this crack in this frame
                all_polygons = []
                all_classes = []
                total_area = 0.0
                total_score = 0.0
                total_weight = 0.0

                for poly_data in polygons_in_frame:
                    polygon_coords = poly_data['polygon']
                    area = poly_data.get('area', 0.0)
                    score = poly_data.get('score', 0.0)

                    all_polygons.append(polygon_coords)
                    # Collect class string if available
                    cls = poly_data.get('class') or poly_data.get('class_name')
                    all_classes.append(cls if cls is not None else 'unknown')
                    total_area += area
                    total_score += score * area
                    total_weight += area

                # Compute weighted average score
                avg_score = total_score / max(total_weight, 1.0)

                # Compute bounding box encompassing all polygons
                all_points = []
                for polygon in all_polygons:
                    all_points.extend(polygon)

                if all_points:
                    bbox = bbox_of_polygon(all_points)
                else:
                    bbox = [0, 0, 0, 0]

                track_frame = TrackFrame(
                    frame_id=frame_id,
                    polygons=all_polygons,
                    bbox=bbox,
                    score=avg_score,
                    area=total_area,
                    polygon_classes=all_classes
                )

                track_frames.append(track_frame)

            # Create provenance
            provenance = TrackProvenance(
                created_from_frames=frame_ids,
                matched_via="pixel_overlap+dense_flow"
            )

            # Create track object
            track = CrackTrack(
                crack_id=crack_id,
                frames=track_frames,
                provenance=provenance,
                class_label=self.track_class.get(crack_id)
            )

            # Save track JSON
            track_path = os.path.join(track_dir, "track.json")
            save_json(track, track_path)

            logger.info(f"Exported track {crack_id}: {len(track_frames)} frames")

        logger.info(f"Exported {len(self.tracks)} tracks to {output_dir}")

    def load_tracks_from_directory(self, tracks_dir: str) -> int:
        """
        Load track JSONs from a directory into the in-memory tracker structure.

        Args:
            tracks_dir: Directory containing per-track subfolders with track.json

        Returns:
            Number of tracks loaded
        """
        self.tracks = {}

        if not os.path.exists(tracks_dir):
            logger.warning(f"Tracks directory not found: {tracks_dir}")
            return 0

        loaded = 0
        for entry in os.listdir(tracks_dir):
            if not entry.startswith("crack_"):
                continue

            try:
                crack_id = int(entry.split("_")[1])
            except Exception:
                continue

            track_json = os.path.join(tracks_dir, entry, "track.json")
            if not os.path.exists(track_json):
                continue

            try:
                data = load_json(track_json)
            except Exception as e:
                logger.warning(f"Failed to load {track_json}: {e}")
                continue

            frames = data.get("frames", [])
            # Normalize structure to: self.tracks[crack_id][frame_id] = [ { 'polygon': [...] }, ... ]
            frame_map: Dict[int, List[Dict]] = {}

            if isinstance(frames, list):
                for frame_obj in frames:
                    fid = int(frame_obj.get("frame_id"))
                    polys = frame_obj.get("polygons", [])
                    classes = frame_obj.get("polygon_classes", [])
                    items = []
                    for idx, p in enumerate(polys):
                        item = { 'polygon': p }
                        if idx < len(classes):
                            item['class'] = classes[idx]
                        items.append(item)
                    frame_map[fid] = items
            elif isinstance(frames, dict):
                for fid_str, value in frames.items():
                    try:
                        fid = int(fid_str)
                    except Exception:
                        continue
                    # value may be list of polygons or list of dicts with 'polygon'
                    items = []
                    if isinstance(value, list) and value and isinstance(value[0], dict) and 'polygon' in value[0]:
                        # Already dict items, pass through
                        for obj in value:
                            items.append({'polygon': obj.get('polygon'), 'class': obj.get('class') or obj.get('class_name')})
                    else:
                        # Assume list of polygons
                        items = [{ 'polygon': p } for p in (value or [])]
                    frame_map[fid] = items

            if frame_map:
                self.tracks[crack_id] = frame_map
                loaded += 1

        logger.info(f"Loaded {loaded} tracks from {tracks_dir}")
        return loaded

    def generate_track_overlays(self, frames_dir: str = "video_frames",
                               output_dir: str = "tracks",
                               cleaned_dir: str = "cleaned_detections",
                               dense_flow_dir: str = None):
        """
        Generate enhanced overlay images for each track with pixel overlap details.

        Args:
            frames_dir: Directory containing original frame images
            output_dir: Output directory containing track subdirectories
            cleaned_dir: Directory containing cleaned detection data
            dense_flow_dir: Optional directory containing dense flow data
        """
        if not should_save_debug_outputs():
            return

        # Generate multi-track overlays first
        self.generate_multi_track_overlays(frames_dir, output_dir)

        # Generate individual track overlays with enhanced visualizations
        for crack_id, frame_data in self.tracks.items():
            track_dir = os.path.join(output_dir, f"crack_{crack_id:06d}")
            os.makedirs(track_dir, exist_ok=True)

            frame_ids = sorted(frame_data.keys())

            for i, frame_id in enumerate(frame_ids):
                # Load original frame image
                frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
                if not os.path.exists(frame_path):
                    continue

                image = cv2.imread(frame_path)
                if image is None:
                    continue

                polygons_in_frame = frame_data[frame_id]

                # Prepare polygon data for standard overlay
                polygon_data = []
                for poly_data in polygons_in_frame:
                    polygon_data.append({
                        'id': f"crack_{crack_id}",
                        'polygon': poly_data['polygon'],
                        'score': poly_data.get('score', 0.0)
                    })

                # Create standard overlay
                overlay_image = draw_polygon_overlay(image, polygon_data)

                # Add crack ID and frame info
                text = f"Crack {crack_id:06d} | Frame {frame_id}"
                cv2.putText(overlay_image, text, (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                cv2.putText(overlay_image, text, (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Visualize predicted polygon position in the next frame if dense flow is available
                if dense_flow_dir and i < len(frame_ids) - 1:
                    next_frame_id = frame_ids[i + 1]
                    dense_flow_data = self.load_dense_flow_cached(frame_id, next_frame_id, dense_flow_dir)
                    height, width = image.shape[:2]
                    predicted_overlay = overlay_image.copy()
                    predicted_count = 0

                    if dense_flow_data is not None:
                        for poly_data in polygons_in_frame:
                            predicted_polygon = self._predict_polygon_with_dense_flow(
                                poly_data['polygon'],
                                (height, width),
                                dense_flow_data,
                            )
                            if predicted_polygon:
                                pts = np.array(predicted_polygon, dtype=np.int32)
                                if pts.shape[0] >= 3:
                                    cv2.polylines(
                                        predicted_overlay,
                                        [pts],
                                        isClosed=True,
                                        color=(0, 0, 255),
                                        thickness=2,
                                        lineType=cv2.LINE_AA,
                                    )
                                    predicted_count += 1

                    if predicted_count > 0:
                        label = f"Predicted → frame {next_frame_id:06d}"
                        cv2.putText(
                            predicted_overlay,
                            label,
                            (20, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                        )
                        prediction_path = os.path.join(
                            track_dir,
                            f"frame_{frame_id:06d}_prediction_next_{next_frame_id:06d}.png",
                        )
                        cv2.imwrite(prediction_path, predicted_overlay)

                # Save standard overlay
                overlay_path = os.path.join(track_dir, f"frame_{frame_id:06d}_overlay.png")
                cv2.imwrite(overlay_path, overlay_image)

                # Create detailed overlap visualization if this is not the first frame
                if i > 0:
                    prev_frame_id = frame_ids[i - 1]
                    prev_frame_data = frame_data[prev_frame_id]

                    # For each polygon in current frame, try to find its predecessor
                    for poly_data in polygons_in_frame:
                        current_polygon = poly_data['polygon']

                        # Find the best matching polygon from previous frame
                        best_match = None
                        best_overlap = 0.0

                        for prev_poly_data in prev_frame_data:
                            prev_polygon = prev_poly_data['polygon']

                            # Extract pixels and compute overlap
                            height, width = image.shape[:2]
                            pixels_A = self.extract_polygon_pixels(prev_polygon, (height, width))
                            pixels_B = self.extract_polygon_pixels(current_polygon, (height, width))

                            # Load dense flow data if available
                            mapped_pixels_A = pixels_A
                            if dense_flow_dir:
                                dense_flow_file_1 = f"pair_{prev_frame_id:06d}_{frame_id:06d}.json"
                                dense_flow_file_2 = f"{prev_frame_id:06d}_{frame_id:06d}.json"

                                dense_flow_path_1 = os.path.join(dense_flow_dir, dense_flow_file_1)
                                dense_flow_path_2 = os.path.join(dense_flow_dir, dense_flow_file_2)

                                if os.path.exists(dense_flow_path_1):
                                    dense_flow_data = load_json(dense_flow_path_1)
                                    mapped_pixels_A = self.map_pixels_via_dense_flow(pixels_A, dense_flow_data)
                                elif os.path.exists(dense_flow_path_2):
                                    dense_flow_data = load_json(dense_flow_path_2)
                                    mapped_pixels_A = self.map_pixels_via_dense_flow(pixels_A, dense_flow_data)

                            # Compute overlap percentage
                            percentage_A, percentage_frame = self.compute_pixel_overlap(
                                mapped_pixels_A, pixels_B, (height, width)
                            )

                            if percentage_A > best_overlap:
                                best_overlap = percentage_A
                                best_match = {
                                    'prev_polygon': prev_polygon,
                                    'mapped_pixels': mapped_pixels_A,
                                    'overlap_stats': (percentage_A, percentage_frame)
                                }

                        # Create detailed overlap visualization if match found
                        if best_match and best_overlap > 0:
                            detail_overlay = self.create_overlap_detail_overlay(
                                image,
                                best_match['prev_polygon'],
                                current_polygon,
                                best_match['mapped_pixels'],
                                best_match['overlap_stats'],
                                crack_id,
                                prev_frame_id,
                                frame_id
                            )

                            detail_path = os.path.join(track_dir,
                                                     f"frame_{frame_id:06d}_overlap_detail.png")
                            cv2.imwrite(detail_path, detail_overlay)

            # Generate timeline visualization for this track
            timeline = self.create_track_timeline(crack_id, frames_dir)
            if timeline.size > 0:
                timeline_path = os.path.join(track_dir, "track_timeline.png")
                cv2.imwrite(timeline_path, timeline)

        # Generate comprehensive tracking summary
        self.create_tracking_summary(output_dir, frames_dir)

        logger.info(f"Generated enhanced visualizations for {len(self.tracks)} tracks")


def track_cracks_across_frames(frames_dir: str = "video_frames",
                              cleaned_dir: str = "cleaned_detections",
                              keypoints_dir: str = "keypoint_traces",
                              output_dir: str = "tracks",
                              dense_flow_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Track cracks across all frames.

    Args:
        frames_dir: Directory containing frame images
        cleaned_dir: Directory containing cleaned detection JSON files
        keypoints_dir: Directory containing keypoint matching data
        output_dir: Output directory for tracks
        dense_flow_dir: Optional directory containing dense flow data from Phase 3.5

    Returns:
        Summary statistics
    """
    with PhaseResourceTracker("phase4", logger) as resource_tracker:
        # Get frame IDs from cleaned detections
        frame_ids = []
        for filename in os.listdir(cleaned_dir):
            if filename.startswith("frame_") and filename.endswith(".json"):
                frame_num_str = filename[6:-5]
                try:
                    frame_id = int(frame_num_str)
                    frame_ids.append(frame_id)
                except ValueError:
                    continue

        frame_ids.sort()

        if len(frame_ids) < 1:
            raise ValueError(f"No cleaned detection files found in {cleaned_dir}")

        logger.info(f"Tracking cracks across {len(frame_ids)} frames")

        # Check dense flow availability
        use_dense_flow = dense_flow_dir is not None and os.path.exists(dense_flow_dir)
        if use_dense_flow:
            logger.info(f"Dense flow data available at: {dense_flow_dir}")
        else:
            logger.info("Using sparse keypoint matching only (no dense flow)")

        # Initialize tracker
        tracker = CrackTracker()

        # Load first frame and initialize tracks
        first_frame_path = os.path.join(cleaned_dir, f"frame_{frame_ids[0]:06d}.json")
        first_frame_data = load_json(first_frame_path)
        first_frame_polygons = first_frame_data['detections']

        image_height = first_frame_data['image_size']['height']
        image_width = first_frame_data['image_size']['width']
        image_shape = (image_height, image_width)

        tracker.initialize_from_frame(frame_ids[0], first_frame_polygons)
        resource_tracker.record()

        # Process consecutive frame pairs
        total_assignments = 0
        total_new_tracks = 0

        for i in range(len(frame_ids) - 1):
            frame_A_id = frame_ids[i]
            frame_B_id = frame_ids[i + 1]

            # Load cleaned detections for both frames
            frame_A_path = os.path.join(cleaned_dir, f"frame_{frame_A_id:06d}.json")
            frame_B_path = os.path.join(cleaned_dir, f"frame_{frame_B_id:06d}.json")

            frame_A_data = load_json(frame_A_path)
            frame_B_data = load_json(frame_B_path)

            polygons_A = frame_A_data['detections']
            polygons_B = frame_B_data['detections']

            # Load dense flow data if available (with caching)
            dense_flow_data = None
            if use_dense_flow:
                dense_flow_data = tracker.load_dense_flow_cached(frame_A_id, frame_B_id, dense_flow_dir)

            # Match polygons using pixel-based association
            stats = tracker.match_polygons_via_pixels(
                frame_A_id, frame_B_id, polygons_A, polygons_B,
                image_shape, dense_flow_data
            )

            total_assignments += stats['assignments']
            total_new_tracks += stats['new_tracks']

            # Periodic memory cleanup to prevent accumulation
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i+1}/{len(frame_ids)-1} frame pairs")
                tracker.cleanup_old_cache(frame_B_id)
                resource_tracker.record()

        # Export tracks
        tracker.export_tracks(output_dir)

        # Generate enhanced overlay images with pixel overlap details
        tracker.generate_track_overlays(frames_dir, output_dir, cleaned_dir, dense_flow_dir)

        # Return summary
        summary = {
            "total_frames": len(frame_ids),
            "processed_pairs": len(frame_ids) - 1,
            "total_tracks": len(tracker.tracks),
            "total_assignments": total_assignments,
            "total_new_tracks": total_new_tracks,
            "avg_assignments_per_pair": total_assignments / max(len(frame_ids) - 1, 1)
        }

        logger.info(f"Phase 4 complete: {summary}")
        return summary
