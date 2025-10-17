"""
Phase 3.5: Dense optical flow estimation using patch-based local motion models.
"""
import cv2
import numpy as np
import os
from typing import List, Dict, Any, Tuple, Optional
import logging
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.spatial import cKDTree

from config import (
    DENSE_FLOW_PATCH_SIZE_FRAC, DENSE_FLOW_OVERLAP_FRAC,
    DENSE_FLOW_SEARCH_RADIUS_FRAC, DENSE_FLOW_MIN_MATCHES,
    DENSE_FLOW_AFFINE_THRESHOLD, RANSAC_CONFIDENCE, SPARSE_GRID_SPACING_FRAC,
    REGIONAL_GRID_SIZE, REGIONAL_SAME_WEIGHT, REGIONAL_ADJACENT_WEIGHT,
    REGIONAL_DISTANT_WEIGHT, REGIONAL_MIN_PATCHES
)
from schemas import load_json, save_json
from utils import get_scale_relative_value, draw_keypoint_overlay, should_save_debug_outputs
from resource_monitor import PhaseResourceTracker

logger = logging.getLogger(__name__)


class DenseOpticalFlowEstimator:
    """Dense optical flow estimation using patch-based local motion models."""

    def __init__(self):
        """Initialize the dense flow estimator."""
        pass

    def create_patch_grid(self, image_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        """
        Create overlapping patch grid for dense flow estimation.

        Args:
            image_shape: (height, width) of image

        Returns:
            List of (top, left, bottom, right) patch coordinates
        """
        H, W = image_shape
        patch_h = int(H * DENSE_FLOW_PATCH_SIZE_FRAC)
        patch_w = int(W * DENSE_FLOW_PATCH_SIZE_FRAC)

        step_h = int(patch_h * (1 - DENSE_FLOW_OVERLAP_FRAC))
        step_w = int(patch_w * (1 - DENSE_FLOW_OVERLAP_FRAC))

        patches = []
        for i in range(0, H - patch_h + 1, step_h):
            for j in range(0, W - patch_w + 1, step_w):
                patches.append((i, j, min(i + patch_h, H), min(j + patch_w, W)))

        logger.info(f"Created {len(patches)} patches of size {patch_h}x{patch_w} with {DENSE_FLOW_OVERLAP_FRAC*100}% overlap")
        return patches

    def collect_patch_matches(self, patch_center: Tuple[float, float],
                            matches: List[Tuple], image_shape: Tuple[int, int]) -> List[Tuple]:
        """
        Collect keypoint matches within search radius of patch center.

        Args:
            patch_center: (x, y) center of patch
            matches: List of keypoint matches from Phase 3
            image_shape: (height, width) of image

        Returns:
            List of matches within search radius
        """
        center_x, center_y = patch_center
        search_radius = get_scale_relative_value(image_shape, DENSE_FLOW_SEARCH_RADIUS_FRAC)

        patch_matches = []
        for match in matches:
            kp_a, kp_b, distance, scale_filter = match
            kp_x, kp_y = kp_a.pt

            # Check if keypoint is within search radius
            dist_to_center = math.sqrt((kp_x - center_x)**2 + (kp_y - center_y)**2)
            if dist_to_center <= search_radius:
                patch_matches.append(match)

        return patch_matches

    def fit_local_motion_model(self, matches: List[Tuple]) -> Tuple[Optional[np.ndarray], str, int]:
        """
        Fit local motion model to patch matches using RANSAC.

        Args:
            matches: List of keypoint matches

        Returns:
            Tuple of (transform_matrix, model_type, inlier_count)
        """
        if len(matches) < DENSE_FLOW_MIN_MATCHES:
            return None, "NONE", 0

        # Extract point correspondences
        pts_a = np.array([kp_a.pt for kp_a, kp_b, _, _ in matches], dtype=np.float32)
        pts_b = np.array([kp_b.pt for kp_a, kp_b, _, _ in matches], dtype=np.float32)

        # Try affine transformation if enough matches
        if len(matches) >= DENSE_FLOW_AFFINE_THRESHOLD:
            try:
                transform, mask = cv2.estimateAffinePartial2D(
                    pts_a, pts_b,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=5.0,  # More generous for local patches
                    confidence=RANSAC_CONFIDENCE,
                    maxIters=1000
                )

                if transform is not None and mask is not None:
                    # Validate the transformation matrix
                    if (transform.shape == (2, 3) and
                        np.all(np.isfinite(transform)) and
                        np.abs(transform).max() < 1000):  # Reasonable bounds
                        inlier_count = np.sum(mask)
                        if inlier_count >= DENSE_FLOW_MIN_MATCHES:
                            return transform, "AFFINE", inlier_count
            except:
                pass

        # Fallback to translation-only model
        # Calculate median translation with validation
        translations = pts_b - pts_a

        # Check for valid translations
        if not np.all(np.isfinite(translations)):
            return None, "NONE", 0

        median_dx = np.median(translations[:, 0])
        median_dy = np.median(translations[:, 1])

        # Validate median values
        if not (np.isfinite(median_dx) and np.isfinite(median_dy)):
            return None, "NONE", 0

        # Sanity check - reject extreme translations (>100 pixels)
        if abs(median_dx) > 100 or abs(median_dy) > 100:
            return None, "NONE", 0

        # Count inliers for translation model (within 3 pixels)
        predicted = pts_a + np.array([median_dx, median_dy])
        errors = np.linalg.norm(pts_b - predicted, axis=1)
        inliers = errors < 3.0
        inlier_count = np.sum(inliers)

        if inlier_count >= DENSE_FLOW_MIN_MATCHES:
            # Create translation matrix
            transform = np.array([[1, 0, median_dx],
                                [0, 1, median_dy]], dtype=np.float32)
            return transform, "TRANSLATION", inlier_count

        return None, "NONE", 0

    def apply_transform_to_patch(self, patch_bounds: Tuple[int, int, int, int],
                               transform: np.ndarray, model_type: str, image_shape: Tuple[int, int]) -> Tuple[float, float]:
        """
        Calculate representative motion vector for patch.

        Args:
            patch_bounds: (top, left, bottom, right) patch coordinates
            transform: Transformation matrix
            model_type: "AFFINE" or "TRANSLATION"
            image_shape: (height, width) of image for sparse grid calculation

        Returns:
            Single motion vector (dx, dy) for the patch
        """
        top, left, bottom, right = patch_bounds

        # Use patch center as representative point
        center_x = (left + right) / 2
        center_y = (top + bottom) / 2
        center_point = np.array([[center_x, center_y]], dtype=np.float32)

        if model_type == "AFFINE":
            # Validate transformation matrix before applying
            if transform is None or transform.shape != (2, 3):
                return (0.0, 0.0)
            else:
                # Check for invalid values in transform matrix
                if not np.all(np.isfinite(transform)):
                    return (0.0, 0.0)
                else:
                    try:
                        # Apply affine transformation safely
                        ones = np.ones((1, 1), dtype=np.float32)
                        homo_coords = np.hstack([center_point, ones])

                        # Apply transform with overflow protection
                        with np.errstate(all='ignore'):
                            transformed = homo_coords @ transform.T

                        # Check for invalid results
                        if not np.all(np.isfinite(transformed)):
                            return (0.0, 0.0)

                    except (ValueError, OverflowError):
                        return (0.0, 0.0)

        else:  # TRANSLATION
            # Apply translation with validation
            if transform is None or transform.shape != (2, 3):
                return (0.0, 0.0)
            else:
                translation = transform[0:2, 2]
                if np.all(np.isfinite(translation)):
                    transformed = center_point + translation
                else:
                    return (0.0, 0.0)

        # Calculate motion vector
        motion_vector = transformed[0] - center_point[0]
        dx, dy = float(motion_vector[0]), float(motion_vector[1])

        return (dx, dy)

    def create_sparse_flow_field(self, patches_data: List[Dict], image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Create sparse flow field with one vector per patch.

        Args:
            patches_data: List of patch data with motion vectors
            image_shape: (height, width) of image

        Returns:
            Sparse flow field (H, W, 2) with vectors only at patch centers
        """
        H, W = image_shape
        flow_field = np.zeros((H, W, 2), dtype=np.float32)

        for patch_data in patches_data:
            bounds = patch_data['bounds']
            motion_vector = patch_data['motion']

            top, left, bottom, right = bounds
            center_x = int((left + right) / 2)
            center_y = int((top + bottom) / 2)

            # Ensure center is within bounds
            center_y = max(0, min(center_y, H - 1))
            center_x = max(0, min(center_x, W - 1))

            # Store motion vector at patch center
            flow_field[center_y, center_x] = motion_vector

        return flow_field

    def fill_flow_gaps(self, flow_field: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """
        Fill gaps in flow field using nearest neighbor interpolation.

        Args:
            flow_field: Dense flow field with gaps
            valid_mask: Boolean mask of valid flow pixels

        Returns:
            Flow field with gaps filled
        """
        invalid_mask = ~valid_mask
        if not np.any(invalid_mask):
            return flow_field

        # Collect coordinates of valid and invalid pixels
        valid_coords = np.column_stack(np.where(valid_mask))
        if valid_coords.size == 0:
            return flow_field

        invalid_coords = np.column_stack(np.where(invalid_mask))
        if invalid_coords.size == 0:
            return flow_field

        # Guard against pathological ROIs that would explode memory/time
        max_query_points = 500_000  # ~500k coords keeps memory bounded
        max_pairwise_cost = 50_000_000  # soft cap on invalid*valid combinations
        pairwise_cost = len(valid_coords) * len(invalid_coords)
        max_valid_points = 250_000
        if (
            pairwise_cost > max_pairwise_cost or
            len(invalid_coords) > max_query_points or
            len(valid_coords) > max_valid_points
        ):
            logger.info(
                "[Phase3.5][FLOW] Skipping gap fill due to ROI size - valid:%d invalid:%d cost:%d",
                len(valid_coords),
                len(invalid_coords),
                pairwise_cost,
            )
            return flow_field

        try:
            # Build KD-tree once over valid pixels
            tree = cKDTree(valid_coords)

            # Query invalid pixels in manageable batches
            batch_size = 75_000
            for start in range(0, len(invalid_coords), batch_size):
                chunk = invalid_coords[start:start + batch_size]
                # workers=-1 lets scipy parallelize if available; fallback to default otherwise
                _, nearest_idx = tree.query(chunk, k=1, workers=-1)
                nearest_coords = valid_coords[nearest_idx]
                flow_field[chunk[:, 0], chunk[:, 1]] = flow_field[nearest_coords[:, 0], nearest_coords[:, 1]]
        except MemoryError:
            logger.warning(
                "[Phase3.5][FLOW] MemoryError during gap fill (valid:%d invalid:%d); leaving ROI sparse",
                len(valid_coords),
                len(invalid_coords),
            )
        except Exception as exc:
            logger.warning(
                "[Phase3.5][FLOW] Failed gap fill via KD-tree (valid:%d invalid:%d): %s",
                len(valid_coords),
                len(invalid_coords),
                exc,
            )

        return flow_field

    def get_patch_region(self, patch_center: Tuple[float, float], image_shape: Tuple[int, int]) -> Tuple[int, int]:
        """
        Determine which region of the 3x3 grid a patch belongs to.

        Args:
            patch_center: (x, y) center coordinates of the patch
            image_shape: (height, width) of the image

        Returns:
            Tuple (row, col) representing region indices (0-2, 0-2)
        """
        height, width = image_shape
        center_x, center_y = patch_center

        # Calculate region boundaries
        region_width = width / REGIONAL_GRID_SIZE
        region_height = height / REGIONAL_GRID_SIZE

        # Determine region indices
        col = min(int(center_x / region_width), REGIONAL_GRID_SIZE - 1)
        row = min(int(center_y / region_height), REGIONAL_GRID_SIZE - 1)

        return (row, col)

    def regions_adjacent(self, region1: Tuple[int, int], region2: Tuple[int, int]) -> bool:
        """
        Check if two regions are adjacent (sharing an edge or corner).

        Args:
            region1: (row, col) of first region
            region2: (row, col) of second region

        Returns:
            True if regions are adjacent, False otherwise
        """
        row1, col1 = region1
        row2, col2 = region2

        # Adjacent if row difference <= 1 AND col difference <= 1 AND not the same region
        row_diff = abs(row1 - row2)
        col_diff = abs(col1 - col2)

        return (row_diff <= 1 and col_diff <= 1) and (row_diff != 0 or col_diff != 0)

    def interpolate_with_regional_consensus(self, patch_center: Tuple[float, float],
                                          successful_patches: List[Dict],
                                          image_shape: Tuple[int, int]) -> Optional[Tuple[float, float]]:
        """
        Interpolate motion using regional consensus approach.

        Args:
            patch_center: (x, y) center of the failed patch
            successful_patches: List of successful patch data
            image_shape: (height, width) of the image

        Returns:
            Interpolated (dx, dy) motion or None if insufficient data
        """
        if len(successful_patches) < REGIONAL_MIN_PATCHES:
            return None

        center_x, center_y = patch_center
        target_region = self.get_patch_region(patch_center, image_shape)

        # Collect weighted motion contributions
        total_weight = 0.0
        weighted_dx = 0.0
        weighted_dy = 0.0

        for patch in successful_patches:
            other_x, other_y = patch['center']
            patch_region = self.get_patch_region((other_x, other_y), image_shape)

            # Calculate spatial distance
            distance = math.sqrt((center_x - other_x)**2 + (center_y - other_y)**2)

            # Get patch size for distance normalization
            patch_size = patch.get('patch_size', 100)

            # Spatial weight (closer = higher weight)
            spatial_weight = 1.0 / (distance + patch_size)

            # Regional weight based on relationship
            if patch_region == target_region:
                regional_weight = REGIONAL_SAME_WEIGHT
            elif self.regions_adjacent(patch_region, target_region):
                regional_weight = REGIONAL_ADJACENT_WEIGHT
            else:
                regional_weight = REGIONAL_DISTANT_WEIGHT

            # Combined weight (no confidence bias)
            final_weight = spatial_weight * regional_weight

            # Add weighted contribution
            dx, dy = patch['motion']
            weighted_dx += dx * final_weight
            weighted_dy += dy * final_weight
            total_weight += final_weight

        if total_weight > 0:
            interpolated_dx = weighted_dx / total_weight
            interpolated_dy = weighted_dy / total_weight

            # Log regional analysis for debugging
            region_stats = {}
            for patch in successful_patches:
                patch_region = self.get_patch_region(patch['center'], image_shape)
                region_key = f"R{patch_region[0]}{patch_region[1]}"
                if region_key not in region_stats:
                    region_stats[region_key] = 0
                region_stats[region_key] += 1

            logger.debug(f"Regional consensus for {target_region}: used {len(successful_patches)} patches "
                        f"from regions {region_stats}, motion=({interpolated_dx:.2f}, {interpolated_dy:.2f})")

            return (interpolated_dx, interpolated_dy)

        return None


    def calculate_global_motion_estimate(self, successful_patches: List[Dict]) -> Optional[Tuple[float, float]]:
        """
        Calculate global motion estimate from all successful patches.

        Args:
            successful_patches: List of successful patch data

        Returns:
            Global (dx, dy) motion estimate or None
        """
        if len(successful_patches) < 3:
            return None

        # Collect all motion vectors weighted by confidence
        motions = []
        weights = []

        for patch in successful_patches:
            dx, dy = patch['motion']
            confidence = patch['confidence']
            motions.append([dx, dy])
            weights.append(confidence)

        motions = np.array(motions)
        weights = np.array(weights)

        # Calculate weighted median (more robust than mean for outliers)
        if len(motions) >= 5:
            # Use median for robustness
            global_dx = np.median(motions[:, 0])
            global_dy = np.median(motions[:, 1])
        else:
            # Use weighted average for small samples
            total_weight = np.sum(weights)
            if total_weight > 0:
                global_dx = np.sum(motions[:, 0] * weights) / total_weight
                global_dy = np.sum(motions[:, 1] * weights) / total_weight
            else:
                return None

        return (global_dx, global_dy)

    def estimate_dense_flow(self, matches: List[Tuple], image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Estimate dense optical flow from sparse keypoint matches.

        Args:
            matches: List of keypoint matches from Phase 3
            image_shape: (height, width) of image

        Returns:
            Dense flow field (H, W, 2)
        """
        logger.info(f"Estimating dense flow from {len(matches)} matches for {image_shape} image")

        # Create patch grid
        patches = self.create_patch_grid(image_shape)
        patches_data = []
        successful_patches = []  # Track successful patches for interpolation
        failed_patches = []      # Track failed patches for later processing

        # First pass: Process patches with sufficient matches
        for i, patch_bounds in enumerate(patches):
            top, left, bottom, right = patch_bounds
            center_x = (left + right) / 2
            center_y = (top + bottom) / 2
            patch_size = max(bottom - top, right - left)

            # Collect matches for this patch
            patch_matches = self.collect_patch_matches((center_x, center_y), matches, image_shape)

            if len(patch_matches) < DENSE_FLOW_MIN_MATCHES:
                failed_patches.append({
                    'bounds': patch_bounds,
                    'center': (center_x, center_y),
                    'patch_size': patch_size,
                    'reason': 'insufficient_matches'
                })
                continue

            # Fit local motion model
            transform, model_type, inlier_count = self.fit_local_motion_model(patch_matches)

            if transform is None:
                failed_patches.append({
                    'bounds': patch_bounds,
                    'center': (center_x, center_y),
                    'patch_size': patch_size,
                    'reason': 'invalid_transform'
                })
                continue

            # Calculate representative motion vector for patch
            motion_vector = self.apply_transform_to_patch(patch_bounds, transform, model_type, image_shape)

            # Use the calculated motion vector directly
            median_dx, median_dy = motion_vector

            # Calculate confidence based on inlier count and model quality
            confidence = min(1.0, inlier_count / len(patch_matches))

            patch_data = {
                'bounds': patch_bounds,
                'motion': motion_vector,
                'confidence': confidence,
                'inlier_count': inlier_count,
                'model_type': model_type
            }

            patches_data.append(patch_data)

            # Track for interpolation
            successful_patches.append({
                'center': (center_x, center_y),
                'motion': (median_dx, median_dy),
                'confidence': confidence,
                'patch_size': patch_size
            })

        logger.info(f"First pass: {len(patches_data)} successful, {len(failed_patches)} failed patches")

        # Second pass: Process failed patches using interpolation
        global_motion = self.calculate_global_motion_estimate(successful_patches)

        for failed_patch in failed_patches:
            patch_bounds = failed_patch['bounds']
            center = failed_patch['center']

            # Try regional consensus interpolation first
            interpolated_motion = self.interpolate_with_regional_consensus(center, successful_patches, image_shape)

            if interpolated_motion is not None:
                dx, dy = interpolated_motion
                fallback_source = "regional_consensus"
            elif global_motion is not None:
                dx, dy = global_motion
                fallback_source = "global_motion"
            else:
                dx, dy = (0.0, 0.0)  # Last resort
                fallback_source = "zero_motion"

            # Use interpolated motion directly
            motion_vector = (dx, dy)

            # Lower confidence for interpolated patches
            confidence = 0.3 if fallback_source == "spatial_interpolation" else 0.1

            patches_data.append({
                'bounds': patch_bounds,
                'motion': motion_vector,
                'confidence': confidence,
                'inlier_count': 0,
                'model_type': f"FALLBACK_{fallback_source.upper()}"
            })

        logger.info(f"After interpolation: {len(patches_data)} total patches")

        if not patches_data:
            logger.warning("No valid patches found, returning zero flow")
            return np.zeros((*image_shape, 2), dtype=np.float32), []

        # Create sparse flow field with one vector per patch
        sparse_flow = self.create_sparse_flow_field(patches_data, image_shape)

        return sparse_flow, patches_data

    def create_flow_visualization(self, image: np.ndarray, patches_data: List[Dict],
                                 dense_flow: np.ndarray) -> np.ndarray:
        """
        Create visualization of dense optical flow with patch boxes and median motion arrows.

        Args:
            image: Input frame image
            patches_data: List of patch data with flow information
            dense_flow: Dense flow field

        Returns:
            Visualization image with patch boxes and arrows
        """
        # Convert to color if grayscale
        if len(image.shape) == 2:
            vis_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            vis_image = image.copy()

        # Make image slightly transparent to show overlays better
        vis_image = (vis_image * 0.7).astype(np.uint8)

        # Draw patches and motion arrows
        for patch_data in patches_data:
            bounds = patch_data['bounds']
            motion_vector = patch_data['motion']
            confidence = patch_data['confidence']
            model_type = patch_data['model_type']

            top, left, bottom, right = bounds
            center_x = (left + right) // 2
            center_y = (top + bottom) // 2

            # Use the stored motion vector directly
            median_dx, median_dy = motion_vector
            median_magnitude = np.sqrt(median_dx**2 + median_dy**2)

            # Skip patches with very small motion
            if median_magnitude < 0.5:
                continue

            # Choose color based on model type
            if model_type == "AFFINE":
                box_color = (0, 255, 0)  # Green for affine
            elif model_type == "TRANSLATION":
                box_color = (0, 255, 255)  # Yellow for translation
            else:
                box_color = (255, 0, 0)  # Blue for fallback methods

            # Adjust alpha based on confidence
            alpha = int(confidence * 255)
            box_color = (*box_color[:2], min(alpha, 200))

            # Draw patch boundary box
            cv2.rectangle(vis_image, (left, top), (right-1, bottom-1), box_color, 2)

            # Draw confidence text
            conf_text = f"{confidence:.2f}"
            cv2.putText(vis_image, conf_text, (left + 5, top + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 1)

            # Draw motion arrow
            arrow_scale = 10.0  # Scale factor for arrow visibility
            end_x = int(center_x + median_dx * arrow_scale)
            end_y = int(center_y + median_dy * arrow_scale)

            # Arrow color based on magnitude (blue to red spectrum)
            max_magnitude = 5.0  # Normalize to this max
            normalized_mag = min(median_magnitude / max_magnitude, 1.0)
            arrow_color = (
                int(255 * normalized_mag),      # Blue component (high for small motion)
                int(255 * (1 - normalized_mag)), # Green component
                int(255 * normalized_mag)       # Red component (high for large motion)
            )

            # Draw arrow
            cv2.arrowedLine(vis_image, (center_x, center_y), (end_x, end_y),
                           arrow_color, 2, tipLength=0.3)

            # Draw magnitude text
            mag_text = f"{median_magnitude:.1f}px"
            cv2.putText(vis_image, mag_text, (center_x - 20, center_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, arrow_color, 1)

        # Add legend
        legend_y = 30
        cv2.putText(vis_image, "Dense Optical Flow Visualization", (10, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        legend_y += 25
        cv2.putText(vis_image, f"Total patches: {len(patches_data)}", (10, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        legend_y += 20
        cv2.putText(vis_image, "Green=Affine, Yellow=Translation, Blue=Fallback", (10, legend_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        return vis_image


def process_frame_pair_dense_flow(frame_a_id: int, frame_b_id: int,
                                 frames_dir: str = "video_frames",
                                 keypoints_dir: str = "keypoint_traces",
                                 output_dir: str = "keypoint_traces/dense_flow"):
    """
    Process dense optical flow for a pair of frames.

    Args:
        frame_a_id: First frame ID
        frame_b_id: Second frame ID
        frames_dir: Directory containing frame images
        keypoints_dir: Directory containing keypoint match results
        output_dir: Output directory for dense flow
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load keypoint matches from Phase 3 - try both naming conventions
    pair_file_with_prefix = os.path.join(keypoints_dir, "pairs", f"pair_{frame_a_id:06d}_{frame_b_id:06d}.json")
    pair_file_direct = os.path.join(keypoints_dir, "pairs", f"{frame_a_id:06d}_{frame_b_id:06d}.json")

    if os.path.exists(pair_file_with_prefix):
        pair_file = pair_file_with_prefix
    elif os.path.exists(pair_file_direct):
        pair_file = pair_file_direct
    else:
        logger.error(f"Keypoint pair file not found. Tried: {pair_file_with_prefix} and {pair_file_direct}")
        return

    pair_data = load_json(pair_file)

    # Extract matches - need to reconstruct match tuples from JSON data
    # Filter out outliers that don't agree with homography
    matches = []

    for match_data in pair_data.get('matches', []):
        # Create dummy keypoint objects from the stored data
        kp_a = cv2.KeyPoint(
            x=match_data['kp_A']['x'],
            y=match_data['kp_A']['y'],
            size=10.0  # Dummy size
        )
        kp_b = cv2.KeyPoint(
            x=match_data['kp_B']['x'],
            y=match_data['kp_B']['y'],
            size=10.0  # Dummy size
        )

        distance = match_data['quality']['dist']
        scale_filter = (match_data['scale'], match_data['filter_type'])

        matches.append((kp_a, kp_b, distance, scale_filter))

    logger.info(f"Dense flow using all {len(matches)} keypoints")

    if not matches:
        logger.warning(f"No matches found for frame pair {frame_a_id}-{frame_b_id}")
        return

    # Get image shape
    image_size = pair_data['image_size']
    image_shape = (image_size['height'], image_size['width'])

    save_debug = should_save_debug_outputs()
    frame_a_image = None
    if save_debug:
        frame_a_path = os.path.join(frames_dir, f"frame_{frame_a_id:06d}.png")
        frame_a_image = cv2.imread(frame_a_path)
        if frame_a_image is None:
            logger.error(f"Could not load frame image for visualization: {frame_a_path}")
            save_debug = False

    # Estimate sparse flow (with patches)
    estimator = DenseOpticalFlowEstimator()
    sparse_flow, patches_data = estimator.estimate_dense_flow(matches, image_shape)

    # Densify the sparse flow for Phase 5 consumption
    valid_mask = np.any(sparse_flow != 0, axis=2)
    dense_flow = estimator.fill_flow_gaps(sparse_flow, valid_mask)

    # Save DENSE flow to disk (Phase 5 will load this)
    flow_file = os.path.join(output_dir, f"flow_{frame_a_id:06d}_{frame_b_id:06d}.npy")
    np.save(flow_file, dense_flow)

    # Create and save visualization using SPARSE flow (shows patches clearly)
    if patches_data and save_debug and frame_a_image is not None:
        vis_image = estimator.create_flow_visualization(frame_a_image, patches_data, sparse_flow)
        vis_file = os.path.join(output_dir, f"flow_{frame_a_id:06d}_{frame_b_id:06d}_vis.png")
        cv2.imwrite(vis_file, vis_image)
        logger.info(f"Dense flow visualization saved: {vis_file}")

    logger.info(f"Dense flow saved (densified): {flow_file} (shape: {dense_flow.shape})")


def _process_dense_flow_pair_task(payload: Tuple[int, int, str, str]) -> Tuple[int, int]:
    """Run dense flow generation for a pair inside a worker."""
    frame_a_id, frame_b_id, keypoints_dir, output_dir = payload

    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass

    process_frame_pair_dense_flow(
        frame_a_id,
        frame_b_id,
        keypoints_dir=keypoints_dir,
        output_dir=output_dir,
    )

    return frame_a_id, frame_b_id


def process_all_frames_dense_flow(keypoints_dir: str = "keypoint_traces",
                                 output_dir: str = "keypoint_traces/dense_flow") -> Dict[str, Any]:
    """
    Process dense optical flow for all frame pairs.

    Args:
        keypoints_dir: Directory containing keypoint match results
        output_dir: Output directory for dense flow

    Returns:
        Summary statistics
    """
    with PhaseResourceTracker("phase3_5", logger) as tracker:
        pairs_dir = os.path.join(keypoints_dir, "pairs")
        if not os.path.exists(pairs_dir):
            raise FileNotFoundError(f"Keypoint pairs directory not found: {pairs_dir}")

        # Get all pair files - handle multiple naming conventions
        pair_files = []
        for filename in os.listdir(pairs_dir):
            if filename.endswith(".json"):
                # Handle both "pair_XXXXXX_YYYYYY.json" and "XXXXXX_YYYYYY.json" formats
                name_without_ext = filename[:-5]  # Remove ".json"

                # Try "pair_" prefix format first
                if name_without_ext.startswith("pair_"):
                    parts = name_without_ext[5:].split("_")  # Remove "pair_" prefix
                else:
                    # Try direct format
                    parts = name_without_ext.split("_")

                # Extract frame numbers - should be exactly 2 parts
                if len(parts) == 2:
                    try:
                        frame_a = int(parts[0])
                        frame_b = int(parts[1])
                        pair_files.append((frame_a, frame_b))
                    except ValueError:
                        # Skip files that don't match frame number pattern
                        continue

        pair_files.sort()

        if not pair_files:
            raise ValueError(f"No pair files found in {pairs_dir}")

        logger.info(f"Processing dense flow for {len(pair_files)} frame pairs")
        tracker.record()

        processed_pairs = 0
        total_pairs = len(pair_files)

        pair_payloads: List[Tuple[int, int, str, str]] = [
            (frame_a, frame_b, keypoints_dir, output_dir)
            for frame_a, frame_b in pair_files
        ]

        env_workers = os.environ.get("CIVICSCAN_PHASE3_5_WORKERS")
        if env_workers:
            try:
                requested_workers = int(env_workers)
            except ValueError:
                requested_workers = 0
            max_workers = max(1, requested_workers)
        else:
            cpu_default = max(1, (os.cpu_count() or 1) - 1)
            max_workers = cpu_default

        max_workers = min(max_workers, total_pairs) if total_pairs else 1

        if max_workers <= 1:
            for payload in pair_payloads:
                frame_a, frame_b = payload[0], payload[1]
                try:
                    _process_dense_flow_pair_task(payload)
                except Exception as exc:  # noqa: BLE001
                    logger.error(f"Error processing frame pair {frame_a}-{frame_b}: {exc}")
                    continue

                processed_pairs += 1
                if processed_pairs % 10 == 0:
                    logger.info(f"Processed {processed_pairs}/{total_pairs} frame pairs")
                    tracker.record()
        else:
            logger.info(f"Using {max_workers} worker processes for Phase 3.5")
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_pair = {
                    executor.submit(_process_dense_flow_pair_task, payload): (payload[0], payload[1])
                    for payload in pair_payloads
                }

                for future in as_completed(future_to_pair):
                    frame_a, frame_b = future_to_pair[future]
                    try:
                        future.result()
                    except Exception as exc:  # noqa: BLE001
                        logger.error(f"Error processing frame pair {frame_a}-{frame_b}: {exc}")
                        continue

                    processed_pairs += 1
                    if processed_pairs % 10 == 0:
                        logger.info(f"Processed {processed_pairs}/{total_pairs} frame pairs")
                        tracker.record()

        summary = {
            "processed_pairs": processed_pairs,
            "total_pairs": total_pairs,
            "success_rate": processed_pairs / max(total_pairs, 1)
        }

        logger.info(f"Phase 3.5 complete: {summary}")
        return summary
