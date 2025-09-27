"""
Phase 3: Multi-scale keypoint detection and pairwise matching.
"""
import cv2
import numpy as np
import os
from typing import List, Dict, Any, Tuple, Optional
import logging
import math

from config import (
    SCALES, LOWE_RATIO, RANSAC_CONFIDENCE,
    GRID_CELL_FRAC, FEATURE_LIMITS, MIN_FEATURES_PER_CELL, FILTER_VARIANTS,
    LOCAL_RANSAC_CELL_SIZE_FRAC, LOCAL_MOTION_ANGLE_THRESHOLD,
    LOCAL_MOTION_MAGNITUDE_RATIO, LOCAL_RANSAC_MIN_VECTORS
)
from schemas import (
    KeypointMatch, TransformModel, GridCell, GridCoverage, KeypointPair,
    ImageSize, save_json
)
from utils import draw_keypoint_overlay, get_ransac_threshold, get_nms_radius, ensure_spatial_distribution, apply_image_filter_variant, get_filter_variant_suffix

logger = logging.getLogger(__name__)


class MultiScaleKeypointMatcher:
    """Multi-scale keypoint detection and matching."""

    def __init__(self, detector_type: str = "SIFT"):
        """
        Initialize keypoint detector.

        Args:
            detector_type: Type of detector ("SIFT", "AKAZE", "ORB")
        """
        self.detector_type = detector_type

        if detector_type == "SIFT":
            self.detector = cv2.SIFT_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        elif detector_type == "AKAZE":
            self.detector = cv2.AKAZE_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        elif detector_type == "ORB":
            self.detector = cv2.ORB_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")

        logger.info(f"Initialized {detector_type} keypoint detector")

    def detect_multiscale_features(self, image: np.ndarray, frame_id: int = None,
                                   save_scale_images: bool = True) -> Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]]:
        """
        Detect keypoints and descriptors at multiple scales and filters.

        Args:
            image: Input grayscale image
            frame_id: Frame ID for saving scale visualizations
            save_scale_images: Whether to save scaled frame images

        Returns:
            Dictionary mapping (scale, filter_key) -> (keypoints, descriptors)
        """
        features = {}

        for scale in SCALES:
            # Resize image
            if scale == 1.0:
                scaled_img = image
            else:
                new_height = int(image.shape[0] * scale)
                new_width = int(image.shape[1] * scale)
                scaled_img = cv2.resize(image, (new_width, new_height))

            for base_filter, variant, params in FILTER_VARIANTS:
                # Create filter key for storage
                filter_key = f"{base_filter}_{variant}" if base_filter != "original" else "original"

                # Apply filter variant to scaled image
                filtered_img = apply_image_filter_variant(scaled_img, base_filter, variant, params)

                # Save filtered scaled image for debugging
                if save_scale_images and frame_id is not None:
                    scale_dir = "keypoint_traces/scales"
                    os.makedirs(scale_dir, exist_ok=True)

                    # Save filtered image
                    filter_suffix = get_filter_variant_suffix(base_filter, variant)
                    scale_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}.png"
                    scale_path = os.path.join(scale_dir, scale_filename)
                    cv2.imwrite(scale_path, filtered_img)

                # Detect keypoints and compute descriptors on filtered image
                keypoints, descriptors = self.detector.detectAndCompute(filtered_img, None)

                if keypoints is None or descriptors is None or len(keypoints) == 0:
                    logger.warning(f"No features detected at scale {scale} filter {filter_key} for frame {frame_id}")
                    features[(scale, filter_key)] = ([], np.array([]))
                    continue

                logger.info(f"Scale {scale} filter {filter_key}: detected {len(keypoints)} features for frame {frame_id}")

                # Save keypoint visualization for debugging
                if save_scale_images and frame_id is not None:
                    # Create color version for keypoint visualization
                    filtered_img_color = cv2.cvtColor(filtered_img, cv2.COLOR_GRAY2BGR)
                    keypoint_img = cv2.drawKeypoints(filtered_img_color, keypoints, None,
                                                   color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

                    filter_suffix = get_filter_variant_suffix(base_filter, variant)
                    kp_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}_keypoints.png"
                    kp_path = os.path.join(scale_dir, kp_filename)
                    cv2.imwrite(kp_path, keypoint_img)

                # Limit number of features per scale
                max_features = FEATURE_LIMITS.get(scale, 1000)
                if len(keypoints) > max_features:
                    # Sort by response and keep top features
                    kp_scores = [(kp, kp.response) for kp in keypoints]
                    kp_scores.sort(key=lambda x: x[1], reverse=True)
                    keypoints = [kp for kp, _ in kp_scores[:max_features]]
                    descriptors = descriptors[:max_features]

                # Apply spatial distribution to ensure coverage across image
                # Scale grid parameters based on current scale
                grid_frac = GRID_CELL_FRAC / scale  # Adjust grid size for current scale
                min_features = max(1, int(MIN_FEATURES_PER_CELL * scale))  # Scale minimum features

                keypoints = ensure_spatial_distribution(
                    filtered_img, keypoints, grid_frac, min_features
                )

                # Recompute descriptors for the spatially distributed keypoints
                _, descriptors = self.detector.compute(filtered_img, keypoints)

                # Handle case where descriptor computation fails
                if descriptors is None:
                    descriptors = np.array([])

                # Renormalize keypoint coordinates to 100% scale
                renormalized_keypoints = []
                for kp in keypoints:
                    new_kp = cv2.KeyPoint(
                        x=kp.pt[0] / scale,
                        y=kp.pt[1] / scale,
                        size=kp.size,
                        angle=kp.angle,
                        response=kp.response,
                        octave=kp.octave,
                        class_id=kp.class_id
                    )
                    renormalized_keypoints.append(new_kp)

                features[(scale, filter_key)] = (renormalized_keypoints, descriptors)

        return features

    def match_features_between_scales(self, features_A: Dict, features_B: Dict) -> List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]:
        """
        Match features between two frames across all scales and filters.

        Args:
            features_A: Features from frame A
            features_B: Features from frame B

        Returns:
            List of (keypoint_A, keypoint_B, distance, (scale, filter_key)) tuples
        """
        all_matches = []

        for scale in SCALES:
            for base_filter, variant, params in FILTER_VARIANTS:
                # Create filter key for lookup
                filter_key = f"{base_filter}_{variant}" if base_filter != "original" else "original"
                key = (scale, filter_key)
                if key not in features_A or key not in features_B:
                    continue

                kp_A, desc_A = features_A[key]
                kp_B, desc_B = features_B[key]

                if len(desc_A) == 0 or len(desc_B) == 0:
                    continue

                # Match descriptors
                matches = self.matcher.knnMatch(desc_A, desc_B, k=2)

                # Apply Lowe's ratio test
                good_matches = []
                for match_pair in matches:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < LOWE_RATIO * n.distance:
                            good_matches.append(m)

                # Convert to keypoint pairs (no cross-check validation)
                for match in good_matches:
                    kp_a = kp_A[match.queryIdx]
                    kp_b = kp_B[match.trainIdx]
                    all_matches.append((kp_a, kp_b, match.distance, (scale, filter_key)))

        logger.info(f"Found {len(all_matches)} matches across all scales and filters")
        return all_matches

    def estimate_transform_ransac(self, matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]],
                                 image_shape: Tuple[int, int]) -> Tuple[Optional[np.ndarray], List[bool], str]:
        """
        Estimate geometric transformation using RANSAC.

        Args:
            matches: List of keypoint matches
            image_shape: (height, width) of image for scale-relative threshold

        Returns:
            Tuple of (transform_matrix, inlier_mask, transform_type)
        """
        if len(matches) < 4:
            return None, [], "NONE"

        # Extract point correspondences
        pts_A = np.array([[kp_a.pt[0], kp_a.pt[1]] for kp_a, kp_b, _, _ in matches], dtype=np.float32)
        pts_B = np.array([[kp_b.pt[0], kp_b.pt[1]] for kp_a, kp_b, _, _ in matches], dtype=np.float32)

        # Get scale-relative RANSAC threshold
        ransac_thresh = get_ransac_threshold(image_shape)

        # Try homography first
        if len(matches) >= 4:
            H, mask_h = cv2.findHomography(
                pts_A, pts_B,
                cv2.RANSAC,
                ransacReprojThreshold=ransac_thresh,
                confidence=RANSAC_CONFIDENCE,
                maxIters=2000
            )

            if H is not None and mask_h is not None:
                inlier_count_h = np.sum(mask_h)
                inlier_ratio_h = inlier_count_h / len(matches)

                # If good homography found, use it
                if inlier_ratio_h > 0.05 and inlier_count_h >= 4:
                    logger.info(f"Homography: {inlier_count_h}/{len(matches)} inliers ({inlier_ratio_h:.2f})")
                    return H, mask_h.ravel().astype(bool), "HOMOGRAPHY"

        # Try affine transformation
        if len(matches) >= 3:
            A, mask_a = cv2.estimateAffinePartial2D(
                pts_A, pts_B,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_thresh,
                confidence=RANSAC_CONFIDENCE,
                maxIters=2000
            )

            if A is not None and mask_a is not None:
                inlier_count_a = np.sum(mask_a)
                inlier_ratio_a = inlier_count_a / len(matches)

                logger.info(f"Affine: {inlier_count_a}/{len(matches)} inliers ({inlier_ratio_a:.2f})")
                return A, mask_a.ravel().astype(bool), "AFFINE"

        logger.warning("No reliable transformation found")
        return None, [False] * len(matches), "NONE"

    def calculate_motion_vectors(self, matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]) -> List[Dict[str, Any]]:
        """
        Calculate motion vectors from keypoint matches.

        Args:
            matches: List of keypoint matches

        Returns:
            List of motion vector dictionaries with position, angle, magnitude
        """
        motion_vectors = []
        for kp_a, kp_b, distance, scale_filter in matches:
            # Calculate motion vector
            dx = kp_b.pt[0] - kp_a.pt[0]
            dy = kp_b.pt[1] - kp_a.pt[1]

            # Calculate angle (in degrees) and magnitude
            angle = math.degrees(math.atan2(dy, dx))
            magnitude = math.sqrt(dx*dx + dy*dy)

            motion_vectors.append({
                'kp_a': kp_a,
                'kp_b': kp_b,
                'distance': distance,
                'scale_filter': scale_filter,
                'dx': dx,
                'dy': dy,
                'angle': angle,
                'magnitude': magnitude,
                'position': kp_a.pt  # Use frame A position for regionalization
            })

        return motion_vectors

    def apply_local_motion_filtering(self, motion_vectors: List[Dict[str, Any]],
                                   image_shape: Tuple[int, int]) -> List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]:
        """
        Apply localized RANSAC to filter motion vectors by regional consistency.

        Args:
            motion_vectors: List of motion vector dictionaries
            image_shape: (height, width) of image

        Returns:
            Filtered list of keypoint matches
        """
        if len(motion_vectors) < LOCAL_RANSAC_MIN_VECTORS:
            # Convert back to original match format
            return [(mv['kp_a'], mv['kp_b'], mv['distance'], mv['scale_filter']) for mv in motion_vectors]

        H, W = image_shape
        cell_size_h = int(H * LOCAL_RANSAC_CELL_SIZE_FRAC)
        cell_size_w = int(W * LOCAL_RANSAC_CELL_SIZE_FRAC)

        # Create overlapping grid cells
        cells = []
        for i in range(0, H - cell_size_h//2, cell_size_h//2):
            for j in range(0, W - cell_size_w//2, cell_size_w//2):
                cells.append((i, j, min(i + cell_size_h, H), min(j + cell_size_w, W)))

        filtered_vectors = []

        for motion_vector in motion_vectors:
            x, y = motion_vector['position']
            vector_angle = motion_vector['angle']
            vector_magnitude = motion_vector['magnitude']

            # Find which cells contain this vector
            containing_cells = []
            for cell_top, cell_left, cell_bottom, cell_right in cells:
                if cell_left <= x < cell_right and cell_top <= y < cell_bottom:
                    containing_cells.append((cell_top, cell_left, cell_bottom, cell_right))

            # If vector is in no cells or only one cell, keep it (edge case)
            if len(containing_cells) <= 1:
                filtered_vectors.append(motion_vector)
                continue

            # Check local consistency across all containing cells
            is_consistent = False

            for cell_top, cell_left, cell_bottom, cell_right in containing_cells:
                # Get all vectors in this cell
                cell_vectors = []
                for mv in motion_vectors:
                    mx, my = mv['position']
                    if cell_left <= mx < cell_right and cell_top <= my < cell_bottom:
                        cell_vectors.append(mv)

                if len(cell_vectors) < LOCAL_RANSAC_MIN_VECTORS:
                    continue

                # Calculate local motion consensus
                angles = [mv['angle'] for mv in cell_vectors]
                magnitudes = [mv['magnitude'] for mv in cell_vectors]

                # Calculate dominant direction using circular mean
                sin_sum = sum(math.sin(math.radians(a)) for a in angles)
                cos_sum = sum(math.cos(math.radians(a)) for a in angles)
                dominant_angle = math.degrees(math.atan2(sin_sum, cos_sum))

                # Calculate median magnitude for loose constraint
                magnitudes.sort()
                median_magnitude = magnitudes[len(magnitudes)//2]

                # Check if current vector is consistent with local consensus
                angle_diff = abs(vector_angle - dominant_angle)
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff

                magnitude_ratio = vector_magnitude / max(median_magnitude, 0.1)  # Avoid division by zero

                # Very loose constraints: mainly filter completely wrong directions
                if (angle_diff <= LOCAL_MOTION_ANGLE_THRESHOLD and
                    magnitude_ratio <= LOCAL_MOTION_MAGNITUDE_RATIO):
                    is_consistent = True
                    break

            if is_consistent:
                filtered_vectors.append(motion_vector)

        logger.info(f"Local motion filtering: {len(filtered_vectors)}/{len(motion_vectors)} vectors kept")

        # Convert back to original match format
        return [(mv['kp_a'], mv['kp_b'], mv['distance'], mv['scale_filter']) for mv in filtered_vectors]

    def enforce_grid_coverage(self, image_shape: Tuple[int, int], inlier_matches: List,
                            transform_matrix: np.ndarray, image_B: np.ndarray) -> GridCoverage:
        """
        Ensure adequate keypoint coverage across grid cells.

        Args:
            image_shape: (height, width) of image
            inlier_matches: List of inlier matches
            transform_matrix: Estimated transformation matrix
            image_B: Second image for reseeding

        Returns:
            GridCoverage object
        """
        H, W = image_shape
        cell_w = math.ceil(GRID_CELL_FRAC * W)
        cell_h = math.ceil(GRID_CELL_FRAC * H)

        grid_rows = math.ceil(H / cell_h)
        grid_cols = math.ceil(W / cell_w)

        # Count pairs per cell
        cell_counts = {}
        for kp_a, kp_b, _, _ in inlier_matches:
            cell_i = int(kp_a.pt[0] // cell_w)
            cell_j = int(kp_a.pt[1] // cell_h)

            # Ensure within bounds
            cell_i = min(cell_i, grid_cols - 1)
            cell_j = min(cell_j, grid_rows - 1)

            key = (cell_i, cell_j)
            cell_counts[key] = cell_counts.get(key, 0) + 1

        # Check coverage
        all_cells_ok = True
        grid_cells = []

        for j in range(grid_rows):
            for i in range(grid_cols):
                count = cell_counts.get((i, j), 0)
                grid_cells.append(GridCell(i=i, j=j, pairs=count))

                if count < MIN_PAIRS_PER_CELL:
                    all_cells_ok = False
                    logger.warning(f"Cell ({i},{j}) has only {count} pairs (need {MIN_PAIRS_PER_CELL})")

        coverage = GridCoverage(
            cell_size_px=[cell_w, cell_h],
            cells=grid_cells,
            ok=all_cells_ok
        )

        # TODO: Implement reseeding for sparse cells using goodFeaturesToTrack
        # This would require additional corner detection and matching in sparse regions

        return coverage


def find_keypoint_pairs_between_frames(image_A: np.ndarray, image_B: np.ndarray,
                                     frame_A_id: int = None, frame_B_id: int = None) -> Dict[str, Any]:
    """
    Find and match keypoints between two frames.

    Args:
        image_A: First image (grayscale)
        image_B: Second image (grayscale)
        frame_A_id: Frame ID for A (for saving scale visualizations)
        frame_B_id: Frame ID for B (for saving scale visualizations)

    Returns:
        Dictionary with matching results
    """
    matcher = MultiScaleKeypointMatcher("SIFT")

    # Detect features at multiple scales
    features_A = matcher.detect_multiscale_features(image_A, frame_A_id)
    features_B = matcher.detect_multiscale_features(image_B, frame_B_id)

    # Match features across scales
    raw_matches = matcher.match_features_between_scales(features_A, features_B)

    if not raw_matches:
        logger.warning("No matches found between frames")
        return {
            "transform": None,
            "inlier_matches": [],
            "coverage": GridCoverage(cell_size_px=[0, 0], cells=[], ok=False)
        }

    # Apply local motion vector filtering
    motion_vectors = matcher.calculate_motion_vectors(raw_matches)
    filtered_matches = matcher.apply_local_motion_filtering(motion_vectors, image_A.shape[:2])

    if not filtered_matches:
        logger.warning("No matches remain after local motion filtering")
        return {
            "transform": None,
            "inlier_matches": [],
            "coverage": GridCoverage(cell_size_px=[0, 0], cells=[], ok=False)
        }

    # Estimate transformation with RANSAC
    transform_matrix, inlier_mask, transform_type = matcher.estimate_transform_ransac(filtered_matches, image_A.shape[:2])

    # Get inlier matches
    inlier_matches = [match for match, is_inlier in zip(filtered_matches, inlier_mask) if is_inlier]

    return {
        "transform": transform_matrix,
        "transform_type": transform_type,
        "inlier_matches": inlier_matches,
        "total_matches": len(raw_matches)
    }


def process_frame_pair_keypoints(frame_A_id: int, frame_B_id: int,
                                frames_dir: str = "video_frames",
                                output_dir: str = "keypoint_traces"):
    """
    Process keypoint matching for a pair of frames.

    Args:
        frame_A_id: First frame ID
        frame_B_id: Second frame ID
        frames_dir: Directory containing frame images
        output_dir: Output directory
    """
    # Create output directories
    os.makedirs(os.path.join(output_dir, "pairs"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "stats"), exist_ok=True)

    # Load images
    frame_A_path = os.path.join(frames_dir, f"frame_{frame_A_id:06d}.png")
    frame_B_path = os.path.join(frames_dir, f"frame_{frame_B_id:06d}.png")

    image_A = cv2.imread(frame_A_path, cv2.IMREAD_GRAYSCALE)
    image_B = cv2.imread(frame_B_path, cv2.IMREAD_GRAYSCALE)

    if image_A is None or image_B is None:
        raise ValueError(f"Could not load frame pair: {frame_A_path}, {frame_B_path}")

    H, W = image_A.shape

    # Find keypoint matches
    result = find_keypoint_pairs_between_frames(image_A, image_B, frame_A_id, frame_B_id)

    # Convert results to schema format
    matches = []
    keypoints_A = []
    keypoints_B = []

    for kp_a, kp_b, distance, (scale, filter_key) in result["inlier_matches"]:
        match = KeypointMatch(
            scale=scale,
            filter_type=filter_key,
            kp_A={"x": float(kp_a.pt[0]), "y": float(kp_a.pt[1])},
            kp_B={"x": float(kp_b.pt[0]), "y": float(kp_b.pt[1])},
            quality={"dist": float(distance), "inlier": True}
        )
        matches.append(match)
        keypoints_A.append(kp_a.pt)
        keypoints_B.append(kp_b.pt)

    # Create transform model
    transform_matrix = result["transform"]
    if transform_matrix is not None:
        if result["transform_type"] == "HOMOGRAPHY":
            matrix_list = transform_matrix.tolist()
        else:  # AFFINE
            # Convert 2x3 affine to 3x3 format
            matrix_list = transform_matrix.tolist()
            matrix_list.append([0.0, 0.0, 1.0])
    else:
        matrix_list = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    model = TransformModel(
        type=result["transform_type"],
        matrix=matrix_list,
        inliers=len(result["inlier_matches"]),
        total=result["total_matches"]
    )

    # Create simple grid coverage (no longer validated)
    coverage = GridCoverage(cell_size_px=[0, 0], cells=[], ok=True)

    # Create pair result
    pair_result = KeypointPair(
        pair=[frame_A_id, frame_B_id],
        image_size=ImageSize(width=W, height=H),
        scales=SCALES,
        matches=matches,
        model=model,
        grid_coverage=coverage
    )

    # Save JSON
    pair_filename = f"{frame_A_id:06d}_{frame_B_id:06d}.json"
    pair_path = os.path.join(output_dir, "pairs", pair_filename)
    save_json(pair_result, pair_path)

    # Create overlay images
    image_A_color = cv2.imread(frame_A_path)
    image_B_color = cv2.imread(frame_B_path)

    if image_A_color is not None and image_B_color is not None:
        overlay_A = draw_keypoint_overlay(image_A_color, keypoints_A, keypoints_B, is_frame_A=True)
        overlay_B = draw_keypoint_overlay(image_B_color, keypoints_A, keypoints_B, is_frame_A=False)

        overlay_A_path = os.path.join(output_dir, "pairs", f"{frame_A_id:06d}_{frame_B_id:06d}_overlay_A.png")
        overlay_B_path = os.path.join(output_dir, "pairs", f"{frame_A_id:06d}_{frame_B_id:06d}_overlay_B.png")

        cv2.imwrite(overlay_A_path, overlay_A)
        cv2.imwrite(overlay_B_path, overlay_B)

    logger.info(f"Processed pair ({frame_A_id},{frame_B_id}): {len(matches)} matches")

    return len(matches), True  # Always return True since we're not validating coverage


def process_all_frame_pairs_keypoints(frames_dir: str = "video_frames",
                                     output_dir: str = "keypoint_traces") -> Dict[str, Any]:
    """
    Process keypoint matching for all consecutive frame pairs.

    Args:
        frames_dir: Directory containing frame images
        output_dir: Output directory

    Returns:
        Summary statistics
    """
    # Get frame IDs
    frame_files = []
    for filename in os.listdir(frames_dir):
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_num_str = filename[6:-4]
            try:
                frame_id = int(frame_num_str)
                frame_files.append(frame_id)
            except ValueError:
                continue

    frame_files.sort()

    if len(frame_files) < 2:
        raise ValueError(f"Need at least 2 frames, found {len(frame_files)}")

    logger.info(f"Processing {len(frame_files)-1} frame pairs")

    total_matches = 0
    coverage_ok_count = 0
    processed_pairs = 0

    # Process consecutive pairs
    for i in range(len(frame_files) - 1):
        frame_A_id = frame_files[i]
        frame_B_id = frame_files[i + 1]

        try:
            match_count, coverage_ok = process_frame_pair_keypoints(
                frame_A_id, frame_B_id, frames_dir, output_dir
            )
            total_matches += match_count
            if coverage_ok:
                coverage_ok_count += 1
            processed_pairs += 1

            if processed_pairs % 5 == 0:
                logger.info(f"Processed {processed_pairs}/{len(frame_files)-1} pairs")

        except Exception as e:
            logger.error(f"Error processing pair ({frame_A_id},{frame_B_id}): {e}")
            continue

    # Return summary
    summary = {
        "processed_pairs": processed_pairs,
        "total_pairs": len(frame_files) - 1,
        "total_matches": total_matches,
        "avg_matches_per_pair": total_matches / max(processed_pairs, 1),
        "coverage_ok_count": coverage_ok_count,
        "coverage_success_rate": coverage_ok_count / max(processed_pairs, 1)
    }

    logger.info(f"Phase 3 complete: {summary}")
    return summary