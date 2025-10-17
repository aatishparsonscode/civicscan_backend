"""
Phase 3b: Feature matching using pre-extracted features from Phase 3a.

This phase loads cached features and performs cross-scale matching,
enabling CPU-friendly processing for cloud deployment.
"""
import cv2
import numpy as np
import os
import math
from typing import List, Dict, Any, Tuple, Optional
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict

from phase3a_feature_extraction import load_frame_features, FrameFeatures
from config import (
    LOWE_RATIO, RANSAC_CONFIDENCE, SCALES
)
from schemas import (
    KeypointMatch, TransformModel, GridCoverage, KeypointPair,
    ImageSize, save_json
)
from utils import (
    draw_keypoint_overlay,
    get_ransac_threshold,
    should_save_debug_outputs,
)
from resource_monitor import PhaseResourceTracker

logger = logging.getLogger(__name__)


def deserialize_keypoint(kp_data: Tuple[float, float, float, float, float, int, int]) -> cv2.KeyPoint:
    """
    Reconstruct cv2.KeyPoint from serialized tuple.

    Args:
        kp_data: Tuple of (x, y, size, angle, response, octave, class_id)

    Returns:
        cv2.KeyPoint object
    """
    x, y, size, angle, response, octave, class_id = kp_data
    return cv2.KeyPoint(
        x=float(x),
        y=float(y),
        size=float(size),
        angle=float(angle),
        response=float(response),
        octave=int(octave),
        class_id=int(class_id)
    )


def reconstruct_features(frame_features: FrameFeatures) -> Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]]:
    """
    Reconstruct cv2.KeyPoint objects from serialized FrameFeatures.

    Args:
        frame_features: FrameFeatures object with serialized data

    Returns:
        Dictionary mapping (scale, filter_key) to (keypoints, descriptors)
    """
    reconstructed = {}

    for (scale, filter_key), (keypoints_data, descriptors) in frame_features.features.items():
        # Reconstruct keypoints
        keypoints = [deserialize_keypoint(kp_data) for kp_data in keypoints_data]

        # Descriptors are already numpy arrays
        reconstructed[(scale, filter_key)] = (keypoints, descriptors)

    return reconstructed


class FeatureMatcher:
    """Lightweight feature matcher for pre-extracted features (CPU-friendly)."""

    def __init__(self, detector_type: str = "SIFT", use_cuda: bool = False):
        """
        Initialize feature matcher.

        Args:
            detector_type: Type of detector used during extraction
            use_cuda: Whether to use CUDA for matching (if available)
        """
        self.detector_type = detector_type
        self.cuda_enabled = False
        self.cuda_matcher = None
        self.cuda_stream = None

        # Set up CPU matcher
        if detector_type in ["SIFT", "SUPERPOINT"]:
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            self.matcher_norm = cv2.NORM_L2
        elif detector_type in ["AKAZE", "ORB"]:
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            self.matcher_norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")

        # Try to set up CUDA matcher if requested
        if use_cuda and hasattr(cv2, "cuda"):
            try:
                if hasattr(cv2.cuda, "getCudaEnabledDeviceCount") and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                    self.cuda_matcher = cv2.cuda.DescriptorMatcher_createBFMatcher(self.matcher_norm)
                    self.cuda_stream = cv2.cuda.Stream()
                    self.cuda_enabled = True
                    logger.info("CUDA matcher initialized for %s", detector_type)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to initialize CUDA matcher; using CPU: %s", exc)

        logger.info("Initialized %s feature matcher (cuda_enabled=%s)", detector_type, self.cuda_enabled)

    def match_features_between_scales(
        self,
        features_A: Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]],
        features_B: Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]],
        scales: List[float],
        filter_variant_keys: List[str],
        image_shape: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]:
        """
        Match features between two frames across all scales and filters.

        Args:
            features_A: Features from frame A
            features_B: Features from frame B
            scales: List of scales to match
            filter_variant_keys: List of filter keys to match

        Returns:
            List of (keypoint_A, keypoint_B, distance, (scale, filter_key)) tuples
        """
        all_matches = []
        use_gpu_matcher = self.cuda_enabled and self.cuda_matcher is not None

        height = width = None
        bucket_count_x = bucket_count_y = None
        bucket_centers: Dict[int, Tuple[float, float]] = {}
        bucket_neighbors: Dict[int, List[int]] = {}
        cell_w = cell_h = None

        if image_shape is not None:
            height, width = image_shape
            cell_w = max(1.0, width * 0.30)
            cell_h = max(1.0, height * 0.30)
            bucket_count_x = max(1, int(math.ceil(width / cell_w)))
            bucket_count_y = max(1, int(math.ceil(height / cell_h)))

            for by in range(bucket_count_y):
                for bx in range(bucket_count_x):
                    bucket_id = by * bucket_count_x + bx
                    center_x = min(width - 1, (bx + 0.5) * cell_w)
                    center_y = min(height - 1, (by + 0.5) * cell_h)
                    bucket_centers[bucket_id] = (center_x, center_y)

            for bucket_id, center in bucket_centers.items():
                distances = []
                for other_id, other_center in bucket_centers.items():
                    dx = center[0] - other_center[0]
                    dy = center[1] - other_center[1]
                    distances.append((dx * dx + dy * dy, other_id))
                distances.sort(key=lambda x: x[0])
                bucket_neighbors[bucket_id] = [bid for _, bid in distances[:4]]

        for scale in scales:
            for filter_key in filter_variant_keys:
                key = (scale, filter_key)

                if key not in features_A or key not in features_B:
                    continue

                kp_A, desc_A = features_A[key]
                kp_B, desc_B = features_B[key]

                if len(desc_A) == 0 or len(desc_B) == 0:
                    continue

                # Build spatial buckets for frame B descriptors
                if bucket_count_x is not None and bucket_count_y is not None:
                    bucket_to_B: Dict[int, List[int]] = defaultdict(list)
                    for idx_b, kp in enumerate(kp_B):
                        bx = int(kp.pt[0] / cell_w) if cell_w else 0
                        by = int(kp.pt[1] / cell_h) if cell_h else 0
                        bx = min(max(bx, 0), bucket_count_x - 1)
                        by = min(max(by, 0), bucket_count_y - 1)
                        bucket_id = by * bucket_count_x + bx
                        bucket_to_B[bucket_id].append(idx_b)
                else:
                    bucket_to_B = defaultdict(list)
                    bucket_to_B[0] = list(range(len(kp_B)))
                    bucket_neighbors = {0: [0]}

                bucket_to_A: Dict[int, List[int]] = defaultdict(list)
                for idx_a, kp in enumerate(kp_A):
                    if bucket_count_x is not None and bucket_count_y is not None:
                        bx = int(kp.pt[0] / cell_w) if cell_w else 0
                        by = int(kp.pt[1] / cell_h) if cell_h else 0
                        bx = min(max(bx, 0), bucket_count_x - 1)
                        by = min(max(by, 0), bucket_count_y - 1)
                        bucket_id = by * bucket_count_x + bx
                    else:
                        bucket_id = 0
                    bucket_to_A[bucket_id].append(idx_a)

                for bucket_id, a_indices in bucket_to_A.items():
                    if not a_indices:
                        continue

                    candidate_bucket_ids = bucket_neighbors.get(bucket_id, [bucket_id])
                    candidate_b_indices: List[int] = []
                    seen = set()
                    for cbid in candidate_bucket_ids:
                        for idx_b in bucket_to_B.get(cbid, []):
                            if idx_b not in seen:
                                candidate_b_indices.append(idx_b)
                                seen.add(idx_b)

                    if not candidate_b_indices:
                        candidate_b_indices = list(range(len(kp_B)))

                    desc_A_subset = desc_A[a_indices]
                    desc_B_subset = desc_B[candidate_b_indices]

                    if desc_A_subset.size == 0 or desc_B_subset.size == 0:
                        continue

                    matches = None
                    if use_gpu_matcher:
                        try:
                            desc_a_gpu = cv2.cuda_GpuMat()
                            desc_b_gpu = cv2.cuda_GpuMat()
                            desc_a_gpu.upload(desc_A_subset)
                            desc_b_gpu.upload(desc_B_subset)
                            matches_gpu = self.cuda_matcher.knnMatchAsync(
                                desc_a_gpu, desc_b_gpu, 2, None, self.cuda_stream
                            )
                            if self.cuda_stream is not None:
                                self.cuda_stream.waitForCompletion()
                            matches = self.cuda_matcher.knnMatchConvert(matches_gpu)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("CUDA knnMatchAsync failed; falling back to CPU: %s", exc)
                            use_gpu_matcher = False

                    if matches is None:
                        matches = self.matcher.knnMatch(desc_A_subset, desc_B_subset, k=2)

                    for match_pair in matches:
                        if len(match_pair) != 2:
                            continue
                        m, n = match_pair
                        if m.distance >= LOWE_RATIO * n.distance:
                            continue

                        kp_a = kp_A[a_indices[m.queryIdx]]
                        kp_b = kp_B[candidate_b_indices[m.trainIdx]]
                        all_matches.append((kp_a, kp_b, m.distance, (scale, filter_key)))

        logger.info("Found %d matches across all scales and filters", len(all_matches))
        return all_matches

    def estimate_transform_ransac(
        self,
        matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]],
        image_shape: Tuple[int, int]
    ) -> Tuple[Optional[np.ndarray], List[bool], str]:
        """
        Estimate geometric transformation using RANSAC.

        Args:
            matches: List of keypoint matches
            image_shape: (height, width) of image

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
                    logger.info("Homography: %d/%d inliers (%.2f)", inlier_count_h, len(matches), inlier_ratio_h)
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

                logger.info("Affine: %d/%d inliers (%.2f)", inlier_count_a, len(matches), inlier_ratio_a)
                return A, mask_a.ravel().astype(bool), "AFFINE"

        logger.warning("No reliable transformation found")
        return None, [False] * len(matches), "NONE"

    def calculate_motion_vectors(
        self,
        matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]
    ) -> List[Dict[str, Any]]:
        """
        Calculate motion vectors from keypoint matches.

        Args:
            matches: List of keypoint matches

        Returns:
            List of motion vector dictionaries
        """
        motion_vectors = []
        for kp_a, kp_b, distance, scale_filter in matches:
            dx = kp_b.pt[0] - kp_a.pt[0]
            dy = kp_b.pt[1] - kp_a.pt[1]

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
                'position': kp_a.pt
            })

        return motion_vectors

    def apply_local_motion_filtering(
        self,
        motion_vectors: List[Dict[str, Any]],
        image_shape: Tuple[int, int]
    ) -> List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]:
        """
        Apply localized RANSAC to filter motion vectors by regional consistency.

        Args:
            motion_vectors: List of motion vector dictionaries
            image_shape: (height, width) of image

        Returns:
            Filtered list of keypoint matches
        """
        from config import (
            LOCAL_RANSAC_CELL_SIZE_FRAC, LOCAL_MOTION_ANGLE_THRESHOLD,
            LOCAL_MOTION_MAGNITUDE_RATIO, LOCAL_RANSAC_MIN_VECTORS
        )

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

            # If vector is in no cells or only one cell, keep it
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

                # Calculate median magnitude
                magnitudes.sort()
                median_magnitude = magnitudes[len(magnitudes)//2]

                # Check if current vector is consistent with local consensus
                angle_diff = abs(vector_angle - dominant_angle)
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff

                magnitude_ratio = vector_magnitude / max(median_magnitude, 0.1)

                if (angle_diff <= LOCAL_MOTION_ANGLE_THRESHOLD and
                    magnitude_ratio <= LOCAL_MOTION_MAGNITUDE_RATIO):
                    is_consistent = True
                    break

            if is_consistent:
                filtered_vectors.append(motion_vector)

        logger.info("Local motion filtering: %d/%d vectors kept", len(filtered_vectors), len(motion_vectors))

        # Convert back to original match format
        return [(mv['kp_a'], mv['kp_b'], mv['distance'], mv['scale_filter']) for mv in filtered_vectors]


def process_frame_pair_matching(
    frame_A_id: int,
    frame_B_id: int,
    features_dir: str = "keypoint_features",
    output_dir: str = "keypoint_traces",
    frames_dir: str = "video_frames",
    detector_type: str = "SIFT",
    use_cuda: bool = False
) -> Tuple[int, bool]:
    """
    Process keypoint matching for a pair of frames using pre-extracted features.

    Args:
        frame_A_id: First frame ID
        frame_B_id: Second frame ID
        features_dir: Directory containing cached features
        output_dir: Output directory for match results
        frames_dir: Directory containing frame images (for overlays)
        detector_type: Type of keypoint detector
        use_cuda: Whether to use CUDA for matching

    Returns:
        Tuple of (match_count, coverage_ok)
    """
    # Load pre-extracted features
    features_A_obj = load_frame_features(frame_A_id, features_dir)
    features_B_obj = load_frame_features(frame_B_id, features_dir)

    if features_A_obj is None or features_B_obj is None:
        raise ValueError(f"Failed to load features for frame pair ({frame_A_id}, {frame_B_id})")

    # Reconstruct cv2.KeyPoint objects
    features_A = reconstruct_features(features_A_obj)
    features_B = reconstruct_features(features_B_obj)

    # Initialize matcher
    matcher = FeatureMatcher(detector_type=detector_type.upper(), use_cuda=use_cuda)

    # Match features across scales
    raw_matches = matcher.match_features_between_scales(
        features_A, features_B,
        features_A_obj.scales,
        features_A_obj.filter_variant_keys,
        features_A_obj.image_shape,
    )

    if not raw_matches:
        logger.warning("No matches found between frames %d and %d", frame_A_id, frame_B_id)
        # Create empty result
        _save_empty_result(frame_A_id, frame_B_id, features_A_obj.image_shape,
                          features_A_obj.scales, output_dir)
        return 0, False

    # Apply local motion filtering
    motion_vectors = matcher.calculate_motion_vectors(raw_matches)
    filtered_matches = matcher.apply_local_motion_filtering(motion_vectors, features_A_obj.image_shape)

    if not filtered_matches:
        logger.warning("No matches remain after filtering for frames %d and %d", frame_A_id, frame_B_id)
        _save_empty_result(frame_A_id, frame_B_id, features_A_obj.image_shape,
                          features_A_obj.scales, output_dir)
        return 0, False

    # Estimate transformation
    transform_matrix, inlier_mask, transform_type = matcher.estimate_transform_ransac(
        filtered_matches, features_A_obj.image_shape
    )

    # Get inlier matches
    inlier_matches = [match for match, is_inlier in zip(filtered_matches, inlier_mask) if is_inlier]

    # Save results
    _save_match_results(
        frame_A_id, frame_B_id,
        features_A_obj.image_shape,
        features_A_obj.scales,
        inlier_matches,
        len(raw_matches),
        transform_matrix,
        transform_type,
        output_dir,
        frames_dir
    )

    logger.info("Processed pair (%d,%d): %d matches", frame_A_id, frame_B_id, len(inlier_matches))
    return len(inlier_matches), True


def _save_empty_result(frame_A_id: int, frame_B_id: int, image_shape: Tuple[int, int],
                       scales: List[float], output_dir: str) -> None:
    """Save empty match result."""
    os.makedirs(os.path.join(output_dir, "pairs"), exist_ok=True)

    H, W = image_shape
    pair_result = KeypointPair(
        pair=[frame_A_id, frame_B_id],
        image_size=ImageSize(width=W, height=H),
        scales=scales,
        matches=[],
        model=TransformModel(
            type="NONE",
            matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            inliers=0,
            total=0
        ),
        grid_coverage=GridCoverage(cell_size_px=[0, 0], cells=[], ok=False)
    )

    pair_filename = f"{frame_A_id:06d}_{frame_B_id:06d}.json"
    pair_path = os.path.join(output_dir, "pairs", pair_filename)
    save_json(pair_result, pair_path)


def _save_match_results(
    frame_A_id: int, frame_B_id: int,
    image_shape: Tuple[int, int],
    scales: List[float],
    inlier_matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]],
    total_matches: int,
    transform_matrix: Optional[np.ndarray],
    transform_type: str,
    output_dir: str,
    frames_dir: str
) -> None:
    """Save match results to JSON and overlay images."""
    os.makedirs(os.path.join(output_dir, "pairs"), exist_ok=True)

    H, W = image_shape

    # Convert matches to schema format
    matches = []
    keypoints_A = []
    keypoints_B = []

    for kp_a, kp_b, distance, (scale, filter_key) in inlier_matches:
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
    if transform_matrix is not None:
        if transform_type == "HOMOGRAPHY":
            matrix_list = transform_matrix.tolist()
        else:  # AFFINE
            matrix_list = transform_matrix.tolist()
            matrix_list.append([0.0, 0.0, 1.0])
    else:
        matrix_list = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    model = TransformModel(
        type=transform_type,
        matrix=matrix_list,
        inliers=len(inlier_matches),
        total=total_matches
    )

    # Create pair result
    pair_result = KeypointPair(
        pair=[frame_A_id, frame_B_id],
        image_size=ImageSize(width=W, height=H),
        scales=scales,
        matches=matches,
        model=model,
        grid_coverage=GridCoverage(cell_size_px=[0, 0], cells=[], ok=True)
    )

    # Save JSON
    pair_filename = f"{frame_A_id:06d}_{frame_B_id:06d}.json"
    pair_path = os.path.join(output_dir, "pairs", pair_filename)
    save_json(pair_result, pair_path)

    # Create overlay images
    frame_A_path = os.path.join(frames_dir, f"frame_{frame_A_id:06d}.png")
    frame_B_path = os.path.join(frames_dir, f"frame_{frame_B_id:06d}.png")

    save_debug = should_save_debug_outputs()
    image_A_color = cv2.imread(frame_A_path) if save_debug else None
    image_B_color = cv2.imread(frame_B_path) if save_debug else None

    if image_A_color is not None and image_B_color is not None:
        overlay_A = draw_keypoint_overlay(image_A_color, keypoints_A, keypoints_B, is_frame_A=True)
        overlay_B = draw_keypoint_overlay(image_B_color, keypoints_A, keypoints_B, is_frame_A=False)

        overlay_A_path = os.path.join(output_dir, "pairs", f"{frame_A_id:06d}_{frame_B_id:06d}_overlay_A.png")
        overlay_B_path = os.path.join(output_dir, "pairs", f"{frame_A_id:06d}_{frame_B_id:06d}_overlay_B.png")

        cv2.imwrite(overlay_A_path, overlay_A)
        cv2.imwrite(overlay_B_path, overlay_B)


def _process_pair_parallel_task(payload: Tuple[int, int, str, str, str, str, bool]) -> Tuple[int, int, int, bool]:
    """Run Phase 3b pair matching inside a worker process."""
    frame_A_id, frame_B_id, features_dir, output_dir, frames_dir, detector_type, use_cuda = payload

    try:
        cv2.setNumThreads(1)
    except Exception:  # noqa: BLE001
        pass

    match_count, coverage_ok = process_frame_pair_matching(
        frame_A_id,
        frame_B_id,
        features_dir=features_dir,
        output_dir=output_dir,
        frames_dir=frames_dir,
        detector_type=detector_type,
        use_cuda=use_cuda,
    )

    return frame_A_id, frame_B_id, match_count, coverage_ok


def process_all_frame_pairs_matching(
    features_dir: str = "keypoint_features",
    output_dir: str = "keypoint_traces",
    frames_dir: str = "video_frames",
    detector_type: str = "SIFT",
    use_cuda: bool = False
) -> Dict[str, Any]:
    """
    Process keypoint matching for all consecutive frame pairs using cached features.

    Args:
        features_dir: Directory containing cached features
        output_dir: Output directory for match results
        frames_dir: Directory containing frame images
        detector_type: Type of keypoint detector
        use_cuda: Whether to use CUDA for matching

    Returns:
        Summary statistics
    """
    with PhaseResourceTracker("phase3b", logger) as tracker:
        logger.info("Starting Phase 3b: Feature Matching")
        logger.info("Detector: %s, CUDA: %s", detector_type, use_cuda)

        # Create output directories
        os.makedirs(os.path.join(output_dir, "pairs"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "stats"), exist_ok=True)

        # Get list of feature files
        feature_files = []
        for filename in os.listdir(features_dir):
            if filename.startswith("frame_") and filename.endswith(".pkl"):
                frame_num_str = filename[6:-4]
                try:
                    frame_id = int(frame_num_str)
                    feature_files.append(frame_id)
                except ValueError:
                    continue

        feature_files.sort()

        if len(feature_files) < 2:
            raise ValueError(f"Need at least 2 feature files, found {len(feature_files)}")

        logger.info("Found %d frames to match", len(feature_files))
        tracker.record()

        pair_payloads: List[Tuple[int, int, str, str, str, str, bool]] = [
            (
                feature_files[i],
                feature_files[i + 1],
                features_dir,
                output_dir,
                frames_dir,
                detector_type,
                use_cuda,
            )
            for i in range(len(feature_files) - 1)
        ]

        total_matches = 0
        coverage_ok_count = 0
        processed_pairs = 0
        total_pairs = len(pair_payloads)

        env_workers = os.environ.get("CIVICSCAN_PHASE3B_WORKERS")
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
                frame_A_id, frame_B_id = payload[0], payload[1]
                try:
                    _, _, match_count, coverage_ok = _process_pair_parallel_task(payload)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Error processing pair (%d,%d): %s", frame_A_id, frame_B_id, exc)
                    continue

                total_matches += match_count
                if coverage_ok:
                    coverage_ok_count += 1
                processed_pairs += 1

                if processed_pairs % 5 == 0:
                    logger.info("Processed %d/%d pairs", processed_pairs, total_pairs)
                    tracker.record()
        else:
            logger.info("Using %d worker processes for Phase 3b", max_workers)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_pair = {
                    executor.submit(_process_pair_parallel_task, payload): (payload[0], payload[1])
                    for payload in pair_payloads
                }

                for future in as_completed(future_to_pair):
                    frame_A_id, frame_B_id = future_to_pair[future]
                    try:
                        _, _, match_count, coverage_ok = future.result()
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Error processing pair (%d,%d): %s", frame_A_id, frame_B_id, exc)
                        continue

                    total_matches += match_count
                    if coverage_ok:
                        coverage_ok_count += 1
                    processed_pairs += 1

                    if processed_pairs % 5 == 0:
                        logger.info("Processed %d/%d pairs", processed_pairs, total_pairs)
                        tracker.record()

        summary = {
            "total_pairs": total_pairs,
            "processed_pairs": processed_pairs,
            "matches": total_matches,
            "total_matches": total_matches,
            "coverage_ok_pairs": coverage_ok_count,
        }

        stats_path = os.path.join(output_dir, "stats", "phase3b_summary.json")
        save_json(summary, stats_path)
        logger.info("Phase 3b summary saved to %s", stats_path)

        logger.info("Phase 3b complete: %d pairs processed, %d total matches",
                    processed_pairs, total_matches)
        if processed_pairs:
            avg_matches = total_matches / max(processed_pairs, 1)
            logger.info("Average: %.1f matches/pair", avg_matches)

        return summary
