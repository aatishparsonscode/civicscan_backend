"""
Phase 4: Cross-frame crack tracking with persistent IDs.
"""
import cv2
import numpy as np
import os
from typing import List, Dict, Any, Tuple, Set
import logging
from collections import defaultdict
from shapely.geometry import Polygon, Point

from config import NEAR_TOL_FRAC, MATCHING_ALPHA, MATCHING_BETA
from schemas import (
    TrackFrame, TrackProvenance, CrackTrack, load_json, save_json
)
from utils import (
    points_inside_or_near_polygon, warp_polygon_by_homography,
    warp_polygon_by_affine, compute_polygon_iou, bbox_of_polygon,
    draw_polygon_overlay
)

logger = logging.getLogger(__name__)


class CrackTracker:
    """Track cracks across frames using keypoint-based association."""

    def __init__(self):
        self.tracks: Dict[int, Dict[int, List[Dict]]] = {}  # crack_id -> {frame_id -> [polygons]}
        self.next_crack_id = 0
        self.crack_owner: Dict[Tuple[int, str], int] = {}  # (frame_id, polygon_id) -> crack_id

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

    def match_polygons_to_tracks(self, frame_A_id: int, frame_B_id: int,
                                polygons_A: List[Dict], polygons_B: List[Dict],
                                keypoint_data: Dict, image_shape: Tuple[int, int]) -> Dict[str, Any]:
        """
        Match polygons from frame A to frame B and update tracks.

        Args:
            frame_A_id: Source frame ID
            frame_B_id: Target frame ID
            polygons_A: Polygons from frame A
            polygons_B: Polygons from frame B
            keypoint_data: Keypoint matching data
            image_shape: Image dimensions

        Returns:
            Matching statistics
        """
        # Extract transformation info
        transform_matrix = None
        transform_type = keypoint_data.get('model', {}).get('type', 'NONE')

        if transform_type in ['HOMOGRAPHY', 'AFFINE']:
            matrix_list = keypoint_data.get('model', {}).get('matrix', [])
            if matrix_list:
                if transform_type == "HOMOGRAPHY":
                    transform_matrix = np.array(matrix_list, dtype=np.float32)
                else:  # AFFINE
                    # Convert from 3x3 back to 2x3 for OpenCV
                    transform_matrix = np.array(matrix_list[:2], dtype=np.float32)

        keypoint_matches = keypoint_data.get('matches', [])

        # Build candidate edges (crack_id, polygon_B_id, score)
        edges = []

        for poly_A in polygons_A:
            # Get crack ID for this polygon in frame A
            crack_id = self.crack_owner.get((frame_A_id, poly_A['id']))
            if crack_id is None:
                continue

            # Find keypoints near polygon A
            polygon_A_coords = poly_A['polygon']
            nearby_keypoints = self.find_keypoints_near_polygon(
                keypoint_matches, polygon_A_coords, image_shape, 'A'
            )

            # Map keypoints to frame B
            mapped_keypoints = self.map_keypoints_to_frame(
                nearby_keypoints, transform_matrix, transform_type
            )

            if not mapped_keypoints:
                continue

            # Score against all polygons in frame B
            for poly_B in polygons_B:
                polygon_B_coords = poly_B['polygon']

                score = self.compute_matching_score(
                    polygon_A_coords, polygon_B_coords, mapped_keypoints,
                    image_shape, transform_matrix, transform_type
                )

                if score > 0:
                    edges.append((crack_id, poly_B['id'], score))

        # Sort edges by score (highest first)
        edges.sort(key=lambda x: x[2], reverse=True)

        # Resolve assignments (greedy matching)
        assigned_polygons_B: Set[str] = set()
        assignments = []

        for crack_id, poly_B_id, score in edges:
            if poly_B_id in assigned_polygons_B:
                # Check if we can allow one-to-many (split case)
                existing_crack = None
                for existing_crack_id, existing_poly_id, _ in assignments:
                    if existing_poly_id == poly_B_id:
                        existing_crack = existing_crack_id
                        break

                # Allow split if it's the same crack
                if existing_crack == crack_id:
                    assignments.append((crack_id, poly_B_id, score))
                # Otherwise skip this assignment
                continue

            # Make assignment
            assignments.append((crack_id, poly_B_id, score))
            assigned_polygons_B.add(poly_B_id)

        # Update tracks with assignments
        for crack_id, poly_B_id, score in assignments:
            # Find the polygon data
            poly_B_data = None
            for poly in polygons_B:
                if poly['id'] == poly_B_id:
                    poly_B_data = poly
                    break

            if poly_B_data:
                # Add to existing track
                if crack_id not in self.tracks:
                    self.tracks[crack_id] = {}
                if frame_B_id not in self.tracks[crack_id]:
                    self.tracks[crack_id][frame_B_id] = []

                self.tracks[crack_id][frame_B_id].append(poly_B_data)
                self.crack_owner[(frame_B_id, poly_B_id)] = crack_id

        # Create new tracks for unassigned polygons in frame B
        new_tracks = 0
        for poly_B in polygons_B:
            if poly_B['id'] not in assigned_polygons_B:
                crack_id = self.next_crack_id
                self.next_crack_id += 1

                self.tracks[crack_id] = {frame_B_id: [poly_B]}
                self.crack_owner[(frame_B_id, poly_B['id'])] = crack_id
                new_tracks += 1

        stats = {
            "frame_pair": [frame_A_id, frame_B_id],
            "polygons_A": len(polygons_A),
            "polygons_B": len(polygons_B),
            "assignments": len(assignments),
            "new_tracks": new_tracks,
            "transform_type": transform_type
        }

        logger.info(f"Matched frame pair ({frame_A_id},{frame_B_id}): "
                   f"{len(assignments)} assignments, {new_tracks} new tracks")

        return stats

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
                total_area = 0.0
                total_score = 0.0
                total_weight = 0.0

                for poly_data in polygons_in_frame:
                    polygon_coords = poly_data['polygon']
                    area = poly_data.get('area', 0.0)
                    score = poly_data.get('score', 0.0)

                    all_polygons.append(polygon_coords)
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
                    area=total_area
                )

                track_frames.append(track_frame)

            # Create provenance
            provenance = TrackProvenance(
                created_from_frames=frame_ids,
                matched_via="keypoints+buffer"
            )

            # Create track object
            track = CrackTrack(
                crack_id=crack_id,
                frames=track_frames,
                provenance=provenance
            )

            # Save track JSON
            track_path = os.path.join(track_dir, "track.json")
            save_json(track, track_path)

            logger.info(f"Exported track {crack_id}: {len(track_frames)} frames")

        logger.info(f"Exported {len(self.tracks)} tracks to {output_dir}")

    def generate_track_overlays(self, frames_dir: str = "video_frames", output_dir: str = "tracks"):
        """
        Generate overlay images for each track.

        Args:
            frames_dir: Directory containing original frame images
            output_dir: Output directory containing track subdirectories
        """
        for crack_id, frame_data in self.tracks.items():
            track_dir = os.path.join(output_dir, f"crack_{crack_id:06d}")

            for frame_id, polygons_in_frame in frame_data.items():
                # Load original frame image
                frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
                if not os.path.exists(frame_path):
                    continue

                image = cv2.imread(frame_path)
                if image is None:
                    continue

                # Prepare polygon data for overlay
                polygon_data = []
                for poly_data in polygons_in_frame:
                    polygon_data.append({
                        'id': f"crack_{crack_id}",
                        'polygon': poly_data['polygon'],
                        'score': poly_data.get('score', 0.0)
                    })

                # Create overlay
                overlay_image = draw_polygon_overlay(image, polygon_data)

                # Add crack ID and frame info
                text = f"Crack {crack_id:06d} | Frame {frame_id}"
                cv2.putText(overlay_image, text, (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                cv2.putText(overlay_image, text, (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Save overlay
                overlay_path = os.path.join(track_dir, f"frame_{frame_id:06d}_overlay.png")
                cv2.imwrite(overlay_path, overlay_image)


def track_cracks_across_frames(frames_dir: str = "video_frames",
                              cleaned_dir: str = "cleaned_detections",
                              keypoints_dir: str = "keypoint_traces",
                              output_dir: str = "tracks") -> Dict[str, Any]:
    """
    Track cracks across all frames.

    Args:
        frames_dir: Directory containing frame images
        cleaned_dir: Directory containing cleaned detection JSON files
        keypoints_dir: Directory containing keypoint matching data
        output_dir: Output directory for tracks

    Returns:
        Summary statistics
    """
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

        # Load keypoint matching data
        keypoint_file = f"{frame_A_id:06d}_{frame_B_id:06d}.json"
        keypoint_path = os.path.join(keypoints_dir, "pairs", keypoint_file)

        if not os.path.exists(keypoint_path):
            logger.warning(f"Keypoint data not found: {keypoint_path}")
            continue

        keypoint_data = load_json(keypoint_path)

        # Match polygons and update tracks
        stats = tracker.match_polygons_to_tracks(
            frame_A_id, frame_B_id, polygons_A, polygons_B,
            keypoint_data, image_shape
        )

        total_assignments += stats['assignments']
        total_new_tracks += stats['new_tracks']

        if (i + 1) % 10 == 0:
            logger.info(f"Processed {i+1}/{len(frame_ids)-1} frame pairs")

    # Export tracks
    tracker.export_tracks(output_dir)

    # Generate overlay images
    tracker.generate_track_overlays(frames_dir, output_dir)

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