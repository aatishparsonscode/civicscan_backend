"""
Phase 2: Polygon cleanup, splitting, merging, and filtering.
"""
import cv2
import numpy as np
import os
import multiprocessing as mp
from typing import List, Dict, Any, Tuple, Optional
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from shapely.geometry import Polygon
from shapely.ops import unary_union

from config import (
    DISCARD_TOP_FRAC, MIN_AREA_FRAC_LARGEST, MIN_AREA_FRAC_FRAME,
    PHASE2_NUM_WORKERS, PHASE2_MAX_WORKERS
)
from schemas import (
    CleanedDetection, DiscardedDetection, CleanedDetectionsFrame,
    ImageSize, load_json, save_json
)
from utils import (
    rasterize_polygon, thin_bridge_clean, connected_components, get_morphological_kernel,
    mask_to_polygon_area, merge_touching_polygons, fully_within_top_fraction,
    bbox_of_polygon, draw_polygon_overlay, generate_uuid, should_save_debug_outputs
)
from resource_monitor import PhaseResourceTracker

logger = logging.getLogger(__name__)


def clean_frame_polygons(image_size: Tuple[int, int], raw_detections: List[Dict]) -> Tuple[List[CleanedDetection], List[DiscardedDetection]]:
    """
    Clean, split, merge, and filter polygons for a single frame.

    Args:
        image_size: (height, width) of the image
        raw_detections: List of raw detection dictionaries

    Returns:
        Tuple of (cleaned_detections, discarded_detections)
    """
    H, W = image_size
    masks_and_origins = []  # [(mask, [source_ids], class_label)]
    discarded = []

    logger.info(f"Cleaning {len(raw_detections)} raw detections")

    # Step 1: Convert each raw polygon to mask, apply morphological operations, get components
    for det in raw_detections:
        polygon = det.get('polygon', [])
        if not polygon:
            discarded.append(DiscardedDetection(
                reason="empty_polygon",
                raw_id=det['id']
            ))
            continue

        # Rasterize polygon to binary mask
        mask = rasterize_polygon(polygon, (H, W))
        if mask.sum() == 0:
            discarded.append(DiscardedDetection(
                reason="empty_after_raster",
                raw_id=det['id']
            ))
            continue

        # Apply thin-bridge cleaning (morphological open -> close)
        kernel_size = get_morphological_kernel(image_size)
        cleaned_mask = thin_bridge_clean(mask, kernel_size)
        if cleaned_mask.sum() == 0:
            discarded.append(DiscardedDetection(
                reason="empty_after_morph",
                raw_id=det['id']
            ))
            continue

        # Get connected components
        for label, component_mask in connected_components(cleaned_mask):
            if component_mask.sum() > 0:
                # Keep class label from raw detection
                masks_and_origins.append((component_mask, [det['id']], det.get('class', 'unknown')))

    logger.info(f"After morphological processing: {len(masks_and_origins)} components")

    # Step 2: Convert masks back to polygons and compute areas
    polygon_data = []  # [(polygon, area, source_ids, class_label)]
    for mask, source_ids, class_label in masks_and_origins:
        polygon, area = mask_to_polygon_area(mask)
        if polygon and area > 0:
            polygon_data.append((polygon, area, source_ids, class_label))

    if not polygon_data:
        logger.info("No valid polygons after mask processing")
        return [], discarded

    # Step 3: Filter by minimum area per-class (relative to largest polygon within that class)
    filtered_polygons = []  # [(polygon, area, source_ids, class_label)]
    # Group areas by class
    class_groups: Dict[str, List[Tuple[List[Tuple[float, float]], float, List[str], str]]] = {}
    for polygon, area, source_ids, class_label in polygon_data:
        class_groups.setdefault(class_label, []).append((polygon, area, source_ids, class_label))

    total_kept = 0
    for cls, items in class_groups.items():
        cls_areas = [it[1] for it in items]
        cls_max_area = max(cls_areas) if cls_areas else 0.0
        cls_min_area_threshold = MIN_AREA_FRAC_LARGEST * cls_max_area if cls_max_area > 0 else 0.0
        for polygon, area, source_ids, class_label in items:
            if area >= cls_min_area_threshold:
                filtered_polygons.append((polygon, area, source_ids, class_label))
                total_kept += 1
            else:
                for source_id in source_ids:
                    discarded.append(DiscardedDetection(
                        reason="small_area",
                        raw_id=source_id
                    ))

    logger.info(f"After per-class area filtering: {total_kept} polygons kept across {len(class_groups)} classes")

    if not filtered_polygons:
        return [], discarded

    # Step 4: Merge touching/overlapping polygons per-class (do NOT merge across classes)
    merged_polys_with_class: List[Tuple[Polygon, str]] = []
    # Group by class
    merge_groups: Dict[str, List[List[Tuple[float, float]]]] = {}
    for poly_coords, _, _, class_label in filtered_polygons:
        merge_groups.setdefault(class_label, []).append(poly_coords)

    for cls, poly_list in merge_groups.items():
        merged = merge_touching_polygons(poly_list, image_size)
        for m in merged:
            merged_polys_with_class.append((m, cls))

    logger.info(f"After per-class merging: {len(merged_polys_with_class)} polygons")

    # Step 5: Filter by minimum frame area (1% of total frame)
    total_frame_area = H * W
    min_frame_area_threshold = MIN_AREA_FRAC_FRAME * total_frame_area

    frame_area_filtered: List[Tuple[Polygon, str]] = []
    for i, (shapely_poly, class_label) in enumerate(merged_polys_with_class):
        area = float(shapely_poly.area)
        if area >= min_frame_area_threshold:
            frame_area_filtered.append((shapely_poly, class_label))
        else:
            discarded.append(DiscardedDetection(
                reason="small_frame_area",
                raw_id=f"merged-{i}"
            ))

    logger.info(f"After frame area filtering: {len(frame_area_filtered)} polygons (min frame area: {min_frame_area_threshold:.1f})")

    # Prepare shapely polygons for raw detections with class labels for class mapping
    raw_shapely: List[Tuple[Polygon, str, str]] = []  # (polygon, class, raw_id)
    for det in raw_detections:
        rpoly = det.get('polygon', [])
        if not rpoly:
            continue
        try:
            sp = Polygon(rpoly).buffer(0)
            if sp.is_valid and not sp.is_empty:
                raw_shapely.append((sp, det.get('class', 'unknown'), det.get('id', 'raw')))
        except Exception:
            continue

    # Step 6: Apply top-fraction discard rule
    final_detections = []
    for i, (shapely_poly, class_label) in enumerate(frame_area_filtered):
        # Convert back to coordinate list
        if hasattr(shapely_poly, 'exterior'):
            polygon_coords = list(shapely_poly.exterior.coords)[:-1]  # Remove duplicate last point
        else:
            continue

        # Check if fully within top fraction
        if fully_within_top_fraction(polygon_coords, H, DISCARD_TOP_FRAC):
            # Find original source IDs for this merged polygon
            # This is approximate since we've merged polygons
            discarded.append(DiscardedDetection(
                reason="top_40",
                raw_id=f"merged-{i}"  # Use a placeholder ID for merged polygons
            ))
            continue

        # Recompute area and bbox
        area = float(shapely_poly.area)
        bbox = bbox_of_polygon(polygon_coords)

        # Estimate score from original detections
        # For now, use a default score since we don't have pixel-level probabilities
        estimated_score = 0.7  # Could be improved with actual probability maps

        # Collect source IDs (approximate for merged polygons)
        source_ids = [f"component-{i}"]  # Simplified for merged components

        # Create cleaned detection
        cleaned_det = CleanedDetection(
            id=generate_uuid(),
            from_raw_ids=source_ids,
            score=estimated_score,
            class_name=class_label,
            bbox=bbox,
            polygon=polygon_coords,
            area=area
        )

        final_detections.append(cleaned_det)

    logger.info(f"Final cleaned detections: {len(final_detections)}")
    return final_detections, discarded


def process_frame_cleanup(frame_id: int, raw_detections_dir: str = "raw_detections",
                         output_dir: str = "cleaned_detections"):
    """
    Process cleanup for a single frame.

    Args:
        frame_id: Frame number
        raw_detections_dir: Directory containing raw detection JSON files
        output_dir: Output directory for cleaned detections
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load raw detections
    raw_json_path = os.path.join(raw_detections_dir, f"frame_{frame_id:06d}.json")
    if not os.path.exists(raw_json_path):
        raise FileNotFoundError(f"Raw detections not found: {raw_json_path}")

    raw_data = load_json(raw_json_path)

    # Extract image size and detections
    image_size = (raw_data['image_size']['height'], raw_data['image_size']['width'])
    raw_detections = raw_data['detections']

    # Clean polygons
    cleaned_detections, discarded_detections = clean_frame_polygons(image_size, raw_detections)

    # Create cleaned frame object
    cleaned_frame = CleanedDetectionsFrame(
        frame_id=frame_id,
        image_size=ImageSize(width=image_size[1], height=image_size[0]),
        detections=cleaned_detections,
        discarded=discarded_detections
    )

    # Save cleaned JSON
    cleaned_json_path = os.path.join(output_dir, f"frame_{frame_id:06d}.json")
    save_json(cleaned_frame, cleaned_json_path)

    save_debug = should_save_debug_outputs()

    if save_debug:
        frame_image_path = os.path.join("video_frames", f"frame_{frame_id:06d}.png")
        if os.path.exists(frame_image_path):
            image = cv2.imread(frame_image_path)
            if image is not None:
                polygon_data = []
                for det in cleaned_detections:
                    polygon_data.append({
                        'id': det.id,
                        'polygon': det.polygon,
                        'score': det.score,
                        'class': getattr(det, 'class_name', 'unknown')
                    })

                overlay_image = draw_polygon_overlay(image, polygon_data)
                overlay_path = os.path.join(output_dir, f"frame_{frame_id:06d}_overlay.png")
                cv2.imwrite(overlay_path, overlay_image)

    logger.info(f"Processed frame {frame_id}: {len(cleaned_detections)} cleaned, {len(discarded_detections)} discarded")
    return len(cleaned_detections), len(discarded_detections)


def _process_frame_worker(args: Tuple[int, str, str]) -> Tuple[int, int, int]:
    """
    Worker function for parallel frame processing.

    Args:
        args: Tuple of (frame_id, raw_detections_dir, output_dir)

    Returns:
        Tuple of (frame_id, cleaned_count, discarded_count)
    """
    frame_id, raw_detections_dir, output_dir = args
    try:
        cleaned_count, discarded_count = process_frame_cleanup(
            frame_id, raw_detections_dir, output_dir
        )
        return frame_id, cleaned_count, discarded_count
    except Exception as e:
        logger.error(f"Error processing frame {frame_id}: {e}")
        return frame_id, 0, 0


def process_all_frames_cleanup(raw_detections_dir: str = "raw_detections",
                              output_dir: str = "cleaned_detections",
                              num_workers: Optional[int] = None) -> Dict[str, Any]:
    """
    Process cleanup for all frames in parallel.

    Args:
        raw_detections_dir: Directory containing raw detection JSON files
        output_dir: Output directory for cleaned detections
        num_workers: Number of parallel workers (None = auto)

    Returns:
        Summary statistics
    """
    with PhaseResourceTracker("phase2", logger) as tracker:
        # Get all raw detection files
        if not os.path.exists(raw_detections_dir):
            raise FileNotFoundError(f"Raw detections directory not found: {raw_detections_dir}")

        json_files = []
        for filename in os.listdir(raw_detections_dir):
            if filename.startswith("frame_") and filename.endswith(".json"):
                # Extract frame number
                frame_num_str = filename[6:-5]  # Remove "frame_" and ".json"
                try:
                    frame_id = int(frame_num_str)
                    json_files.append(frame_id)
                except ValueError:
                    continue

        json_files.sort()

        if not json_files:
            raise ValueError(f"No frame JSON files found in {raw_detections_dir}")

        # Determine number of workers
        if num_workers is None:
            num_workers = PHASE2_NUM_WORKERS

        if num_workers is None:
            # Auto-detect: use all CPUs minus 1 (dedicated instance optimization)
            cpu_count = mp.cpu_count()
            num_workers = max(1, min(cpu_count - 1, PHASE2_MAX_WORKERS))
        else:
            num_workers = min(num_workers, PHASE2_MAX_WORKERS)

        logger.info(f"Phase 2 [CPU]: Processing cleanup for {len(json_files)} frames with {num_workers} parallel workers")

        total_cleaned = 0
        total_discarded = 0
        processed_frames = 0

        # Prepare worker arguments
        worker_args = [(frame_id, raw_detections_dir, output_dir) for frame_id in json_files]

        # Process frames in parallel
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            future_to_frame = {
                executor.submit(_process_frame_worker, args): args[0]
                for args in worker_args
            }

            # Collect results as they complete
            for future in as_completed(future_to_frame):
                frame_id = future_to_frame[future]
                try:
                    _, cleaned_count, discarded_count = future.result()
                    total_cleaned += cleaned_count
                    total_discarded += discarded_count
                    processed_frames += 1

                    # Record resources periodically
                    if processed_frames % 10 == 0:
                        tracker.record()
                        logger.info(f"Processed {processed_frames}/{len(json_files)} frames")

                except Exception as e:
                    logger.error(f"Error collecting result for frame {frame_id}: {e}")
                    continue

        # Return summary
        summary = {
            "processed_frames": processed_frames,
            "total_frames": len(json_files),
            "total_cleaned_detections": total_cleaned,
            "total_discarded_detections": total_discarded,
            "avg_cleaned_per_frame": total_cleaned / max(processed_frames, 1),
            "discard_rate": total_discarded / max(total_cleaned + total_discarded, 1),
            "num_workers": num_workers
        }

        logger.info(f"Phase 2 complete: {summary}")
        return summary
