"""
Phase 2: Polygon cleanup, splitting, merging, and filtering.
"""
import cv2
import numpy as np
import os
from typing import List, Dict, Any, Tuple
import logging
from shapely.geometry import Polygon
from shapely.ops import unary_union

from config import (
    DISCARD_TOP_FRAC, MIN_AREA_FRAC_LARGEST, MIN_AREA_FRAC_FRAME
)
from schemas import (
    CleanedDetection, DiscardedDetection, CleanedDetectionsFrame,
    ImageSize, load_json, save_json
)
from utils import (
    rasterize_polygon, thin_bridge_clean, connected_components, get_morphological_kernel,
    mask_to_polygon_area, merge_touching_polygons, fully_within_top_fraction,
    bbox_of_polygon, draw_polygon_overlay, generate_uuid
)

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
    masks_and_origins = []  # [(mask, [source_ids])]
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
                masks_and_origins.append((component_mask, [det['id']]))

    logger.info(f"After morphological processing: {len(masks_and_origins)} components")

    # Step 2: Convert masks back to polygons and compute areas
    polygon_data = []  # [(polygon, area, source_ids)]
    for mask, source_ids in masks_and_origins:
        polygon, area = mask_to_polygon_area(mask)
        if polygon and area > 0:
            polygon_data.append((polygon, area, source_ids))

    if not polygon_data:
        logger.info("No valid polygons after mask processing")
        return [], discarded

    # Step 3: Filter by minimum area (relative to largest polygon in frame)
    areas = [area for _, area, _ in polygon_data]
    max_area = max(areas)
    min_area_threshold = MIN_AREA_FRAC_LARGEST * max_area

    filtered_polygons = []
    for polygon, area, source_ids in polygon_data:
        if area >= min_area_threshold:
            filtered_polygons.append((polygon, area, source_ids))
        else:
            for source_id in source_ids:
                discarded.append(DiscardedDetection(
                    reason="small_area",
                    raw_id=source_id
                ))

    logger.info(f"After area filtering: {len(filtered_polygons)} polygons (min area: {min_area_threshold:.1f})")

    if not filtered_polygons:
        return [], discarded

    # Step 4: Merge touching/overlapping polygons
    polygons_for_merge = [poly for poly, _, _ in filtered_polygons]
    merged_shapely_polygons = merge_touching_polygons(polygons_for_merge, image_size)

    logger.info(f"After merging: {len(merged_shapely_polygons)} polygons")

    # Step 5: Filter by minimum frame area (1% of total frame)
    total_frame_area = H * W
    min_frame_area_threshold = MIN_AREA_FRAC_FRAME * total_frame_area

    frame_area_filtered = []
    for i, shapely_poly in enumerate(merged_shapely_polygons):
        area = float(shapely_poly.area)
        if area >= min_frame_area_threshold:
            frame_area_filtered.append(shapely_poly)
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
    for i, shapely_poly in enumerate(frame_area_filtered):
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

        # Assign class by overlapping raw detection polygons (weighted by intersection area)
        class_weights: Dict[str, float] = {}
        try:
            for sp, cls, rid in raw_shapely:
                inter = shapely_poly.intersection(sp)
                inter_area = float(inter.area) if not inter.is_empty else 0.0
                if inter_area > 0:
                    class_weights[cls] = class_weights.get(cls, 0.0) + inter_area
        except Exception:
            pass
        if class_weights:
            assigned_class = max(class_weights.items(), key=lambda kv: kv[1])[0]
        else:
            # Fallback: majority class among raw detections in this frame
            counts: Dict[str, int] = {}
            for _, cls, _ in raw_shapely:
                counts[cls] = counts.get(cls, 0) + 1
            assigned_class = max(counts, key=counts.get) if counts else 'unknown'

        # Create cleaned detection
        cleaned_det = CleanedDetection(
            id=generate_uuid(),
            from_raw_ids=source_ids,
            score=estimated_score,
            class_name=assigned_class,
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

    # Create overlay image
    frame_image_path = os.path.join("video_frames", f"frame_{frame_id:06d}.png")
    if os.path.exists(frame_image_path):
        image = cv2.imread(frame_image_path)
        if image is not None:
            # Convert detections to format expected by draw_polygon_overlay
            polygon_data = []
            for det in cleaned_detections:
                polygon_data.append({
                    'id': det.id,
                    'polygon': det.polygon,
                    'score': det.score
                })

            overlay_image = draw_polygon_overlay(image, polygon_data)
            overlay_path = os.path.join(output_dir, f"frame_{frame_id:06d}_overlay.png")
            cv2.imwrite(overlay_path, overlay_image)

    logger.info(f"Processed frame {frame_id}: {len(cleaned_detections)} cleaned, {len(discarded_detections)} discarded")
    return len(cleaned_detections), len(discarded_detections)


def process_all_frames_cleanup(raw_detections_dir: str = "raw_detections",
                              output_dir: str = "cleaned_detections") -> Dict[str, Any]:
    """
    Process cleanup for all frames.

    Args:
        raw_detections_dir: Directory containing raw detection JSON files
        output_dir: Output directory for cleaned detections

    Returns:
        Summary statistics
    """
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

    logger.info(f"Processing cleanup for {len(json_files)} frames")

    total_cleaned = 0
    total_discarded = 0
    processed_frames = 0

    # Process each frame
    for frame_id in json_files:
        try:
            cleaned_count, discarded_count = process_frame_cleanup(
                frame_id, raw_detections_dir, output_dir
            )
            total_cleaned += cleaned_count
            total_discarded += discarded_count
            processed_frames += 1

            if processed_frames % 10 == 0:
                logger.info(f"Processed {processed_frames}/{len(json_files)} frames")

        except Exception as e:
            logger.error(f"Error processing frame {frame_id}: {e}")
            continue

    # Return summary
    summary = {
        "processed_frames": processed_frames,
        "total_frames": len(json_files),
        "total_cleaned_detections": total_cleaned,
        "total_discarded_detections": total_discarded,
        "avg_cleaned_per_frame": total_cleaned / max(processed_frames, 1),
        "discard_rate": total_discarded / max(total_cleaned + total_discarded, 1)
    }

    logger.info(f"Phase 2 complete: {summary}")
    return summary
