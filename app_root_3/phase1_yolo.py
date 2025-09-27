"""
Phase 1: Tiled YOLO inference for crack detection.
"""
import cv2
import numpy as np
import os
from ultralytics import YOLO
from typing import List, Dict, Any, Tuple
import logging
from config import TILE_SIZE, TILE_OVERLAP, YOLO_CONF
from schemas import RawDetection, RawDetectionsFrame, ImageSize, save_json
from utils import bbox_of_polygon, draw_polygon_overlay, generate_uuid

logger = logging.getLogger(__name__)


class YOLOCrackDetector:
    """YOLO-based crack detector with tiled inference."""

    def __init__(self, model_path: str = "yolov8s-seg.pt"):
        """
        Initialize YOLO model.

        Args:
            model_path: Path to YOLO model weights
        """
        self.model = YOLO(model_path)
        logger.info(f"Loaded YOLO model from {model_path}")

    def run_tiled_inference(self, image: np.ndarray) -> List[RawDetection]:
        """
        Run YOLO inference on tiled image.

        Args:
            image: Input image (H, W, 3)

        Returns:
            List of RawDetection objects
        """
        H, W = image.shape[:2]
        stride = int(TILE_SIZE * (1 - TILE_OVERLAP))
        detections = []
        detection_id = 0

        logger.info(f"Processing image {W}x{H} with tiles of size {TILE_SIZE}, stride {stride}")

        # Generate tile coordinates
        tile_coords = []
        for y0 in range(0, max(1, H - TILE_SIZE + 1), stride):
            for x0 in range(0, max(1, W - TILE_SIZE + 1), stride):
                # Ensure tile doesn't go beyond image boundaries
                y1 = min(y0 + TILE_SIZE, H)
                x1 = min(x0 + TILE_SIZE, W)
                tile_coords.append((x0, y0, x1, y1))

        logger.info(f"Generated {len(tile_coords)} tiles")

        # Process each tile
        for tile_idx, (x0, y0, x1, y1) in enumerate(tile_coords):
            # Extract tile
            tile = image[y0:y1, x0:x1]

            # Skip if tile is too small
            if tile.shape[0] < 32 or tile.shape[1] < 32:
                continue

            # Run YOLO inference on tile
            try:
                results = self.model(tile, conf=YOLO_CONF, verbose=False)

                # Process results
                for result in results:
                    if result.masks is not None and len(result.masks) > 0:
                        boxes = result.boxes
                        masks = result.masks

                        for i in range(len(masks)):
                            # Get confidence score
                            confidence = float(boxes.conf[i]) if boxes is not None else 0.0

                            # Skip low confidence detections
                            if confidence < YOLO_CONF:
                                continue

                            # Get class name from YOLO results
                            class_id = int(boxes.cls[i]) if boxes is not None else 0
                            class_name = self.model.names[class_id] if class_id in self.model.names else "unknown"

                            # Extract mask and convert to polygon
                            mask = masks.data[i].cpu().numpy()

                            # Resize mask to tile size if needed
                            if mask.shape != (tile.shape[0], tile.shape[1]):
                                mask = cv2.resize(mask, (tile.shape[1], tile.shape[0]))

                            # Convert mask to polygon
                            polygon = self._mask_to_polygon(mask)

                            if not polygon:
                                continue

                            # Convert tile-local coordinates to full-frame coordinates
                            full_frame_polygon = [(x + x0, y + y0) for x, y in polygon]

                            # Create detection object
                            detection = RawDetection(
                                id=f"raw-{detection_id}",
                                class_name=class_name,
                                score=confidence,
                                bbox=bbox_of_polygon(full_frame_polygon),
                                polygon=full_frame_polygon,
                                tile={"tx": x0, "ty": y0}
                            )

                            detections.append(detection)
                            detection_id += 1

            except Exception as e:
                logger.warning(f"Error processing tile {tile_idx} at ({x0},{y0}): {e}")
                continue

        logger.info(f"Found {len(detections)} raw detections")
        return detections

    def _mask_to_polygon(self, mask: np.ndarray, simplify_epsilon: float = 1.0) -> List[Tuple[float, float]]:
        """
        Convert binary mask to polygon contour.

        Args:
            mask: Binary mask (H, W)
            simplify_epsilon: Epsilon for polygon simplification

        Returns:
            List of (x, y) coordinates
        """
        # Ensure mask is binary
        mask_binary = (mask > 0.5).astype(np.uint8)

        # Find contours
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            return []

        # Use the largest contour
        largest_contour = max(contours, key=cv2.contourArea)

        # Simplify contour slightly to reduce noise (but preserve detail as per spec)
        epsilon = simplify_epsilon
        simplified = cv2.approxPolyDP(largest_contour, epsilon, True)

        # Convert to list of tuples
        polygon = [(float(point[0][0]), float(point[0][1])) for point in simplified]

        return polygon


def process_frame(frame_path: str, model: YOLOCrackDetector, output_dir: str = "raw_detections"):
    """
    Process a single frame through YOLO detection.

    Args:
        frame_path: Path to frame image
        model: YOLO detector instance
        output_dir: Output directory for results
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load image
    image = cv2.imread(frame_path)
    if image is None:
        raise ValueError(f"Could not load image: {frame_path}")

    H, W = image.shape[:2]

    # Extract frame number from filename
    frame_filename = os.path.basename(frame_path)
    frame_number = int(frame_filename.split('_')[1].split('.')[0])

    # Run detection
    detections = model.run_tiled_inference(image)

    # Create frame detection object
    frame_detections = RawDetectionsFrame(
        frame_id=frame_number,
        image_size=ImageSize(width=W, height=H),
        detections=detections
    )

    # Save JSON
    json_filename = f"frame_{frame_number:06d}.json"
    json_path = os.path.join(output_dir, json_filename)
    save_json(frame_detections, json_path)

    # Create and save overlay
    overlay_filename = f"frame_{frame_number:06d}_overlay.png"
    overlay_path = os.path.join(output_dir, overlay_filename)

    # Convert detections to format expected by draw_polygon_overlay
    polygon_data = []
    for det in detections:
        polygon_data.append({
            'id': det.id,
            'polygon': det.polygon,
            'score': det.score,
            'class': det.class_name
        })

    overlay_image = draw_polygon_overlay(image, polygon_data)
    cv2.imwrite(overlay_path, overlay_image)

    logger.info(f"Processed frame {frame_number}: {len(detections)} detections saved")
    return len(detections)


def process_all_frames(frames_dir: str = "video_frames",
                      model_path: str = "yolov8s-seg.pt",
                      output_dir: str = "raw_detections") -> Dict[str, Any]:
    """
    Process all extracted frames through YOLO detection.

    Args:
        frames_dir: Directory containing extracted frames
        model_path: Path to YOLO model weights
        output_dir: Output directory for results

    Returns:
        Summary statistics
    """
    # Initialize model
    model = YOLOCrackDetector(model_path)

    # Get all frame files
    frame_files = []
    for filename in os.listdir(frames_dir):
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_files.append(os.path.join(frames_dir, filename))

    frame_files.sort()

    if not frame_files:
        raise ValueError(f"No frame files found in {frames_dir}")

    logger.info(f"Processing {len(frame_files)} frames")

    total_detections = 0
    processed_frames = 0

    # Process each frame
    for frame_path in frame_files:
        try:
            detection_count = process_frame(frame_path, model, output_dir)
            total_detections += detection_count
            processed_frames += 1

            if processed_frames % 10 == 0:
                logger.info(f"Processed {processed_frames}/{len(frame_files)} frames, "
                          f"{total_detections} total detections")

        except Exception as e:
            logger.error(f"Error processing {frame_path}: {e}")
            continue

    # Return summary
    summary = {
        "processed_frames": processed_frames,
        "total_frames": len(frame_files),
        "total_detections": total_detections,
        "avg_detections_per_frame": total_detections / max(processed_frames, 1)
    }

    logger.info(f"Phase 1 complete: {summary}")
    return summary
