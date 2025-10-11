"""
Phase 1: Tiled YOLO inference for crack detection.
"""
import cv2
import numpy as np
import os
from ultralytics import YOLO
from typing import List, Dict, Any, Tuple, Optional
import logging
import torch
from config import (
    TILE_SIZE, TILE_OVERLAP, YOLO_CONF,
    PHASE1_FRAME_BATCH_SIZE, PHASE1_TILE_BATCH_SIZE, PHASE1_AUTO_BATCH_SIZE
)
from schemas import RawDetection, RawDetectionsFrame, ImageSize, save_json
from utils import bbox_of_polygon, draw_polygon_overlay, generate_uuid

logger = logging.getLogger(__name__)


class YOLOCrackDetector:
    """YOLO-based crack detector with tiled inference."""

    def __init__(self, model_path: str = "yolov8s-seg.pt",
                 device: Optional[str] = None,
                 half_precision: Optional[bool] = None):
        """
        Initialize YOLO model.

        Args:
            model_path: Path to YOLO model weights
        """
        self.model = YOLO(model_path)

        requested_device = (device or "auto").lower()
        if requested_device in {"cpu", "cuda", "cuda:0"}:
            preferred_device = requested_device
        else:
            preferred_device = "cuda" if torch.cuda.is_available() else "cpu"

        if preferred_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested for YOLO but torch.cuda.is_available() is False; falling back to CPU")
            preferred_device = "cpu"

        self.device = preferred_device

        try:
            self.model.to(self.device)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to move YOLO model to %s: %s", self.device, exc)
            self.device = "cpu"
            self.model.to(self.device)

        if half_precision is None:
            self.use_half = self.device.startswith("cuda")
        else:
            self.use_half = bool(half_precision) and self.device.startswith("cuda")

        if self.use_half:
            try:
                self.model.model.half()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to enable half precision for YOLO model: %s", exc)
                self.use_half = False

        logger.info(
            "Loaded YOLO model from %s (device=%s, half_precision=%s)",
            model_path,
            self.device,
            self.use_half,
        )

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
                results = self.model(
                    tile,
                    conf=YOLO_CONF,
                    verbose=False,
                    device=self.device,
                    half=self.use_half,
                )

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

    def _generate_tiles(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """
        Generate tiles for an image.

        Args:
            image: Input image (H, W, 3)

        Returns:
            Tuple of (tiles, tile_coords) where tile_coords are (x0, y0, x1, y1)
        """
        H, W = image.shape[:2]
        stride = int(TILE_SIZE * (1 - TILE_OVERLAP))
        tiles = []
        tile_coords = []

        for y0 in range(0, max(1, H - TILE_SIZE + 1), stride):
            for x0 in range(0, max(1, W - TILE_SIZE + 1), stride):
                y1 = min(y0 + TILE_SIZE, H)
                x1 = min(x0 + TILE_SIZE, W)

                # Extract tile
                tile = image[y0:y1, x0:x1]

                # Skip if tile is too small
                if tile.shape[0] < 32 or tile.shape[1] < 32:
                    continue

                tiles.append(tile)
                tile_coords.append((x0, y0, x1, y1))

        return tiles, tile_coords

    def _process_tiles_batch(self, tiles: List[np.ndarray],
                            tile_batch_size: int = PHASE1_TILE_BATCH_SIZE) -> List[Any]:
        """
        Process tiles in batches through YOLO GPU.

        Args:
            tiles: List of tile images
            tile_batch_size: Number of tiles to process per GPU call

        Returns:
            List of YOLO results (one per tile)
        """
        all_results = []

        # Process tiles in batches
        for i in range(0, len(tiles), tile_batch_size):
            tile_batch = tiles[i:i+tile_batch_size]

            try:
                # Single batched GPU inference call
                batch_results = self.model(
                    tile_batch,
                    conf=YOLO_CONF,
                    verbose=False,
                    device=self.device,
                    half=self.use_half,
                    stream=False  # Don't use streaming for batches
                )

                all_results.extend(batch_results)

            except Exception as e:
                logger.warning(f"Error processing tile batch {i}-{i+len(tile_batch)}: {e}")
                # Fallback: process tiles individually
                for tile in tile_batch:
                    try:
                        result = self.model(
                            tile,
                            conf=YOLO_CONF,
                            verbose=False,
                            device=self.device,
                            half=self.use_half
                        )
                        all_results.extend(result)
                    except Exception as e2:
                        logger.error(f"Error processing individual tile: {e2}")
                        continue

        return all_results

    def _tiles_to_detections(self, tile_results: List[Any],
                            tile_coords: List[Tuple[int, int, int, int]]) -> List[RawDetection]:
        """
        Convert tile results to full-frame detections.

        Args:
            tile_results: YOLO results for each tile
            tile_coords: Coordinates of each tile (x0, y0, x1, y1)

        Returns:
            List of RawDetection objects in full-frame coordinates
        """
        detections = []
        detection_id = 0

        for result, (x0, y0, x1, y1) in zip(tile_results, tile_coords):
            if result.masks is not None and len(result.masks) > 0:
                boxes = result.boxes
                masks = result.masks

                for i in range(len(masks)):
                    # Get confidence score
                    confidence = float(boxes.conf[i]) if boxes is not None else 0.0

                    # Skip low confidence detections
                    if confidence < YOLO_CONF:
                        continue

                    # Get class name
                    class_id = int(boxes.cls[i]) if boxes is not None else 0
                    class_name = self.model.names[class_id] if class_id in self.model.names else "unknown"

                    # Extract mask and convert to polygon
                    mask = masks.data[i].cpu().numpy()

                    # Resize mask to tile size if needed
                    tile_h, tile_w = (y1 - y0), (x1 - x0)
                    if mask.shape != (tile_h, tile_w):
                        mask = cv2.resize(mask, (tile_w, tile_h))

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

        return detections

    def run_batch_inference(self, images: List[np.ndarray]) -> List[List[RawDetection]]:
        """
        Process a batch of images with tiled YOLO inference.

        Args:
            images: List of images to process (typically 2-8 images)

        Returns:
            List of detection lists, one per image
        """
        all_detections = []

        for image in images:
            # Generate tiles for this image
            tiles, tile_coords = self._generate_tiles(image)

            if not tiles:
                logger.warning("No valid tiles generated for image")
                all_detections.append([])
                continue

            logger.debug(f"Generated {len(tiles)} tiles for image {image.shape}")

            # Batch process all tiles through GPU
            device_label = "GPU" if self.device.startswith("cuda") else "CPU"
            logger.info(f"[{device_label}] Processing {len(tiles)} tiles in batches of {PHASE1_TILE_BATCH_SIZE}")
            tile_results = self._process_tiles_batch(tiles, PHASE1_TILE_BATCH_SIZE)

            # Convert tile results to full-frame detections
            detections = self._tiles_to_detections(tile_results, tile_coords)

            all_detections.append(detections)
            logger.info(f"Found {len(detections)} detections in image")

        return all_detections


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
                      output_dir: str = "raw_detections",
                      device: str = "auto",
                      half_precision: Optional[bool] = None,
                      batch_size: Optional[int] = None) -> Dict[str, Any]:
    """
    Process all extracted frames through YOLO detection with batching.

    Args:
        frames_dir: Directory containing extracted frames
        model_path: Path to YOLO model weights
        output_dir: Output directory for results
        device: Device for inference ('auto', 'cpu', 'cuda')
        half_precision: Whether to use half precision (None = auto)
        batch_size: Frames to process simultaneously (None = use config default)

    Returns:
        Summary statistics
    """
    # Initialize model
    model = YOLOCrackDetector(model_path, device=device, half_precision=half_precision)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Get all frame files
    frame_files = []
    for filename in os.listdir(frames_dir):
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_files.append(os.path.join(frames_dir, filename))

    frame_files.sort()

    if not frame_files:
        raise ValueError(f"No frame files found in {frames_dir}")

    # Determine batch size
    if batch_size is None:
        batch_size = PHASE1_FRAME_BATCH_SIZE

    device_label = "GPU" if model.device.startswith("cuda") else "CPU"
    logger.info(f"Phase 1 [{device_label}]: Processing {len(frame_files)} frames with batch size {batch_size}")

    total_detections = 0
    processed_frames = 0

    # Stream through frames in batches
    for batch_start in range(0, len(frame_files), batch_size):
        batch_paths = frame_files[batch_start:batch_start+batch_size]

        try:
            # Load batch into memory
            batch_images = []
            batch_frame_numbers = []

            for frame_path in batch_paths:
                image = cv2.imread(frame_path)
                if image is None:
                    logger.warning(f"Could not load image: {frame_path}")
                    continue

                batch_images.append(image)

                # Extract frame number
                frame_filename = os.path.basename(frame_path)
                frame_number = int(frame_filename.split('_')[1].split('.')[0])
                batch_frame_numbers.append(frame_number)

            if not batch_images:
                logger.warning("No valid images in batch")
                continue

            # Batch inference
            batch_detections = model.run_batch_inference(batch_images)

            # Save results for each frame
            for frame_path, image, frame_number, detections in zip(
                batch_paths[:len(batch_images)],
                batch_images,
                batch_frame_numbers,
                batch_detections
            ):
                H, W = image.shape[:2]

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

                total_detections += len(detections)
                processed_frames += 1

            # Clear batch from memory
            del batch_images
            torch.cuda.empty_cache()

            if processed_frames % 10 == 0:
                logger.info(f"Processed {processed_frames}/{len(frame_files)} frames, "
                          f"{total_detections} total detections")

        except Exception as e:
            logger.error(f"Error processing batch starting at {batch_start}: {e}")
            continue

    # Return summary
    summary = {
        "processed_frames": processed_frames,
        "total_frames": len(frame_files),
        "total_detections": total_detections,
        "avg_detections_per_frame": total_detections / max(processed_frames, 1),
        "batch_size": batch_size
    }

    logger.info(f"Phase 1 complete: {summary}")
    return summary
