"""
Phase 3a: Multi-scale keypoint feature extraction and caching.

This phase extracts features from all frames and saves them to disk,
enabling GPU/CPU workload separation for cloud deployment.
"""
import cv2
import numpy as np
import os
import pickle
import torch
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import logging
from contextlib import contextmanager

try:
    import psutil
except Exception:  # noqa: BLE001
    psutil = None

from phase3_keypoints import MultiScaleKeypointMatcher
from config import (
    PHASE3A_DETECTOR_AUTO, PHASE3A_FRAME_BATCH_SIZE,
    PHASE3A_SUPERPOINT_MAX_BATCH, PHASE3A_FORCE_DETECTOR
)
from utils import should_save_debug_outputs

logger = logging.getLogger(__name__)


def _bytes_to_gib(value: float) -> float:
    return value / (1024 ** 3)


@contextmanager
def _cuda_device_scope(device: torch.device):
    """Context manager that ensures torch ops run on the matcher device."""
    if device.type != "cuda":
        yield
        return

    prev_device = torch.cuda.current_device()
    device_index = device.index if device.index is not None else prev_device
    if device_index != prev_device:
        torch.cuda.set_device(device_index)
    try:
        yield
    finally:
        if prev_device != device_index:
            torch.cuda.set_device(prev_device)


def log_resource_usage(prefix: str, matcher: MultiScaleKeypointMatcher) -> None:
    """Log current CPU and GPU usage to help diagnose performance issues."""
    details: List[str] = []

    if psutil is not None:
        try:
            cpu_percent = psutil.cpu_percent(interval=None)
            virtual_mem = psutil.virtual_memory()
            details.append(
                f"CPU {cpu_percent:.1f}% | RAM { _bytes_to_gib(virtual_mem.used):.2f}GiB/{ _bytes_to_gib(virtual_mem.total):.2f}GiB"
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to capture CPU stats: %s", exc)

    if matcher.device.type == "cuda" and torch.cuda.is_available():
        try:
            with _cuda_device_scope(matcher.device):
                free, total = torch.cuda.mem_get_info()
                allocated = torch.cuda.memory_allocated()
                reserved = torch.cuda.memory_reserved()
            details.append(
                "GPU mem alloc {:.2f}GiB reserved {:.2f}GiB free {:.2f}GiB/{:.2f}GiB".format(
                    _bytes_to_gib(allocated),
                    _bytes_to_gib(reserved),
                    _bytes_to_gib(free),
                    _bytes_to_gib(total),
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to capture GPU stats: %s", exc)

    if details:
        logger.info("%s resource usage: %s", prefix, " | ".join(details))


def get_optimal_detector(use_cuda: bool) -> str:
    """
    Auto-select optimal detector based on hardware.

    Args:
        use_cuda: Whether CUDA is requested

    Returns:
        "SUPERPOINT" for GPU (supports batching), "SIFT" for CPU
    """
    if PHASE3A_FORCE_DETECTOR is not None:
        logger.info(f"Using forced detector: {PHASE3A_FORCE_DETECTOR}")
        return PHASE3A_FORCE_DETECTOR

    if not PHASE3A_DETECTOR_AUTO:
        logger.info("Auto-detection disabled, defaulting to SIFT")
        return "SIFT"

    if use_cuda and torch.cuda.is_available():
        # GPU available → Use SuperPoint (true batching)
        logger.info("GPU detected: Using SuperPoint (supports batching)")
        return "SUPERPOINT"
    elif hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
        # CUDA OpenCV available → Use CUDA SIFT (pseudo-batching)
        logger.info("CUDA OpenCV detected: Using SIFT with GPU acceleration")
        return "SIFT"
    else:
        # CPU only → Use standard SIFT
        logger.info("No GPU detected: Using CPU SIFT")
        return "SIFT"


@dataclass
class FrameFeatures:
    """
    Serializable container for frame feature data.

    Attributes:
        frame_id: Frame identifier
        image_shape: (height, width) of the frame
        features: Dict mapping (scale, filter_key) to (keypoints_data, descriptors)
                  where keypoints_data is a list of tuples (x, y, size, angle, response, octave, class_id)
        scales: List of scales used during extraction
        filter_variant_keys: List of filter variant keys used
    """
    frame_id: int
    image_shape: Tuple[int, int]
    features: Dict[Tuple[float, str], Tuple[List[Tuple[float, ...]], np.ndarray]] = field(default_factory=dict)
    scales: List[float] = field(default_factory=list)
    filter_variant_keys: List[str] = field(default_factory=list)


def serialize_keypoint(kp: cv2.KeyPoint) -> Tuple[float, float, float, float, float, int, int]:
    """
    Convert cv2.KeyPoint to serializable tuple.

    Args:
        kp: OpenCV KeyPoint object

    Returns:
        Tuple of (x, y, size, angle, response, octave, class_id)
    """
    return (
        float(kp.pt[0]),
        float(kp.pt[1]),
        float(kp.size),
        float(kp.angle),
        float(kp.response),
        int(kp.octave),
        int(kp.class_id)
    )


def build_frame_features_from_raw(
    raw_features: Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]],
    frame_id: int,
    image_shape: Tuple[int, int],
    matcher: MultiScaleKeypointMatcher
) -> Tuple[FrameFeatures, int]:
    """Convert detector outputs into serializable frame features."""
    serialized_features: Dict[Tuple[float, str], Tuple[List[Tuple[float, ...]], np.ndarray]] = {}

    for (scale, filter_key), (keypoints, descriptors) in raw_features.items():
        keypoints_data = [serialize_keypoint(kp) for kp in keypoints]

        if descriptors is not None and len(descriptors) > 0:
            descriptors_array = descriptors.astype(np.float32, copy=False)
        else:
            descriptors_array = np.array([], dtype=np.float32)

        serialized_features[(scale, filter_key)] = (keypoints_data, descriptors_array)

    frame_features = FrameFeatures(
        frame_id=frame_id,
        image_shape=image_shape,
        features=serialized_features,
        scales=list(matcher.scales),
        filter_variant_keys=list(matcher.filter_variant_keys)
    )

    total_keypoints = sum(len(kp_data) for kp_data, _ in serialized_features.values())

    return frame_features, total_keypoints


def extract_frame_features(
    image: np.ndarray,
    frame_id: int,
    matcher: MultiScaleKeypointMatcher,
    save_scale_images: bool = True
) -> FrameFeatures:
    """
    Extract multi-scale features from a single frame.

    Args:
        image: Input grayscale image
        frame_id: Frame identifier for debug output
        matcher: Initialized MultiScaleKeypointMatcher instance
        save_scale_images: Whether to save debug scale images

    Returns:
        FrameFeatures object with serialized keypoints and descriptors
    """
    # Extract features using existing detector
    raw_features = matcher.detect_multiscale_features(
        image,
        frame_id=frame_id,
        save_scale_images=save_scale_images
    )

    frame_features, total_keypoints = build_frame_features_from_raw(
        raw_features,
        frame_id,
        image.shape[:2],
        matcher,
    )

    logger.info(
        "Extracted features for frame %d: %d scale-filter combinations, %d total keypoints",
        frame_id,
        len(frame_features.features),
        total_keypoints,
    )

    return frame_features


def save_frame_features(features: FrameFeatures, output_dir: str = "keypoint_features") -> str:
    """
    Save frame features to disk as a pickle file.

    Args:
        features: FrameFeatures object to save
        output_dir: Directory to save features

    Returns:
        Path to saved file
    """
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, f"frame_{features.frame_id:06d}.pkl")

    try:
        with open(output_path, 'wb') as f:
            pickle.dump(features, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Get file size for logging
        file_size_kb = os.path.getsize(output_path) / 1024
        logger.debug(
            "Saved features for frame %d to %s (%.1f KB)",
            features.frame_id,
            output_path,
            file_size_kb
        )

        return output_path
    except Exception as e:
        logger.error("Failed to save features for frame %d: %s", features.frame_id, e)
        raise


def load_frame_features(frame_id: int, features_dir: str = "keypoint_features") -> Optional[FrameFeatures]:
    """
    Load frame features from disk.

    Args:
        frame_id: Frame identifier
        features_dir: Directory containing feature files

    Returns:
        FrameFeatures object or None if not found
    """
    feature_path = os.path.join(features_dir, f"frame_{frame_id:06d}.pkl")

    if not os.path.exists(feature_path):
        logger.warning("Feature file not found: %s", feature_path)
        return None

    try:
        with open(feature_path, 'rb') as f:
            features = pickle.load(f)

        logger.debug("Loaded features for frame %d from %s", frame_id, feature_path)
        return features
    except Exception as e:
        logger.error("Failed to load features for frame %d: %s", frame_id, e)
        return None


def extract_all_frame_features(
    frames_dir: str = "video_frames",
    output_dir: str = "keypoint_features",
    detector_type: Optional[str] = None,
    use_cuda: bool = False,
    batch_size: Optional[int] = None
) -> Dict[str, Any]:
    """
    Extract and save features for all frames in a directory with batching.

    Args:
        frames_dir: Directory containing frame images
        output_dir: Directory to save feature files
        detector_type: Type of keypoint detector (None = auto-select)
        use_cuda: Whether to use CUDA acceleration
        batch_size: Frames to process simultaneously (None = use config default)

    Returns:
        Summary statistics dictionary
    """
    logger.info("Starting Phase 3a: Feature Extraction")

    # Auto-select detector if not specified
    if detector_type is None:
        detector_type = get_optimal_detector(use_cuda)

    detector_type = detector_type.upper()

    # Check if debug outputs should be disabled (for performance)
    save_debug_images = should_save_debug_outputs()

    logger.info("Detector: %s, CUDA: %s, Debug outputs: %s",
                detector_type, use_cuda, "enabled" if save_debug_images else "disabled")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Initialize matcher once (reused across all frames)
    matcher = MultiScaleKeypointMatcher(detector_type=detector_type, use_cuda=use_cuda)

    # Get list of frame files
    frame_files = []
    for filename in os.listdir(frames_dir):
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_num_str = filename[6:-4]  # Extract number from "frame_NNNNNN.png"
            try:
                frame_id = int(frame_num_str)
                frame_files.append(frame_id)
            except ValueError:
                continue

    frame_files.sort()

    if len(frame_files) == 0:
        raise ValueError(f"No frames found in {frames_dir}")

    # Determine batch size
    if batch_size is None:
        batch_size = PHASE3A_FRAME_BATCH_SIZE if detector_type == "SUPERPOINT" else 4

    logger.info("Found %d frames to process with batch size %d", len(frame_files), batch_size)

    # Process statistics
    total_keypoints = 0
    total_file_size_kb = 0
    processed_frames = 0

    # Stream through frames in batches
    for batch_start in range(0, len(frame_files), batch_size):
        batch_ids = frame_files[batch_start:batch_start+batch_size]
        logger.debug("Processing batch starting at frame %d, batch_ids: %s", batch_start, batch_ids)

        try:
            # Load batch as grayscale
            batch_images = []
            valid_batch_ids = []

            for frame_id in batch_ids:
                frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")

                # Check if file exists
                if not os.path.exists(frame_path):
                    logger.error("Frame file does not exist: %s", frame_path)
                    continue

                # Check file size
                file_size = os.path.getsize(frame_path)
                if file_size == 0:
                    logger.error("Frame file is empty (0 bytes): %s", frame_path)
                    continue

                logger.debug("Loading frame %d from %s (size: %d bytes)", frame_id, frame_path, file_size)
                image = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)

                if image is None:
                    logger.error("cv2.imread returned None for frame %d at path: %s", frame_id, frame_path)
                    continue

                # Validate image properties
                if image.size == 0:
                    logger.error("Frame %d loaded but has size 0: shape=%s, dtype=%s",
                               frame_id, image.shape, image.dtype)
                    continue

                logger.debug("Frame %d loaded successfully: shape=%s, dtype=%s, size=%d pixels, min=%d, max=%d",
                           frame_id, image.shape, image.dtype, image.size, image.min(), image.max())

                batch_images.append(image)
                valid_batch_ids.append(frame_id)

            if not batch_images:
                logger.warning("No valid images in batch")
                continue

            # Extract features for batch
            if detector_type == "SUPERPOINT":
                max_superpoint_batch = max(1, PHASE3A_SUPERPOINT_MAX_BATCH)
                current_chunk_size = min(max_superpoint_batch, len(batch_images))
                chunk_start = 0

                while chunk_start < len(batch_images):
                    chunk_end = min(chunk_start + current_chunk_size, len(batch_images))
                    chunk_images = batch_images[chunk_start:chunk_end]
                    chunk_ids = valid_batch_ids[chunk_start:chunk_end]

                    if not chunk_images:
                        break

                    log_resource_usage(
                        f"SuperPoint chunk frames {chunk_ids[0]}-{chunk_ids[-1]}",
                        matcher,
                    )

                    # Validate all images before batch processing
                    logger.debug("Validating %d images before SuperPoint batch processing", len(chunk_images))
                    for idx, (img, fid) in enumerate(zip(chunk_images, chunk_ids)):
                        if img is None:
                            logger.error("Image %d (frame_id=%d) is None before batch processing!", idx, fid)
                        elif img.size == 0:
                            logger.error("Image %d (frame_id=%d) has size 0 before batch processing: shape=%s",
                                       idx, fid, img.shape)
                        else:
                            logger.debug("Image %d (frame_id=%d) valid: shape=%s, dtype=%s, size=%d, min=%d, max=%d",
                                       idx, fid, img.shape, img.dtype, img.size, img.min(), img.max())

                    try:
                        logger.info("Calling detect_multiscale_features_batch for frames %s (save_scale_images=%s)",
                                  chunk_ids, save_debug_images)
                        raw_features_batch = matcher.detect_multiscale_features_batch(
                            chunk_images,
                            frame_ids=chunk_ids,
                            save_scale_images=save_debug_images,
                        )
                        logger.info("detect_multiscale_features_batch completed successfully for frames %s", chunk_ids)
                    except RuntimeError as e:
                        err_msg = str(e)
                        if "out of memory" in err_msg.lower():
                            logger.error(
                                "CUDA OOM during SuperPoint batch for frames %s: %s",
                                chunk_ids,
                                err_msg,
                            )
                            if matcher.device.type == "cuda" and torch.cuda.is_available():
                                with _cuda_device_scope(matcher.device):
                                    torch.cuda.empty_cache()
                                    try:
                                        torch.cuda.reset_peak_memory_stats()
                                    except Exception:  # noqa: BLE001
                                        pass
                            if current_chunk_size == 1:
                                raise
                            current_chunk_size = max(1, current_chunk_size - 1)
                            logger.info(
                                "Reducing SuperPoint batch size to %d and retrying",
                                current_chunk_size,
                            )
                            continue
                        if "stack expects each tensor to be equal size" in err_msg.lower():
                            if current_chunk_size == 1:
                                logger.error(
                                    "SuperPoint tensor shape mismatch persisted for frame chunk %s: %s",
                                    chunk_ids,
                                    err_msg,
                                )
                                chunk_start = chunk_end
                                continue

                            current_chunk_size = max(1, current_chunk_size // 2)
                            logger.warning(
                                "SuperPoint produced variable tensor sizes for frames %s; reducing batch size to %d",
                                chunk_ids,
                                current_chunk_size,
                            )
                            continue
                        logger.error(
                            "Failed SuperPoint batch for frames %s: %s",
                            chunk_ids,
                            err_msg,
                        )
                        chunk_start = chunk_end
                        continue
                    except Exception as e:
                        logger.error(
                            "Failed SuperPoint batch for frames %s: %s",
                            chunk_ids,
                            e,
                        )
                        chunk_start = chunk_end
                        continue

                    for raw_features, image, frame_id in zip(
                        raw_features_batch, chunk_images, chunk_ids
                    ):
                        try:
                            frame_features, frame_keypoints = build_frame_features_from_raw(
                                raw_features,
                                frame_id,
                                image.shape[:2],
                                matcher,
                            )

                            saved_path = save_frame_features(frame_features, output_dir)

                            total_keypoints += frame_keypoints
                            total_file_size_kb += os.path.getsize(saved_path) / 1024
                            processed_frames += 1

                            logger.info(
                                "Extracted features for frame %d: %d scale-filter combinations, %d total keypoints",
                                frame_id,
                                len(frame_features.features),
                                frame_keypoints,
                            )
                        except Exception as e:
                            logger.error("Failed to process frame %d: %s", frame_id, e)
                            continue

                    chunk_start = chunk_end

                    if current_chunk_size < max_superpoint_batch:
                        current_chunk_size = min(max_superpoint_batch, current_chunk_size * 2)
            else:
                for image, frame_id in zip(batch_images, valid_batch_ids):
                    try:
                        frame_features = extract_frame_features(
                            image,
                            frame_id,
                            matcher,
                            save_scale_images=save_debug_images,
                        )

                        saved_path = save_frame_features(frame_features, output_dir)

                        frame_keypoints = sum(
                            len(kp_data) for kp_data, _ in frame_features.features.values()
                        )
                        total_keypoints += frame_keypoints
                        total_file_size_kb += os.path.getsize(saved_path) / 1024
                        processed_frames += 1

                    except Exception as e:
                        logger.error("Failed to process frame %d: %s", frame_id, e)
                        continue

            # Clear batch from memory
            del batch_images
            if use_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()

            if processed_frames % 10 == 0:
                logger.info("Processed %d/%d frames", processed_frames, len(frame_files))

        except Exception as e:
            logger.error("Error processing batch starting at %d: %s", batch_start, e)
            continue

    # Summary statistics
    avg_keypoints = total_keypoints / max(processed_frames, 1)
    avg_file_size_kb = total_file_size_kb / max(processed_frames, 1)

    summary = {
        "processed_frames": processed_frames,
        "total_frames": len(frame_files),
        "total_keypoints": total_keypoints,
        "avg_keypoints_per_frame": avg_keypoints,
        "total_storage_kb": total_file_size_kb,
        "avg_storage_per_frame_kb": avg_file_size_kb,
        "detector_type": detector_type,
        "use_cuda": use_cuda,
        "batch_size": batch_size,
        "scales": list(matcher.scales),
        "filter_variants": list(matcher.filter_variant_keys)
    }

    logger.info("Phase 3a complete: %d frames processed, %d total keypoints",
                processed_frames, total_keypoints)
    logger.info("Average: %.1f keypoints/frame, %.1f KB/frame",
                avg_keypoints, avg_file_size_kb)

    return summary
