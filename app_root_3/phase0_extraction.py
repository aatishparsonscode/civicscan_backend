"""
Phase 0: Video frame extraction.
"""
import cv2
import os
from typing import Tuple, Optional, List
import logging
from concurrent.futures import ThreadPoolExecutor
from config import PHASE0_WRITE_BATCH_SIZE

logger = logging.getLogger(__name__)


def _write_frame_worker(args: Tuple[str, int, any]) -> bool:
    """
    Worker function to write a single frame to disk.

    Args:
        args: Tuple of (output_dir, frame_number, frame_data)

    Returns:
        True if write successful, False otherwise
    """
    output_dir, frame_number, frame = args
    frame_filename = f"frame_{frame_number:06d}.png"
    frame_path = os.path.join(output_dir, frame_filename)

    try:
        success = cv2.imwrite(frame_path, frame)
        if not success:
            logger.warning(f"Failed to write frame {frame_number}")
            return False
        return True
    except Exception as e:
        logger.error(f"Error writing frame {frame_number}: {e}")
        return False


def _write_frames_parallel(frame_buffer: List[Tuple[int, any]], output_dir: str, max_workers: int = 8) -> int:
    """
    Write multiple frames to disk in parallel using ThreadPoolExecutor.

    Args:
        frame_buffer: List of (frame_number, frame_data) tuples
        output_dir: Directory to save frames
        max_workers: Maximum number of parallel write threads

    Returns:
        Number of successfully written frames
    """
    if not frame_buffer:
        return 0

    # Prepare arguments for parallel writes
    write_args = [(output_dir, frame_num, frame) for frame_num, frame in frame_buffer]

    # Parallel write using ThreadPoolExecutor
    successful_writes = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(_write_frame_worker, write_args)
        successful_writes = sum(1 for success in results if success)

    return successful_writes


def extract_frames(video_path: str, output_dir: str = "video_frames",
                  frame_start: int = 1, max_frames: Optional[int] = None) -> Tuple[int, Tuple[int, int], float]:
    """
    Extract frames from video file.

    Args:
        video_path: Path to input video file
        output_dir: Directory to save extracted frames
        frame_start: Frame number to start from (1-indexed)
        max_frames: Maximum number of frames to extract (None for all)

    Returns:
        Tuple of (frame_count, (width, height), fps)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Debug: Check if file exists and print file info
    if not os.path.exists(video_path):
        raise ValueError(f"Video file does not exist: {video_path}")

    file_size = os.path.getsize(video_path)
    logger.info(f"Video file exists: {video_path}, size: {file_size} bytes")

    # Try different OpenCV backends for better compatibility
    backends_to_try = [
        cv2.CAP_AVFOUNDATION,  # macOS native (best for .mov)
        cv2.CAP_FFMPEG,        # FFmpeg backend
        cv2.CAP_ANY            # Auto-detect
    ]

    cap = None
    for backend in backends_to_try:
        logger.info(f"Trying OpenCV backend: {backend}")
        cap = cv2.VideoCapture(video_path, backend)
        if cap.isOpened():
            logger.info(f"Successfully opened video with backend: {backend}")
            break
        cap.release()

    if cap is None or not cap.isOpened():
        # Try without specifying backend
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file with any backend: {video_path}")

    # Get video metadata
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(f"Video metadata: {width}x{height}, {fps} FPS, {total_frames} frames")
    logger.info(f"Frame extraction settings: start={frame_start}, max_frames={max_frames}")
    logger.info(f"Phase 0 [CPU]: Parallel frame writing with batch size {PHASE0_WRITE_BATCH_SIZE}")

    frame_count = 0
    current_frame_number = 1
    frame_buffer = []  # Buffer for batched writes

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Check if we've reached the starting frame
            if current_frame_number < frame_start:
                current_frame_number += 1
                continue

            # Check if we've extracted enough frames
            if max_frames is not None and frame_count >= max_frames:
                logger.info(f"Reached maximum frame limit: {max_frames}")
                break

            # Add frame to buffer
            frame_buffer.append((current_frame_number, frame.copy()))
            frame_count += 1
            current_frame_number += 1

            # Flush buffer when it reaches batch size
            if len(frame_buffer) >= PHASE0_WRITE_BATCH_SIZE:
                successful_writes = _write_frames_parallel(frame_buffer, output_dir)
                if successful_writes < len(frame_buffer):
                    logger.warning(f"Some frames failed to write: {len(frame_buffer) - successful_writes}/{len(frame_buffer)}")
                frame_buffer.clear()  # Clear buffer to free memory

                if frame_count % 100 == 0:
                    logger.info(f"Extracted {frame_count} frames (current frame: {current_frame_number-1})...")

        # Flush remaining frames in buffer
        if frame_buffer:
            successful_writes = _write_frames_parallel(frame_buffer, output_dir)
            if successful_writes < len(frame_buffer):
                logger.warning(f"Some final frames failed to write: {len(frame_buffer) - successful_writes}/{len(frame_buffer)}")
            frame_buffer.clear()

    finally:
        cap.release()

    end_frame = frame_start + frame_count - 1 if frame_count > 0 else frame_start
    logger.info(f"Extraction complete: {frame_count} frames saved to {output_dir} (frames {frame_start}-{end_frame})")
    return frame_count, (width, height), fps


def get_video_metadata(video_path: str) -> dict:
    """
    Get video metadata without extracting frames.

    Args:
        video_path: Path to video file

    Returns:
        Dictionary with video metadata
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    try:
        metadata = {
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_seconds": cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
        }
    finally:
        cap.release()

    return metadata


def list_extracted_frames(frames_dir: str = "video_frames") -> list:
    """
    List all extracted frame files in order.

    Args:
        frames_dir: Directory containing extracted frames

    Returns:
        List of frame file paths in order
    """
    if not os.path.exists(frames_dir):
        return []

    frame_files = []
    for filename in os.listdir(frames_dir):
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_files.append(os.path.join(frames_dir, filename))

    # Sort by frame number
    frame_files.sort()
    return frame_files


def get_frame_ids(frames_dir: str = "video_frames") -> list:
    """
    Get list of frame IDs (frame numbers) from extracted frames.

    Args:
        frames_dir: Directory containing extracted frames

    Returns:
        List of frame IDs as integers
    """
    frame_files = list_extracted_frames(frames_dir)
    frame_ids = []

    for frame_path in frame_files:
        filename = os.path.basename(frame_path)
        # Extract frame number from filename like "frame_000001.png"
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_num_str = filename[6:-4]  # Remove "frame_" and ".png"
            try:
                frame_id = int(frame_num_str)
                frame_ids.append(frame_id)
            except ValueError:
                continue

    return sorted(frame_ids)