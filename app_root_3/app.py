"""
CivicScan FastAPI Application - 4-Phase Computer Vision Pipeline for Crack Detection and Tracking
"""
import os
import logging
import asyncio
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import uuid
import shutil
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks, Form
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import our pipeline modules
from phase0_extraction import extract_frames, get_video_metadata
from phase1_yolo import process_all_frames
from phase2_cleanup import process_all_frames_cleanup
from phase3_keypoints import process_all_frame_pairs_keypoints
from phase3_5_dense_flow import process_all_frames_dense_flow
from phase4_tracking import track_cracks_across_frames, CrackTracker
from phase5_track_merging import merge_fragmented_tracks
from phase6_best_frame import select_best_frames
from phase6_5_arbitration import arbitrate_best_frames
from phase7_best_video import make_best_frames_video
from phase8_crack_classification import classify_cracks_phase8
from phase9_measurement import measure_widths_phase9
from phase10_report import generate_phase10_report
from utils import create_output_directories
import json
import glob
import numpy as np
import cv2
import tempfile
import sys
from io import BytesIO
from PIL import Image
import base64
import torch

from s3_mirror import mirror_phase_outputs
from batch_client import get_batch_client



# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="CivicScan API",
    description="Computer vision pipeline for crack detection and tracking in infrastructure",
    version="1.0.0"
)

# --- YOLOP lane model (lazy-loaded) ---
LANE_MODEL = None

def get_lane_model():
    """Load and cache the YOLOP lane detection model."""
    global LANE_MODEL
    if LANE_MODEL is None:
        try:
            base_dir = Path(__file__).resolve().parent
            # Ensure local app_root_3 is importable
            if str(base_dir) not in sys.path:
                sys.path.append(str(base_dir))
            from yolop_model import load_yolop_model  # noqa: E402
            LANE_MODEL = load_yolop_model(device='cpu')
            logger.info("YOLOP lane model loaded (device=cpu)")
        except Exception as e:
            logger.error(f"Failed to load YOLOP lane model: {e}")
            raise
    return LANE_MODEL

# Ensure existing jobs are discovered on startup even if lifespan is not wired
@app.on_event("startup")
async def _startup_scan_jobs():
    try:
        create_output_directories()
        if not os.path.exists(DEFAULT_MODEL_PATH):
            logger.warning(f"Default model not found: {DEFAULT_MODEL_PATH}")
        scan_existing_jobs()
    except Exception as e:
        logger.error(f"Startup initialization failed: {e}")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state for tracking processing jobs
processing_jobs: Dict[str, Dict[str, Any]] = {}

# Default model path (updated per user's request)
DEFAULT_MODEL_PATH = "best-16-500-epoch.pt"

_s3_flag = os.environ.get("S3_MIRROR_ENABLED", "0").lower()
if _s3_flag in {"1", "true", "yes", "on"}:
    _s3_bucket = os.environ.get("S3_BUCKET")
    _s3_prefix = os.environ.get("S3_PREFIX", "jobs/")
    if not _s3_bucket:
        logger.warning("S3 mirroring enabled but S3_BUCKET is not configured.")
    else:
        logger.info("S3 mirroring enabled: bucket=%s prefix=%s", _s3_bucket, _s3_prefix)

# Batch mode configuration
USE_BATCH_MODE = os.environ.get("USE_BATCH_MODE", "0").lower() in {"1", "true", "yes", "on"}
if USE_BATCH_MODE:
    logger.info("🚀 Batch mode ENABLED - Jobs will be submitted to AWS Batch")
else:
    logger.info("💻 Local mode - Jobs will run as background tasks")


def _resolve_bool_flag(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    lowered = value.strip().lower()
    if lowered in {"", "auto"}:
        return default
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


def _resolve_torch_device(pref: Optional[str]) -> str:
    target = (pref or "auto").strip().lower()
    if target in {"cpu"}:
        return "cpu"
    if target.startswith("cuda") or target == "gpu":
        if torch.cuda.is_available():
            return "cuda" if target in {"cuda", "gpu"} else target
        logger.warning("CUDA requested via %s but torch.cuda.is_available() is False; using CPU", target)
        return "cpu"
    if target == "auto" or target == "":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


_device_pref_env = os.environ.get("CIVICSCAN_DEVICE", "auto")
_half_pref_env = os.environ.get("CIVICSCAN_HALF_PRECISION", "auto")
_keypoint_pref_env = os.environ.get("CIVICSCAN_KEYPOINTS_DEVICE", "auto")
_keypoint_backend_env = os.environ.get("CIVICSCAN_KEYPOINTS_BACKEND", "SIFT")

TORCH_DEVICE = _resolve_torch_device(_device_pref_env)
USE_HALF_PRECISION = _resolve_bool_flag(_half_pref_env, default=TORCH_DEVICE.startswith("cuda"))
USE_CUDA_KEYPOINTS = _resolve_bool_flag(_keypoint_pref_env, default=TORCH_DEVICE.startswith("cuda"))
KEYPOINTS_BACKEND = _keypoint_backend_env.strip().upper() or "SIFT"
if KEYPOINTS_BACKEND not in {"SIFT", "AKAZE", "ORB", "SUPERPOINT"}:
    logger.warning("Unsupported keypoint backend %s; falling back to SIFT", KEYPOINTS_BACKEND)
    KEYPOINTS_BACKEND = "SIFT"

logger.info(
    "Computation configuration: torch_device=%s, half_precision=%s, cuda_keypoints=%s, keypoint_backend=%s",
    TORCH_DEVICE,
    USE_HALF_PRECISION,
    USE_CUDA_KEYPOINTS,
    KEYPOINTS_BACKEND,
)


from coordinate_overlay_service import (
    process_coordinate_overlay,
    process_coordinate_overlay_from_H,
    parse_homography_line,
    save_homography_only,
    ensure_job_dir,
)


def update_job_phase(job_id: str, phase: str, results: Optional[Dict[str, Any]] = None) -> None:
    """
    Update job phase and save metadata.

    Args:
        job_id: Job identifier
        phase: Current phase name
        results: Optional phase results to store
    """
    job = processing_jobs[job_id]
    job["phase"] = phase
    if results is not None:
        if "results" not in job:
            job["results"] = {}
        job["results"][phase] = results
    save_job_metadata(job_id, job)

    try:
        mirror_phase_outputs(job_id, job.get("job_dir"), phase, results)
    except Exception as exc:  # noqa: BLE001
        logger.warning("S3 mirror failed for job %s phase %s: %s", job_id, phase, exc)


def save_job_metadata(job_id: str, job_data: Dict[str, Any]) -> None:
    """
    Save job metadata to disk for persistence across server restarts.

    Args:
        job_id: Job identifier
        job_data: Job data dictionary
    """
    try:
        job_dir = job_data.get("job_dir")
        if job_dir and os.path.exists(job_dir):
            metadata_path = os.path.join(job_dir, "job_metadata.json")
            # Create a clean copy without potentially large data
            metadata = {
                "job_id": job_id,
                "status": job_data.get("status"),
                "video_path": job_data.get("video_path"),
                "job_dir": job_data.get("job_dir"),
                "config": job_data.get("config"),
                "phase": job_data.get("phase"),
                "created_at": job_data.get("created_at"),
                "results": job_data.get("results", {}),
                "has_calibration": job_data.get("has_calibration"),
            }
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.debug(f"Saved metadata for job {job_id}")
    except Exception as e:
        logger.warning(f"Failed to save metadata for job {job_id}: {e}")


def load_job_metadata(job_dir: str) -> Optional[Dict[str, Any]]:
    """
    Load job metadata from disk.

    Args:
        job_dir: Job directory path

    Returns:
        Job metadata dictionary or None if not found/invalid
    """
    try:
        metadata_path = os.path.join(job_dir, "job_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        logger.warning(f"Failed to load metadata from {job_dir}: {e}")
    return None


def detect_job_status(job_dir: str) -> str:
    """
    Detect job status based on existing output files and directories.

    Args:
        job_dir: Job directory path

    Returns:
        Detected status string
    """
    if not os.path.exists(job_dir):
        return "failed"

    # Check for various output indicators
    video_frames_dir = os.path.join(job_dir, "video_frames")
    yolo_dir = os.path.join(job_dir, "yolo_output")
    keypoints_dir = os.path.join(job_dir, "keypoint_traces")
    dense_flow_dir = os.path.join(job_dir, "dense_flow")
    tracks_dir = os.path.join(job_dir, "tracks")
    tracks_post_merge_dir = os.path.join(job_dir, "tracks_post_merge")

    # Check completion markers in reverse order (latest phases first)
    if os.path.exists(tracks_post_merge_dir) and os.listdir(tracks_post_merge_dir):
        return "completed"  # Phase 5 completed
    elif os.path.exists(tracks_dir) and os.listdir(tracks_dir):
        return "completed"  # Phase 4 completed (can run Phase 5)
    elif os.path.exists(dense_flow_dir) and os.listdir(dense_flow_dir):
        return "completed"  # Phase 3.5 completed
    elif os.path.exists(keypoints_dir) and os.path.exists(os.path.join(keypoints_dir, "pairs")):
        return "completed"  # Phase 3 completed
    elif os.path.exists(yolo_dir) and os.listdir(yolo_dir):
        return "completed"  # Phase 1-2 completed
    elif os.path.exists(video_frames_dir) and os.listdir(video_frames_dir):
        return "completed"  # Phase 0 completed
    else:
        return "uploaded"  # Only uploaded, no processing done


def scan_existing_jobs() -> None:
    """
    Scan the jobs directory and recover existing jobs into memory.
    Called on startup to restore job state from disk.
    """
    jobs_base_dir = "jobs"
    if not os.path.exists(jobs_base_dir):
        logger.info("No jobs directory found, starting with empty job state")
        return

    recovered_count = 0

    try:
        # Find all job directories
        job_dirs = glob.glob(os.path.join(jobs_base_dir, "*"))
        job_dirs = [d for d in job_dirs if os.path.isdir(d)]

        for job_dir in job_dirs:
            job_id = os.path.basename(job_dir)

            # Skip if not a valid UUID-like job ID
            if len(job_id) != 36 or job_id.count('-') != 4:
                continue

            # Try to load metadata
            metadata = load_job_metadata(job_dir)
            if metadata:
                # Use saved metadata
                job_data = metadata.copy()
            else:
                # Create minimal job data if no metadata file
                video_files = glob.glob(os.path.join(job_dir, "*.mp4"))
                video_files.extend(glob.glob(os.path.join(job_dir, "*.mov")))
                video_files.extend(glob.glob(os.path.join(job_dir, "*.avi")))

                video_path = video_files[0] if video_files else None
                job_data = {
                    "job_id": job_id,
                    "video_path": video_path,
                    "job_dir": job_dir,
                    "config": {},
                    "results": {}
                }

            job_data.setdefault("job_id", job_id)

            # Detect current status
            job_data["status"] = detect_job_status(job_dir)
            job_data.setdefault("results", {})

            # Add to memory
            processing_jobs[job_id] = job_data
            recovered_count += 1

            logger.info(f"Recovered job {job_id}: status={job_data['status']}")

    except Exception as e:
        logger.error(f"Failed to scan existing jobs: {e}")

    logger.info(f"Recovered {recovered_count} existing jobs from disk")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize application on startup and cleanup on shutdown."""
    logger.info("Starting CivicScan API")

    # Create output directories
    create_output_directories()

    # Check if default model exists
    if not os.path.exists(DEFAULT_MODEL_PATH):
        logger.warning(f"Default model not found: {DEFAULT_MODEL_PATH}")
    else:
        logger.info(f"Default model found: {DEFAULT_MODEL_PATH}")

    # Recover existing jobs from disk
    scan_existing_jobs()

    yield

    # Cleanup on shutdown
    logger.info("Shutting down CivicScan API")


# Pydantic models for API requests/responses
class ProcessingStatus(BaseModel):
    job_id: str
    status: str  # "pending", "running", "completed", "failed"
    phase: Optional[str] = None
    progress: Optional[float] = None
    message: Optional[str] = None
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class PipelineConfig(BaseModel):
    model_path: Optional[str] = DEFAULT_MODEL_PATH
    run_all_phases: bool = True
    phases_to_run: Optional[List[str]] = None  # ["phase0", "phase1", "phase2", "phase3", "phase3_5", "phase4", "phase5", "phase6", "phase6_5", "phase7", "phase8", "phase9", "phase10"]
    frame_start: Optional[int] = 1  # Frame number to start from (1-indexed)
    max_frames: Optional[int] = None  # Maximum number of frames to process
    # New: start at a specific phase and run all following phases (overrides phases_to_run)
    start_phase: Optional[str] = None  # one of: "phase0","phase1","phase2","phase3","phase3_5","phase4","phase5","phase6","phase6_5","phase7","phase8","phase9","phase10"


class VideoMetadata(BaseModel):
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "CivicScan API - Infrastructure Crack Detection and Tracking",
        "version": "1.0.0",
        "phases": [
            "Phase 0: Video Frame Extraction",
            "Phase 1: Tiled YOLO Inference",
            "Phase 2: Polygon Cleanup and Filtering",
            "Phase 3: Multi-scale Keypoint Matching",
            "Phase 4: Cross-frame Crack Tracking",
            "Phase 5: Track Merging",
            "Phase 6: Best Frame Selection",
            "Phase 6.5: Cross-class Arbitration (optional)",
            "Phase 7: Best-Frames Video",
            "Phase 8: Crack Type Classification",
            "Phase 9: Width Measurement (Homography)",
            "Phase 10: Crack Report Generation"
        ]
    }


def _validate_calibration_payload(payload: Any) -> int:
    """Validate minimal calibration schema. Returns paper count or raises ValueError."""
    if not isinstance(payload, dict):
        raise ValueError("calibration must be a JSON object")
    papers = payload.get("papers")
    if not isinstance(papers, list):
        raise ValueError("calibration.papers must be a list")
    return len(papers)


@app.post("/upload-video", response_model=Dict[str, str])
async def upload_video(
    file: UploadFile = File(...),
    calibration_file: UploadFile = File(None),
    calibration_json: Optional[str] = Form(None),
):
    """
    Upload a video file for processing.

    Args:
        file: Video file to upload

    Returns:
        Dictionary with job_id and upload status
    """
    # Validate file type
    if not file.content_type or not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File must be a video")

    # Generate job ID
    job_id = str(uuid.uuid4())

    # Create job directory
    job_dir = f"jobs/{job_id}"
    os.makedirs(job_dir, exist_ok=True)

    # Determine file extension from original filename or content type
    original_filename = file.filename or "video"
    if "." in original_filename:
        file_extension = original_filename.split(".")[-1].lower()
    else:
        # Map content types to extensions
        content_type_map = {
            "video/mp4": "mp4",
            "video/avi": "avi",
            "video/mov": "mov",
            "video/quicktime": "mov",
            "video/x-msvideo": "avi",
            "video/webm": "webm"
        }
        file_extension = content_type_map.get(file.content_type, "mp4")

    # Save uploaded file with correct extension
    video_path = os.path.join(job_dir, f"input_video.{file_extension}")
    try:
        with open(video_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Failed to save video: {str(e)}")

    # Test if OpenCV can read the video
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail=f"Video file format not supported by OpenCV. Please use MP4, AVI, or MOV format."
        )
    cap.release()

    # Optionally save calibration JSON into calibration/papers.json
    calib_saved = False
    calib_dir = os.path.join(job_dir, "calibration")
    os.makedirs(calib_dir, exist_ok=True)
    try:
        calib_payload: Optional[Dict[str, Any]] = None
        if calibration_file is not None:
            try:
                raw = await calibration_file.read()
                calib_payload = json.loads(raw.decode("utf-8"))
            except Exception as e:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"Invalid calibration_file JSON: {e}")
        elif calibration_json is not None:
            try:
                calib_payload = json.loads(calibration_json)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"Invalid calibration_json: {e}")

        if calib_payload is not None:
            paper_count = _validate_calibration_payload(calib_payload)
            out_path = os.path.join(calib_dir, "papers.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(calib_payload, f, indent=2)
            calib_saved = True
    except HTTPException:
        # surface validation errors as-is
        raise
    except Exception as e:  # noqa: BLE001
        # Non-fatal: keep the job; client can upload calibration later
        logger.warning("Failed to save calibration for job %s: %s", job_id, e)

    # Initialize job status
    job_data = {
        "status": "uploaded",
        "video_path": video_path,
        "job_dir": job_dir,
        "created_at": asyncio.get_event_loop().time(),
        "job_id": job_id,
        "has_calibration": bool(calib_saved),
    }
    processing_jobs[job_id] = job_data

    # Save job metadata to disk
    save_job_metadata(job_id, job_data)

    # If using Batch mode, upload video to S3
    if USE_BATCH_MODE:
        try:
            s3_bucket = os.environ.get("S3_BUCKET", "civicscan-dev-data")
            s3_prefix = os.environ.get("S3_PREFIX", "jobs").rstrip("/")
            s3_key = f"{s3_prefix}/{job_id}/input_video.{file_extension}"

            import boto3
            s3_client = boto3.client('s3')
            s3_client.upload_file(video_path, s3_bucket, s3_key)
            logger.info(f"Video uploaded to S3: s3://{s3_bucket}/{s3_key}")

            # Also upload metadata to S3
            metadata_key = f"{s3_prefix}/{job_id}/metadata.json"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=metadata_key,
                Body=json.dumps(job_data, default=str),
                ContentType='application/json'
            )
            logger.info(f"Metadata uploaded to S3: s3://{s3_bucket}/{metadata_key}")

            # Upload calibration file if it exists
            if calib_saved:
                calib_path = os.path.join(calib_dir, "papers.json")
                calib_s3_key = f"{s3_prefix}/{job_id}/calibration/papers.json"
                s3_client.upload_file(calib_path, s3_bucket, calib_s3_key)
                logger.info(f"Calibration uploaded to S3: s3://{s3_bucket}/{calib_s3_key}")

        except Exception as e:
            logger.error(f"Failed to upload to S3: {e}")
            # Don't fail the upload if S3 fails, job can still run locally

    logger.info(f"Video uploaded for job {job_id}: {file.filename} -> {video_path}")

    return {"job_id": job_id, "status": "uploaded", "message": "Video uploaded successfully"}


@app.post("/lane-overlay")
async def lane_overlay(
    file: UploadFile = File(...),
    include_drivable: bool = False,
    lane_alpha: float = 1.0,
    drivable_alpha: float = 0.0
):
    """
    Generate a lane-line overlay image using the YOLOP model.

    Args:
        file: Image file upload
        include_drivable: Include drivable area overlay if True
        lane_alpha: Opacity for lane lines (0.0–1.0)
        drivable_alpha: Opacity for drivable area (0.0–1.0)

    Returns:
        PNG image with overlay
    """
    try:
        contents = await file.read()
        # Open as PIL to preserve RGB order so internal preprocessing is correct
        image = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

    # Load model lazily
    try:
        model = get_lane_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load lane model: {str(e)}")

    try:
        # Only include drivable overlay if requested
        effective_drivable_alpha = drivable_alpha if include_drivable else 0.0
        overlay = model.create_overlay(
            image,
            lane_color=(0, 255, 0),
            drivable_color=(255, 0, 0),
            lane_alpha=float(lane_alpha),
            drivable_alpha=float(effective_drivable_alpha)
        )

        # Encode as PNG
        buffer = BytesIO()
        Image.fromarray(overlay).save(buffer, format="PNG")
        buffer.seek(0)
        return StreamingResponse(buffer, media_type="image/png")
    except Exception as e:
        logger.error(f"Lane overlay failed: {e}")
        raise HTTPException(status_code=500, detail=f"Lane overlay failed: {str(e)}")


@app.post("/jobs/{job_id}/overlay/coordinate-system")
async def coordinate_system_overlay(
    job_id: str,
    file: UploadFile = File(..., description="Input image file (JPG/PNG) for overlay"),
    corners: Optional[str] = Form(None, description="JSON string of 4 image-space corners [[x0,y0],[x1,y1],[x2,y2],[x3,y3]] in any order; orientation auto-resolved", example='[[123,456],[987,450],[1002,820],[112,830]]'),
    homography: Optional[str] = Form(None, description="Optional world→image homography (row-major 3x3) as JSON list of 9 or 3x3 nested list; if provided, corners are ignored", example='[-0.9,-0.08,2018,0.30,-0.16,1780,0.00012,0.000091,1.0]'),
    world_width: float = Form(..., description="One physical dimension of the rectangle (assigned automatically for corners; used as world extent with homography)", example=1.20),
    world_height: float = Form(..., description="The other physical dimension (assigned automatically for corners; used as world extent with homography)", example=1.68),
    grid_spacing: float = Form(..., description="Spacing between grid lines (same units as the dimensions)", example=0.10),
    units: str = Form("m", description="Units label used for display and metadata", example="m"),
    return_type: str = Form("image", description="Response type: image|json|both", example="image"),
):
    """
    Create a coordinate-system overlay aligned to a quadrilateral, save under the job, and return overlay and metadata.

    Example curl (corners):
    curl -X POST "http://localhost:8000/jobs/123e4567-e89b-12d3-a456-426614174000/overlay/coordinate-system" \
         -F "file=@lane_model_2/YOLOP/road.jpg" \
         -F 'corners=[[123,456],[987,450],[1002,820],[112,830]]' \
         -F "world_width=1.20" -F "world_height=1.68" -F "grid_spacing=0.10" \
         -F "units=m" \
         -F "return_type=image" --output overlay.png
    Example curl (homography):
    curl -X POST "http://localhost:8000/jobs/123e4567-e89b-12d3-a456-426614174000/overlay/coordinate-system" \
         -F "file=@lane_model_2/YOLOP/road.jpg" \
         -F 'homography=[-0.9,-0.08,2018,0.30,-0.16,1780,0.00012,0.000091,1.0]' \
         -F "world_width=210" -F "world_height=297" -F "grid_spacing=10" -F "units=mm" \
         -F "return_type=image" --output overlay.png
    """
    # Ensure job dir exists
    ensure_job_dir(job_id)

    # Read image
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents)).convert("RGB")
        img_rgb = np.array(image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")

    # Parse input mode (homography or corners)
    H = None
    img_corners = None
    if homography:
        try:
            H_json = json.loads(homography)
            if isinstance(H_json, list) and len(H_json) == 9:
                H = np.array(H_json, dtype=np.float64).reshape(3, 3)
            elif isinstance(H_json, list) and len(H_json) == 3 and all(isinstance(row, list) and len(row) == 3 for row in H_json):
                H = np.array(H_json, dtype=np.float64)
            else:
                raise ValueError("homography must be 9 elements or 3x3 nested list")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid homography: {str(e)}")
    elif corners:
        try:
            cdata = json.loads(corners)
            if not (isinstance(cdata, list) and len(cdata) == 4 and all(len(p) == 2 for p in cdata)):
                raise ValueError("corners must be 4 [x,y] points")
            img_corners = np.array(cdata, dtype=np.float32)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid corners: {str(e)}")
    else:
        raise HTTPException(status_code=400, detail="Provide either 'homography' or 'corners'")

    # Validate sizes
    if world_width <= 0 or world_height <= 0:
        raise HTTPException(status_code=400, detail="world_width and world_height must be > 0")
    if grid_spacing <= 0:
        raise HTTPException(status_code=400, detail="grid_spacing must be > 0")
    # Delegate to service for orientation, homography, drawing, and saving
    try:
        if H is not None:
            overlay_rgb, saved_meta = process_coordinate_overlay_from_H(
                job_id,
                img_rgb,
                H,
                float(world_width),
                float(world_height),
                float(grid_spacing),
                units,
            )
        else:
            overlay_rgb, saved_meta = process_coordinate_overlay(
                job_id,
                img_rgb,
                img_corners.astype(np.float32),
                float(world_width),
                float(world_height),
                float(grid_spacing),
                units,
            )
    except Exception as e:
        logger.exception("Failed to draw coordinate overlay")
        raise HTTPException(status_code=500, detail=f"Failed to draw overlay: {str(e)}")

    # Build responses
    if return_type == "json":
        return JSONResponse(content=saved_meta)
    elif return_type == "both":
        buf = BytesIO()
        Image.fromarray(overlay_rgb).save(buf, format="PNG")
        overlay_b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        merged = saved_meta.copy()
        merged["overlay_png_b64"] = overlay_b64
        return JSONResponse(content=merged)
    else:
        # Return image/png by default
        buffer = BytesIO()
        Image.fromarray(overlay_rgb).save(buffer, format="PNG")
        buffer.seek(0)
        return StreamingResponse(buffer, media_type="image/png")


@app.get("/jobs/{job_id}/coordinate-system")
async def get_coordinate_system(job_id: str):
    """Return the latest saved coordinate-system calibration metadata for a job."""
    calib_dir = os.path.join("jobs", job_id, "calibration")
    latest = os.path.join(calib_dir, "latest.json")
    if not os.path.exists(latest):
        raise HTTPException(status_code=404, detail="No coordinate system saved for this job")
    try:
        with open(latest, "r") as f:
            data = json.load(f)
        return JSONResponse(content=data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load calibration: {str(e)}")


@app.get("/jobs/{job_id}/coordinate-system/overlay")
async def get_coordinate_system_overlay(job_id: str):
    """Return the latest saved coordinate-system overlay image for a job."""
    calib_dir = os.path.join("jobs", job_id, "calibration")
    latest = os.path.join(calib_dir, "latest.json")
    if not os.path.exists(latest):
        raise HTTPException(status_code=404, detail="No coordinate system saved for this job")
    try:
        with open(latest, "r") as f:
            data = json.load(f)
        overlay_path = data.get("overlay_path")
        if not overlay_path or not os.path.exists(overlay_path):
            raise HTTPException(status_code=404, detail="Overlay image not found")
        return FileResponse(overlay_path, media_type="image/png")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load overlay: {str(e)}")


@app.post("/jobs/{job_id}/homography")
async def save_homography(
    job_id: str,
    homography_line: str = Form(..., description="Comma or whitespace-separated 9 numbers (row-major 3x3). Example: '1.481133, -0.059430, 1641.000000, 0.209139, 0.019083, 1734.000000, 0.000170, -0.000164, 1.000000'"),
    include_inverse: bool = Form(False, description="If true, compute and store the inverse in the JSON output"),
    normalize: bool = Form(True, description="If true, normalize H so H[2,2]=1 when possible"),
):
    """
    Save a provided homography matrix for a job in both .txt (one-line) and .json formats.

    This does not generate an overlay or update latest.json; it simply persists the matrix under the job
    so it can be reused later.

    Example:
    curl -X POST "http://localhost:8000/jobs/<job_id>/homography" \
         -F "homography_line=1.481133, -0.059430, 1641.000000, 0.209139, 0.019083, 1734.000000, 0.000170, -0.000164, 1.000000" \
         -F "include_inverse=false" -F "normalize=true"
    """
    ensure_job_dir(job_id)
    try:
        H = parse_homography_line(homography_line)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid homography_line: {str(e)}")

    try:
        payload = save_homography_only(job_id, H, include_inverse=bool(include_inverse), normalize=bool(normalize))
        return JSONResponse(content=payload)
    except Exception as e:
        logger.exception("Failed to save homography")
        raise HTTPException(status_code=500, detail=f"Failed to save homography: {str(e)}")

@app.post("/process/{job_id}")
async def start_processing(
    job_id: str,
    background_tasks: BackgroundTasks,
    config: PipelineConfig = PipelineConfig()
):
    """
    Start processing pipeline for uploaded video.

    Args:
        job_id: Job identifier
        background_tasks: FastAPI background tasks
        config: Pipeline configuration

    Returns:
        Processing status
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = processing_jobs[job_id]

    # Allow re-running completed jobs; only block if already queued or running
    if job["status"] in ["pending", "running"]:
        raise HTTPException(status_code=400, detail=f"Job already {job['status']}")

    # Validate frame limit parameters
    if config.frame_start is not None and config.frame_start < 1:
        raise HTTPException(status_code=400, detail="frame_start must be >= 1")

    if config.max_frames is not None and config.max_frames < 1:
        raise HTTPException(status_code=400, detail="max_frames must be >= 1")

    # Update job status
    job["status"] = "pending"
    job["config"] = config.model_dump()

    # Save updated job metadata
    save_job_metadata(job_id, job)

    # Choose processing mode: Batch or Local
    if USE_BATCH_MODE:
        # Re-upload updated metadata to S3 with config
        try:
            import boto3
            s3_client = boto3.client('s3')
            s3_bucket = os.environ.get("S3_BUCKET", "civicscan-dev-data")
            s3_prefix = os.environ.get("S3_PREFIX", "jobs").rstrip("/")
            metadata_key = f"{s3_prefix}/{job_id}/metadata.json"

            s3_client.put_object(
                Bucket=s3_bucket,
                Key=metadata_key,
                Body=json.dumps(job, default=str),
                ContentType='application/json'
            )
            logger.info(f"Updated metadata uploaded to S3: s3://{s3_bucket}/{metadata_key}")
        except Exception as e:
            logger.error(f"Failed to upload updated metadata to S3: {e}")
            # Don't fail the job submission if S3 upload fails

        # Submit to AWS Batch
        batch_client = get_batch_client()
        batch_job_id = batch_client.submit_job(job_id, config.model_dump())

        if not batch_job_id:
            raise HTTPException(status_code=500, detail="Failed to submit job to AWS Batch")

        job["batch_job_id"] = batch_job_id
        job["status"] = "submitted"
        save_job_metadata(job_id, job)

        return {
            "job_id": job_id,
            "batch_job_id": batch_job_id,
            "status": "submitted",
            "message": "Job submitted to AWS Batch"
        }
    else:
        # Run locally as background task
        background_tasks.add_task(run_pipeline_background, job_id, config)

        return {"job_id": job_id, "status": "pending", "message": "Processing started"}


async def run_pipeline_background(job_id: str, config: PipelineConfig):
    """
    Run the complete pipeline in the background.

    Args:
        job_id: Job identifier
        config: Pipeline configuration
    """
    job = processing_jobs[job_id]
    job["status"] = "running"
    job["results"] = {}

    # Save running status
    save_job_metadata(job_id, job)

    try:
        video_path = job["video_path"]
        job_dir = job["job_dir"]

        # Change to job directory for processing
        original_cwd = os.getcwd()
        os.chdir(job_dir)

        try:
            # Build the phase execution plan
            phases_order = [
                "phase0", "phase1", "phase2",
                "phase3", "phase3a", "phase3b", "phase3_5", "phase4", "phase5", "phase6", "phase6_5", "phase7", "phase8", "phase9", "phase10"
            ]
            if config.start_phase:
                try:
                    start_idx = phases_order.index(config.start_phase)
                    planned_phases = set(phases_order[start_idx:])
                except ValueError:
                    # Invalid start_phase; fall back to existing behavior
                    planned_phases = set(phases_order) if config.run_all_phases else set(config.phases_to_run or [])
            else:
                planned_phases = set(phases_order) if config.run_all_phases else set(config.phases_to_run or [])

            def should_run(phase: str) -> bool:
                return phase in planned_phases

            # Phase 0: Frame Extraction
            if should_run("phase0"):
                logger.info(f"Job {job_id}: Starting Phase 0 - Frame Extraction")
                job["phase"] = "phase0"

                # Use absolute path for video file (relative to original working directory)
                abs_video_path = os.path.join(original_cwd, video_path)
                logger.info(f"Job {job_id}: Processing video at {abs_video_path}")

                frame_start = config.frame_start or 1
                max_frames = config.max_frames
                logger.info(f"Job {job_id}: Frame limits - start: {frame_start}, max: {max_frames}")

                frame_count, (width, height), fps = extract_frames(
                    abs_video_path, "video_frames",
                    frame_start=frame_start,
                    max_frames=max_frames
                )
                phase0_results = {
                    "frame_count": frame_count,
                    "image_size": {"width": width, "height": height},
                    "fps": fps
                }
                update_job_phase(job_id, "phase0", phase0_results)
                logger.info(f"Job {job_id}: Phase 0 complete - {frame_count} frames extracted")

            # Phase 1: YOLO Inference
            if should_run("phase1"):
                logger.info(f"Job {job_id}: Starting Phase 1 - YOLO Inference")
                job["phase"] = "phase1"

                model_path = os.path.join(original_cwd, config.model_path)
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"Model not found: {model_path}")

                phase1_results = process_all_frames(
                    frames_dir="video_frames",
                    model_path=model_path,
                    output_dir="raw_detections",
                    device=TORCH_DEVICE,
                    half_precision=USE_HALF_PRECISION,
                )
                update_job_phase(job_id, "phase1", phase1_results)
                logger.info(f"Job {job_id}: Phase 1 complete - {phase1_results['total_detections']} detections")

            # Phase 2: Polygon Cleanup
            if should_run("phase2"):
                logger.info(f"Job {job_id}: Starting Phase 2 - Polygon Cleanup")
                job["phase"] = "phase2"

                phase2_results = process_all_frames_cleanup(
                    raw_detections_dir="raw_detections",
                    output_dir="cleaned_detections"
                )
                update_job_phase(job_id, "phase2", phase2_results)
                logger.info(f"Job {job_id}: Phase 2 complete - {phase2_results['total_cleaned_detections']} cleaned")

            # Phase 3: Keypoint Matching (backward compatibility - runs 3a + 3b inline)
            if should_run("phase3"):
                logger.info(f"Job {job_id}: Starting Phase 3 - Keypoint Matching")
                job["phase"] = "phase3"

                phase3_results = process_all_frame_pairs_keypoints(
                    frames_dir="video_frames",
                    output_dir="keypoint_traces",
                    detector_type=KEYPOINTS_BACKEND,
                    use_cuda=USE_CUDA_KEYPOINTS,
                )
                update_job_phase(job_id, "phase3", phase3_results)
                logger.info(f"Job {job_id}: Phase 3 complete - {phase3_results['total_matches']} matches")

            # Phase 3a: Feature Extraction (GPU-optimized)
            if should_run("phase3a"):
                logger.info(f"Job {job_id}: Starting Phase 3a - Feature Extraction")
                job["phase"] = "phase3a"

                from phase3a_feature_extraction import extract_all_frame_features
                phase3a_results = extract_all_frame_features(
                    frames_dir="video_frames",
                    output_dir="keypoint_features",
                    detector_type=KEYPOINTS_BACKEND,
                    use_cuda=USE_CUDA_KEYPOINTS,
                )
                update_job_phase(job_id, "phase3a", phase3a_results)
                logger.info(f"Job {job_id}: Phase 3a complete - {phase3a_results['total_keypoints']} keypoints extracted")

            # Phase 3b: Feature Matching (CPU-friendly)
            if should_run("phase3b"):
                logger.info(f"Job {job_id}: Starting Phase 3b - Feature Matching")
                job["phase"] = "phase3b"

                from phase3b_feature_matching import process_all_frame_pairs_matching
                phase3b_results = process_all_frame_pairs_matching(
                    features_dir="keypoint_features",
                    output_dir="keypoint_traces",
                    frames_dir="video_frames",
                    detector_type=KEYPOINTS_BACKEND,
                    use_cuda=USE_CUDA_KEYPOINTS,
                )
                update_job_phase(job_id, "phase3b", phase3b_results)
                logger.info(f"Job {job_id}: Phase 3b complete - {phase3b_results['total_matches']} matches")

            # Phase 3.5: Dense Optical Flow
            if should_run("phase3_5"):
                logger.info(f"Job {job_id}: Starting Phase 3.5 - Dense Optical Flow")
                job["phase"] = "phase3_5"

                phase3_5_results = process_all_frames_dense_flow(
                    keypoints_dir="keypoint_traces",
                    output_dir="keypoint_traces/dense_flow"
                )
                update_job_phase(job_id, "phase3_5", phase3_5_results)
                logger.info(f"Job {job_id}: Phase 3.5 complete - {phase3_5_results['processed_pairs']} flow fields")

            # Compute dense_flow_dir availability once for later phases
            dense_flow_dir = "keypoint_traces/dense_flow" if os.path.exists("keypoint_traces/dense_flow") else None

            # Phase 4: Crack Tracking
            if should_run("phase4"):
                logger.info(f"Job {job_id}: Starting Phase 4 - Crack Tracking")

                phase4_results = track_cracks_across_frames(
                    frames_dir="video_frames",
                    cleaned_dir="cleaned_detections",
                    keypoints_dir="keypoint_traces",
                    output_dir="tracks",
                    dense_flow_dir=dense_flow_dir
                )
                update_job_phase(job_id, "phase4", phase4_results)
                logger.info(f"Job {job_id}: Phase 4 complete - {phase4_results['total_tracks']} tracks")

            # Phase 5: Track Merging
            if should_run("phase5"):
                logger.info(f"Job {job_id}: Starting Phase 5 - Track Merging")

                phase5_results = merge_fragmented_tracks(
                    tracks_dir="tracks",
                    frames_dir="video_frames",
                    dense_flow_dir=dense_flow_dir,
                    output_tracks_dir="tracks_post_merge"
                )
                update_job_phase(job_id, "phase5", phase5_results)
                logger.info(f"Job {job_id}: Phase 5 complete - "
                          f"{phase5_results.get('tracks_before', 0)} → "
                          f"{phase5_results.get('tracks_after', 0)} tracks "
                          f"({phase5_results.get('total_merges', 0)} merges)")

                # Generate fresh overlays for post-merge tracks without altering Phase 4 outputs
                try:
                    tracker_post = CrackTracker()
                    loaded_count = tracker_post.load_tracks_from_directory("tracks_post_merge")
                    if loaded_count > 0:
                        tracker_post.generate_track_overlays(
                            frames_dir="video_frames",
                            output_dir="tracks_post_merge",
                            cleaned_dir="cleaned_detections",
                            dense_flow_dir=None
                        )
                        logger.info("Job %s: Generated post-merge track overlays in tracks_post_merge", job_id)
                    else:
                        logger.warning("Job %s: No tracks loaded for post-merge overlays", job_id)
                except Exception as e:
                    logger.warning(f"Job {job_id}: Failed to generate post-merge overlays: {e}")

                # Also generate overlays for second-pass projection merges if present
                try:
                    if os.path.exists("tracks_post_merge_2") and os.listdir("tracks_post_merge_2"):
                        tracker_post2 = CrackTracker()
                        loaded_count2 = tracker_post2.load_tracks_from_directory("tracks_post_merge_2")
                        if loaded_count2 > 0:
                            tracker_post2.generate_track_overlays(
                                frames_dir="video_frames",
                                output_dir="tracks_post_merge_2",
                                cleaned_dir="cleaned_detections",
                                dense_flow_dir=None
                            )
                            logger.info("Job %s: Generated projection-merge overlays in tracks_post_merge_2", job_id)
                        else:
                            logger.warning("Job %s: No tracks loaded for projection-merge overlays", job_id)
                except Exception as e:
                    logger.warning(f"Job {job_id}: Failed to generate tracks_post_merge_2 overlays: {e}")

            # Phase 6: Best Frame Selection
            if should_run("phase6"):
                logger.info(f"Job {job_id}: Starting Phase 6 - Best Frame Selection")
                # Prefer second-pass projection merges if present
                tracks_dir_for_phase6 = "tracks_post_merge_2" if os.path.exists("tracks_post_merge_2") and os.listdir("tracks_post_merge_2") else "tracks_post_merge"
                phase6_results = select_best_frames(
                    tracks_dir=tracks_dir_for_phase6,
                    frames_dir="video_frames",
                    output_dir="phase6_best_frames"
                )
                update_job_phase(job_id, "phase6", phase6_results)
                logger.info(f"Job {job_id}: Phase 6 complete - Best frames saved to phase6_best_frames")

            # Phase 6.5: Cross-class arbitration on best frames (optional)
            if should_run("phase6_5"):
                try:
                    arb_results = arbitrate_best_frames(
                        phase6_dir="phase6_best_frames",
                        tracks_dir="tracks_post_merge_2" if os.path.exists("tracks_post_merge_2") and os.listdir("tracks_post_merge_2") else "tracks_post_merge",
                        frames_dir="video_frames",
                        output_dir="phase6_arbitrated_frames"
                    )
                    if isinstance(arb_results, dict) and arb_results.get("arbitration") == "disabled":
                        logger.info("Job %s: Phase 6.5 arbitration disabled by config", job_id)
                    else:
                        update_job_phase(job_id, "phase6_5", arb_results)
                        logger.info("Job %s: Phase 6.5 arbitration complete: %s", job_id, arb_results)
                except Exception as e:
                    logger.warning("Job %s: Phase 6.5 arbitration failed: %s", job_id, e)

            # Phase 7: Best-Frames Video (slow motion)
            if should_run("phase7"):
                logger.info(f"Job {job_id}: Starting Phase 7 - Best-Frames Video")
                phase7_results = make_best_frames_video(
                    phase6_dir="phase6_best_frames",
                    frames_dir="video_frames",
                    output_dir="phase7_best_video"
                )
                update_job_phase(job_id, "phase7", phase7_results)
                logger.info(f"Job {job_id}: Phase 7 complete - Video at {phase7_results.get('video_path')}")

            # Phase 8: Crack Type Classification
            if should_run("phase8"):
                logger.info(f"Job {job_id}: Starting Phase 8 - Crack Type Classification")
                phase8_results = classify_cracks_phase8(
                    phase6_5_dir="phase6_arbitrated_frames",
                    frames_dir="video_frames",
                    output_dir="phase8_crack_classification"
                )
                update_job_phase(job_id, "phase8", phase8_results)
                logger.info(
                    "Job %s: Phase 8 complete - %d tracks processed, overlays=%d",
                    job_id,
                    int(phase8_results.get("tracks_processed", 0)),
                    int(phase8_results.get("overlays_written", 0)),
                )

            # Phase 9: Width Measurement (Homography)
            if should_run("phase9"):
                logger.info(f"Job {job_id}: Starting Phase 9 - Width Measurement (Homography)")
                phase9_results = measure_widths_phase9(
                    phase8_dir="phase8_crack_classification",
                    calib_dir="calibration",
                    output_dir="phase9_measurements",
                )
                update_job_phase(job_id, "phase9", phase9_results)
                logger.info(
                    "Job %s: Phase 9 complete - %s (segments mapped=%s)",
                    job_id,
                    phase9_results.get("status"),
                    phase9_results.get("segments_mapped"),
                )

            # Phase 10: Final Crack Report
            if should_run("phase10"):
                logger.info(f"Job {job_id}: Starting Phase 10 - Crack Report Generation")
                phase10_results = generate_phase10_report(
                    phase9_dir="phase9_measurements",
                    frames_dir="video_frames",
                    output_dir="phase10_report",
                )
                update_job_phase(job_id, "phase10", phase10_results)
                logger.info(
                    "Job %s: Phase 10 complete - summary at %s (records=%s)",
                    job_id,
                    phase10_results.get("summary_path"),
                    phase10_results.get("total_records"),
                )

            # Mark as completed
            job["status"] = "completed"
            job["phase"] = "complete"
            logger.info(f"Job {job_id}: Pipeline completed successfully")

            # Save completion status
            save_job_metadata(job_id, job)

        finally:
            # Restore original working directory
            os.chdir(original_cwd)

    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)
        logger.error(f"Job {job_id}: Pipeline failed - {str(e)}")

        # Save failure status
        save_job_metadata(job_id, job)


@app.get("/status/{job_id}", response_model=ProcessingStatus)
async def get_processing_status(job_id: str):
    """
    Get processing status for a job.

    Args:
        job_id: Job identifier

    Returns:
        Processing status
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = processing_jobs[job_id]

    # If using Batch mode and job has a batch_job_id, query AWS Batch for status
    if USE_BATCH_MODE and "batch_job_id" in job:
        batch_client = get_batch_client()
        batch_status = batch_client.get_job_status(job["batch_job_id"])

        if batch_status:
            # Map Batch or Step Function status to our status
            batch_state = batch_status["status"]
            is_step_function = job["batch_job_id"].startswith("arn:aws:states")

            if is_step_function:
                if batch_state in ["RUNNING"]:
                    status = "running"
                    message = "Pipeline orchestration in progress (Step Functions)"
                elif batch_state in ["SUCCEEDED"]:
                    status = "completed"
                    message = "Pipeline completed successfully"
                elif batch_state in ["FAILED"]:
                    status = "failed"
                    message = batch_status.get("statusReason", "Pipeline failed")
                else:
                    status = job["status"]
                    message = job.get("message")
            else:
                if batch_state in ["SUBMITTED", "PENDING", "RUNNABLE"]:
                    status = "pending"
                    message = f"Queued in AWS Batch ({batch_state})"
                elif batch_state in ["STARTING", "RUNNING"]:
                    status = "running"
                    message = f"Running on GPU ({batch_state})"
                elif batch_state == "SUCCEEDED":
                    status = "completed"
                    message = "Processing completed successfully"
                elif batch_state == "FAILED":
                    status = "failed"
                    message = batch_status.get("statusReason", "Job failed")
                else:
                    status = job["status"]
                    message = job.get("message")

            return ProcessingStatus(
                job_id=job_id,
                status=status,
                phase=job.get("phase"),
                message=message,
                results=job.get("results"),
                error=job.get("error")
            )

    # Local mode or no batch status available
    return ProcessingStatus(
        job_id=job_id,
        status=job["status"],
        phase=job.get("phase"),
        message=job.get("message"),
        results=job.get("results"),
        error=job.get("error")
    )


@app.get("/results/{job_id}")
async def get_results(job_id: str):
    """
    Get detailed results for a completed job.

    Args:
        job_id: Job identifier

    Returns:
        Detailed processing results
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = processing_jobs[job_id]

    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail=f"Job not completed (status: {job['status']})")

    return {
        "job_id": job_id,
        "status": job["status"],
        "results": job.get("results", {}),
        "job_dir": job["job_dir"]
    }


@app.get("/download/{job_id}/{file_type}")
async def download_results(job_id: str, file_type: str):
    """
    Download result files from a completed job.

    Args:
        job_id: Job identifier
        file_type: Type of file to download ("raw_detections", "cleaned_detections", etc.)

    Returns:
        File download response
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = processing_jobs[job_id]
    job_dir = job["job_dir"]

    # Map file types to directories
    file_type_map = {
        "video_frames": "video_frames",
        "raw_detections": "raw_detections",
        "cleaned_detections": "cleaned_detections",
        "keypoint_traces": "keypoint_traces",
        "tracks": "tracks"
    }

    if file_type not in file_type_map:
        raise HTTPException(status_code=400, detail=f"Invalid file type: {file_type}")

    target_dir = os.path.join(job_dir, file_type_map[file_type])

    if not os.path.exists(target_dir):
        raise HTTPException(status_code=404, detail=f"Results not found for {file_type}")

    # Create zip file of the directory
    import zipfile
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as tmp_file:
        zip_path = tmp_file.name

    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(target_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, target_dir)
                    zipf.write(file_path, arcname)

        return FileResponse(
            zip_path,
            media_type='application/zip',
            filename=f"{job_id}_{file_type}.zip"
        )
    except Exception as e:
        os.unlink(zip_path)
        raise HTTPException(status_code=500, detail=f"Failed to create zip file: {str(e)}")


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """
    Delete a job and all its associated files.

    Args:
        job_id: Job identifier

    Returns:
        Deletion status
    """
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = processing_jobs[job_id]
    job_dir = job.get("job_dir")

    # Remove job directory
    if job_dir and os.path.exists(job_dir):
        try:
            shutil.rmtree(job_dir)
        except Exception as e:
            logger.warning(f"Failed to remove job directory {job_dir}: {e}")

    # Remove from memory
    del processing_jobs[job_id]

    return {"job_id": job_id, "status": "deleted"}


@app.get("/jobs")
async def list_jobs():
    """
    List all jobs and their statuses.

    Returns:
        List of job statuses
    """
    jobs = []
    for job_id, job_data in processing_jobs.items():
        jobs.append({
            "job_id": job_id,
            "status": job_data["status"],
            "phase": job_data.get("phase"),
            "created_at": job_data.get("created_at")
        })

    return {"jobs": jobs}


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        log_level="info"
    )
