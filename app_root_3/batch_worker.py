#!/usr/bin/env python3
"""
AWS Batch Worker - Standalone pipeline executor for GPU processing

This script runs in AWS Batch containers to process videos:
1. Downloads input video from S3
2. Runs all pipeline phases (0-10)
3. Uploads results to S3
4. Updates job status

Usage:
    python batch_worker.py <job_id>
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Any, Iterable, List, Optional, Sequence

import boto3
from botocore.exceptions import ClientError
import psutil


def _sanitize_module_source(relative_path: str) -> None:
    """
    Remove embedded NUL bytes from a Python source file before import.
    AWS Batch occasionally ends up with UTF-16 encoded copies of our modules,
    which surface as ValueError: source code string cannot contain null bytes.
    To keep the worker resilient we strip the NULs and rewrite the file so
    importlib can compile it normally.
    """
    startup_logger = logging.getLogger("batch_worker.startup")
    module_path = Path(__file__).resolve().parent / relative_path

    try:
        raw_bytes = module_path.read_bytes()
    except FileNotFoundError:
        startup_logger.error("Missing module source during startup: %s", module_path)
        return
    except OSError as exc:
        startup_logger.error("Failed reading %s: %s", module_path, exc)
        return

    null_count = raw_bytes.count(b"\x00")
    if null_count == 0:
        return

    cleaned_bytes = raw_bytes.replace(b"\x00", b"")
    try:
        cleaned_text = cleaned_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        startup_logger.error("Could not decode sanitized source for %s: %s", module_path, exc)
        return

    try:
        compile(cleaned_text, str(module_path), "exec")
    except Exception as exc:
        startup_logger.error("Sanitized source for %s failed to compile: %s", module_path, exc)
        return

    module_path.write_text(cleaned_text, encoding="utf-8")
    startup_logger.warning(
        "Removed %d NUL bytes from %s before import", null_count, module_path.name
    )


# Repair known-problem modules before importing them.
_sanitize_module_source("phase4_tracking.py")

# Import pipeline modules
from phase0_extraction import extract_frames
from phase1_yolo import process_all_frames
from phase2_cleanup import process_all_frames_cleanup
from phase3_keypoints import process_all_frame_pairs_keypoints
from phase3a_feature_extraction import extract_all_frame_features
from phase3b_feature_matching import process_all_frame_pairs_matching
from phase3_5_dense_flow import process_all_frames_dense_flow
from phase4_tracking import track_cracks_across_frames, CrackTracker
from phase5_track_merging import merge_fragmented_tracks
from phase6_best_frame import select_best_frames
from phase6_5_arbitration import arbitrate_best_frames
from phase7_best_video import make_best_frames_video
from phase8_crack_classification import classify_cracks_phase8
from phase9_measurement import measure_widths_phase9
from utils import should_save_debug_outputs
from phase10_report import generate_phase10_report
from s3_mirror import mirror_phase_outputs, restore_phase_directory


# Ordered list of pipeline phases executed by the worker
PIPELINE_PHASE_SEQUENCE: Sequence[str] = (
    "phase0",
    "phase1",
    "phase2",
    "phase3a",
    "phase3b",
    "phase3_5",
    "phase4",
    "phase5",
    "phase6",
    "phase6_5",
    "phase7",
    "phase8",
    "phase9",
    "phase10",
)


def _normalize_phase(phase: str) -> str:
    return phase.strip().lower()


def _phase_lookup(name: str) -> Optional[str]:
    normalized = _normalize_phase(name)
    for phase in PIPELINE_PHASE_SEQUENCE:
        if _normalize_phase(phase) == normalized:
            return phase
    return None


def _parse_phase_selection(
    selection: Optional[str],
    default: Optional[Iterable[str]] = None
) -> List[str]:
    if not selection:
        return list(default) if default is not None else list(PIPELINE_PHASE_SEQUENCE)

    selection = selection.strip()
    if not selection:
        return list(default) if default is not None else list(PIPELINE_PHASE_SEQUENCE)

    if selection in {"*", "all", "ALL"}:
        return list(PIPELINE_PHASE_SEQUENCE)

    # Allow comma-separated list
    if "," in selection:
        phases: List[str] = []
        for token in selection.split(","):
            matched = _phase_lookup(token)
            if not matched:
                raise ValueError(f"Unknown phase in selection: {token}")
            phases.append(matched)
        return phases

    # Allow range syntax start-end
    if "-" in selection:
        start_token, end_token = selection.split("-", 1)
        start_phase = _phase_lookup(start_token)
        end_phase = _phase_lookup(end_token)
        if not start_phase or not end_phase:
            raise ValueError(f"Unknown phase range: {selection}")
        start_index = PIPELINE_PHASE_SEQUENCE.index(start_phase)
        end_index = PIPELINE_PHASE_SEQUENCE.index(end_phase)
        if start_index > end_index:
            raise ValueError(f"Invalid phase range: {selection}")
        return list(PIPELINE_PHASE_SEQUENCE[start_index:end_index + 1])

    matched_single = _phase_lookup(selection)
    if not matched_single:
        raise ValueError(f"Unknown phase selection: {selection}")
    return [matched_single]


def _resolve_requested_phases(
    cli_phases: Optional[str],
    cli_phase_start: Optional[str],
    cli_phase_end: Optional[str]
) -> List[str]:
    env_phase_selection = os.environ.get("CIVICSCAN_PHASES") or os.environ.get("CIVICSCAN_PHASE_RANGE")
    env_phase_start = os.environ.get("CIVICSCAN_PHASE_START")
    env_phase_end = os.environ.get("CIVICSCAN_PHASE_END")

    selection = cli_phases or env_phase_selection
    if selection:
        return _parse_phase_selection(selection)

    phase_start = cli_phase_start or env_phase_start
    phase_end = cli_phase_end or env_phase_end
    if phase_start or phase_end:
        start = _phase_lookup(phase_start) if phase_start else PIPELINE_PHASE_SEQUENCE[0]
        end = _phase_lookup(phase_end) if phase_end else PIPELINE_PHASE_SEQUENCE[-1]
        if not start or not end:
            raise ValueError(f"Invalid phase start/end selection: {phase_start}-{phase_end}")
        start_index = PIPELINE_PHASE_SEQUENCE.index(start)
        end_index = PIPELINE_PHASE_SEQUENCE.index(end)
        if start_index > end_index:
            raise ValueError(f"Phase start {start} occurs after end {end}")
        return list(PIPELINE_PHASE_SEQUENCE[start_index:end_index + 1])

    return list(PIPELINE_PHASE_SEQUENCE)


def _phases_to_restore(phases_to_run: Sequence[str]) -> List[str]:
    if not phases_to_run:
        return []
    max_index = max(PIPELINE_PHASE_SEQUENCE.index(phase) for phase in phases_to_run)
    run_set = set(phases_to_run)
    restore: List[str] = []
    for idx, phase in enumerate(PIPELINE_PHASE_SEQUENCE):
        if idx > max_index:
            break
        if phase not in run_set:
            restore.append(phase)
    return restore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)
logger = logging.getLogger(__name__)


def _format_bytes(num_bytes: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    value = float(num_bytes)
    for unit in units:
        if abs(value) < 1024.0:
            return f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{value:.1f}EiB"


def log_system_stats(label: str) -> None:
    """Log CPU, memory, disk, and GPU stats for diagnostics."""
    try:
        vm = psutil.virtual_memory()
        swap = psutil.swap_memory()
        cpu_percent = psutil.cpu_percent(interval=None)
        logger.info(
            "[%s] CPU %.1f%% | RAM %s/%s (%.1f%%) | Swap %s/%s (%.1f%%)",
            label,
            cpu_percent,
            _format_bytes(vm.used),
            _format_bytes(vm.total),
            vm.percent,
            _format_bytes(swap.used),
            _format_bytes(swap.total) if swap.total else "0.0B",
            swap.percent if swap.total else 0.0,
        )
    except Exception as exc:
        logger.warning("[%s] Failed to gather CPU/memory stats: %s", label, exc)

    try:
        cwd_usage = psutil.disk_usage(os.getcwd())
        root_usage = psutil.disk_usage("/")
        logger.info(
            "[%s] Disk cwd %s/%s (%.1f%%) | root %s/%s (%.1f%%)",
            label,
            _format_bytes(cwd_usage.used),
            _format_bytes(cwd_usage.total),
            cwd_usage.percent,
            _format_bytes(root_usage.used),
            _format_bytes(root_usage.total),
            root_usage.percent,
        )
    except Exception as exc:
        logger.warning("[%s] Failed to gather disk stats: %s", label, exc)

    try:
        df_proc = subprocess.run(
            ["df", "-h"],
            check=False,
            capture_output=True,
            text=True,
        )
        df_output = df_proc.stdout.strip()
        if df_output:
            for line in df_output.splitlines():
                logger.info("[%s] df -h | %s", label, line)
    except Exception as exc:
        logger.warning("[%s] Failed to run df -h: %s", label, exc)

    try:
        import torch

        if torch.cuda.is_available():
            device_index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device_index)
            allocated = torch.cuda.memory_allocated(device_index)
            reserved = torch.cuda.memory_reserved(device_index)
            total = props.total_memory
            logger.info(
                "[%s] GPU %s (%d) memory alloc %s | reserved %s | total %s",
                label,
                props.name,
                device_index,
                _format_bytes(allocated),
                _format_bytes(reserved),
                _format_bytes(total),
            )
    except Exception as exc:
        logger.warning("[%s] Failed to gather GPU stats: %s", label, exc)


@contextmanager
def phase_resource_logging(phase_name: str):
    label_prefix = phase_name.strip().lower()
    log_system_stats(f"{label_prefix}-before")
    try:
        yield
    finally:
        log_system_stats(f"{label_prefix}-after")


def get_env_config() -> Dict[str, Any]:
    """Get configuration from environment variables."""
    device_pref = os.environ.get("CIVICSCAN_DEVICE", "cuda").lower()
    if device_pref == "cuda":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = "cpu"

    half_precision_flag = os.environ.get("CIVICSCAN_HALF_PRECISION", "auto").lower()
    if half_precision_flag == "auto":
        half_precision = device == "cuda"
    else:
        half_precision = half_precision_flag in {"1", "true", "yes", "on"}

    keypoint_device_flag = os.environ.get("CIVICSCAN_KEYPOINTS_DEVICE", "cuda").lower()
    use_cuda_keypoints = keypoint_device_flag in {"cuda", "1", "true", "yes", "on"} and device == "cuda"

    keypoints_backend = os.environ.get("CIVICSCAN_KEYPOINTS_BACKEND", "SUPERPOINT").strip().upper()
    if keypoints_backend not in {"SIFT", "AKAZE", "ORB", "SUPERPOINT"}:
        logger.warning(f"Unsupported keypoint backend {keypoints_backend}; falling back to SIFT")
        keypoints_backend = "SIFT"

    debug_outputs_enabled = should_save_debug_outputs()

    return {
        "device": device,
        "half_precision": half_precision,
        "use_cuda_keypoints": use_cuda_keypoints,
        "keypoints_backend": keypoints_backend,
        "s3_bucket": os.environ.get("S3_BUCKET", "civicscan-dev-data"),
        "s3_prefix": os.environ.get("S3_PREFIX", "jobs"),
        "aws_region": os.environ.get("AWS_REGION", "us-west-2"),
        "debug_outputs_enabled": debug_outputs_enabled,
    }


def download_from_s3(bucket: str, key: str, local_path: str) -> bool:
    """Download a file from S3."""
    try:
        s3 = boto3.client('s3')
        logger.info(f"Downloading s3://{bucket}/{key} to {local_path}")
        s3.download_file(bucket, key, local_path)
        return True
    except ClientError as e:
        logger.error(f"Failed to download from S3: {e}")
        return False


def upload_to_s3(bucket: str, key: str, local_path: str) -> bool:
    """Upload a file to S3."""
    try:
        s3 = boto3.client('s3')
        logger.info(f"Uploading {local_path} to s3://{bucket}/{key}")
        s3.upload_file(local_path, bucket, key)
        return True
    except ClientError as e:
        logger.error(f"Failed to upload to S3: {e}")
        return False


def get_job_metadata_from_s3(bucket: str, job_id: str, s3_prefix: str) -> Optional[Dict[str, Any]]:
    """Retrieve job metadata from S3."""
    try:
        s3 = boto3.client('s3')
        prefix = s3_prefix.rstrip("/")
        key = f"{prefix}/{job_id}/metadata.json"
        logger.info(f"Downloading job metadata from s3://{bucket}/{key}")

        response = s3.get_object(Bucket=bucket, Key=key)
        metadata = json.loads(response['Body'].read().decode('utf-8'))
        return metadata
    except ClientError as e:
        logger.error(f"Failed to get job metadata: {e}")
        return None


def update_job_status_s3(bucket: str, job_id: str, s3_prefix: str, status: str,
                         phase: Optional[str] = None, error: Optional[str] = None) -> bool:
    """Update job status in S3."""
    try:
        s3 = boto3.client('s3')
        prefix = s3_prefix.rstrip("/")
        key = f"{prefix}/{job_id}/status.json"

        status_data = {
            "job_id": job_id,
            "status": status,
            "phase": phase,
            "error": error
        }

        s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(status_data, indent=2),
            ContentType="application/json"
        )
        logger.info(f"Updated job status to: {status} (phase: {phase})")
        return True
    except ClientError as e:
        logger.error(f"Failed to update job status: {e}")
        return False


def find_video_file_s3(bucket: str, job_id: str, s3_prefix: str) -> Optional[str]:
    """Find the input video file in S3 by listing objects."""
    try:
        s3 = boto3.client('s3')
        prefix = s3_prefix.rstrip("/")
        video_prefix = f"{prefix}/{job_id}/"

        response = s3.list_objects_v2(Bucket=bucket, Prefix=video_prefix)

        if 'Contents' not in response:
            logger.error(f"No files found in s3://{bucket}/{video_prefix}")
            return None

        # Look for video files
        video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
        for obj in response['Contents']:
            key = obj['Key']
            if any(key.lower().endswith(ext) for ext in video_extensions):
                # Skip if it's in a subdirectory (like phase7_best_video/)
                relative_path = key[len(video_prefix):]
                if '/' not in relative_path:
                    return key

        logger.error(f"No video file found in s3://{bucket}/{video_prefix}")
        return None
    except ClientError as e:
        logger.error(f"Failed to list S3 objects: {e}")
        return None


def run_pipeline(
    job_id: str,
    job_dir: Path,
    video_path: Path,
    config: Dict[str, Any],
    phases_to_run: Sequence[str],
) -> Dict[str, Any]:
    """
    Run the complete pipeline.

    Args:
        job_id: Job identifier
        job_dir: Working directory for the job
        video_path: Path to input video
        config: Pipeline configuration

    Returns:
        Dictionary with results from each phase
    """
    if not phases_to_run:
        raise ValueError("No pipeline phases selected for execution")

    results = {}
    env_config = get_env_config()
    phase_set = {phase for phase in phases_to_run}

    logger.info("Executing phases: %s", ", ".join(phases_to_run))

    logger.info(f"Starting pipeline for job {job_id}")
    logger.info(f"Device: {env_config['device']}, Half precision: {env_config['half_precision']}")
    logger.info(f"Keypoints: {env_config['keypoints_backend']} (CUDA: {env_config['use_cuda_keypoints']})")
    logger.info("Debug outputs: %s", "enabled" if env_config['debug_outputs_enabled'] else "disabled")

    # Change to job directory
    original_cwd = os.getcwd()
    os.chdir(job_dir)

    try:
        # Get pipeline config from metadata
        pipeline_config = config.get("config", {})
        frame_start = pipeline_config.get("frame_start", 1)
        max_frames = pipeline_config.get("max_frames")
        model_path = pipeline_config.get("model_path", "best-16-500-epoch.pt")

        # Build absolute model path
        abs_model_path = Path(original_cwd) / model_path
        if not abs_model_path.exists():
            raise FileNotFoundError(f"Model not found: {abs_model_path}")

        # Phase 0: Frame Extraction
        if "phase0" in phase_set:
            with phase_resource_logging("phase0"):
                logger.info(f"Job {job_id}: Starting Phase 0 - Frame Extraction")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase0")

                frame_count, (width, height), fps = extract_frames(
                    str(video_path), "video_frames",
                    frame_start=frame_start,
                    max_frames=max_frames
                )
                phase0_results = {
                    "frame_count": frame_count,
                    "image_size": {"width": width, "height": height},
                    "fps": fps
                }
                results["phase0"] = phase0_results
                mirror_phase_outputs(job_id, str(job_dir), "phase0", phase0_results)
                logger.info(f"Job {job_id}: Phase 0 complete - {frame_count} frames extracted")

        # Phase 1: YOLO Inference
        if "phase1" in phase_set:
            with phase_resource_logging("phase1"):
                logger.info(f"Job {job_id}: Starting Phase 1 - YOLO Inference")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase1")

                phase1_results = process_all_frames(
                    frames_dir="video_frames",
                    model_path=str(abs_model_path),
                    output_dir="raw_detections",
                    device=env_config['device'],
                    half_precision=env_config['half_precision'],
                )
                results["phase1"] = phase1_results
                mirror_phase_outputs(job_id, str(job_dir), "phase1", phase1_results)
                logger.info(f"Job {job_id}: Phase 1 complete - {phase1_results['total_detections']} detections")

        # Phase 2: Polygon Cleanup
        if "phase2" in phase_set:
            with phase_resource_logging("phase2"):
                logger.info(f"Job {job_id}: Starting Phase 2 - Polygon Cleanup")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase2")

                phase2_results = process_all_frames_cleanup(
                    raw_detections_dir="raw_detections",
                    output_dir="cleaned_detections"
                )
                results["phase2"] = phase2_results
                mirror_phase_outputs(job_id, str(job_dir), "phase2", phase2_results)
                logger.info(f"Job {job_id}: Phase 2 complete - {phase2_results['total_cleaned_detections']} cleaned")

        # Phase 3a: Feature Extraction (GPU-optimized)
        if "phase3a" in phase_set:
            with phase_resource_logging("phase3a"):
                logger.info(f"Job {job_id}: Starting Phase 3a - Feature Extraction")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase3a")

                phase3a_results = extract_all_frame_features(
                    frames_dir="video_frames",
                    output_dir="keypoint_features",
                    detector_type=env_config['keypoints_backend'],
                    use_cuda=env_config['use_cuda_keypoints'],
                )
                results["phase3a"] = phase3a_results
                mirror_phase_outputs(job_id, str(job_dir), "phase3a", phase3a_results)
                logger.info(f"Job {job_id}: Phase 3a complete - {phase3a_results['total_keypoints']} keypoints extracted")

        # Phase 3b: Feature Matching (CPU-friendly)
        if "phase3b" in phase_set:
            with phase_resource_logging("phase3b"):
                logger.info(f"Job {job_id}: Starting Phase 3b - Feature Matching")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase3b")

                phase3b_results = process_all_frame_pairs_matching(
                    features_dir="keypoint_features",
                    output_dir="keypoint_traces",
                    frames_dir="video_frames",
                    detector_type=env_config['keypoints_backend'],
                    use_cuda=env_config['use_cuda_keypoints'],
                )
                results["phase3b"] = phase3b_results
                mirror_phase_outputs(job_id, str(job_dir), "phase3b", phase3b_results)
                logger.info(f"Job {job_id}: Phase 3b complete - {phase3b_results['total_matches']} matches")

        # Phase 3.5: Dense Optical Flow
        if "phase3_5" in phase_set:
            with phase_resource_logging("phase3_5"):
                logger.info(f"Job {job_id}: Starting Phase 3.5 - Dense Optical Flow")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase3_5")

                phase3_5_results = process_all_frames_dense_flow(
                    keypoints_dir="keypoint_traces",
                    output_dir="keypoint_traces/dense_flow"
                )
                results["phase3_5"] = phase3_5_results
                mirror_phase_outputs(job_id, str(job_dir), "phase3_5", phase3_5_results)
                logger.info(f"Job {job_id}: Phase 3.5 complete")

        dense_flow_dir = "keypoint_traces/dense_flow" if os.path.exists("keypoint_traces/dense_flow") else None

        # Phase 4: Tracking
        if "phase4" in phase_set:
            with phase_resource_logging("phase4"):
                logger.info(f"Job {job_id}: Starting Phase 4 - Tracking")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase4")

                phase4_results = track_cracks_across_frames(
                    frames_dir="video_frames",
                    cleaned_dir="cleaned_detections",
                    keypoints_dir="keypoint_traces",
                    output_dir="tracks",
                    dense_flow_dir=dense_flow_dir
                )
                results["phase4"] = phase4_results
                mirror_phase_outputs(job_id, str(job_dir), "phase4", phase4_results)
                logger.info(f"Job {job_id}: Phase 4 complete - {phase4_results['total_tracks']} tracks")

        # Phase 5: Track Merging
        if "phase5" in phase_set:
            with phase_resource_logging("phase5"):
                logger.info(f"Job {job_id}: Starting Phase 5 - Track Merging")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase5")

                phase5_results = merge_fragmented_tracks(
                    tracks_dir="tracks",
                    frames_dir="video_frames",
                    dense_flow_dir=dense_flow_dir,
                    output_tracks_dir="tracks_post_merge"
                )
                results["phase5"] = phase5_results
                mirror_phase_outputs(job_id, str(job_dir), "phase5", phase5_results)
                logger.info(f"Job {job_id}: Phase 5 complete - {phase5_results.get('final_track_count', 0)} merged tracks")

                # Generate overlays for merged tracks to mirror app flow
                try:
                    tracker_post = CrackTracker()
                    loaded_count = tracker_post.load_tracks_from_directory("tracks_post_merge")
                    if loaded_count > 0:
                        tracker_post.generate_track_overlays(
                            frames_dir="video_frames",
                            output_dir="tracks_post_merge",
                            cleaned_dir="cleaned_detections",
                            dense_flow_dir=None,
                        )
                        logger.info("Job %s: Generated post-merge track overlays in tracks_post_merge", job_id)
                    else:
                        logger.warning("Job %s: No tracks loaded for post-merge overlays", job_id)
                except Exception as exc:
                    logger.warning("Job %s: Failed to generate post-merge overlays: %s", job_id, exc)

                try:
                    if os.path.exists("tracks_post_merge_2") and os.listdir("tracks_post_merge_2"):
                        tracker_post2 = CrackTracker()
                        loaded_count2 = tracker_post2.load_tracks_from_directory("tracks_post_merge_2")
                        if loaded_count2 > 0:
                            tracker_post2.generate_track_overlays(
                                frames_dir="video_frames",
                                output_dir="tracks_post_merge_2",
                                cleaned_dir="cleaned_detections",
                                dense_flow_dir=None,
                            )
                            logger.info("Job %s: Generated projection-merge overlays in tracks_post_merge_2", job_id)
                        else:
                            logger.warning("Job %s: No tracks loaded for projection-merge overlays", job_id)
                except Exception as exc:
                    logger.warning("Job %s: Failed to generate tracks_post_merge_2 overlays: %s", job_id, exc)

        # Phase 6: Best Frame Selection
        if "phase6" in phase_set:
            with phase_resource_logging("phase6"):
                logger.info(f"Job {job_id}: Starting Phase 6 - Best Frame Selection")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase6")

                tracks_dir_for_phase6 = (
                    "tracks_post_merge_2"
                    if os.path.exists("tracks_post_merge_2") and os.listdir("tracks_post_merge_2")
                    else "tracks_post_merge"
                )

                phase6_results = select_best_frames(
                    tracks_dir=tracks_dir_for_phase6,
                    frames_dir="video_frames",
                    output_dir="phase6_best_frames"
                )
                results["phase6"] = phase6_results
                mirror_phase_outputs(job_id, str(job_dir), "phase6", phase6_results)
                logger.info(f"Job {job_id}: Phase 6 complete")
        else:
            tracks_dir_for_phase6 = (
                "tracks_post_merge_2"
                if os.path.exists("tracks_post_merge_2") and os.listdir("tracks_post_merge_2")
                else "tracks_post_merge"
            )

        # Phase 6.5: Best Frame Arbitration
        if "phase6_5" in phase_set:
            with phase_resource_logging("phase6_5"):
                logger.info(f"Job {job_id}: Starting Phase 6.5 - Best Frame Arbitration")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase6_5")

                phase6_5_results = arbitrate_best_frames(
                    phase6_dir="phase6_best_frames",
                    tracks_dir=tracks_dir_for_phase6,
                    frames_dir="video_frames",
                    output_dir="phase6_arbitrated_frames"
                )
                results["phase6_5"] = phase6_5_results
                mirror_phase_outputs(job_id, str(job_dir), "phase6_5", phase6_5_results)
                logger.info(f"Job {job_id}: Phase 6.5 complete")

        # Phase 7: Best Video
        if "phase7" in phase_set:
            with phase_resource_logging("phase7"):
                logger.info(f"Job {job_id}: Starting Phase 7 - Best Video")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase7")

                phase7_results = make_best_frames_video(
                    phase6_dir="phase6_best_frames",
                    frames_dir="video_frames",
                    output_dir="phase7_best_video"
                )
                results["phase7"] = phase7_results
                mirror_phase_outputs(job_id, str(job_dir), "phase7", phase7_results)
                logger.info(f"Job {job_id}: Phase 7 complete")

        # Phase 8: Crack Classification
        if "phase8" in phase_set:
            with phase_resource_logging("phase8"):
                logger.info(f"Job {job_id}: Starting Phase 8 - Crack Classification")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase8")

                phase8_results = classify_cracks_phase8(
                    phase6_5_dir="phase6_arbitrated_frames",
                    frames_dir="video_frames",
                    output_dir="phase8_crack_classification"
                )
                results["phase8"] = phase8_results
                mirror_phase_outputs(job_id, str(job_dir), "phase8", phase8_results)
                logger.info(f"Job {job_id}: Phase 8 complete")

        # Phase 9: Width Measurement
        if "phase9" in phase_set:
            with phase_resource_logging("phase9"):
                logger.info(f"Job {job_id}: Starting Phase 9 - Width Measurement")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase9")

                phase9_results = measure_widths_phase9(
                    phase8_dir="phase8_crack_classification",
                    calib_dir="calibration",
                    output_dir="phase9_measurements"
                )
                results["phase9"] = phase9_results
                mirror_phase_outputs(job_id, str(job_dir), "phase9", phase9_results)
                logger.info(f"Job {job_id}: Phase 9 complete")

        # Phase 10: Report Generation
        if "phase10" in phase_set:
            with phase_resource_logging("phase10"):
                logger.info(f"Job {job_id}: Starting Phase 10 - Report Generation")
                update_job_status_s3(env_config['s3_bucket'], job_id, env_config['s3_prefix'],
                                     "running", phase="phase10")

                phase10_results = generate_phase10_report(
                    phase9_dir="phase9_measurements",
                    frames_dir="video_frames",
                    output_dir="phase10_report"
                )
                results["phase10"] = phase10_results
                mirror_phase_outputs(job_id, str(job_dir), "phase10", phase10_results)
                logger.info(f"Job {job_id}: Phase 10 complete")

        logger.info(f"Pipeline complete for job {job_id}")
        return results

    finally:
        os.chdir(original_cwd)


def main():
    """Main entry point for batch worker."""
    parser = argparse.ArgumentParser(description='AWS Batch worker for CivicScan pipeline')
    parser.add_argument('job_id', help='Job ID to process')
    parser.add_argument(
        '--phases',
        help='Comma-separated list or range of phases to run (e.g. "phase0-phase3a" or "phase3b,phase3_5")'
    )
    parser.add_argument('--phase-start', help='Starting phase (inclusive) when running a contiguous range')
    parser.add_argument('--phase-end', help='Ending phase (inclusive) when running a contiguous range')
    args = parser.parse_args()

    job_id = args.job_id
    logger.info(f"Starting batch worker for job: {job_id}")

    try:
        phases_to_run = _resolve_requested_phases(args.phases, args.phase_start, args.phase_end)
    except ValueError as exc:
        logger.error("Invalid phase selection: %s", exc)
        sys.exit(2)

    logger.info("Debug outputs enabled: %s", "yes" if should_save_debug_outputs() else "no")

    phases_to_restore = _phases_to_restore(phases_to_run)
    logger.info("Requested phases: %s", ", ".join(phases_to_run))
    if phases_to_restore:
        logger.info("Will restore artifacts for phases: %s", ", ".join(phases_to_restore))

    # Get environment config
    env_config = get_env_config()
    bucket = env_config['s3_bucket']
    s3_prefix = env_config['s3_prefix']

    # Create local working directory
    work_dir = Path(f"/tmp/jobs/{job_id}")
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Update status to running
        update_job_status_s3(bucket, job_id, s3_prefix, "running")

        # Get job metadata from S3
        logger.info("Fetching job metadata from S3")
        metadata = get_job_metadata_from_s3(bucket, job_id, s3_prefix)
        if not metadata:
            raise RuntimeError("Failed to retrieve job metadata from S3")

        # Find and download input video
        logger.info("Looking for input video in S3")
        video_key = find_video_file_s3(bucket, job_id, s3_prefix)
        if not video_key:
            raise RuntimeError("Input video not found in S3")

        video_filename = Path(video_key).name
        local_video_path = work_dir / video_filename

        if not download_from_s3(bucket, video_key, str(local_video_path)):
            raise RuntimeError("Failed to download input video from S3")

        logger.info(f"Video downloaded to: {local_video_path}")

        # Download calibration file if it exists
        if metadata.get("has_calibration"):
            try:
                calib_key = f"{s3_prefix}/{job_id}/calibration/papers.json"
                calib_dir = work_dir / "calibration"
                calib_dir.mkdir(exist_ok=True)
                local_calib_path = calib_dir / "papers.json"

                if download_from_s3(bucket, calib_key, str(local_calib_path)):
                    logger.info(f"Calibration downloaded to: {local_calib_path}")
                else:
                    logger.warning("Calibration file not found in S3, continuing without it")
            except Exception as e:
                logger.warning(f"Failed to download calibration: {e}, continuing without it")

        # Restore prerequisite phase outputs if needed (for split execution)
        for phase in phases_to_restore:
            try:
                restore_phase_directory(job_id, str(work_dir), phase)
            except Exception as exc:
                logger.warning("Failed to restore phase %s for job %s: %s", phase, job_id, exc)

        # Run the pipeline
        results = run_pipeline(job_id, work_dir, local_video_path, metadata, phases_to_run)

        # Upload final status based on executed phases
        if "phase10" in phases_to_run:
            update_job_status_s3(bucket, job_id, s3_prefix, "completed", phase="done")
        else:
            last_phase = phases_to_run[-1]
            update_job_status_s3(bucket, job_id, s3_prefix, "running", phase=last_phase)

        logger.info(f"✅ Job {job_id} completed successfully")
        sys.exit(0)

    except Exception as e:
        logger.error(f"❌ Job {job_id} failed: {str(e)}", exc_info=True)
        update_job_status_s3(bucket, job_id, s3_prefix, "failed", error=str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
