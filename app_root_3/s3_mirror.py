"""Utility helpers for mirroring per-phase outputs to Amazon S3."""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

try:
    import boto3
    from botocore.exceptions import BotoCoreError, ClientError
except ImportError:  # pragma: no cover - boto3 optional in local dev
    boto3 = None  # type: ignore
    BotoCoreError = ClientError = Exception  # type: ignore

logger = logging.getLogger(__name__)


_PHASE_OUTPUT_MAP = {
    "phase0": ["video_frames"],
    "phase1": ["raw_detections"],
    "phase2": ["cleaned_detections"],
    "phase3a": ["keypoint_features"],
    "phase3b": ["keypoint_traces"],
    "phase3": ["keypoint_traces"],
    "phase3_5": ["keypoint_traces/dense_flow"],
    "phase4": ["tracks"],
    "phase5": ["tracks_post_merge", "tracks_post_merge_2"],
    "phase6": ["phase6_best_frames"],
    "phase6_5": ["phase6_arbitrated_frames"],
    "phase7": ["phase7_best_video"],
    "phase8": ["phase8_crack_classification"],
    "phase9": ["phase9_measurements"],
    "phase10": ["phase10_report"],
}

_s3_client = None


def _is_enabled() -> bool:
    flag = os.environ.get("S3_MIRROR_ENABLED", "0").lower()
    if flag in {"1", "true", "yes", "on"}:
        if boto3 is None:
            logger.warning("S3 mirroring requested but boto3 is not installed; skipping uploads")
            return False
        if not os.environ.get("S3_BUCKET"):
            logger.warning("S3 mirroring requested but S3_BUCKET is not configured; skipping uploads")
            return False
        return True
    return False


def _get_s3_client():
    global _s3_client
    if _s3_client is None:
        if boto3 is None:
            raise RuntimeError("boto3 is not available for S3 mirroring")
        session_kwargs: Dict[str, Any] = {}
        region = os.environ.get("AWS_REGION")
        if region:
            session_kwargs["region_name"] = region
        _s3_client = boto3.client("s3", **session_kwargs)
    return _s3_client


def _base_prefix() -> str:
    prefix = os.environ.get("S3_PREFIX", "jobs/")
    if not prefix:
        return ""
    if not prefix.endswith("/"):
        prefix = f"{prefix}/"
    return prefix


def _coerce_jsonable(value: Any) -> Any:
    import numpy as np  # type: ignore

    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _coerce_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_coerce_jsonable(v) for v in value]
    if isinstance(value, np.generic):  # numpy scalar
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _write_json(bucket: str, key: str, payload: Dict[str, Any]) -> None:
    client = _get_s3_client()
    body = json.dumps(payload, indent=2).encode("utf-8")
    client.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json")


def _upload_directory(bucket: str, prefix: str, local_dir: Path) -> int:
    """Upload files under local_dir to S3 prefix. Returns file count."""
    client = _get_s3_client()
    count = 0
    for path in local_dir.rglob("*"):
        if path.is_dir():
            continue
        rel_path = path.relative_to(local_dir).as_posix()
        key = f"{prefix}{rel_path}" if rel_path else prefix.rstrip("/")
        try:
            client.upload_file(str(path), bucket, key)
            count += 1
        except (BotoCoreError, ClientError) as exc:
            logger.warning("S3 upload failed for %s -> s3://%s/%s: %s", path, bucket, key, exc)
    return count


def mirror_phase_outputs(job_id: str, job_dir: Optional[str], phase: str, results: Optional[Dict[str, Any]]) -> None:
    """Mirror phase output directories to S3 if enabled."""
    if not _is_enabled():
        return
    if not job_dir:
        logger.debug("S3 mirror skipped for job %s phase %s: missing job_dir", job_id, phase)
        return
    bucket = os.environ.get("S3_BUCKET")
    if not bucket:
        return

    dirs: Iterable[str] = _PHASE_OUTPUT_MAP.get(phase, [])
    if not dirs:
        return

    base_prefix = _base_prefix()
    timestamp = datetime.now(tz=timezone.utc).isoformat()
    for rel_dir in dirs:
        local_path = Path(job_dir) / rel_dir
        if not local_path.exists():
            continue
        if local_path.is_dir() and not any(local_path.iterdir()):
            # avoid creating empty prefixes unnecessarily
            continue
        s3_prefix = f"{base_prefix}{job_id}/{rel_dir.strip('/')}/"
        uploaded = 0
        try:
            if local_path.is_file():
                client = _get_s3_client()
                key = s3_prefix.rstrip("/")
                client.upload_file(str(local_path), bucket, key)
                uploaded = 1
            else:
                uploaded = _upload_directory(bucket, s3_prefix, local_path)
        except (BotoCoreError, ClientError) as exc:
            logger.warning("S3 mirroring error for job %s phase %s: %s", job_id, phase, exc)
            continue

        manifest_payload = {
            "job_id": job_id,
            "phase": phase,
            "relative_dir": rel_dir,
            "uploaded_files": uploaded,
            "updated_at": timestamp,
            "results": _coerce_jsonable(results) if results else {},
        }
        manifest_key = f"{s3_prefix}manifest.json"
        done_key = f"{s3_prefix}DONE.json"
        try:
            _write_json(bucket, manifest_key, manifest_payload)
            _write_json(bucket, done_key, {**manifest_payload, "marker": "done"})
        except (BotoCoreError, ClientError) as exc:
            logger.warning("Failed to write S3 manifest for job %s phase %s: %s", job_id, phase, exc)


def _download_prefix(bucket: str, prefix: str, local_dir: Path) -> int:
    client = _get_s3_client()
    paginator = client.get_paginator("list_objects_v2")

    if not local_dir.exists():
        local_dir.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj.get("Key")
            if not key or key.endswith("/"):
                continue
            if not key.startswith(prefix):
                continue
            relative_key = key[len(prefix):]
            if not relative_key:
                # This happens if the key matches the prefix without trailing slash
                relative_key = Path(prefix).name
            destination = local_dir / relative_key
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                client.download_file(bucket, key, str(destination))
                downloaded += 1
            except (BotoCoreError, ClientError) as exc:
                logger.warning("Failed to download s3://%s/%s -> %s: %s", bucket, key, destination, exc)
    return downloaded


def restore_phase_directory(job_id: str, job_dir: Optional[str], phase: str) -> int:
    """Restore a mirrored phase directory from S3 onto the local filesystem."""
    if not job_dir:
        logger.debug("S3 restore skipped for job %s phase %s: missing job_dir", job_id, phase)
        return 0

    bucket = os.environ.get("S3_BUCKET")
    if not bucket:
        logger.debug("S3 restore skipped for job %s phase %s: missing S3_BUCKET", job_id, phase)
        return 0

    dirs: Iterable[str] = _PHASE_OUTPUT_MAP.get(phase, [])
    if not dirs:
        logger.debug("S3 restore skipped for job %s phase %s: no mapped directories", job_id, phase)
        return 0

    base_prefix = _base_prefix()
    restored_files = 0

    for rel_dir in dirs:
        local_path = Path(job_dir) / rel_dir
        s3_prefix = f"{base_prefix}{job_id}/{rel_dir.strip('/')}/"
        try:
            restored_files += _download_prefix(bucket, s3_prefix, local_path)
        except (BotoCoreError, ClientError) as exc:
            logger.warning("Failed to restore job %s phase %s directory %s: %s", job_id, phase, rel_dir, exc)

    if restored_files:
        logger.info("Restored %s files for job %s phase %s", restored_files, job_id, phase)
    else:
        logger.warning("No files restored for job %s phase %s; prefix may be empty", job_id, phase)

    return restored_files
