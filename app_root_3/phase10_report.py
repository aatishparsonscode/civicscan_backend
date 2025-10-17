"""Phase 10: Generate lightweight crack report artifacts for frontend consumption.

Consumes Phase 9 measurement outputs and emits per-crack JSON payloads,
copies relevant visuals, and writes an aggregate summary file with quick stats.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import logging
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Set

import numpy as np

from schemas import load_json
from resource_monitor import PhaseResourceTracker


MM_PER_INCH = 25.4

logger = logging.getLogger(__name__)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _mm_to_in(mm: Optional[float]) -> Optional[float]:
    if mm is None or not math.isfinite(mm):
        return None
    return mm / MM_PER_INCH


def _mm2_to_in2(mm2: Optional[float]) -> Optional[float]:
    if mm2 is None or not math.isfinite(mm2):
        return None
    return mm2 / (MM_PER_INCH ** 2)


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _compute_width_stats(widths_mm: Sequence[float]) -> Optional[Dict[str, Dict[str, Optional[float]]]]:
    arr = np.array(list(widths_mm), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    arr_sorted = np.sort(arr)
    count = int(arr_sorted.size)
    min_v = float(arr_sorted[0])
    max_v = float(arr_sorted[-1])
    q25, q50, q75 = [float(x) for x in np.percentile(arr_sorted, [25, 50, 75])]
    mean = float(np.mean(arr_sorted))
    mask_iqr = (arr_sorted >= q25) & (arr_sorted <= q75)
    mean_iqr = float(np.mean(arr_sorted[mask_iqr])) if np.any(mask_iqr) else mean

    stats_mm = {
        "count": count,
        "min": _round(min_v),
        "max": _round(max_v),
        "median": _round(q50),
        "mean": _round(mean),
        "mean_iqr": _round(mean_iqr),
        "p25": _round(q25),
        "p50": _round(q50),
        "p75": _round(q75),
    }

    stats_in = {
        key: _round(_mm_to_in(value)) if key != "count" else stats_mm["count"]
        for key, value in stats_mm.items()
    }

    return {"mm": stats_mm, "inch": stats_in}


def _safe_copy(src: Optional[str], dst: str) -> Optional[str]:
    if not src:
        return None
    if not os.path.exists(src):
        return None
    _ensure_dir(os.path.dirname(dst))
    shutil.copy2(src, dst)
    return dst


def _collect_strip_widths(poly: Dict[str, Dict[str, object]]) -> List[float]:
    widths: List[float] = []
    for strip in poly.get("strip_profiles_world", []) or []:
        if not isinstance(strip, dict):
            continue
        width_world = strip.get("width_world")
        if isinstance(width_world, (int, float)) and math.isfinite(width_world):
            widths.append(float(width_world))
    return widths


def _axis_length_mm(poly: Dict[str, object]) -> Optional[float]:
    for key in (
        "axis_length_world_multi_total",
        "axis_length_world",
    ):
        value = poly.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return None


def _bounding_box_metrics(poly: Dict[str, object]) -> Dict[str, Optional[float]]:
    bbox = poly.get("alligator_bounding_box_world") or {}
    if not isinstance(bbox, dict):
        bbox = {}
    width_mm = bbox.get("width_world_total")
    height_mm = bbox.get("height_world_total")
    area_mm2 = bbox.get("area_world")
    return {
        "width_mm": _round(width_mm),
        "width_in": _round(_mm_to_in(width_mm)),
        "height_mm": _round(height_mm),
        "height_in": _round(_mm_to_in(height_mm)),
        "area_mm2": _round(area_mm2),
        "area_in2": _round(_mm2_to_in2(area_mm2)),
    }


def _polygon_area_metrics(poly: Dict[str, object]) -> Dict[str, Optional[float]]:
    area_mm2 = poly.get("alligator_polygon_area_world")
    return {
        "area_mm2": _round(area_mm2),
        "area_in2": _round(_mm2_to_in2(area_mm2)),
    }


def generate_phase10_report(
    phase9_dir: str = "phase9_measurements",
    frames_dir: str = "video_frames",
    output_dir: str = "phase10_report",
) -> Dict[str, object]:
    """Create Phase 10 artifacts from Phase 9 outputs."""
    with PhaseResourceTracker("phase10", logger) as tracker:
        _ensure_dir(output_dir)
        data_dir = os.path.join(output_dir, "data")
        visuals_dir = os.path.join(output_dir, "visuals")
        _ensure_dir(data_dir)
        _ensure_dir(visuals_dir)

        summary: Dict[str, object] = {
            "tracks_processed": 0,
            "total_width_measurements": 0,
            "output_dir": output_dir,
        }

        if not os.path.exists(phase9_dir):
            logger.warning("[Phase10] Phase 9 directory missing: %s", phase9_dir)
            return summary | {"status": "no_phase9"}

        measurement_files = sorted(
            f for f in os.listdir(phase9_dir) if f.endswith("_measurements.json")
        )
        if not measurement_files:
            logger.warning("[Phase10] No measurement files found in %s", phase9_dir)
            return summary | {"status": "no_measurements"}

        aggregate_widths_mm: List[float] = []
        track_summaries: List[Dict[str, object]] = []

        for idx, fname in enumerate(measurement_files, 1):
            path_in = os.path.join(phase9_dir, fname)
            try:
                measurement = load_json(path_in)
            except Exception as exc:  # noqa: BLE001
                logger.error("[Phase10] Failed to load %s: %s", fname, exc)
                continue

            track_summary = _summarize_track_measurement(measurement, frames_dir, visuals_dir)
            if track_summary is None:
                continue

            track_summaries.append(track_summary)
            summary["tracks_processed"] = summary.get("tracks_processed", 0) + 1
            summary["total_width_measurements"] = summary.get("total_width_measurements", 0) + track_summary.get("strip_count", 0)

            widths_mm = track_summary.get("widths_mm", []) or []
            aggregate_widths_mm.extend(widths_mm)

            data_out_name = fname.replace("_measurements.json", "_report.json")
            save_json(track_summary, os.path.join(data_dir, data_out_name))

            if idx % 10 == 0:
                tracker.record()

        # Aggregate summary
        if aggregate_widths_mm:
            summary["width_statistics"] = _compute_width_stats(aggregate_widths_mm)
        else:
            summary["width_statistics"] = None

        summary["tracks"] = track_summaries
        save_json(summary, os.path.join(output_dir, "summary.json"))
        tracker.record()
        return summary | {"status": "completed"}

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 10 crack report artifacts")
    parser.add_argument("--phase9-dir", default="phase9_measurements")
    parser.add_argument("--frames-dir", default="video_frames")
    parser.add_argument("--output-dir", default="phase10_report")
    args = parser.parse_args(argv)

    result = generate_phase10_report(
        phase9_dir=args.phase9_dir,
        frames_dir=args.frames_dir,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "summary_path": result["summary_path"],
                "total_records": result["total_records"],
                "class_counts": result["class_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
