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
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from schemas import load_json


MM_PER_INCH = 25.4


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

    _ensure_dir(output_dir)
    data_dir = os.path.join(output_dir, "data")
    visuals_dir = os.path.join(output_dir, "visuals")
    _ensure_dir(data_dir)
    _ensure_dir(visuals_dir)

    records: List[Dict[str, object]] = []
    class_counter: Counter[str] = Counter()
    track_ids_seen: set[int] = set()

    phase9_jsons = sorted(
        [
            os.path.join(phase9_dir, name)
            for name in os.listdir(phase9_dir)
            if name.startswith("crack_") and name.endswith("_widths.json")
        ]
    )

    for json_path in phase9_jsons:
        try:
            doc = load_json(json_path)
        except Exception:
            continue

        track_id = doc.get("track_id")
        frame_id = doc.get("frame_id")
        overlays = doc.get("overlays") or {}
        polygons = doc.get("polygons") or []
        if not isinstance(polygons, list) or not polygons:
            continue

        try:
            track_int = int(track_id)
        except Exception:
            track_int = -1
        track_ids_seen.add(track_int)

        track_folder = os.path.join(visuals_dir, f"crack_{track_int:06d}")
        _ensure_dir(track_folder)

        # Copy frame visual once per track
        if isinstance(frame_id, (int, float)):
            frame_name = f"frame_{int(frame_id):06d}.png"
            frame_src = os.path.join(frames_dir, frame_name)
            frame_dst_rel = os.path.join("visuals", f"crack_{track_int:06d}", frame_name)
            frame_dst_abs = os.path.join(output_dir, frame_dst_rel)
            frame_copied = _safe_copy(frame_src, frame_dst_abs)
        else:
            frame_dst_rel = None
            frame_copied = None

        overlay_paths: Dict[str, Optional[str]] = {}
        if isinstance(overlays, dict):
            for key, rel_path in overlays.items():
                if not rel_path:
                    overlay_paths[key] = None
                    continue
                overlay_src = rel_path
                if not os.path.isabs(overlay_src):
                    overlay_src = os.path.normpath(overlay_src)
                overlay_name = os.path.basename(overlay_src)
                overlay_dst_rel = os.path.join("visuals", f"crack_{track_int:06d}", overlay_name)
                overlay_dst_abs = os.path.join(output_dir, overlay_dst_rel)
                copied = _safe_copy(overlay_src, overlay_dst_abs)
                overlay_paths[key] = overlay_dst_rel if copied else None

        for poly_index, poly in enumerate(polygons):
            if not isinstance(poly, dict):
                continue

            klass = poly.get("type") or "unknown"
            klass_str = str(klass)
            class_counter[klass_str] += 1

            widths_mm = _collect_strip_widths(poly)
            width_stats = _compute_width_stats(widths_mm)

            length_mm = _axis_length_mm(poly) if klass_str in ("longitudinal", "transverse") else None
            dims: Dict[str, Dict[str, Optional[float]]] = {}
            if length_mm is not None:
                dims["length"] = {"mm": _round(length_mm), "inch": _round(_mm_to_in(length_mm))}
            if width_stats is not None:
                median_mm = width_stats["mm"].get("median")
                dims["width"] = {
                    "mm": _round(median_mm) if median_mm is not None else None,
                    "inch": _round(_mm_to_in(median_mm)) if median_mm is not None else None,
                }

            bbox_metrics = _bounding_box_metrics(poly) if klass_str == "alligator" else None
            poly_area_metrics = _polygon_area_metrics(poly) if klass_str == "alligator" else None

            record_id = f"crack_{track_int:06d}_poly_{poly_index:02d}"
            record = {
                "record_id": record_id,
                "track_id": track_int,
                "frame_ids": [int(frame_id)] if isinstance(frame_id, (int, float)) else [],
                "class": klass_str,
                "dimensions": dims,
                "strip_width_stats": width_stats,
                "areas": {
                    "bounding_box": bbox_metrics,
                    "polygon": poly_area_metrics,
                }
                if klass_str == "alligator"
                else None,
                "visuals": {
                    "frame": frame_dst_rel if frame_copied else None,
                    "overlays": overlay_paths,
                },
                "source": {
                    "phase9_json": os.path.normpath(json_path),
                    "polygon_index": poly_index,
                },
            }

            # Remove None areas for non-alligator classes
            if klass_str != "alligator":
                record.pop("areas", None)

            # Compute width stats in inches already handled inside _compute_width_stats
            data_path = os.path.join(data_dir, f"{record_id}.json")
            with open(data_path, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)

            record_rel = os.path.relpath(data_path, output_dir)
            record_with_path = dict(record)
            record_with_path["data_path"] = record_rel
            records.append(record_with_path)

    summary = {
        "total_polygons": len(records),
        "unique_tracks": len([tid for tid in track_ids_seen if tid >= 0]),
        "class_counts": dict(class_counter),
        "data_dir": os.path.relpath(data_dir, output_dir),
        "visuals_dir": os.path.relpath(visuals_dir, output_dir),
        "records": [
            {
                "record_id": rec["record_id"],
                "class": rec["class"],
                "track_id": rec["track_id"],
                "data_path": rec["data_path"],
                "frame_ids": rec.get("frame_ids", []),
            }
            for rec in records
        ],
    }

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return {
        "summary_path": summary_path,
        "total_records": len(records),
        "class_counts": dict(class_counter),
    }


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
