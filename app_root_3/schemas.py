"""
JSON schema definitions for CivicScan pipeline outputs.
"""
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
import json


@dataclass
class ImageSize:
    width: int
    height: int

    def to_dict(self):
        return {"width": self.width, "height": self.height}


@dataclass
class BBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def to_list(self):
        return [self.x_min, self.y_min, self.x_max, self.y_max]


@dataclass
class RawDetection:
    id: str
    class_name: str = "crack"
    score: float = 0.0
    bbox: List[float] = None
    polygon: List[List[float]] = None
    tile: Optional[Dict[str, int]] = None

    def to_dict(self):
        return {
            "id": self.id,
            "class": self.class_name,
            "score": self.score,
            "bbox": self.bbox,
            "polygon": self.polygon,
            "tile": self.tile
        }


@dataclass
class CleanedDetection:
    id: str
    from_raw_ids: List[str]
    score: float = 0.0
    class_name: str = "unknown"
    bbox: List[float] = None
    polygon: List[List[float]] = None
    area: float = 0.0

    def to_dict(self):
        return {
            "id": self.id,
            "from_raw_ids": self.from_raw_ids,
            "score": self.score,
            "class": self.class_name,
            "bbox": self.bbox,
            "polygon": self.polygon,
            "area": self.area
        }


@dataclass
class DiscardedDetection:
    reason: str  # "small_area", "top_40", "empty_after_morph"
    raw_id: str

    def to_dict(self):
        return {
            "reason": self.reason,
            "raw_id": self.raw_id
        }


@dataclass
class RawDetectionsFrame:
    frame_id: int
    image_size: ImageSize
    detections: List[RawDetection]

    def to_dict(self):
        return {
            "frame_id": self.frame_id,
            "image_size": self.image_size.to_dict(),
            "detections": [d.to_dict() for d in self.detections]
        }


@dataclass
class CleanedDetectionsFrame:
    frame_id: int
    image_size: ImageSize
    detections: List[CleanedDetection]
    discarded: List[DiscardedDetection]

    def to_dict(self):
        return {
            "frame_id": self.frame_id,
            "image_size": self.image_size.to_dict(),
            "detections": [d.to_dict() for d in self.detections],
            "discarded": [d.to_dict() for d in self.discarded]
        }


@dataclass
class KeypointMatch:
    scale: float
    filter_type: str
    kp_A: Dict[str, float]  # {"x": xA100, "y": yA100}
    kp_B: Dict[str, float]  # {"x": xB100, "y": yB100}
    quality: Dict[str, Union[float, bool]]  # {"dist": d, "inlier": true}

    def to_dict(self):
        return {
            "scale": self.scale,
            "filter_type": self.filter_type,
            "kp_A": self.kp_A,
            "kp_B": self.kp_B,
            "quality": self.quality
        }


@dataclass
class TransformModel:
    type: str  # "HOMOGRAPHY" or "AFFINE"
    matrix: List[List[float]]
    inliers: int
    total: int

    def to_dict(self):
        return {
            "type": self.type,
            "matrix": self.matrix,
            "inliers": self.inliers,
            "total": self.total
        }


@dataclass
class GridCell:
    i: int
    j: int
    pairs: int

    def to_dict(self):
        return {
            "i": self.i,
            "j": self.j,
            "pairs": self.pairs
        }


@dataclass
class GridCoverage:
    cell_size_px: List[int]
    cells: List[GridCell]
    ok: bool

    def to_dict(self):
        return {
            "cell_size_px": self.cell_size_px,
            "cells": [c.to_dict() for c in self.cells],
            "ok": self.ok
        }


@dataclass
class KeypointPair:
    pair: List[int]  # [frame_i, frame_i+1]
    image_size: ImageSize
    scales: List[float]
    matches: List[KeypointMatch]
    model: TransformModel
    grid_coverage: GridCoverage

    def to_dict(self):
        return {
            "pair": self.pair,
            "image_size": self.image_size.to_dict(),
            "scales": self.scales,
            "matches": [m.to_dict() for m in self.matches],
            "model": self.model.to_dict(),
            "grid_coverage": self.grid_coverage.to_dict()
        }


@dataclass
class TrackFrame:
    frame_id: int
    polygons: List[List[List[float]]]  # List of polygons, each polygon is list of [x,y] points
    bbox: List[float]
    score: float
    area: float
    polygon_classes: Optional[List[str]] = None

    def to_dict(self):
        data = {
            "frame_id": self.frame_id,
            "polygons": self.polygons,
            "bbox": self.bbox,
            "score": self.score,
            "area": self.area
        }
        if self.polygon_classes is not None:
            data["polygon_classes"] = self.polygon_classes
        return data


@dataclass
class TrackProvenance:
    created_from_frames: List[int]
    matched_via: str = "keypoints+buffer"

    def to_dict(self):
        return {
            "created_from_frames": self.created_from_frames,
            "matched_via": self.matched_via
        }


@dataclass
class CrackTrack:
    crack_id: int
    frames: List[TrackFrame]
    provenance: TrackProvenance
    class_label: Optional[str] = None

    def to_dict(self):
        data = {
            "crack_id": self.crack_id,
            "frames": [f.to_dict() for f in self.frames],
            "provenance": self.provenance.to_dict()
        }
        if self.class_label is not None:
            data["class_label"] = self.class_label
        return data


def save_json(data: Any, filepath: str):
    """Save data structure to JSON file."""
    with open(filepath, 'w') as f:
        if hasattr(data, 'to_dict'):
            json.dump(data.to_dict(), f, indent=2)
        else:
            json.dump(data, f, indent=2)


def load_json(filepath: str) -> Dict[str, Any]:
    """Load JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)
