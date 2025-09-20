"""Modular crack tracking pipeline.

This module exposes building blocks that implement the crack-tracking plan:

1. Keypoint extraction/matching is handled externally; we only consume the matches.
2. Frame-level crack detection with YOLO tiling and polygon merging.
3. Cross-frame association using keypoint evidence, motion forecasting, and gap bridging.
4. Track representation + scoring helpers for best-frame selection.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import networkx as nx
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO
import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap

# --- Logging --------------------------------------------------------------

logger = logging.getLogger("crack-tracker.merge")

# --- Data classes ---------------------------------------------------------

@dataclass
class CrackDetection:
    frame_index: int
    polygon: List[Tuple[float, float]]
    confidence: float
    area: float
    bbox: Tuple[int, int, int, int]
    keypoint_indices: List[int] = field(default_factory=list)
    keypoint_points: List[Tuple[float, float]] = field(default_factory=list)
    keypoint_descriptors: Optional[np.ndarray] = None

    def centroid(self) -> Tuple[float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        if not xs or not ys:
            return 0.0, 0.0
        return float(sum(xs) / len(xs)), float(sum(ys) / len(ys))


@dataclass
class CrackTrackSpan:
    frame: int
    polygon: List[Tuple[float, float]]
    confidence: float
    area: float
    bbox: Tuple[int, int, int, int]
    keypoint_indices: List[int]
    keypoint_count: int
    keypoint_points: List[Tuple[float, float]]
    keypoint_descriptors: Optional[np.ndarray]
    score: float = 0.0
    confidence_value: float = 0.0
    size_value: float = 0.0
    edge_value: float = 0.0
    shape_value: float = 0.0
    inferred: bool = False
    is_best: bool = False


@dataclass
class CrackTrack:
    crack_id: int
    spans: List[CrackTrackSpan] = field(default_factory=list)
    active: bool = True
    missed_frames: int = 0
    last_motion: Tuple[float, float] = (0.0, 0.0)

    def last_span(self) -> Optional[CrackTrackSpan]:
        return self.spans[-1] if self.spans else None

    def add_span(self, span: CrackTrackSpan) -> None:
        last = self.last_span()
        if last is not None:
            dx = (span.bbox[0] + span.bbox[2] / 2) - (last.bbox[0] + last.bbox[2] / 2)
            dy = (span.bbox[1] + span.bbox[3] / 2) - (last.bbox[1] + last.bbox[3] / 2)
            self.last_motion = (dx, dy)
        self.spans.append(span)
        self.missed_frames = 0
        self.active = True

    def mark_missing(self) -> None:
        self.missed_frames += 1
        if self.missed_frames > 1:
            self.active = False


@dataclass
class TrackMergeMetrics:
    match_count: int
    match_ratio: float
    iou_value: float
    score: float
    translation: Tuple[float, float]


@dataclass
class BridgeVisualizationStep:
    frame: int
    predicted_polygon: List[Tuple[float, float]]
    actual_polygon: Optional[List[Tuple[float, float]]] = None
    note: str = ""
    prev_points: List[Tuple[float, float]] = field(default_factory=list)
    next_points: List[Tuple[float, float]] = field(default_factory=list)
    projected_good: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(
        default_factory=list
    )
    projected_bad: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(
        default_factory=list
    )


@dataclass
class BridgeStepResult:
    frame_curr: int
    frame_next: int
    dx: float
    dy: float
    prev_filtered: List[Tuple[float, float]]
    next_filtered: List[Tuple[float, float]]
    next_indices: List[int]
    descriptor_rows: Optional[np.ndarray]
    projected_good: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    projected_bad: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    prev_points_all: List[Tuple[float, float]]
    next_points_all: List[Tuple[float, float]]
    projections_all: List[Tuple[Tuple[float, float], Tuple[float, float]]]
    inlier_weight_sum: float = 0.0


@dataclass
class FrameKeypointData:
    keypoints: List[cv2.KeyPoint]
    descriptors: Optional[np.ndarray]
    frame_shape: Tuple[int, int]


@dataclass
class CrackAtom:
    mask: np.ndarray
    centroid: Tuple[float, float]
    area: float
    bbox: Tuple[int, int, int, int]
    parent_track_id: int
    atom_index: int


@dataclass
class AtomSignature:
    atom_id: str
    centroid: Tuple[float, float]
    neighbor_angles: List[float]
    neighbor_distances: List[float]
    area_ratio: float
    # Enhanced fields for visualization
    frame_index: int = -1
    neighbor_centroids: List[Tuple[float, float]] = None
    neighbor_types: List[bool] = None  # True for context atoms, False for target atoms
    neighbor_track_ids: List[int] = None
    target_atom_index: int = -1
    all_target_atoms: List[object] = None  # For visualization context
    all_context_atoms: List[object] = None  # For visualization context


# --- Atom Visualization ---------------------------------------------------

def _create_atom_debug_dir(run_dir: Path) -> Path:
    """Create atom debug directory structure."""
    atom_debug_dir = run_dir / "atom_debug"
    atom_debug_dir.mkdir(parents=True, exist_ok=True)
    return atom_debug_dir

def _visualize_atoms_comparison(
    atoms_a: List[CrackAtom],
    atoms_b: List[CrackAtom],
    track_id_a: int,
    track_id_b: int,
    frame_a: int,
    frame_b: int,
    matches: Dict[int, int],
    ratio_a: float,
    ratio_b: float,
    frame_shape: Tuple[int, int],
    debug_dir: Path,
    context_atoms_a: List[CrackAtom] = None,
    context_atoms_b: List[CrackAtom] = None
) -> None:
    """Create visualization of atom comparison between two tracks."""

    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # Track A atoms with context
    context_count_a = len(context_atoms_a) if context_atoms_a else 0
    ax1.set_title(f'Track {track_id_a} (Frame {frame_a})\n{len(atoms_a)} target + {context_count_a} context atoms')
    ax1.set_xlim(0, frame_shape[1])
    ax1.set_ylim(frame_shape[0], 0)  # Flip Y axis for image coordinates

    # Draw target atoms
    for i, atom in enumerate(atoms_a):
        color = 'red' if i in matches else 'blue'
        circle = plt.Circle(atom.centroid, 10, color=color, alpha=0.7)
        ax1.add_patch(circle)
        ax1.text(atom.centroid[0], atom.centroid[1], str(i),
                ha='center', va='center', fontsize=8, fontweight='bold')

    # Draw context atoms
    if context_atoms_a:
        for i, atom in enumerate(context_atoms_a):
            circle = plt.Circle(atom.centroid, 6, color='gray', alpha=0.4)
            ax1.add_patch(circle)
            ax1.text(atom.centroid[0], atom.centroid[1], f'C{i}',
                    ha='center', va='center', fontsize=6, fontweight='bold')

    # Track B atoms with context
    context_count_b = len(context_atoms_b) if context_atoms_b else 0
    ax2.set_title(f'Track {track_id_b} (Frame {frame_b})\n{len(atoms_b)} target + {context_count_b} context atoms')
    ax2.set_xlim(0, frame_shape[1])
    ax2.set_ylim(frame_shape[0], 0)

    # Draw target atoms
    for i, atom in enumerate(atoms_b):
        color = 'red' if i in matches.values() else 'blue'
        circle = plt.Circle(atom.centroid, 10, color=color, alpha=0.7)
        ax2.add_patch(circle)
        ax2.text(atom.centroid[0], atom.centroid[1], str(i),
                ha='center', va='center', fontsize=8, fontweight='bold')

    # Draw context atoms
    if context_atoms_b:
        for i, atom in enumerate(context_atoms_b):
            circle = plt.Circle(atom.centroid, 6, color='gray', alpha=0.4)
            ax2.add_patch(circle)
            ax2.text(atom.centroid[0], atom.centroid[1], f'C{i}',
                    ha='center', va='center', fontsize=6, fontweight='bold')

    # Combined view with matches and context
    total_context = len(context_atoms_a or []) + len(context_atoms_b or [])
    ax3.set_title(f'Frame Context & Matches\n{len(matches)} target matches, {total_context} context atoms')
    ax3.set_xlim(0, frame_shape[1])
    ax3.set_ylim(frame_shape[0], 0)

    # Draw context atoms first (background)
    if context_atoms_a:
        for i, atom in enumerate(context_atoms_a):
            circle = plt.Circle(atom.centroid, 5, color='lightgray', alpha=0.3)
            ax3.add_patch(circle)

    if context_atoms_b:
        for i, atom in enumerate(context_atoms_b):
            circle = plt.Circle(atom.centroid, 5, color='lightgray', alpha=0.3)
            ax3.add_patch(circle)

    # Draw target atoms (foreground)
    for i, atom in enumerate(atoms_a):
        color = 'red' if i in matches else 'lightblue'
        circle = plt.Circle(atom.centroid, 10, color=color, alpha=0.7)
        ax3.add_patch(circle)
        ax3.text(atom.centroid[0], atom.centroid[1], f'A{i}',
                ha='center', va='center', fontsize=7, fontweight='bold')

    for i, atom in enumerate(atoms_b):
        color = 'red' if i in matches.values() else 'lightgreen'
        circle = plt.Circle(atom.centroid, 8, color=color, alpha=0.7)
        ax3.add_patch(circle)
        ax3.text(atom.centroid[0], atom.centroid[1], f'B{i}',
                ha='center', va='center', fontsize=7, fontweight='bold')

    # Draw match lines
    for a_idx, b_idx in matches.items():
        atom_a = atoms_a[a_idx]
        atom_b = atoms_b[b_idx]
        ax3.plot([atom_a.centroid[0], atom_b.centroid[0]],
                [atom_a.centroid[1], atom_b.centroid[1]],
                'purple', linewidth=2, alpha=0.8)

    # Statistics
    ax4.axis('off')
    context_count_a = len(context_atoms_a) if context_atoms_a else 0
    context_count_b = len(context_atoms_b) if context_atoms_b else 0

    stats_text = f"""Frame-Context Comparison:

Track {track_id_a} (Frame {frame_a}):
  • Target atoms: {len(atoms_a)}
  • Context atoms: {context_count_a}
  • Matched atoms: {len([i for i in range(len(atoms_a)) if i in matches])}
  • Match ratio: {ratio_a:.1%}

Track {track_id_b} (Frame {frame_b}):
  • Target atoms: {len(atoms_b)}
  • Context atoms: {context_count_b}
  • Matched atoms: {len([i for i in range(len(atoms_b)) if i in matches.values()])}
  • Match ratio: {ratio_b:.1%}

Context Analysis:
  • Total frame context: {context_count_a + context_count_b} atoms
  • Target matches: {len(matches)}
  • Frame distance: {abs(frame_a - frame_b)} frames

Legend:
  🔴 Red circles: Matched target atoms
  🔵 Blue circles: Unmatched target atoms
  ⚪ Gray circles: Context atoms (other cracks)
  💜 Purple lines: Target atom matches
"""
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace')

    plt.tight_layout()

    # Save visualization
    filename = f"atoms_comparison_track_{track_id_a}_vs_{track_id_b}.png"
    filepath = debug_dir / filename
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    # Save match data as JSON
    match_data = {
        'track_a': track_id_a,
        'track_b': track_id_b,
        'frame_a': frame_a,
        'frame_b': frame_b,
        'atoms_a_count': len(atoms_a),
        'atoms_b_count': len(atoms_b),
        'matches': matches,
        'ratio_a': ratio_a,
        'ratio_b': ratio_b,
        'atoms_a_centroids': [atom.centroid for atom in atoms_a],
        'atoms_b_centroids': [atom.centroid for atom in atoms_b]
    }

    json_filename = f"atoms_data_track_{track_id_a}_vs_{track_id_b}.json"
    json_filepath = debug_dir / json_filename
    with open(json_filepath, 'w') as f:
        json.dump(match_data, f, indent=2)

def _visualize_single_track_atoms(
    atoms: List[CrackAtom],
    track_id: int,
    frame: int,
    polygon: List[Tuple[float, float]],
    frame_shape: Tuple[int, int],
    debug_dir: Path,
    title_suffix: str = ""
) -> None:
    """Create visualization of atoms for a single track."""

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    title = f'Track {track_id} Atoms (Frame {frame}){title_suffix}\n{len(atoms)} atoms generated'
    ax.set_title(title)
    ax.set_xlim(0, frame_shape[1])
    ax.set_ylim(frame_shape[0], 0)  # Flip Y axis for image coordinates

    # Draw original polygon
    if polygon:
        poly_x = [p[0] for p in polygon] + [polygon[0][0]]
        poly_y = [p[1] for p in polygon] + [polygon[0][1]]
        ax.plot(poly_x, poly_y, 'black', linewidth=2, label='Original Crack Polygon')

    # Draw atoms
    for i, atom in enumerate(atoms):
        circle = plt.Circle(atom.centroid, 15, color='red', alpha=0.6)
        ax.add_patch(circle)
        ax.text(atom.centroid[0], atom.centroid[1], str(i),
                ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save visualization
    suffix = f"_{title_suffix}" if title_suffix else ""
    filename = f"single_track_{track_id}_frame_{frame}{suffix}.png"
    filepath = debug_dir / filename
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()


def _visualize_multi_frame_comparison(
    vis_atoms_a: List[CrackAtom], vis_atoms_b: List[CrackAtom],
    track_a_id: int, track_b_id: int,
    best_frame_a: int, best_frame_b: int,
    ratio_a: float, ratio_b: float, match_debug: Dict,
    frame_shape: Tuple[int, int], debug_dir: Path,
    vis_context_a: List[CrackAtom], vis_context_b: List[CrackAtom]
) -> None:
    """Visualize multi-frame signature comparison with enhanced debugging."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Extract match details
        relationship_score = match_debug.get('avg_relationship_score', 0.0)
        position_score = match_debug.get('avg_position_score', 0.0)
        avg_position_distance = match_debug.get('avg_position_distance', 0.0)
        best_matches_count = match_debug.get('best_matches_count', 0)
        signatures_a_count = match_debug.get('signatures_a_count', 0)
        signatures_b_count = match_debug.get('signatures_b_count', 0)

        # Plot Track A best frame
        ax = axes[0, 0]
        ax.set_xlim(0, frame_shape[1])
        ax.set_ylim(frame_shape[0], 0)
        ax.set_title(f'Track {track_a_id} (Frame {best_frame_a})\n{len(vis_atoms_a)} target + {len(vis_context_a)} context atoms')
        ax.set_aspect('equal')

        # Draw target atoms for track A
        for atom in vis_atoms_a:
            circle = patches.Circle(atom.centroid, 15,
                                  linewidth=2, edgecolor='red', facecolor='red', alpha=0.7)
            ax.add_patch(circle)
            ax.text(atom.centroid[0], atom.centroid[1], f'{atom.parent_track_id}',
                   ha='center', va='center', fontsize=8, color='white', weight='bold')

        # Draw context atoms for track A
        for atom in vis_context_a:
            circle = patches.Circle(atom.centroid, 8,
                                  linewidth=1, edgecolor='gray', facecolor='lightgray', alpha=0.5)
            ax.add_patch(circle)
            ax.text(atom.centroid[0], atom.centroid[1], f'{atom.parent_track_id}',
                   ha='center', va='center', fontsize=6, color='black')

        # Plot Track B best frame
        ax = axes[0, 1]
        ax.set_xlim(0, frame_shape[1])
        ax.set_ylim(frame_shape[0], 0)
        ax.set_title(f'Track {track_b_id} (Frame {best_frame_b})\n{len(vis_atoms_b)} target + {len(vis_context_b)} context atoms')
        ax.set_aspect('equal')

        # Draw target atoms for track B
        for atom in vis_atoms_b:
            circle = patches.Circle(atom.centroid, 15,
                                  linewidth=2, edgecolor='blue', facecolor='blue', alpha=0.7)
            ax.add_patch(circle)
            ax.text(atom.centroid[0], atom.centroid[1], f'{atom.parent_track_id}',
                   ha='center', va='center', fontsize=8, color='white', weight='bold')

        # Draw context atoms for track B
        for atom in vis_context_b:
            circle = patches.Circle(atom.centroid, 8,
                                  linewidth=1, edgecolor='gray', facecolor='lightgray', alpha=0.5)
            ax.add_patch(circle)
            ax.text(atom.centroid[0], atom.centroid[1], f'{atom.parent_track_id}',
                   ha='center', va='center', fontsize=6, color='black')

        # Plot signature relationships comparison
        ax = axes[1, 0]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Multi-Frame Signature Analysis')

        y_pos = 0.9
        ax.text(0.05, y_pos, f'Best frame matches: {best_matches_count}', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Signatures A: {signatures_a_count}', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Signatures B: {signatures_b_count}', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Relationship score: {relationship_score:.3f}', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Position score: {position_score:.3f}', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Avg position distance: {avg_position_distance:.1f}px', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Match ratio A: {ratio_a:.1%}', fontsize=10, transform=ax.transAxes)
        y_pos -= 0.1
        ax.text(0.05, y_pos, f'Match ratio B: {ratio_b:.1%}', fontsize=10, transform=ax.transAxes)

        # Decision indicator
        decision = "POTENTIAL MATCH" if ratio_a >= DEDUP_OVERLAP_THRESHOLD and ratio_b >= DEDUP_OVERLAP_THRESHOLD else "NO MATCH"
        color = "green" if ratio_a >= DEDUP_OVERLAP_THRESHOLD and ratio_b >= DEDUP_OVERLAP_THRESHOLD else "red"
        ax.text(0.05, 0.1, f'Decision: {decision}', fontsize=12, weight='bold',
               color=color, transform=ax.transAxes,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen" if color == "green" else "lightcoral"))
        ax.axis('off')

        # Plot detailed frame comparison
        ax = axes[1, 1]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title('Frame Context Comparison')

        # Show frame context details
        context_stats = f"""Frame Analysis:
• Track A frame: {best_frame_a}
• Track B frame: {best_frame_b}
• Frame distance: {abs(best_frame_a - best_frame_b)}

Context Atoms:
• Track A context: {len(vis_context_a)} atoms
• Track B context: {len(vis_context_b)} atoms
• Total context: {len(vis_context_a) + len(vis_context_b)} atoms

Signature Quality:
• Multi-frame signatures used
• Position validation: {position_score:.3f}
• Relationship matching: {relationship_score:.3f}
• Loose absolute positioning enabled

Thresholds:
• Overlap threshold: {DEDUP_OVERLAP_THRESHOLD:.1%}
• Position tolerance: {DEDUP_POSITION_TOLERANCE_LOOSE:.0f}px
• Signature neighbors: {DEDUP_LARGE_SIGNATURE_NEIGHBORS}
"""
        ax.text(0.05, 0.95, context_stats, fontsize=9, transform=ax.transAxes,
                verticalalignment='top', fontfamily='monospace')
        ax.axis('off')

        plt.tight_layout()

        # Save the comparison plot
        filename = f"multi_frame_comparison_track_{track_a_id}_vs_{track_b_id}.png"
        filepath = debug_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"🔍 Multi-frame comparison visualization saved: {filepath}")

    except Exception as e:
        print(f"❌ Error creating multi-frame comparison visualization: {e}")


def _visualize_neighbor_relationships(
    signatures: List[AtomSignature],
    track_id: int,
    frame_shape: Tuple[int, int],
    debug_dir: Path,
    title_suffix: str = ""
) -> None:
    """Visualize neighbor relationships for signatures with connection lines and angular sectors."""
    if not signatures:
        return

    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import numpy as np
        from matplotlib.colors import ListedColormap

        # Group signatures by frame
        signatures_by_frame = {}
        for sig in signatures:
            frame_idx = sig.frame_index
            if frame_idx not in signatures_by_frame:
                signatures_by_frame[frame_idx] = []
            signatures_by_frame[frame_idx].append(sig)

        # Create subplots for each frame
        num_frames = len(signatures_by_frame)
        if num_frames == 0:
            return

        fig, axes = plt.subplots(1, min(num_frames, 3), figsize=(6 * min(num_frames, 3), 8))
        if num_frames == 1:
            axes = [axes]
        elif num_frames > 3:
            # Show only first 3 frames for clarity
            frame_keys = sorted(signatures_by_frame.keys())[:3]
            signatures_by_frame = {k: signatures_by_frame[k] for k in frame_keys}
            axes = axes[:3]

        frame_keys = sorted(signatures_by_frame.keys())

        for plot_idx, frame_idx in enumerate(frame_keys):
            ax = axes[plot_idx] if num_frames > 1 else axes[0]
            frame_sigs = signatures_by_frame[frame_idx]

            ax.set_xlim(0, frame_shape[1])
            ax.set_ylim(frame_shape[0], 0)
            ax.set_title(f'Track {track_id} Frame {frame_idx}\nNeighbor Relationships ({len(frame_sigs)} signatures)')
            ax.set_aspect('equal')

            # Color schemes
            target_colors = plt.cm.Set1(np.linspace(0, 1, len(frame_sigs)))

            # Draw each signature's relationships
            for sig_idx, sig in enumerate(frame_sigs):
                target_color = target_colors[sig_idx]

                # Draw target atom (larger circle)
                target_circle = patches.Circle(sig.centroid, 20,
                                             linewidth=3, edgecolor=target_color,
                                             facecolor=target_color, alpha=0.8)
                ax.add_patch(target_circle)
                ax.text(sig.centroid[0], sig.centroid[1], f'T{sig.target_atom_index}',
                       ha='center', va='center', fontsize=8, color='white', weight='bold')

                # Draw angular sectors (k=10 means 36° sectors)
                k_neighbors = len(sig.neighbor_angles) if sig.neighbor_angles else 10
                sector_angle = 360.0 / k_neighbors

                for sector_idx in range(k_neighbors):
                    start_angle = sector_idx * sector_angle - sector_angle/2
                    end_angle = start_angle + sector_angle

                    # Draw sector boundary lines (very light)
                    for angle in [start_angle, end_angle]:
                        angle_rad = math.radians(angle)
                        line_length = 80
                        end_x = sig.centroid[0] + line_length * math.cos(angle_rad)
                        end_y = sig.centroid[1] + line_length * math.sin(angle_rad)
                        ax.plot([sig.centroid[0], end_x], [sig.centroid[1], end_y],
                               color=target_color, alpha=0.1, linewidth=0.5, linestyle='--')

                # Draw neighbors and connections
                if sig.neighbor_centroids and sig.neighbor_types:
                    for i, (neighbor_pos, is_context, track_id, angle, distance) in enumerate(
                        zip(sig.neighbor_centroids, sig.neighbor_types, sig.neighbor_track_ids,
                            sig.neighbor_angles, sig.neighbor_distances)):

                        # Neighbor circle style based on type
                        if is_context:
                            # Context atom (from different track)
                            neighbor_color = 'gray'
                            neighbor_size = 12
                            alpha = 0.6
                            label = f'C{track_id}'
                        else:
                            # Target atom (from same track)
                            neighbor_color = target_color
                            neighbor_size = 15
                            alpha = 0.7
                            label = f'T{track_id}'

                        # Draw neighbor atom
                        neighbor_circle = patches.Circle(neighbor_pos, neighbor_size,
                                                       linewidth=2, edgecolor=neighbor_color,
                                                       facecolor='white', alpha=alpha)
                        ax.add_patch(neighbor_circle)
                        ax.text(neighbor_pos[0], neighbor_pos[1], label,
                               ha='center', va='center', fontsize=6, color=neighbor_color, weight='bold')

                        # Draw connection line
                        line_style = '-' if not is_context else ':'
                        line_width = 2 if not is_context else 1.5
                        ax.plot([sig.centroid[0], neighbor_pos[0]],
                               [sig.centroid[1], neighbor_pos[1]],
                               color=target_color, alpha=0.7, linewidth=line_width, linestyle=line_style)

                        # Add angle and distance labels
                        mid_x = (sig.centroid[0] + neighbor_pos[0]) / 2
                        mid_y = (sig.centroid[1] + neighbor_pos[1]) / 2
                        ax.text(mid_x, mid_y, f'{angle:.0f}°\n{distance:.2f}',
                               ha='center', va='center', fontsize=6,
                               bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7),
                               color='black')

            # Add legend
            legend_elements = [
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10,
                          label='Target Atoms', markeredgecolor='red', markeredgewidth=2),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markersize=8,
                          label='Same-Track Neighbors', markeredgecolor='blue', markeredgewidth=2),
                plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markersize=8,
                          label='Context Neighbors', markeredgecolor='gray', markeredgewidth=2),
                plt.Line2D([0], [0], color='blue', linewidth=2, label='Target Connections'),
                plt.Line2D([0], [0], color='gray', linewidth=1.5, linestyle=':', label='Context Connections')
            ]
            ax.legend(handles=legend_elements, loc='upper right', fontsize=8)

        plt.tight_layout()

        # Save the visualization
        suffix = f"_{title_suffix}" if title_suffix else ""
        filename = f"neighbor_relationships_track_{track_id}{suffix}.png"
        filepath = debug_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"🔗 Neighbor relationships visualization saved: {filepath}")

    except Exception as e:
        print(f"❌ Error creating neighbor relationships visualization: {e}")


def _visualize_signature_comparison(
    signatures_a: List[AtomSignature],
    signatures_b: List[AtomSignature],
    track_a_id: int,
    track_b_id: int,
    best_matches: List[tuple],
    frame_shape: Tuple[int, int],
    debug_dir: Path
) -> None:
    """Visualize detailed signature comparisons showing which signatures match."""
    if not signatures_a or not signatures_b or not best_matches:
        return

    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        import numpy as np

        # Create figure with signature comparison grid
        num_matches = min(len(best_matches), 6)  # Show up to 6 best matches
        if num_matches == 0:
            return

        fig, axes = plt.subplots(num_matches, 3, figsize=(18, 6 * num_matches))
        if num_matches == 1:
            axes = axes.reshape(1, -1)

        for match_idx, (sig_a, sig_b, score) in enumerate(best_matches[:num_matches]):
            # Left: Signature A with neighbors
            ax_a = axes[match_idx, 0]
            ax_a.set_xlim(0, frame_shape[1])
            ax_a.set_ylim(frame_shape[0], 0)
            ax_a.set_title(f'Track {track_a_id} Signature\nFrame {sig_a.frame_index} (Score: {score:.3f})')
            ax_a.set_aspect('equal')

            # Draw signature A
            _draw_signature_details(ax_a, sig_a, 'red', track_a_id)

            # Middle: Signature B with neighbors
            ax_b = axes[match_idx, 1]
            ax_b.set_xlim(0, frame_shape[1])
            ax_b.set_ylim(frame_shape[0], 0)
            ax_b.set_title(f'Track {track_b_id} Signature\nFrame {sig_b.frame_index} (Score: {score:.3f})')
            ax_b.set_aspect('equal')

            # Draw signature B
            _draw_signature_details(ax_b, sig_b, 'blue', track_b_id)

            # Right: Comparison analysis
            ax_comp = axes[match_idx, 2]
            ax_comp.set_xlim(0, 1)
            ax_comp.set_ylim(0, 1)
            ax_comp.set_title(f'Signature Match Analysis')
            ax_comp.axis('off')

            # Show signature comparison details
            _draw_signature_analysis(ax_comp, sig_a, sig_b, score)

        plt.tight_layout()

        # Save the comparison
        filename = f"signature_comparison_track_{track_a_id}_vs_{track_b_id}.png"
        filepath = debug_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"📊 Signature comparison visualization saved: {filepath}")

    except Exception as e:
        print(f"❌ Error creating signature comparison visualization: {e}")


def _draw_signature_details(ax, signature: AtomSignature, color: str, track_id: int):
    """Draw detailed signature visualization with neighbors and connections."""
    # Draw target atom (center)
    target_circle = patches.Circle(signature.centroid, 20,
                                 linewidth=3, edgecolor=color, facecolor=color, alpha=0.8)
    ax.add_patch(target_circle)
    ax.text(signature.centroid[0], signature.centroid[1], f'T{signature.target_atom_index}',
           ha='center', va='center', fontsize=8, color='white', weight='bold')

    # Draw neighbors and connections
    if signature.neighbor_centroids and signature.neighbor_types:
        for i, (neighbor_pos, is_context, neighbor_track_id, angle, distance) in enumerate(
            zip(signature.neighbor_centroids, signature.neighbor_types,
                signature.neighbor_track_ids, signature.neighbor_angles, signature.neighbor_distances)):

            # Neighbor style based on type
            if is_context:
                neighbor_color = 'gray'
                neighbor_size = 12
                alpha = 0.6
                label = f'C{neighbor_track_id}'
                line_style = ':'
            else:
                neighbor_color = color
                neighbor_size = 15
                alpha = 0.7
                label = f'T{neighbor_track_id}'
                line_style = '-'

            # Draw neighbor
            neighbor_circle = patches.Circle(neighbor_pos, neighbor_size,
                                           linewidth=2, edgecolor=neighbor_color,
                                           facecolor='white', alpha=alpha)
            ax.add_patch(neighbor_circle)
            ax.text(neighbor_pos[0], neighbor_pos[1], label,
                   ha='center', va='center', fontsize=6, color=neighbor_color, weight='bold')

            # Draw connection
            ax.plot([signature.centroid[0], neighbor_pos[0]],
                   [signature.centroid[1], neighbor_pos[1]],
                   color=color, alpha=0.7, linewidth=2, linestyle=line_style)

            # Add angle label
            mid_x = (signature.centroid[0] + neighbor_pos[0]) / 2
            mid_y = (signature.centroid[1] + neighbor_pos[1]) / 2
            ax.text(mid_x, mid_y, f'{angle:.0f}°',
                   ha='center', va='center', fontsize=6,
                   bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.8))


def _draw_signature_analysis(ax, sig_a: AtomSignature, sig_b: AtomSignature, score: float):
    """Draw detailed analysis of signature comparison."""
    y_pos = 0.95
    line_height = 0.08

    # Basic info
    ax.text(0.05, y_pos, f'Match Score: {score:.3f}', fontsize=12, weight='bold', transform=ax.transAxes)
    y_pos -= line_height

    ax.text(0.05, y_pos, f'Frame A: {sig_a.frame_index}, Frame B: {sig_b.frame_index}', fontsize=10, transform=ax.transAxes)
    y_pos -= line_height

    # Neighbor counts
    neighbors_a = len(sig_a.neighbor_angles) if sig_a.neighbor_angles else 0
    neighbors_b = len(sig_b.neighbor_angles) if sig_b.neighbor_angles else 0
    ax.text(0.05, y_pos, f'Neighbors A: {neighbors_a}, Neighbors B: {neighbors_b}', fontsize=10, transform=ax.transAxes)
    y_pos -= line_height

    # Area ratios
    ax.text(0.05, y_pos, f'Area ratio A: {sig_a.area_ratio:.3f}', fontsize=10, transform=ax.transAxes)
    y_pos -= line_height
    ax.text(0.05, y_pos, f'Area ratio B: {sig_b.area_ratio:.3f}', fontsize=10, transform=ax.transAxes)
    y_pos -= line_height * 1.5

    # Angular comparison
    if sig_a.neighbor_angles and sig_b.neighbor_angles:
        ax.text(0.05, y_pos, 'Angular Distribution:', fontsize=10, weight='bold', transform=ax.transAxes)
        y_pos -= line_height

        # Show first few angles
        angles_a_str = ', '.join([f'{a:.0f}°' for a in sig_a.neighbor_angles[:5]])
        angles_b_str = ', '.join([f'{a:.0f}°' for a in sig_b.neighbor_angles[:5]])

        ax.text(0.05, y_pos, f'A: {angles_a_str}{"..." if len(sig_a.neighbor_angles) > 5 else ""}',
               fontsize=9, transform=ax.transAxes)
        y_pos -= line_height
        ax.text(0.05, y_pos, f'B: {angles_b_str}{"..." if len(sig_b.neighbor_angles) > 5 else ""}',
               fontsize=9, transform=ax.transAxes)
        y_pos -= line_height * 1.5

    # Distance comparison
    if sig_a.neighbor_distances and sig_b.neighbor_distances:
        ax.text(0.05, y_pos, 'Distance Distribution:', fontsize=10, weight='bold', transform=ax.transAxes)
        y_pos -= line_height

        # Show first few distances
        dist_a_str = ', '.join([f'{d:.2f}' for d in sig_a.neighbor_distances[:5]])
        dist_b_str = ', '.join([f'{d:.2f}' for d in sig_b.neighbor_distances[:5]])

        ax.text(0.05, y_pos, f'A: {dist_a_str}{"..." if len(sig_a.neighbor_distances) > 5 else ""}',
               fontsize=9, transform=ax.transAxes)
        y_pos -= line_height
        ax.text(0.05, y_pos, f'B: {dist_b_str}{"..." if len(sig_b.neighbor_distances) > 5 else ""}',
               fontsize=9, transform=ax.transAxes)

    # Match quality indicator
    quality = "EXCELLENT" if score >= 0.8 else "GOOD" if score >= 0.6 else "FAIR" if score >= 0.4 else "POOR"
    color = "green" if score >= 0.6 else "orange" if score >= 0.4 else "red"
    ax.text(0.05, 0.1, f'Match Quality: {quality}', fontsize=12, weight='bold',
           color=color, transform=ax.transAxes,
           bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen" if color == "green" else "lightyellow" if color == "orange" else "lightcoral"))


def _visualize_polar_signature_analysis(
    signatures_a: List[AtomSignature],
    signatures_b: List[AtomSignature],
    track_a_id: int,
    track_b_id: int,
    debug_dir: Path
) -> None:
    """Create polar plots showing angular distribution of signatures."""
    if not signatures_a or not signatures_b:
        return

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        # Create polar plot comparison
        fig = plt.figure(figsize=(16, 12))

        # Track A angular distributions
        ax1 = plt.subplot(2, 2, 1, projection='polar')
        ax1.set_title(f'Track {track_a_id} Angular Distributions\n({len(signatures_a)} signatures)', pad=20)

        colors_a = plt.cm.Reds(np.linspace(0.3, 0.9, len(signatures_a)))
        for i, sig in enumerate(signatures_a):
            if sig.neighbor_angles:
                angles_rad = [np.radians(angle) for angle in sig.neighbor_angles]
                distances = sig.neighbor_distances if sig.neighbor_distances else [1.0] * len(angles_rad)
                ax1.scatter(angles_rad, distances, c=[colors_a[i]], alpha=0.7, s=50, label=f'Sig {i}')

        ax1.set_ylim(0, max([max(sig.neighbor_distances) if sig.neighbor_distances else 1
                            for sig in signatures_a], default=1) * 1.1)
        ax1.grid(True, alpha=0.3)

        # Track B angular distributions
        ax2 = plt.subplot(2, 2, 2, projection='polar')
        ax2.set_title(f'Track {track_b_id} Angular Distributions\n({len(signatures_b)} signatures)', pad=20)

        colors_b = plt.cm.Blues(np.linspace(0.3, 0.9, len(signatures_b)))
        for i, sig in enumerate(signatures_b):
            if sig.neighbor_angles:
                angles_rad = [np.radians(angle) for angle in sig.neighbor_angles]
                distances = sig.neighbor_distances if sig.neighbor_distances else [1.0] * len(angles_rad)
                ax2.scatter(angles_rad, distances, c=[colors_b[i]], alpha=0.7, s=50, label=f'Sig {i}')

        ax2.set_ylim(0, max([max(sig.neighbor_distances) if sig.neighbor_distances else 1
                            for sig in signatures_b], default=1) * 1.1)
        ax2.grid(True, alpha=0.3)

        # Combined overlay comparison
        ax3 = plt.subplot(2, 2, 3, projection='polar')
        ax3.set_title(f'Overlay Comparison\nTrack {track_a_id} (red) vs Track {track_b_id} (blue)', pad=20)

        # Plot both tracks overlaid
        for i, sig in enumerate(signatures_a):
            if sig.neighbor_angles:
                angles_rad = [np.radians(angle) for angle in sig.neighbor_angles]
                distances = sig.neighbor_distances if sig.neighbor_distances else [1.0] * len(angles_rad)
                ax3.scatter(angles_rad, distances, c='red', alpha=0.5, s=30, marker='o')

        for i, sig in enumerate(signatures_b):
            if sig.neighbor_angles:
                angles_rad = [np.radians(angle) for angle in sig.neighbor_angles]
                distances = sig.neighbor_distances if sig.neighbor_distances else [1.0] * len(angles_rad)
                ax3.scatter(angles_rad, distances, c='blue', alpha=0.5, s=30, marker='s')

        max_dist = max([max([max(sig.neighbor_distances) if sig.neighbor_distances else 1
                            for sig in sigs], default=1) for sigs in [signatures_a, signatures_b]], default=1)
        ax3.set_ylim(0, max_dist * 1.1)
        ax3.grid(True, alpha=0.3)

        # Angular density histogram
        ax4 = plt.subplot(2, 2, 4)
        ax4.set_title(f'Angular Density Comparison')

        # Collect all angles
        angles_a = []
        angles_b = []
        for sig in signatures_a:
            if sig.neighbor_angles:
                angles_a.extend(sig.neighbor_angles)
        for sig in signatures_b:
            if sig.neighbor_angles:
                angles_b.extend(sig.neighbor_angles)

        if angles_a or angles_b:
            bins = np.arange(0, 361, 36)  # 10 bins for k=10 neighbors
            ax4.hist(angles_a, bins=bins, alpha=0.6, label=f'Track {track_a_id}', color='red', density=True)
            ax4.hist(angles_b, bins=bins, alpha=0.6, label=f'Track {track_b_id}', color='blue', density=True)
            ax4.set_xlabel('Angle (degrees)')
            ax4.set_ylabel('Density')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            ax4.set_xlim(0, 360)

        plt.tight_layout()

        # Save polar analysis
        filename = f"polar_signature_analysis_track_{track_a_id}_vs_{track_b_id}.png"
        filepath = debug_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"🎯 Polar signature analysis saved: {filepath}")

    except Exception as e:
        print(f"❌ Error creating polar signature analysis: {e}")


def _create_threshold_sensitivity_analysis(
    signatures_a: List[AtomSignature],
    signatures_b: List[AtomSignature],
    track_a_id: int,
    track_b_id: int,
    debug_dir: Path
) -> None:
    """Create threshold sensitivity analysis showing what thresholds would enable matches."""
    if not signatures_a or not signatures_b:
        return

    try:
        import matplotlib.pyplot as plt
        import numpy as np

        # Test different threshold combinations
        angle_thresholds = [5, 8, 12, 15, 18, 24, 30, 36]  # degrees
        distance_thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]  # relative

        # Create a grid to store match results
        results_grid = np.zeros((len(angle_thresholds), len(distance_thresholds)))
        neighbor_match_grid = np.zeros((len(angle_thresholds), len(distance_thresholds)))

        # Test each combination
        for i, angle_tol in enumerate(angle_thresholds):
            for j, dist_tol in enumerate(distance_thresholds):
                total_score = 0.0
                total_neighbor_matches = 0
                signature_count = 0

                # Test all signature pairs
                for sig_a in signatures_a:
                    for sig_b in signatures_b:
                        score = match_atom_signatures(sig_a, sig_b, angle_tol, dist_tol, verbose=False)
                        total_score += score

                        # Count neighbor matches manually
                        if sig_a.neighbor_angles and sig_b.neighbor_angles:
                            neighbor_matches = 0
                            shorter_sig = sig_a if len(sig_a.neighbor_angles) <= len(sig_b.neighbor_angles) else sig_b
                            longer_sig = sig_b if len(sig_a.neighbor_angles) <= len(sig_b.neighbor_angles) else sig_a

                            used_indices = set()
                            for idx in range(len(shorter_sig.neighbor_angles)):
                                angle_short = shorter_sig.neighbor_angles[idx]
                                dist_short = shorter_sig.neighbor_distances[idx]

                                for k in range(len(longer_sig.neighbor_angles)):
                                    if k in used_indices:
                                        continue

                                    angle_long = longer_sig.neighbor_angles[k]
                                    dist_long = longer_sig.neighbor_distances[k]

                                    # Calculate differences
                                    angle_diff = abs(angle_short - angle_long)
                                    if angle_diff > 180:
                                        angle_diff = 360 - angle_diff

                                    max_dist = max(dist_short, dist_long, 1e-6)
                                    dist_diff = abs(dist_short - dist_long) / max_dist

                                    # Check if within tolerances
                                    if angle_diff <= angle_tol and dist_diff <= dist_tol:
                                        neighbor_matches += 1
                                        used_indices.add(k)
                                        break

                            total_neighbor_matches += neighbor_matches
                        signature_count += 1

                avg_score = total_score / signature_count if signature_count > 0 else 0.0
                avg_neighbor_matches = total_neighbor_matches / signature_count if signature_count > 0 else 0.0

                results_grid[i, j] = avg_score
                neighbor_match_grid[i, j] = avg_neighbor_matches

        # Create visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

        # Heatmap of average signature scores
        im1 = ax1.imshow(results_grid, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax1.set_title(f'Track {track_a_id} vs {track_b_id}: Average Signature Scores')
        ax1.set_xlabel('Distance Tolerance')
        ax1.set_ylabel('Angle Tolerance (degrees)')
        ax1.set_xticks(range(len(distance_thresholds)))
        ax1.set_xticklabels([f'{d:.1%}' for d in distance_thresholds])
        ax1.set_yticks(range(len(angle_thresholds)))
        ax1.set_yticklabels([f'{a}°' for a in angle_thresholds])

        # Add text annotations
        for i in range(len(angle_thresholds)):
            for j in range(len(distance_thresholds)):
                text = ax1.text(j, i, f'{results_grid[i, j]:.2f}',
                               ha="center", va="center", color="black", fontsize=8)

        plt.colorbar(im1, ax=ax1, label='Average Signature Score')

        # Heatmap of neighbor matches
        im2 = ax2.imshow(neighbor_match_grid, cmap='Blues', aspect='auto')
        ax2.set_title(f'Average Neighbor Matches per Signature')
        ax2.set_xlabel('Distance Tolerance')
        ax2.set_ylabel('Angle Tolerance (degrees)')
        ax2.set_xticks(range(len(distance_thresholds)))
        ax2.set_xticklabels([f'{d:.1%}' for d in distance_thresholds])
        ax2.set_yticks(range(len(angle_thresholds)))
        ax2.set_yticklabels([f'{a}°' for a in angle_thresholds])

        # Add text annotations
        for i in range(len(angle_thresholds)):
            for j in range(len(distance_thresholds)):
                text = ax2.text(j, i, f'{neighbor_match_grid[i, j]:.1f}',
                               ha="center", va="center", color="white" if neighbor_match_grid[i, j] > 5 else "black", fontsize=8)

        plt.colorbar(im2, ax=ax2, label='Average Neighbor Matches')

        # Current thresholds vs recommended
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        ax3.set_title('Threshold Analysis Summary')
        ax3.axis('off')

        # Find optimal thresholds
        best_score_idx = np.unravel_index(np.argmax(results_grid), results_grid.shape)
        best_angle = angle_thresholds[best_score_idx[0]]
        best_distance = distance_thresholds[best_score_idx[1]]
        best_score = results_grid[best_score_idx]

        current_score_idx = (angle_thresholds.index(12), distance_thresholds.index(0.2))
        current_score = results_grid[current_score_idx[0], current_score_idx[1]]

        summary_text = f"""Current Thresholds:
• Angle: 12° (strict)
• Distance: 20% (strict)
• Average score: {current_score:.3f}
• Status: {"✅ Working" if current_score >= 0.7 else "❌ Too strict"}

Recommended Thresholds:
• Angle: {best_angle}° ({best_angle/12:.1f}x current)
• Distance: {best_distance:.1%} ({best_distance/0.2:.1f}x current)
• Average score: {best_score:.3f}
• Improvement: {(best_score/current_score - 1)*100:+.1f}%

Analysis:
• Signatures tested: {len(signatures_a)} × {len(signatures_b)} = {len(signatures_a) * len(signatures_b)}
• Current matching rate: {(current_score >= 0.7) * 100:.0f}%
• Optimal matching rate: {(best_score >= 0.7) * 100:.0f}%"""

        ax3.text(0.05, 0.95, summary_text, fontsize=10, transform=ax3.transAxes,
                verticalalignment='top', fontfamily='monospace')

        # Threshold progression chart
        ax4.plot(angle_thresholds, results_grid[:, distance_thresholds.index(0.2)], 'b-o', label='Current distance (20%)')
        ax4.plot(angle_thresholds, results_grid[:, distance_thresholds.index(0.3)], 'g-s', label='Relaxed distance (30%)')
        ax4.axhline(y=0.7, color='r', linestyle='--', label='Match threshold')
        ax4.axvline(x=12, color='orange', linestyle='--', label='Current angle')
        ax4.set_xlabel('Angle Tolerance (degrees)')
        ax4.set_ylabel('Average Signature Score')
        ax4.set_title('Score vs Angle Tolerance')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save the analysis
        filename = f"threshold_sensitivity_track_{track_a_id}_vs_{track_b_id}.png"
        filepath = debug_dir / filename
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"📈 Threshold sensitivity analysis saved: {filepath}")

    except Exception as e:
        print(f"❌ Error creating threshold sensitivity analysis: {e}")


# --- Frame-level detection ------------------------------------------------

DEFAULT_TILE_SIZE = 1024
DEFAULT_OVERLAP = 0.5
DEFAULT_CONF = 0.5
MIN_POLY_AREA = 50.0


def tiles_for_frame(frame_shape: Tuple[int, int], tile_size: int, overlap: float) -> Iterable[Tuple[int, int, int, int]]:
    height, width = frame_shape
    stride = int(tile_size * (1 - overlap))
    stride = max(1, stride)
    ys = list(range(0, max(1, height - tile_size + 1), stride))
    xs = list(range(0, max(1, width - tile_size + 1), stride))
    if ys[-1] != max(0, height - tile_size):
        ys.append(max(0, height - tile_size))
    if xs[-1] != max(0, width - tile_size):
        xs.append(max(0, width - tile_size))
    for y in ys:
        for x in xs:
            yield (x, y, min(x + tile_size, width), min(y + tile_size, height))


def polygon_union_merge(polygons: Sequence[Sequence[Tuple[float, float]]], frame_shape: Tuple[int, int]) -> List[List[Tuple[float, float]]]:
    if not polygons:
        return []

    mask = np.zeros(frame_shape, dtype=np.uint8)
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32)
        if pts.shape[0] >= 3:
            cv2.fillPoly(mask, [pts], 1)

    num_labels, labels = cv2.connectedComponents(mask)
    merged: List[List[Tuple[float, float]]] = []
    for label in range(1, num_labels):
        component = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < MIN_POLY_AREA:
            continue
        merged.append(contour.squeeze(axis=1).astype(float).tolist())
    return merged


def detect_cracks_frame(
    frame: np.ndarray,
    detector: YOLO,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_OVERLAP,
    conf_thresh: float = DEFAULT_CONF,
) -> List[Tuple[List[Tuple[float, float]], float]]:
    """Run tiled YOLO inference and merge polygons for a frame.

    Returns tuples of (polygon, confidence).
    """
    height, width = frame.shape[:2]
    frame_area = float(height * width)
    combined_mask = np.zeros((height, width), dtype=np.uint8)
    confidence_sums = np.zeros((height, width), dtype=np.float32)
    confidence_counts = np.zeros((height, width), dtype=np.float32)

    for x0, y0, x1, y1 in tiles_for_frame((height, width), tile_size, overlap):
        tile = frame[y0:y1, x0:x1]
        results = detector.predict(tile, conf=conf_thresh, verbose=False)
        if not results:
            continue
        result = results[0]
        if result.masks is None:
            continue
        mask_count = len(result.masks.data)
        tile_confs = (
            result.boxes.conf.cpu().numpy().tolist()
            if result.boxes is not None and result.boxes.conf is not None
            else [1.0] * mask_count
        )
        for idx in range(mask_count):
            mask_data = result.masks.data[idx].cpu().numpy()
            if mask_data.ndim == 3:
                mask_data = mask_data[0]
            mask_resized = cv2.resize(
                mask_data,
                (max(1, x1 - x0), max(1, y1 - y0)),
                interpolation=cv2.INTER_LINEAR,
            )
            mask_resized = np.clip(mask_resized, 0.0, 1.0).astype(np.float32)
            mask_binary = (mask_resized >= 0.5).astype(np.uint8)
            if not np.any(mask_binary):
                continue
            tile_conf = float(tile_confs[idx] if idx < len(tile_confs) else conf_thresh)
            combined_mask[y0:y1, x0:x1] = np.maximum(
                combined_mask[y0:y1, x0:x1],
                mask_binary,
            )
            confidence_sums[y0:y1, x0:x1] += mask_resized * tile_conf
            confidence_counts[y0:y1, x0:x1] += mask_resized

    if not np.any(combined_mask):
        return []

    kernel = np.ones((3, 3), np.uint8)
    mask_clean = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

    num_labels, labels = cv2.connectedComponents(mask_clean)
    polygons: List[List[Tuple[float, float]]] = []
    confidences: List[float] = []
    areas: List[float] = []

    for label in range(1, num_labels):
        component_mask = labels == label
        if not np.any(component_mask):
            continue
        component_uint8 = component_mask.astype(np.uint8)
        contours, _ = cv2.findContours(component_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        if contour.shape[0] < 3:
            continue
        contour_pts = contour.squeeze(axis=1)
        if contour_pts.ndim != 2 or contour_pts.shape[0] < 3:
            continue
        polygon_shape = Polygon(contour_pts)
        if polygon_shape.is_empty or not polygon_shape.is_valid:
            continue
        polygon_shape = polygon_shape.simplify(0.5, preserve_topology=True)
        if polygon_shape.is_empty or not polygon_shape.is_valid:
            continue
        if polygon_shape.area < MIN_POLY_AREA:
            continue
        if not hasattr(polygon_shape, "exterior") or polygon_shape.exterior is None:
            continue
        coords = list(polygon_shape.exterior.coords)
        if len(coords) < 4:
            continue
        polygon = [(float(x), float(y)) for x, y in coords[:-1]]
        if len(polygon) < 3:
            continue
        area_value = float(polygon_shape.area)
        areas.append(area_value)
        weight_sum = float(confidence_counts[component_mask].sum())
        if weight_sum > 1e-6:
            conf_value = float(confidence_sums[component_mask].sum() / weight_sum)
        else:
            conf_value = float(conf_thresh)
        polygons.append(polygon)
        confidences.append(conf_value)

    if not polygons:
        return []

    max_area = max(areas)
    area_threshold = 0.1 * max_area if max_area > 0 else 0.0
    cutoff_y = height * 0.4
    filtered: List[Tuple[List[Tuple[float, float]], float]] = []
    for polygon, confidence, area in zip(polygons, confidences, areas):
        if not polygon:
            continue
        max_y = max(pt[1] for pt in polygon)
        if max_y < cutoff_y:
            continue
        if area_threshold > 0 and area < area_threshold:
            logger.debug(
                "Filtered polygon with area %.1f below 10%% of max area %.1f",
                area,
                max_area,
            )
            continue
        filtered.append((polygon, confidence))

    return filtered


# --- Keypoint association helpers ----------------------------------------


def assign_keypoints_to_polygons(
    keypoints: Sequence[cv2.KeyPoint],
    polygons: Sequence[Sequence[Tuple[float, float]]],
    frame_shape: Optional[Tuple[int, int]] = None,
    fallback_margin_ratio: float = 0.02,
) -> List[List[int]]:
    """Return indices of keypoints that fall inside each polygon.

    When no keypoints fall strictly inside a polygon, optionally include keypoints
    within ``fallback_margin`` pixels of the boundary to aid extrapolation.
    """
    if not polygons or not keypoints:
        return [[] for _ in polygons]

    fallback_margin = 0.0
    if frame_shape is not None and fallback_margin_ratio > 0:
        fallback_margin = max(0.0, fallback_margin_ratio * float(frame_shape[1]))
    kp_points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    assignments: List[List[int]] = [[] for _ in polygons]

    for poly_idx, polygon in enumerate(polygons):
        pts = np.array(polygon, dtype=np.float32)
        if pts.shape[0] < 3:
            continue
        inside: List[int] = []
        near: List[int] = []
        for kp_idx, (x, y) in enumerate(kp_points):
            dist = cv2.pointPolygonTest(pts, (float(x), float(y)), True)
            if dist >= 0:
                inside.append(int(kp_idx))
            elif fallback_margin > 0 and dist >= -fallback_margin * 0.5:
                near.append(int(kp_idx))
        combined: List[int] = []
        if inside:
            combined.extend(inside)
        if near:
            for idx in near:
                if idx not in combined:
                    combined.append(int(idx))
        if combined:
            assignments[poly_idx] = combined
        else:
            assignments[poly_idx] = []
    return assignments


# --- Association logic ---------------------------------------------------

KP_MATCH_MIN = 3
KP_MATCH_RATIO = 0.2
PREDICT_IOU_THRESH = 0.2
KEYPOINT_WEIGHT_SCALE = 10.0
IOU_WEIGHT_SCALE = 5.0
PERSPECTIVE_STRENGTH = 0.6
MERGE_TRANSLATION_TOLERANCE_RATIO = 0.015
MERGE_TRANSLATION_TOLERANCE_MIN = 15.0
MERGE_SOURCE_SPANS = 6
MERGE_TARGET_SPANS = 6
BRIDGE_SHORT_GAP_MARGIN_RATIO = 0.02
BRIDGE_LONG_GAP_MARGIN_RATIO = 0.06
SIFT_RATIO_TEST = 0.75
BRIDGE_ROI_RATIO = 0.3
BRIDGE_POLY_WEIGHT = 0.3
BRIDGE_BBOX_WEIGHT = 0.2
BRIDGE_COVERAGE_WEIGHT = 0.5
BRIDGE_EXPECTED_WINDOW = 4
BRIDGE_EXPECTED_MARGIN = 0.1
MATCH_CANDIDATE_K = 5
MATCH_DESCRIPTOR_EXPANSION = 1.25


def _bbox_from_polygon(poly: Sequence[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    pts = np.array(poly, dtype=np.float32)
    x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
    return int(x), int(y), int(w), int(h)


def _bbox_overlap_stats(
    bbox_a: Tuple[int, int, int, int],
    bbox_b: Tuple[int, int, int, int],
) -> Tuple[float, float, float]:
    ax1 = float(bbox_a[0])
    ay1 = float(bbox_a[1])
    ax2 = ax1 + float(bbox_a[2])
    ay2 = ay1 + float(bbox_a[3])

    bx1 = float(bbox_b[0])
    by1 = float(bbox_b[1])
    bx2 = bx1 + float(bbox_b[2])
    by2 = by1 + float(bbox_b[3])

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0 or area_a <= 0.0 or area_b <= 0.0:
        return 0.0, 0.0, 0.0

    iou = float(intersection / union)
    coverage_a = float(intersection / area_a)
    coverage_b = float(intersection / area_b)
    return iou, coverage_a, coverage_b


def _combined_overlap(
    polygon_a: Sequence[Tuple[float, float]],
    polygon_b: Sequence[Tuple[float, float]],
) -> Tuple[float, float, float, float]:
    poly_iou = _polygon_iou(polygon_a, polygon_b)
    bbox_pred = _bbox_from_polygon(polygon_a)
    bbox_actual = _bbox_from_polygon(polygon_b)
    bbox_iou, coverage_pred, coverage_actual = _bbox_overlap_stats(bbox_pred, bbox_actual)
    coverage = max(coverage_pred, coverage_actual)
    combined = (
        BRIDGE_POLY_WEIGHT * poly_iou
        + BRIDGE_BBOX_WEIGHT * bbox_iou
        + BRIDGE_COVERAGE_WEIGHT * coverage
    )
    return combined, poly_iou, bbox_iou, coverage


def _expected_overlap_from_history(
    track: CrackTrack,
    from_start: bool = False,
) -> Optional[Tuple[float, float, float, float]]:
    if not track.spans:
        return None

    samples: List[Tuple[float, float, float, float]] = []
    valid_spans = [span for span in track.spans if not span.inferred]
    if len(valid_spans) < 2:
        valid_spans = list(track.spans)

    if len(valid_spans) < 2:
        return None

    if from_start:
        window_spans = valid_spans[: BRIDGE_EXPECTED_WINDOW + 1]
    else:
        window_spans = valid_spans[-(BRIDGE_EXPECTED_WINDOW + 1) :]

    if len(window_spans) < 2:
        return None

    for prev, curr in zip(window_spans, window_spans[1:]):
        combined, poly_iou, bbox_iou, coverage = _combined_overlap(prev.polygon, curr.polygon)
        samples.append((combined, poly_iou, bbox_iou, coverage))

    if not samples:
        return None

    combined_vals = np.array([s[0] for s in samples], dtype=np.float32)
    poly_vals = np.array([s[1] for s in samples], dtype=np.float32)
    bbox_vals = np.array([s[2] for s in samples], dtype=np.float32)
    coverage_vals = np.array([s[3] for s in samples], dtype=np.float32)

    return (
        float(np.median(combined_vals)),
        float(np.median(poly_vals)),
        float(np.median(bbox_vals)),
        float(np.median(coverage_vals)),
    )


def _scale_polygon_points(
    polygon: Sequence[Tuple[float, float]],
    scale: float,
) -> List[Tuple[float, float]]:
    if not polygon or not math.isfinite(scale) or scale <= 0:
        return [(float(x), float(y)) for x, y in polygon]
    pts = np.array(polygon, dtype=np.float32)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    scaled: List[Tuple[float, float]] = []
    for x, y in polygon:
        dx = float(x) - cx
        dy = float(y) - cy
        scaled.append((cx + dx * scale, cy + dy * scale))
    return scaled


def _scale_points_about_center(
    points: Sequence[Tuple[float, float]],
    scale: float,
    center: Tuple[float, float],
) -> List[Tuple[float, float]]:
    if not points or not math.isfinite(scale) or scale <= 0:
        return [(float(x), float(y)) for x, y in points]
    cx, cy = center
    scaled: List[Tuple[float, float]] = []
    for x, y in points:
        dx = float(x) - cx
        dy = float(y) - cy
        scaled.append((cx + dx * scale, cy + dy * scale))
    return scaled


def _median_scale_factor(
    frame_a: int,
    frame_b: int,
    tracks: Dict[int, CrackTrack],
    exclude: Set[int],
) -> float:
    ratios: List[float] = []
    for track_id, track in tracks.items():
        if track_id in exclude:
            continue
        span_a = next(
            (span for span in track.spans if span.frame == frame_a and not span.inferred),
            None,
        )
        span_b = next(
            (span for span in track.spans if span.frame == frame_b and not span.inferred),
            None,
        )
        if span_a is None or span_b is None:
            continue
        if span_a.area <= 1e-6 or span_b.area <= 0.0:
            continue
        ratios.append(float(span_b.area / span_a.area))

    if ratios:
        arr = np.array(ratios, dtype=np.float32)
        median = float(np.median(arr))
        return float(max(0.5, min(1.8, median)))
    return 1.10


def _normalize_bbox_for_perspective(
    bbox: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int],
    strength: float,
) -> Tuple[float, float, float, float]:
    height, _ = frame_shape
    if height <= 0:
        return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    x, y, w, h = bbox
    yc = y + h / 2.0
    y_norm = np.clip(yc / height, 0.0, 1.0)
    scale = 1.0 - strength * (y_norm - 0.5)
    scale = max(0.25, scale)

    new_w = max(1.0, w * scale)
    new_h = max(1.0, h * scale)
    xc = x + w / 2.0
    yc = y + h / 2.0
    new_x = xc - new_w / 2.0
    new_y = yc - new_h / 2.0
    return new_x, new_y, new_w, new_h


def _bbox_iou(
    b1: Tuple[int, int, int, int],
    b2: Tuple[int, int, int, int],
    frame_shape: Tuple[int, int],
    perspective_strength: float,
) -> float:
    x1, y1, w1, h1 = _normalize_bbox_for_perspective(b1, frame_shape, perspective_strength)
    x2, y2, w2, h2 = _normalize_bbox_for_perspective(b2, frame_shape, perspective_strength)
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter <= 0:
        return 0.0
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def build_keypoint_vote_table(
    prev_detections: Sequence[CrackDetection],
    curr_detections: Sequence[CrackDetection],
    kp_matches: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], Tuple[int, float]]:
    """Return vote counts and ratios between detections across frames."""
    vote_table: Dict[Tuple[int, int], Tuple[int, float]] = {}
    if not prev_detections or not curr_detections or not kp_matches:
        return vote_table

    # Build lookup from kp index to detection index
    prev_lookup: Dict[int, int] = {}
    for det_idx, detection in enumerate(prev_detections):
        for kp_idx in detection.keypoint_indices:
            prev_lookup[kp_idx] = det_idx

    curr_lookup: Dict[int, int] = {}
    for det_idx, detection in enumerate(curr_detections):
        for kp_idx in detection.keypoint_indices:
            curr_lookup[kp_idx] = det_idx

    votes: Dict[Tuple[int, int], int] = {}
    ratios: Dict[Tuple[int, int], float] = {}

    prev_counts = {idx: len(det.keypoint_indices) for idx, det in enumerate(prev_detections)}

    for prev_kp, curr_kp in kp_matches:
        if prev_kp not in prev_lookup or curr_kp not in curr_lookup:
            continue
        pair = (prev_lookup[prev_kp], curr_lookup[curr_kp])
        votes[pair] = votes.get(pair, 0) + 1

    for pair, count in votes.items():
        prev_det_idx, _ = pair
        prev_count = prev_counts.get(prev_det_idx, 0)
        ratio = (count / prev_count) if prev_count > 0 else 0.0
        ratios[pair] = ratio
        vote_table[pair] = (count, ratio)

    return vote_table


def associate_detections(
    prev_tracks: Dict[int, CrackTrack],
    curr_detections: List[CrackDetection],
    kp_matches: Sequence[Tuple[int, int]],
    frame_shape: Tuple[int, int],
    debug_dir: Optional[Path] = None,
) -> Tuple[Dict[int, int], List[int], List[int]]:
    """Associate current detections with existing tracks.

    Returns mapping of detection index -> track_id, list of new detection indices,
    and list of tracks that remain unmatched.
    """
    # Setup debug logging for track association
    association_logger = None
    if debug_dir:
        association_logger = _setup_process_logger(debug_dir, "track_association", f"frame_{curr_detections[0].frame_index if curr_detections else 'unknown'}")
        association_logger.info("=== TRACK ASSOCIATION PROCESS ===")
        association_logger.info("Previous tracks: %d", len(prev_tracks))
        association_logger.info("Current detections: %d", len(curr_detections))
        association_logger.info("Keypoint matches: %d", len(kp_matches))
        if prev_tracks:
            association_logger.info("Previous track IDs: %s", sorted(prev_tracks.keys()))
        if curr_detections:
            association_logger.info("Current frame: %d", curr_detections[0].frame_index)
        association_logger.info("")

    if not curr_detections:
        if association_logger:
            association_logger.info("No current detections - returning empty associations")
        return {}, list(range(len(curr_detections))), list(prev_tracks.keys())

    prev_entries: List[Tuple[int, CrackTrackSpan]] = []
    candidate_track_ids: List[int] = []
    for track_id, track in prev_tracks.items():
        span = track.last_span()
        if span is None:
            continue
        candidate_track_ids.append(track_id)
        detection = build_crack_detection(
            frame_index=span.frame,
            polygon=span.polygon,
            confidence=span.confidence,
            keypoint_indices=span.keypoint_indices,
            keypoint_points=span.keypoint_points,
            keypoint_descriptors=span.keypoint_descriptors,
        )
        prev_entries.append((track_id, span, detection))

    vote_table = build_keypoint_vote_table(
        [entry[2] for entry in prev_entries],
        curr_detections,
        kp_matches,
    )

    detection_ids = list(range(len(curr_detections)))
    graph = nx.Graph()

    for track_idx, (track_id, span, _) in enumerate(prev_entries):
        track_node = f"t_{track_id}"
        graph.add_node(track_node)
        prev_det_index = track_idx
        track = prev_tracks.get(track_id)
        if track is None:
            continue
        for det_idx in detection_ids:
            det_node = f"d_{det_idx}"
            detection = curr_detections[det_idx]
            pair_key = (prev_det_index, det_idx)
            vote_info = vote_table.get(pair_key)
            weight = 0.0
            vote_contrib = 0.0
            has_vote_support = False
            if vote_info:
                count, ratio = vote_info
                if count >= KP_MATCH_MIN and ratio >= KP_MATCH_RATIO:
                    vote_contrib = KEYPOINT_WEIGHT_SCALE * ratio + count
                    has_vote_support = True

            last_span = span
            dx, dy = track.last_motion
            predicted_bbox = (
                int(last_span.bbox[0] + dx),
                int(last_span.bbox[1] + dy),
                int(last_span.bbox[2]),
                int(last_span.bbox[3]),
            )
            predicted_iou = _bbox_iou(
                predicted_bbox,
                detection.bbox,
                frame_shape,
                PERSPECTIVE_STRENGTH,
            )
            last_box_iou = _bbox_iou(
                last_span.bbox,
                detection.bbox,
                frame_shape,
                PERSPECTIVE_STRENGTH,
            )

            if has_vote_support:
                iou_value = predicted_iou
                iou_contrib = IOU_WEIGHT_SCALE * iou_value if iou_value >= PREDICT_IOU_THRESH else 0.0
            else:
                iou_value = max(predicted_iou, last_box_iou)
                iou_contrib = IOU_WEIGHT_SCALE * iou_value if iou_value > 0 else 0.0

            weight = vote_contrib + iou_contrib
            if weight > 0.0:
                graph.add_edge(track_node, det_node, weight=weight)

    matching = nx.algorithms.matching.max_weight_matching(graph, maxcardinality=True)
    association: Dict[int, int] = {}
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()

    if association_logger:
        association_logger.info("Graph matching complete - found %d matches", len(matching))

    for u, v in matching:
        if u.startswith("t_"):
            track_node, det_node = u, v
        else:
            track_node, det_node = v, u
        track_id = int(track_node.split("_", 1)[1])
        det_id = int(det_node.split("_", 1)[1])

        # Get edge weight for logging
        edge_weight = graph.get_edge_data(track_node, det_node, {}).get('weight', 0.0)

        association[det_id] = track_id
        matched_tracks.add(track_id)
        matched_detections.add(det_id)

        if association_logger:
            association_logger.info("✅ ASSOCIATION: Detection %d → Track %d (weight=%.3f)", det_id, track_id, edge_weight)

    new_detections = [idx for idx in detection_ids if idx not in matched_detections]
    unmatched_tracks = [track_id for track_id in candidate_track_ids if track_id not in matched_tracks]

    if association_logger:
        association_logger.info("")
        association_logger.info("=== ASSOCIATION RESULTS ===")
        association_logger.info("Successful associations: %d", len(association))
        association_logger.info("New detections (no track): %d → %s", len(new_detections), new_detections)
        association_logger.info("Unmatched tracks: %d → %s", len(unmatched_tracks), unmatched_tracks)

        for det_id, track_id in association.items():
            association_logger.info("  Detection %d associated with Track %d", det_id, track_id)

        association_logger.info("")
        association_logger.info("Track association process completed")

    return association, new_detections, unmatched_tracks


# --- Track merging -------------------------------------------------------


def _estimate_translation(
    prev_points: Sequence[Tuple[float, float]],
    next_points: Sequence[Tuple[float, float]],
    matches: Sequence[Tuple[int, int]],
) -> Tuple[float, float]:
    if not matches:
        return 0.0, 0.0

    deltas: List[Tuple[float, float]] = []
    for prev_idx, next_idx in matches:
        if prev_idx >= len(prev_points) or next_idx >= len(next_points):
            continue
        px, py = prev_points[prev_idx]
        nx, ny = next_points[next_idx]
        deltas.append((nx - px, ny - py))

    if not deltas:
        return 0.0, 0.0

    arr = np.array(deltas, dtype=np.float32)
    dx = float(np.median(arr[:, 0]))
    dy = float(np.median(arr[:, 1]))
    return dx, dy


def _translation_tolerance(frame_shape: Tuple[int, int]) -> float:
    height = frame_shape[0] if frame_shape else 0
    tolerance = MERGE_TRANSLATION_TOLERANCE_RATIO * float(height)
    if tolerance < MERGE_TRANSLATION_TOLERANCE_MIN:
        return float(MERGE_TRANSLATION_TOLERANCE_MIN)
    tol = float(tolerance)
    logger.debug(
        "Translation tolerance for frame %sx%s set to %.2f px",
        frame_shape[1] if frame_shape else 0,
        frame_shape[0] if frame_shape else 0,
        tol,
    )
    return tol


def _filter_consistent_matches(
    prev_points: Sequence[Tuple[float, float]],
    next_points: Sequence[Tuple[float, float]],
    matches: Sequence[Tuple[int, int]],
    tolerance: float,
) -> List[Tuple[int, int]]:
    if not matches:
        return []

    vectors: List[Tuple[float, float]] = []
    valid_pairs: List[Tuple[int, int]] = []
    for prev_idx, next_idx in matches:
        if prev_idx >= len(prev_points) or next_idx >= len(next_points):
            continue
        px, py = prev_points[prev_idx]
        nx, ny = next_points[next_idx]
        vectors.append((nx - px, ny - py))
        valid_pairs.append((prev_idx, next_idx))

    if not vectors:
        return []

    vec_array = np.array(vectors, dtype=np.float32)
    med_dx, med_dy = np.median(vec_array, axis=0)

    filtered: List[Tuple[int, int]] = []
    removed = 0
    for (prev_idx, next_idx), (dx, dy) in zip(valid_pairs, vectors):
        delta = float(np.hypot(dx - med_dx, dy - med_dy))
        if delta <= tolerance:
            filtered.append((prev_idx, next_idx))
        else:
            removed += 1

    if removed:
        logger.debug(
            "Filtered %d inconsistent matches (tolerance=%.1f)",
            removed,
            tolerance,
        )

    return filtered


def _estimate_translation_ransac(
    prev_points: Sequence[Tuple[float, float]],
    next_points: Sequence[Tuple[float, float]],
    tolerance: float,
    min_inliers: int,
    weights: Optional[Sequence[float]] = None,
) -> Optional[Tuple[float, float, List[int]]]:
    if len(prev_points) < min_inliers or len(next_points) < min_inliers:
        return None

    if weights is None:
        weights = [1.0] * len(prev_points)
    if len(weights) != len(prev_points):
        raise ValueError("weights must match prev_points length")

    displacements: List[Tuple[int, float, float, float]] = []
    for idx, (prev_pt, next_pt) in enumerate(zip(prev_points, next_points)):
        dx = float(next_pt[0] - prev_pt[0])
        dy = float(next_pt[1] - prev_pt[1])
        displacements.append((idx, dx, dy, float(weights[idx])))

    if len(displacements) < min_inliers:
        return None

    best_inliers: List[int] = []
    best_weight = 0.0

    for _, dx, dy, _ in displacements:
        inliers: List[int] = []
        weight_sum = 0.0
        for cand_idx, cand_dx, cand_dy, cand_w in displacements:
            delta = float(np.hypot(cand_dx - dx, cand_dy - dy))
            if delta <= tolerance:
                inliers.append(cand_idx)
                weight_sum += cand_w
        if weight_sum > best_weight or (weight_sum == best_weight and len(inliers) > len(best_inliers)):
            best_weight = weight_sum
            best_inliers = inliers

    if len(best_inliers) < min_inliers or best_weight <= 0.0:
        return None

    inlier_dx = np.array([displacements[i][1] for i in best_inliers], dtype=np.float32)
    inlier_dy = np.array([displacements[i][2] for i in best_inliers], dtype=np.float32)
    inlier_w = np.array([displacements[i][3] for i in best_inliers], dtype=np.float32)

    weight_sum = float(np.sum(inlier_w))
    if weight_sum <= 0.0:
        final_dx = float(np.median(inlier_dx))
        final_dy = float(np.median(inlier_dy))
    else:
        final_dx = float(np.sum(inlier_dx * inlier_w) / weight_sum)
        final_dy = float(np.sum(inlier_dy * inlier_w) / weight_sum)

    logger.debug(
        "RANSAC translation consensus=%d (weighted=%.2f, dx=%.2f dy=%.2f, tol=%.1f)",
        len(best_inliers),
        best_weight,
        final_dx,
        final_dy,
        tolerance,
    )

    return final_dx, final_dy, best_inliers


def _attempt_bridge_step(
    frame_curr: int,
    frame_next: int,
    current_polygon: Sequence[Tuple[float, float]],
    prev_indices: Sequence[int],
    frame_keypoints: Dict[int, FrameKeypointData],
    matcher: cv2.FlannBasedMatcher,
    fallback_ratio: float,
) -> Tuple[Optional[BridgeStepResult], Optional[str], List[Tuple[float, float]], List[Tuple[float, float]], List[Tuple[Tuple[float, float], Tuple[float, float]]]]:
    data_curr = frame_keypoints.get(frame_curr)
    data_next = frame_keypoints.get(frame_next)
    if data_curr is None or data_next is None:
        reason = f"missing keypoint data for frame {frame_curr}->{frame_next}"
        return None, reason, [], [], []

    keypoints_curr = data_curr.keypoints
    descriptors_curr = data_curr.descriptors
    keypoints_next = data_next.keypoints
    descriptors_next = data_next.descriptors

    if (
        descriptors_curr is None
        or descriptors_next is None
        or len(keypoints_curr) == 0
        or len(keypoints_next) == 0
    ):
        reason = f"missing descriptors for frame {frame_curr}->{frame_next}"
        return None, reason, [], [], []

    frame_h, frame_w = data_curr.frame_shape
    polygon_pts = np.array(current_polygon, dtype=np.float32)
    cx = float(np.mean(polygon_pts[:, 0])) if polygon_pts.size else frame_w / 2.0
    cy = float(np.mean(polygon_pts[:, 1])) if polygon_pts.size else frame_h / 2.0
    half_w = float(BRIDGE_ROI_RATIO * frame_w * 0.5)
    half_h = float(BRIDGE_ROI_RATIO * frame_h * 0.5)
    roi_x0 = max(0.0, cx - half_w)
    roi_y0 = max(0.0, cy - half_h)
    roi_x1 = min(float(frame_w - 1), cx + half_w)
    roi_y1 = min(float(frame_h - 1), cy + half_h)

    roi_indices = [
        idx
        for idx, kp in enumerate(keypoints_curr)
        if roi_x0 <= kp.pt[0] <= roi_x1 and roi_y0 <= kp.pt[1] <= roi_y1
    ]

    indices_set: Set[int] = set(roi_indices)
    if prev_indices:
        indices_set.update(idx for idx in prev_indices if idx < len(keypoints_curr))

    if not indices_set:
        indices_set.update(
            assign_keypoints_to_polygons(
                keypoints_curr,
                [current_polygon],
                data_curr.frame_shape,
                fallback_margin_ratio=fallback_ratio,
            )[0]
        )

    indices_curr = sorted(indices_set)

    if not indices_curr:
        reason = f"no supporting keypoints in frame {frame_curr}"
        return None, reason, [], [], []

    descriptors_subset = descriptors_curr[indices_curr]
    if descriptors_subset.size == 0:
        reason = f"empty descriptor subset for frame {frame_curr}"
        return None, reason, [], [], []

    roi_next_indices = [
        idx
        for idx, kp in enumerate(keypoints_next)
        if roi_x0 <= kp.pt[0] <= roi_x1 and roi_y0 <= kp.pt[1] <= roi_y1
    ]
    if not roi_next_indices:
        roi_next_indices = list(range(len(keypoints_next)))

    descriptors_next_roi = descriptors_next[roi_next_indices]
    if descriptors_next_roi.size == 0:
        reason = f"empty descriptor subset for frame {frame_next}"
        return None, reason, [], [], []

    raw_matches = matcher.knnMatch(
        descriptors_subset,
        descriptors_next_roi,
        k=MATCH_CANDIDATE_K,
    )
    good_matches: List[cv2.DMatch] = []
    for candidates in raw_matches:
        if len(candidates) < 2:
            continue
        sorted_candidates = sorted(candidates, key=lambda m: m.distance)
        best = sorted_candidates[0]
        second = sorted_candidates[1]
        if best.distance >= SIFT_RATIO_TEST * second.distance:
            continue

        prev_idx_local = best.queryIdx
        if prev_idx_local >= len(indices_curr):
            continue
        prev_idx = indices_curr[prev_idx_local]
        if prev_idx >= len(keypoints_curr):
            continue
        prev_pt = keypoints_curr[prev_idx].pt
        prev_x = float(prev_pt[0])
        prev_y = float(prev_pt[1])

        max_descriptor_distance = best.distance * MATCH_DESCRIPTOR_EXPANSION
        selected = best
        min_spatial = math.inf

        for candidate in sorted_candidates:
            if candidate.distance > max_descriptor_distance:
                continue
            if candidate.trainIdx >= len(roi_next_indices):
                continue
            next_idx = roi_next_indices[candidate.trainIdx]
            if next_idx >= len(keypoints_next):
                continue
            next_pt = keypoints_next[next_idx].pt
            spatial_dist = math.hypot(prev_x - next_pt[0], prev_y - next_pt[1])
            if spatial_dist < min_spatial - 1e-6:
                selected = candidate
                min_spatial = spatial_dist
            elif (
                math.isclose(spatial_dist, min_spatial, rel_tol=1e-3, abs_tol=1e-3)
                and candidate.distance < selected.distance
            ):
                selected = candidate
                min_spatial = spatial_dist

        good_matches.append(selected)

    if good_matches:
        reverse_raw = matcher.knnMatch(
            descriptors_next_roi,
            descriptors_subset,
            k=MATCH_CANDIDATE_K,
        )
        reverse_best: Dict[int, int] = {}
        for idx_rev, candidates in enumerate(reverse_raw):
            if len(candidates) < 2:
                continue
            sorted_candidates = sorted(candidates, key=lambda m: m.distance)
            m_rev, n_rev = sorted_candidates[0], sorted_candidates[1]
            if m_rev.distance < SIFT_RATIO_TEST * n_rev.distance:
                reverse_best[idx_rev] = m_rev.trainIdx

        mutual_matches: List[cv2.DMatch] = []
        for match in good_matches:
            if reverse_best.get(match.trainIdx) == match.queryIdx:
                mutual_matches.append(match)
        good_matches = mutual_matches

    prev_points: List[Tuple[float, float]] = []
    next_points: List[Tuple[float, float]] = []
    next_indices_candidates: List[int] = []
    match_weights: List[float] = []
    for match in good_matches:
        query_idx = indices_curr[match.queryIdx]
        train_idx = roi_next_indices[match.trainIdx]
        if query_idx >= len(keypoints_curr) or train_idx >= len(keypoints_next):
            continue
        prev_pt = tuple(float(v) for v in keypoints_curr[query_idx].pt)
        next_pt = tuple(float(v) for v in keypoints_next[train_idx].pt)
        prev_points.append(prev_pt)
        next_points.append(next_pt)
        next_indices_candidates.append(train_idx)
        dist = math.hypot(prev_pt[0] - cx, prev_pt[1] - cy)
        weight = 1.0 / (dist + 1.0)
        if polygon_pts.size:
            inside = cv2.pointPolygonTest(polygon_pts, (prev_pt[0], prev_pt[1]), False)
            if inside >= 0:
                weight *= 1.5
        match_weights.append(weight)

    projections_all: List[Tuple[Tuple[float, float], Tuple[float, float]]] = list(
        zip(prev_points, next_points)
    )

    if len(good_matches) < KP_MATCH_MIN or len(prev_points) < KP_MATCH_MIN:
        reason = (
            f"matches < {KP_MATCH_MIN} between frames {frame_curr}->{frame_next} (good={len(prev_points)})"
        )
        return None, reason, prev_points, next_points, projections_all

    tolerance = _translation_tolerance(data_curr.frame_shape)
    max_delta = tolerance * 3.0
    filtered_prev: List[Tuple[float, float]] = []
    filtered_next: List[Tuple[float, float]] = []
    filtered_weights: List[float] = []
    filtered_indices: List[int] = []
    for prev_pt, next_pt, weight, idx in zip(
        prev_points, next_points, match_weights, next_indices_candidates
    ):
        delta = math.hypot(next_pt[0] - prev_pt[0], next_pt[1] - prev_pt[1])
        if delta <= max_delta:
            filtered_prev.append(prev_pt)
            filtered_next.append(next_pt)
            filtered_weights.append(weight)
            filtered_indices.append(idx)

    if len(filtered_prev) < KP_MATCH_MIN:
        reason = (
            f"post-filter matches < {KP_MATCH_MIN} between frames {frame_curr}->{frame_next}"
        )
        return None, reason, prev_points, next_points, projections_all

    prev_points = filtered_prev
    next_points = filtered_next
    match_weights = filtered_weights
    next_indices_candidates = filtered_indices

    ransac_result = _estimate_translation_ransac(
        prev_points,
        next_points,
        tolerance,
        KP_MATCH_MIN,
        match_weights,
    )

    if ransac_result is None:
        reason = (
            f"RANSAC consensus < {KP_MATCH_MIN} between frames {frame_curr}->{frame_next} (matches={len(prev_points)})"
        )
        return None, reason, prev_points, next_points, projections_all

    dx, dy, inlier_indices = ransac_result
    inlier_set = set(inlier_indices)
    prev_filtered = [prev_points[i] for i in inlier_indices]
    next_filtered = [next_points[i] for i in inlier_indices]
    next_indices_filtered = [next_indices_candidates[i] for i in inlier_indices]

    descriptor_rows = (
        descriptors_next[next_indices_filtered].copy()
        if descriptors_next is not None and next_indices_filtered
        else None
    )

    projected_good = [projections_all[i] for i in inlier_indices]
    projected_bad = [
        projections_all[i] for i in range(len(projections_all)) if i not in inlier_set
    ]

    inlier_weight_sum = float(sum(match_weights[i] for i in inlier_indices))

    result = BridgeStepResult(
        frame_curr=frame_curr,
        frame_next=frame_next,
        dx=dx,
        dy=dy,
        prev_filtered=prev_filtered,
        next_filtered=next_filtered,
        next_indices=next_indices_filtered,
        descriptor_rows=descriptor_rows,
        projected_good=projected_good,
        projected_bad=projected_bad,
        prev_points_all=prev_points,
        next_points_all=next_points,
        projections_all=projections_all,
        inlier_weight_sum=inlier_weight_sum,
    )

    return result, None, [], [], []


def _match_descriptors(
    matcher: cv2.FlannBasedMatcher,
    prev: Optional[np.ndarray],
    curr: Optional[np.ndarray],
) -> List[Tuple[int, int]]:
    if prev is None or curr is None or len(prev) == 0 or len(curr) == 0:
        return []
    if len(curr) < 2:
        return []
    matches = matcher.knnMatch(prev, curr, k=2)
    good: List[Tuple[int, int]] = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < SIFT_RATIO_TEST * n.distance:
            good.append((m.queryIdx, m.trainIdx))
    return good


def _gather_span_history(
    spans: Sequence[CrackTrackSpan],
    count: int,
    from_end: bool,
) -> Tuple[Optional[np.ndarray], List[Tuple[float, float]]]:
    if not spans:
        return None, []

    if count <= 0 or count >= len(spans):
        selected = list(spans)
    elif from_end:
        selected = list(spans[-count:])
    else:
        selected = list(spans[:count])

    descriptors: List[np.ndarray] = []
    points: List[Tuple[float, float]] = []
    for span in selected:
        if span.keypoint_descriptors is None or len(span.keypoint_descriptors) == 0:
            continue
        descriptors.append(span.keypoint_descriptors)
        points.extend((float(x), float(y)) for x, y in span.keypoint_points)

    if not descriptors:
        return None, []

    stacked = np.vstack(descriptors)
    return stacked, points


def _evaluate_track_merge(
    source: CrackTrack,
    target: CrackTrack,
    matcher: cv2.FlannBasedMatcher,
    frame_shape: Tuple[int, int],
) -> Optional[TrackMergeMetrics]:
    if not source.spans or not target.spans:
        return None

    last_span = source.last_span()
    first_span = target.spans[0]

    if last_span is None or first_span is None:
        return None
    if first_span.frame <= last_span.frame:
        return None

    prev_desc, prev_points = _gather_span_history(source.spans, MERGE_SOURCE_SPANS, True)
    next_desc, next_points = _gather_span_history(target.spans, MERGE_TARGET_SPANS, False)
    if prev_desc is None or next_desc is None:
        logger.debug(
            "Skip merge candidate %s->%s: missing descriptor history",
            source.crack_id,
            target.crack_id,
        )
        return None

    matches = _match_descriptors(matcher, prev_desc, next_desc)
    if not matches:
        logger.debug(
            "Skip merge candidate %s->%s: no descriptor matches",
            source.crack_id,
            target.crack_id,
        )
        return None

    tolerance = _translation_tolerance(frame_shape)
    matches = _filter_consistent_matches(
        prev_points,
        next_points,
        matches,
        tolerance,
    )
    if not matches:
        logger.debug(
            "Skip merge candidate %s->%s: matches inconsistent after filtering",
            source.crack_id,
            target.crack_id,
        )
        return None

    match_count = len(matches)
    match_ratio = match_count / max(1, len(prev_desc))
    if match_count < KP_MATCH_MIN or match_ratio < KP_MATCH_RATIO:
        logger.debug(
            "Skip merge candidate %s->%s: insufficient matches (count=%d, ratio=%.3f)",
            source.crack_id,
            target.crack_id,
            match_count,
            match_ratio,
        )
        return None

    dx, dy = _estimate_translation(prev_points, next_points, matches)
    predicted_bbox = (
        int(round(last_span.bbox[0] + dx)),
        int(round(last_span.bbox[1] + dy)),
        int(last_span.bbox[2]),
        int(last_span.bbox[3]),
    )

    predicted_iou = _bbox_iou(
        predicted_bbox,
        first_span.bbox,
        frame_shape,
        PERSPECTIVE_STRENGTH,
    )
    last_box_iou = _bbox_iou(
        last_span.bbox,
        first_span.bbox,
        frame_shape,
        PERSPECTIVE_STRENGTH,
    )
    iou_value = max(predicted_iou, last_box_iou)
    if iou_value < PREDICT_IOU_THRESH:
        logger.debug(
            "Skip merge candidate %s->%s: low IoU %.3f",
            source.crack_id,
            target.crack_id,
            iou_value,
        )
        return None

    vote_contrib = KEYPOINT_WEIGHT_SCALE * match_ratio + match_count
    iou_contrib = IOU_WEIGHT_SCALE * iou_value
    score = vote_contrib + iou_contrib

    logger.debug(
        "Merge candidate %s->%s accepted: matches=%d ratio=%.3f iou=%.3f score=%.2f",
        source.crack_id,
        target.crack_id,
        match_count,
        match_ratio,
        iou_value,
        score,
    )

    return TrackMergeMetrics(
        match_count=match_count,
        match_ratio=float(match_ratio),
        iou_value=float(iou_value),
        score=float(score),
        translation=(dx, dy),
    )


def infer_missing_span(
    track: CrackTrack,
    frame_index: int,
    frame_shape: Tuple[int, int],
    kp_matches: Sequence[Tuple[int, int]],
    current_keypoints: Sequence[cv2.KeyPoint],
    current_descriptors: Optional[np.ndarray],
) -> Optional[CrackTrackSpan]:
    last_span = track.last_span()
    if last_span is None:
        logger.debug("Skip inference for track %s: no last span", track.crack_id)
        return None

    if not kp_matches:
        logger.debug(
            "Skip inference for track %s frame %s: no keypoint matches",
            track.crack_id,
            frame_index,
        )
        return None

    index_lookup: Dict[int, int] = {
        idx: pos for pos, idx in enumerate(last_span.keypoint_indices)
    }
    if not index_lookup:
        logger.debug(
            "Skip inference for track %s frame %s: last span missing keypoint indices",
            track.crack_id,
            frame_index,
        )
        return None

    prev_points: List[Tuple[float, float]] = []
    next_points: List[Tuple[float, float]] = []
    next_indices: List[int] = []
    next_descriptors: List[Optional[np.ndarray]] = []
    local_matches: List[Tuple[int, int]] = []

    for prev_idx, curr_idx in kp_matches:
        pos = index_lookup.get(prev_idx)
        if pos is None or curr_idx >= len(current_keypoints):
            continue
        prev_points.append(last_span.keypoint_points[pos])
        pt = current_keypoints[curr_idx].pt
        next_points.append((float(pt[0]), float(pt[1])) )
        next_indices.append(int(curr_idx))
        if (
            current_descriptors is not None
            and curr_idx < len(current_descriptors)
        ):
            next_descriptors.append(current_descriptors[curr_idx])
        else:
            next_descriptors.append(None)
        local_idx = len(prev_points) - 1
        local_matches.append((local_idx, local_idx))

    if not prev_points:
        logger.debug(
            "Skip inference for track %s frame %s: no overlapping keypoints",
            track.crack_id,
            frame_index,
        )
        return None

    if len(local_matches) < KP_MATCH_MIN:
        logger.debug(
            "Skip inference for track %s frame %s: only %d raw matches",
            track.crack_id,
            frame_index,
            len(local_matches),
        )
        return None

    tolerance = _translation_tolerance(frame_shape)
    filtered_matches = _filter_consistent_matches(
        prev_points,
        next_points,
        local_matches,
        tolerance,
    )
    if len(filtered_matches) < KP_MATCH_MIN:
        logger.debug(
            "Skip inference for track %s frame %s: only %d matches after filtering",
            track.crack_id,
            frame_index,
            len(filtered_matches),
        )
        return None

    keep_indices = [pair[0] for pair in filtered_matches]
    prev_filtered = [prev_points[i] for i in keep_indices]
    next_filtered = [next_points[i] for i in keep_indices]
    next_indices_filtered = [next_indices[i] for i in keep_indices]

    if not prev_filtered or not next_filtered:
        logger.debug(
            "Skip inference for track %s frame %s: filtered keypoint sets empty",
            track.crack_id,
            frame_index,
        )
        return None

    translation_matches = [(i, i) for i in range(len(prev_filtered))]
    dx, dy = _estimate_translation(prev_filtered, next_filtered, translation_matches)

    predicted_polygon = [
        (float(x + dx), float(y + dy)) for x, y in last_span.polygon
    ]
    bbox = bbox_from_polygon(predicted_polygon)
    area = polygon_area(predicted_polygon)

    filtered_descriptor_rows: List[np.ndarray] = []
    for i in keep_indices:
        desc = next_descriptors[i]
        if desc is not None:
            filtered_descriptor_rows.append(desc)
    filtered_descriptors = (
        np.vstack(filtered_descriptor_rows)
        if filtered_descriptor_rows
        else None
    )

    span = CrackTrackSpan(
        frame=frame_index,
        polygon=predicted_polygon,
        confidence=max(0.0, last_span.confidence * 0.95),
        area=area,
        bbox=bbox,
        keypoint_indices=next_indices_filtered,
        keypoint_count=len(next_indices_filtered),
        keypoint_points=next_filtered,
        keypoint_descriptors=filtered_descriptors,
        score=0.0,
        confidence_value=0.0,
        size_value=0.0,
        edge_value=0.0,
        shape_value=0.0,
        inferred=True,
    )

    logger.debug(
        "Inferred span for track %s at frame %s using %d matches",
        track.crack_id,
        frame_index,
        span.keypoint_count,
    )

    return span


def merge_split_tracks(
    tracks: Dict[int, CrackTrack],
    frame_shape: Tuple[int, int],
    matcher: cv2.FlannBasedMatcher,
    frame_keypoints: Dict[int, FrameKeypointData],
    run_dir: Path,
    debug_dir: Optional[Path] = None,
) -> Dict[int, int]:
    """Merge tracks that likely describe the same crack across frame gaps.

    Returns mapping of merged_track_id -> surviving_track_id.
    """
    # Setup debug logging for gap bridging
    bridge_logger = None
    if debug_dir:
        bridge_logger = _setup_process_logger(debug_dir, "gap_bridging")
        bridge_logger.info("=== GAP BRIDGING PROCESS ===")
        bridge_logger.info("Input tracks: %d", len(tracks))
        if tracks:
            bridge_logger.info("Track IDs: %s", sorted(tracks.keys()))

            # Log track frame ranges
            for track_id, track in tracks.items():
                if track.spans:
                    first_frame = track.spans[0].frame
                    last_frame = track.spans[-1].frame
                    bridge_logger.info("Track %d: frames %d-%d (%d spans)",
                                     track_id, first_frame, last_frame, len(track.spans))
        bridge_logger.info("")

    merged_into: Dict[int, int] = {}
    if not tracks:
        if bridge_logger:
            bridge_logger.info("No tracks to process - returning empty")
        return merged_into

    changed = True
    while changed:
        changed = False
        sorted_ids = sorted(
            tracks.keys(),
            key=lambda tid: (
                tracks[tid].spans[0].frame if tracks[tid].spans else float("inf"),
                tid,
            ),
        )

        for source_id in sorted_ids:
            if source_id not in tracks:
                continue
            source_track = tracks[source_id]
            last_span = source_track.last_span()
            if last_span is None:
                continue

            logger.debug(
                "Evaluating merge options for track %s (last frame %s)",
                source_id,
                last_span.frame,
            )

            best_candidate: Optional[Tuple[int, TrackMergeMetrics]] = None
            best_bridge_spans: Optional[List[CrackTrackSpan]] = None

            for target_id in sorted_ids:
                if target_id == source_id or target_id not in tracks:
                    continue
                target_track = tracks[target_id]
                first_span = target_track.spans[0] if target_track.spans else None
                if first_span is None:
                    continue
                if first_span.frame <= last_span.frame:
                    continue

                target_first_span = target_track.spans[0] if target_track.spans else None
                if target_first_span is None:
                    continue
                gap_span = target_first_span.frame - last_span.frame - 1

                metrics = _evaluate_track_merge(source_track, target_track, matcher, frame_shape)
                if bridge_logger:
                    bridge_logger.info("Evaluating merge candidate: Track %d → Track %d (gap=%d frames)",
                                     source_id, target_id, gap_span)

                if metrics is None and gap_span <= 1:
                    if bridge_logger:
                        bridge_logger.info("❌ REJECTED: Track %d → Track %d (metrics evaluation failed, gap=%d)",
                                         source_id, target_id, gap_span)
                    logger.debug(
                        "Merge candidate %s->%s rejected during metric evaluation (gap=%s)",
                        source_id,
                        target_id,
                        gap_span,
                    )
                    continue

                bridge_spans, vis_steps, failure_reason, bridge_quality_metrics = _generate_bridge_spans(
                    source_track,
                    target_track,
                    tracks,
                    frame_keypoints,
                    matcher,
                )

                if metrics is None and bridge_spans is not None:
                    translation_dx = 0.0
                    translation_dy = 0.0
                    if bridge_spans:
                        translation_dx = bridge_spans[-1].polygon[0][0] - last_span.polygon[0][0]
                        translation_dy = bridge_spans[-1].polygon[0][1] - last_span.polygon[0][1]
                    logger.debug(
                        "Merge candidate %s->%s accepted via bridge despite metric failure (gap=%s)",
                        source_id,
                        target_id,
                        gap_span,
                    )

                    # Use actual bridge quality metrics instead of hardcoded zeros
                    if bridge_quality_metrics:
                        bridge_quality = bridge_quality_metrics.get("bridge_quality", 0.0)
                        geometric_consistency = bridge_quality_metrics.get("geometric_consistency", 0.0)
                        confidence_consistency = bridge_quality_metrics.get("confidence_consistency", 0.0)
                        span_count = bridge_quality_metrics.get("span_count", len(bridge_spans))
                    else:
                        bridge_quality = 0.0
                        geometric_consistency = 0.0
                        confidence_consistency = 0.0
                        span_count = len(bridge_spans)

                    metrics = TrackMergeMetrics(
                        match_count=span_count,
                        match_ratio=geometric_consistency,  # Use geometric consistency as "match ratio"
                        iou_value=confidence_consistency,   # Use confidence consistency as "overlap"
                        score=bridge_quality,              # Use bridge quality as overall score
                        translation=(translation_dx, translation_dy),
                    )

                _render_bridge_visuals(
                    run_dir,
                    source_id,
                    target_id,
                    vis_steps,
                    bridge_spans is not None,
                    failure_reason,
                )

                if bridge_spans is None:
                    if bridge_logger:
                        bridge_logger.info("❌ BRIDGE FAILED: Track %d → Track %d (%s)",
                                         source_id, target_id, failure_reason)
                    logger.debug(
                        "Bridge forecast failed for tracks %s->%s: %s",
                        source_id,
                        target_id,
                        failure_reason,
                    )
                    continue

                if bridge_logger:
                    bridge_logger.info("✅ BRIDGE SUCCESS: Track %d → Track %d (%d bridge spans)",
                                     source_id, target_id, len(bridge_spans))
                    bridge_logger.info("   Metrics: matches=%d, ratio=%.3f, iou=%.3f, score=%.2f",
                                     metrics.match_count, metrics.match_ratio, metrics.iou_value, metrics.score)

                logger.debug(
                    "Bridge forecast succeeded for tracks %s->%s (gap spans=%d)",
                    source_id,
                    target_id,
                    len(bridge_spans),
                )
                logger.debug(
                    "Candidate %s->%s metrics: matches=%d ratio=%.3f iou=%.3f score=%.2f",
                    source_id,
                    target_id,
                    metrics.match_count,
                    metrics.match_ratio,
                    metrics.iou_value,
                    metrics.score,
                )

                if best_candidate is None or metrics.score > best_candidate[1].score:
                    best_candidate = (target_id, metrics)
                    best_bridge_spans = bridge_spans

            if best_candidate is None:
                if bridge_logger:
                    bridge_logger.info("❌ NO CANDIDATES: Track %d has no viable merge candidates", source_id)
                logger.debug("No merge candidate selected for track %s", source_id)
                continue

            target_id, metrics = best_candidate
            if target_id not in tracks:
                continue

            target_track = tracks[target_id]
            if best_bridge_spans is None:
                if bridge_logger:
                    bridge_logger.info("❌ NO BRIDGE SPANS: Track %d → Track %d (bridge spans unavailable)",
                                     source_id, target_id)
                logger.debug(
                    "Bridge forecast unavailable for tracks %s and %s",
                    source_id,
                    target_id,
                )
                continue

            if bridge_logger:
                bridge_logger.info("🔄 EXECUTING MERGE: Track %d → Track %d", target_id, source_id)
                bridge_logger.info("   Final metrics: matches=%d, ratio=%.3f, iou=%.3f, score=%.2f",
                                 metrics.match_count, metrics.match_ratio, metrics.iou_value, metrics.score)

            for span in best_bridge_spans:
                source_track.add_span(span)
                if bridge_logger:
                    bridge_logger.info("   Bridge span added at frame %d", span.frame)
                logger.debug(
                    "Bridge span inserted for track %s at frame %s",
                    source_id,
                    span.frame,
                )

            for span in sorted(target_track.spans, key=lambda s: s.frame):
                source_track.add_span(span)
            source_track.active = target_track.active
            source_track.missed_frames = target_track.missed_frames

            merged_into[target_id] = source_id
            del tracks[target_id]
            changed = True

            if bridge_logger:
                bridge_logger.info("✅ MERGE COMPLETED: Track %d merged into Track %d", target_id, source_id)
                bridge_logger.info("   Track %d now has %d spans", source_id, len(source_track.spans))

            logger.info(
                "Merged track %s into %s | matches=%d ratio=%.3f iou=%.3f score=%.2f",
                target_id,
                source_id,
                metrics.match_count,
                metrics.match_ratio,
                metrics.iou_value,
                metrics.score,
            )
            break

    if bridge_logger:
        bridge_logger.info("")
        bridge_logger.info("=== GAP BRIDGING SUMMARY ===")
        bridge_logger.info("Total merges executed: %d", len(merged_into))
        bridge_logger.info("Final track count: %d", len(tracks))
        if merged_into:
            bridge_logger.info("Merge mapping:")
            for merged_id, surviving_id in merged_into.items():
                bridge_logger.info("  Track %d → Track %d", merged_id, surviving_id)
        bridge_logger.info("Gap bridging process completed")

    return merged_into


def _generate_bridge_spans(
    source_track: CrackTrack,
    target_track: CrackTrack,
    all_tracks: Dict[int, CrackTrack],
    frame_keypoints: Dict[int, FrameKeypointData],
    matcher: cv2.FlannBasedMatcher,
) -> Tuple[Optional[List[CrackTrackSpan]], List[BridgeVisualizationStep], Optional[str], Optional[Dict[str, float]]]:
    last_span = source_track.last_span()
    first_span = target_track.spans[0] if target_track.spans else None
    if last_span is None or first_span is None:
        return [], [], None, None

    start_frame = last_span.frame
    end_frame = first_span.frame
    gap_frames = end_frame - start_frame - 1
    if gap_frames <= 0:
        logger.debug(
            "Bridge forecast %s->%s skipped: tracks adjacent (frames %s and %s)",
            source_track.crack_id,
            target_track.crack_id,
            start_frame,
            end_frame,
        )
        step = BridgeVisualizationStep(
            frame=end_frame,
            predicted_polygon=[(float(x), float(y)) for x, y in first_span.polygon],
            actual_polygon=[(float(x), float(y)) for x, y in first_span.polygon],
            note="adjacent",
        )
        return [], [step], None, None

    total_steps = gap_frames + 1
    start_conf = float(last_span.confidence)
    end_conf = float(first_span.confidence)
    conf_step = (end_conf - start_conf) / float(total_steps)

    current_polygon = [(float(x), float(y)) for x, y in last_span.polygon]
    prev_indices = list(last_span.keypoint_indices)
    bridge_spans: List[CrackTrackSpan] = []
    vis_steps: List[BridgeVisualizationStep] = []

    logger.debug(
        "Bridge forecast %s->%s | start_frame=%s end_frame=%s gap_frames=%s",
        source_track.crack_id,
        target_track.crack_id,
        start_frame,
        end_frame,
        gap_frames,
    )

    fallback_ratio = (
        BRIDGE_LONG_GAP_MARGIN_RATIO if gap_frames > 1 else BRIDGE_SHORT_GAP_MARGIN_RATIO
    )

    expected_source = _expected_overlap_from_history(source_track, from_start=False)
    expected_target = _expected_overlap_from_history(target_track, from_start=True)
    expected_overlap: Optional[Tuple[float, float, float, float]] = None
    if expected_source and expected_target:
        expected_overlap = (
            (expected_source[0] + expected_target[0]) * 0.5,
            (expected_source[1] + expected_target[1]) * 0.5,
            (expected_source[2] + expected_target[2]) * 0.5,
            (expected_source[3] + expected_target[3]) * 0.5,
        )
    elif expected_source:
        expected_overlap = expected_source
    elif expected_target:
        expected_overlap = expected_target

    scale_cache: Dict[Tuple[int, int], float] = {}
    exclude_ids: Set[int] = {
        source_track.crack_id,
        target_track.crack_id,
    }

    def _get_scale_factor(frame_a: int, frame_b: int) -> float:
        key = (frame_a, frame_b)
        if key not in scale_cache:
            scale_cache[key] = _median_scale_factor(frame_a, frame_b, all_tracks, exclude_ids)
        return scale_cache[key]

    def _append_failure_step(
        frame_idx: int,
        polygon: Sequence[Tuple[float, float]],
        failure_note: str,
        prev_pts: Optional[Sequence[Tuple[float, float]]] = None,
        next_pts: Optional[Sequence[Tuple[float, float]]] = None,
        good_proj: Optional[
            Sequence[Tuple[Tuple[float, float], Tuple[float, float]]]
        ] = None,
        bad_proj: Optional[
            Sequence[Tuple[Tuple[float, float], Tuple[float, float]]]
        ] = None,
    ) -> None:
        vis_steps.append(
            BridgeVisualizationStep(
                frame=frame_idx,
                predicted_polygon=[(float(x), float(y)) for x, y in polygon]
                if polygon
                else [],
                note=f"failure: {failure_note}",
                prev_points=[(float(x), float(y)) for x, y in prev_pts]
                if prev_pts
                else [],
                next_points=[(float(x), float(y)) for x, y in next_pts]
                if next_pts
                else [],
                projected_good=[
                    (
                        (float(px), float(py)),
                        (float(nx), float(ny)),
                    )
                    for (px, py), (nx, ny) in good_proj
                ]
                if good_proj
                else [],
                projected_bad=[
                    (
                        (float(px), float(py)),
                        (float(nx), float(ny)),
                    )
                    for (px, py), (nx, ny) in bad_proj
                ]
                if bad_proj
                else [],
            )
        )

    steps_processed = 0
    frame_curr = start_frame

    while frame_curr < end_frame:
        data_curr = frame_keypoints.get(frame_curr)
        frame_shape_curr = data_curr.frame_shape if data_curr is not None else (0, 0)

        remaining = end_frame - frame_curr
        max_step = min(2, remaining)
        attempt_sizes = [1]
        if max_step > 1:
            attempt_sizes.append(max_step)

        selected: Optional[Tuple[int, BridgeStepResult]] = None
        failure_snapshot: Optional[Tuple[str, List[Tuple[float, float]], List[Tuple[float, float]], List[Tuple[Tuple[float, float], Tuple[float, float]]]]] = None

        for step_size in attempt_sizes:
            frame_next = frame_curr + step_size
            logger.debug(
                "Bridge %s->%s attempting step %d (frame %d -> %d)",
                source_track.crack_id,
                target_track.crack_id,
                step_size,
                frame_curr,
                frame_next,
            )
            result, reason, fail_prev, fail_next, fail_proj = _attempt_bridge_step(
                frame_curr,
                frame_next,
                current_polygon,
                prev_indices,
                frame_keypoints,
                matcher,
                fallback_ratio,
            )
            if result is not None:
                logger.debug(
                    "Bridge %s->%s accepted step %d (inliers=%d, weight=%.2f)",
                    source_track.crack_id,
                    target_track.crack_id,
                    step_size,
                    len(result.prev_filtered),
                    result.inlier_weight_sum,
                )
                selected = (step_size, result)
                break
            logger.debug(
                "Bridge %s->%s rejected step %d: %s",
                source_track.crack_id,
                target_track.crack_id,
                step_size,
                reason,
            )
            failure_snapshot = (reason, fail_prev, fail_next, fail_proj)

        if selected is None:
            if failure_snapshot is None:
                reason = "bridge step failure"
                fail_prev: List[Tuple[float, float]] = []
                fail_next: List[Tuple[float, float]] = []
                fail_proj: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
            else:
                reason, fail_prev, fail_next, fail_proj = failure_snapshot
            logger.debug(
                "Bridge %s->%s failure at frame %s: %s",
                source_track.crack_id,
                target_track.crack_id,
                frame_curr,
                reason,
            )
            _append_failure_step(frame_curr, current_polygon, reason, fail_prev, fail_next, bad_proj=fail_proj)
            return None, vis_steps, reason, None

        step_size, step_result = selected
        dx = step_result.dx
        dy = step_result.dy
        prev_filtered = step_result.prev_filtered
        next_filtered = step_result.next_filtered
        next_indices_filtered = step_result.next_indices
        descriptor_rows = step_result.descriptor_rows
        projected_good_final = step_result.projected_good
        projected_bad_final = step_result.projected_bad

        polygons_generated: List[List[Tuple[float, float]]] = []
        incremental_dx = dx / float(step_size)
        incremental_dy = dy / float(step_size)
        base_polygon = list(current_polygon)

        for sub in range(1, step_size + 1):
            ratio = sub / float(step_size)
            frame_target = frame_curr + sub
            polygon_sub = [
                (float(x + incremental_dx), float(y + incremental_dy))
                for x, y in base_polygon
            ]

            scale_area = _get_scale_factor(frame_curr + sub - 1, frame_target)
            scale_linear = math.sqrt(max(scale_area, 1e-6))
            if not math.isclose(scale_linear, 1.0, rel_tol=1e-3):
                polygon_sub = _scale_polygon_points(polygon_sub, scale_linear)

            polygons_generated.append(polygon_sub)
            base_polygon = list(polygon_sub)

            steps_processed += 1
            current_confidence = start_conf + conf_step * steps_processed

            prev_display = [tuple(map(float, pt)) for pt in prev_filtered] if prev_filtered else []

            if sub == step_size:
                next_display = [tuple(map(float, pt)) for pt in next_filtered]
                projected_good = projected_good_final
                projected_bad = projected_bad_final
                kp_indices = next_indices_filtered
                kp_points = next_display
                descriptors = descriptor_rows
            else:
                if prev_filtered and next_filtered:
                    next_display = [
                        (
                            float(prev_filtered[i][0] + (next_filtered[i][0] - prev_filtered[i][0]) * ratio),
                            float(prev_filtered[i][1] + (next_filtered[i][1] - prev_filtered[i][1]) * ratio),
                        )
                        for i in range(len(prev_filtered))
                    ]
                    projected_good = [
                        (
                            (float(prev_filtered[i][0]), float(prev_filtered[i][1])),
                            next_display[i],
                        )
                        for i in range(len(prev_filtered))
                    ]
                else:
                    next_display = []
                    projected_good = []

                projected_bad = []
                if step_result.projected_bad:
                    for prev_pt, next_pt in step_result.projected_bad:
                        interp = (
                            float(prev_pt[0] + (next_pt[0] - prev_pt[0]) * ratio),
                            float(prev_pt[1] + (next_pt[1] - prev_pt[1]) * ratio),
                        )
                        projected_bad.append((prev_pt, interp))

                kp_indices = []
                kp_points = next_display
                descriptors = None

                if next_display:
                    centroid = np.array(polygon_sub, dtype=np.float32)
                    if centroid.size:
                        center = (float(np.mean(centroid[:, 0])), float(np.mean(centroid[:, 1])))
                        if not math.isclose(scale_linear, 1.0, rel_tol=1e-3):
                            next_display = _scale_points_about_center(next_display, scale_linear, center)
                            projected_good = [
                                (
                                    (float(prev_filtered[i][0]), float(prev_filtered[i][1])),
                                    next_display[i],
                                )
                                for i in range(min(len(prev_filtered), len(next_display)))
                            ]
                        if projected_bad:
                            adjusted = []
                            for prev_pt, interp in projected_bad:
                                if not math.isclose(scale_linear, 1.0, rel_tol=1e-3):
                                    interp = _scale_points_about_center([interp], scale_linear, center)[0]
                                adjusted.append((prev_pt, interp))
                            projected_bad = adjusted
                    kp_points = next_display

            if frame_target < end_frame:
                data_target = frame_keypoints.get(frame_target)
                frame_shape_target = (
                    data_target.frame_shape if data_target is not None else frame_shape_curr
                )
                detection = build_crack_detection(
                    frame_target,
                    polygon_sub,
                    current_confidence,
                    kp_indices,
                    kp_points,
                    keypoint_descriptors=descriptors,
                )
                score, conf_val, size_val, edge_val, shape_val = compute_detection_score(
                    detection,
                    frame_shape_target,
                )
                span = CrackTrackSpan(
                    frame=frame_target,
                    polygon=detection.polygon,
                    confidence=detection.confidence,
                    area=detection.area,
                    bbox=detection.bbox,
                    keypoint_indices=kp_indices,
                    keypoint_count=len(kp_indices),
                    keypoint_points=detection.keypoint_points,
                    keypoint_descriptors=descriptors,
                    score=score,
                    confidence_value=conf_val,
                    size_value=size_val,
                    edge_value=edge_val,
                    shape_value=shape_val,
                    inferred=True,
                )
                bridge_spans.append(span)
                note = (
                    f"forecast {frame_curr}->{frame_target} (skip)"
                    if step_size > 1 and sub < step_size
                    else f"forecast {frame_curr}->{frame_target}"
                )
                vis_steps.append(
                    BridgeVisualizationStep(
                        frame=frame_target,
                        predicted_polygon=[(float(x), float(y)) for x, y in detection.polygon],
                        note=note,
                        prev_points=prev_display,
                        next_points=next_display,
                        projected_good=projected_good,
                        projected_bad=projected_bad,
                    )
                )
            else:
                poly_iou = _polygon_iou(polygon_sub, first_span.polygon)
                bbox_pred = _bbox_from_polygon(polygon_sub)
                bbox_actual = _bbox_from_polygon(first_span.polygon)
                bbox_iou, coverage_pred, coverage_actual = _bbox_overlap_stats(
                    bbox_pred, bbox_actual
                )
                coverage = max(coverage_pred, coverage_actual)
                combined_score = (
                    BRIDGE_POLY_WEIGHT * poly_iou
                    + BRIDGE_BBOX_WEIGHT * bbox_iou
                    + BRIDGE_COVERAGE_WEIGHT * coverage
                )
                threshold = PREDICT_IOU_THRESH
                if expected_overlap is not None:
                    exp_combined, _, _, exp_coverage = expected_overlap
                    threshold = max(
                        threshold * 0.5,
                        exp_combined - BRIDGE_EXPECTED_MARGIN,
                    )
                note_label = (
                    f"final_match {frame_curr}->{frame_target}"
                    if combined_score >= threshold
                    else f"final_mismatch {frame_curr}->{frame_target}"
                )
                vis_steps.append(
                    BridgeVisualizationStep(
                        frame=frame_target,
                        predicted_polygon=[(float(x), float(y)) for x, y in polygon_sub],
                        actual_polygon=[(float(x), float(y)) for x, y in first_span.polygon],
                        note=(
                            f"{note_label} score={combined_score:.3f} poly={poly_iou:.3f} "
                            f"bbox={bbox_iou:.3f} cov={coverage:.3f} thr={threshold:.3f}"
                        ),
                        prev_points=prev_display,
                        next_points=[tuple(map(float, pt)) for pt in next_filtered],
                        projected_good=projected_good_final,
                        projected_bad=projected_bad_final,
                    )
                )
                if combined_score < threshold:
                    reason = (
                        f"bridge overlap score {combined_score:.3f} (poly {poly_iou:.3f}, bbox {bbox_iou:.3f}) below threshold {threshold:.3f}"
                    )
                    logger.debug(
                        "Bridge %s->%s failure: %s",
                        source_track.crack_id,
                        target_track.crack_id,
                        reason,
                    )
                    return None, vis_steps, reason, None

        current_polygon = [
            (float(x), float(y)) for x, y in polygons_generated[-1]
        ]
        prev_indices = list(next_indices_filtered)
        frame_curr += step_size

    # Calculate basic quality metrics for logging
    if bridge_spans:
        # Motion consistency: how consistent the motion vector is
        start_pos = last_span.polygon[0] if last_span.polygon else (0, 0)
        end_pos = first_span.polygon[0] if first_span.polygon else (0, 0)
        expected_dx = (end_pos[0] - start_pos[0]) / (gap_frames + 1)
        expected_dy = (end_pos[1] - start_pos[1]) / (gap_frames + 1)

        # Calculate distance from source to target (geometric span)
        total_distance = ((end_pos[0] - start_pos[0]) ** 2 + (end_pos[1] - start_pos[1]) ** 2) ** 0.5
        geometric_consistency = min(1.0, 100.0 / max(1.0, total_distance))  # Closer tracks = higher score

        # Confidence consistency (how much confidence changes)
        conf_change = abs(end_conf - start_conf)
        confidence_consistency = max(0.0, 1.0 - conf_change)

        # Simple bridge quality score
        bridge_quality = (geometric_consistency + confidence_consistency) / 2.0

        quality_metrics = {
            "geometric_consistency": float(geometric_consistency),
            "confidence_consistency": float(confidence_consistency),
            "bridge_quality": float(bridge_quality),
            "span_count": len(bridge_spans),
            "gap_frames": gap_frames
        }
    else:
        quality_metrics = {
            "geometric_consistency": 0.0,
            "confidence_consistency": 0.0,
            "bridge_quality": 0.0,
            "span_count": 0,
            "gap_frames": gap_frames
        }

    logger.debug(
        "Bridge %s->%s completed successfully with %d inferred spans",
        source_track.crack_id,
        target_track.crack_id,
        len(bridge_spans),
    )
    return bridge_spans, vis_steps, None, quality_metrics


def _render_bridge_visuals(
    run_dir: Path,
    source_id: int,
    target_id: int,
    steps: Sequence[BridgeVisualizationStep],
    success: bool,
    reason: Optional[str],
) -> None:
    bridges_root = run_dir / "bridge_visuals"
    bridges_root.mkdir(parents=True, exist_ok=True)
    attempt_dir = bridges_root / f"{source_id:04d}_to_{target_id:04d}"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    summary_text = "SUCCESS" if success else "FAILED"
    if reason:
        summary_text = f"{summary_text}: {reason}"

    if not steps:
        note_path = attempt_dir / "summary.txt"
        note_path.write_text(summary_text)
        return

    for idx, step in enumerate(steps):
        frame_path = run_dir / f"frame_{step.frame:04d}.png"
        if not frame_path.exists():
            continue
        image = cv2.imread(str(frame_path))
        if image is None:
            continue

        if step.predicted_polygon:
            pts_pred = np.array(
                [[int(round(x)), int(round(y))] for x, y in step.predicted_polygon],
                dtype=np.int32,
            )
            cv2.polylines(image, [pts_pred], True, (0, 255, 255), 2, cv2.LINE_AA)

        if step.actual_polygon:
            pts_actual = np.array(
                [[int(round(x)), int(round(y))] for x, y in step.actual_polygon],
                dtype=np.int32,
            )
            cv2.polylines(image, [pts_actual], True, (0, 255, 0), 2, cv2.LINE_AA)

        header = f"{source_id}->{target_id} frame {step.frame}"
        note_text = step.note or ""
        cv2.putText(
            image,
            header,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            header,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if note_text:
            cv2.putText(
                image,
                note_text,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                note_text,
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        if step.prev_points:
            for px, py in step.prev_points:
                prev_pt = (int(round(px)), int(round(py)))
                cv2.circle(image, prev_pt, 4, (0, 128, 255), 1)

        if step.next_points:
            for nx, ny in step.next_points:
                next_pt = (int(round(nx)), int(round(ny)))
                cv2.circle(image, next_pt, 4, (255, 0, 255), -1)

        if step.projected_good:
            for (px, py), (nx, ny) in step.projected_good:
                prev_pt = (int(round(px)), int(round(py)))
                next_pt = (int(round(nx)), int(round(ny)))
                cv2.line(image, prev_pt, next_pt, (0, 200, 0), 2, cv2.LINE_AA)
                cv2.circle(image, next_pt, 4, (0, 255, 0), -1)

        if step.projected_bad:
            for (px, py), (nx, ny) in step.projected_bad:
                prev_pt = (int(round(px)), int(round(py)))
                next_pt = (int(round(nx)), int(round(ny)))
                cv2.line(image, prev_pt, next_pt, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.circle(image, next_pt, 4, (0, 0, 255), -1)

        if step.prev_points or step.next_points or step.projected_good or step.projected_bad:
            legend_y = 95
            legend_entries = [
                ("prev keypoint", (0, 128, 255)),
                ("next keypoint", (255, 0, 255)),
                ("projection ok", (0, 200, 0)),
                ("projection reject", (0, 0, 255)),
            ]
            for idx_legend, (label, color) in enumerate(legend_entries):
                y_pos = legend_y + idx_legend * 18
                cv2.putText(
                    image,
                    label,
                    (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    image,
                    label,
                    (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        cv2.putText(
            image,
            summary_text,
            (20, image.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            summary_text,
            (20, image.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        out_path = attempt_dir / f"step_{idx:02d}_frame_{step.frame:04d}.png"
        cv2.imwrite(str(out_path), image)


# --- Scoring --------------------------------------------------------------


def _polygon_iou(
    polygon_a: Sequence[Tuple[float, float]],
    polygon_b: Sequence[Tuple[float, float]],
) -> float:
    shape_a = Polygon(polygon_a)
    shape_b = Polygon(polygon_b)
    if shape_a.is_empty or shape_b.is_empty:
        return 0.0
    intersection = shape_a.intersection(shape_b).area
    if intersection <= 0:
        return 0.0
    union = shape_a.area + shape_b.area - intersection
    return float(intersection / union) if union > 0 else 0.0


EDGE_MARGIN_W = 0.2
SHAPE_WEIGHT = 0.05


def compactness_score(polygon: Sequence[Tuple[float, float]]) -> float:
    poly = Polygon(polygon)
    if poly.is_empty or poly.length <= 0:
        return 0.0
    area = poly.area
    perimeter = poly.length
    value = 4.0 * np.pi * area / (perimeter * perimeter)
    return float(max(0.0, min(1.0, value)))


def calculate_shape_similarity(
    polygon_a: Sequence[Tuple[float, float]],
    polygon_b: Sequence[Tuple[float, float]]
) -> float:
    """
    Calculate shape similarity between two polygons with shift and scale invariance.
    Returns a score between 0 and 1, where 1 is perfect similarity.
    Uses normalized shape descriptors that are translation and scale invariant.
    """
    try:
        poly_a = Polygon(polygon_a)
        poly_b = Polygon(polygon_b)

        if poly_a.is_empty or poly_b.is_empty:
            return 0.0

        # Calculate basic shape metrics
        area_a = poly_a.area
        area_b = poly_b.area
        perimeter_a = poly_a.length
        perimeter_b = poly_b.length

        if area_a <= 0 or area_b <= 0 or perimeter_a <= 0 or perimeter_b <= 0:
            return 0.0

        # 1. Aspect ratio similarity (scale invariant)
        bounds_a = poly_a.bounds  # (minx, miny, maxx, maxy)
        bounds_b = poly_b.bounds

        width_a = bounds_a[2] - bounds_a[0]
        height_a = bounds_a[3] - bounds_a[1]
        width_b = bounds_b[2] - bounds_b[0]
        height_b = bounds_b[3] - bounds_b[1]

        if width_a <= 0 or height_a <= 0 or width_b <= 0 or height_b <= 0:
            return 0.0

        aspect_a = width_a / height_a
        aspect_b = width_b / height_b
        aspect_similarity = min(aspect_a, aspect_b) / max(aspect_a, aspect_b)

        # 2. Compactness similarity (scale invariant)
        compactness_a = compactness_score(polygon_a)
        compactness_b = compactness_score(polygon_b)

        if compactness_a <= 0 or compactness_b <= 0:
            compactness_similarity = 0.0
        else:
            compactness_similarity = min(compactness_a, compactness_b) / max(compactness_a, compactness_b)

        # 3. Perimeter-to-area ratio similarity (scale invariant)
        # This captures boundary complexity
        pa_ratio_a = perimeter_a / math.sqrt(area_a)
        pa_ratio_b = perimeter_b / math.sqrt(area_b)
        pa_similarity = min(pa_ratio_a, pa_ratio_b) / max(pa_ratio_a, pa_ratio_b)

        # 4. Convex hull similarity (scale invariant)
        convex_a = poly_a.convex_hull
        convex_b = poly_b.convex_hull

        convex_area_a = convex_a.area
        convex_area_b = convex_b.area

        if convex_area_a <= 0 or convex_area_b <= 0:
            convexity_similarity = 0.0
        else:
            convexity_ratio_a = area_a / convex_area_a
            convexity_ratio_b = area_b / convex_area_b
            convexity_similarity = min(convexity_ratio_a, convexity_ratio_b) / max(convexity_ratio_a, convexity_ratio_b)

        # Combine metrics with weights
        # Prioritize aspect ratio and compactness as primary shape indicators
        shape_similarity = (
            0.4 * aspect_similarity +      # Most important: overall shape proportion
            0.3 * compactness_similarity + # Important: how "round" vs "elongated"
            0.2 * pa_similarity +          # Boundary complexity
            0.1 * convexity_similarity     # Convexity characteristics
        )

        return float(max(0.0, min(1.0, shape_similarity)))

    except Exception as e:
        logger.warning("Shape similarity calculation failed: %s", e)
        return 0.0


def edge_margin_score(bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, int]) -> float:
    height, width = frame_shape
    x, y, w, h = bbox
    margin = min(x, y, width - (x + w), height - (y + h))
    margin = max(0, margin)
    norm = min(height, width)
    if norm <= 0:
        return 0.0
    value = margin / norm
    return float(max(0.0, min(1.0, value)))


def compute_detection_score(
    detection: CrackDetection,
    frame_shape: Tuple[int, int],
    confidence_weight: float = 0.4,
    area_weight: float = 0.4,
    edge_weight: float = 0.2,
) -> Tuple[float, float, float, float]:
    height, width = frame_shape
    frame_area = float(height * width)
    area_norm = detection.area / frame_area if frame_area > 0 else 0.0
    edge_score = edge_margin_score(detection.bbox, (height, width))
    shape_score = compactness_score(detection.polygon)

    score = (
        confidence_weight * detection.confidence
        + area_weight * area_norm
        + edge_weight * edge_score
        + SHAPE_WEIGHT * shape_score
    )
    return (
        float(score),
        float(detection.confidence),
        float(area_norm),
        float(edge_score),
        float(shape_score),
    )


def select_best_frame(track: CrackTrack, frame_shape: Tuple[int, int]) -> Optional[CrackTrackSpan]:
    if not track.spans:
        return None
    candidates = [span for span in track.spans if not span.inferred]
    if not candidates:
        candidates = track.spans
    best_span = max(candidates, key=lambda span: span.score)
    for span in track.spans:
        span.is_best = span is best_span
    return best_span


# --- Utility --------------------------------------------------------------

def bbox_from_polygon(polygon: Sequence[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    return _bbox_from_polygon(polygon)


def polygon_area(polygon: Sequence[Tuple[float, float]]) -> float:
    poly = Polygon(polygon)
    return float(poly.area) if not poly.is_empty else 0.0


def build_crack_detection(
    frame_index: int,
    polygon: Sequence[Tuple[float, float]],
    confidence: float,
    keypoint_indices: Sequence[int],
    keypoint_points: Optional[Sequence[Tuple[float, float]]],
    keypoint_descriptors: Optional[np.ndarray] = None,
) -> CrackDetection:
    bbox = bbox_from_polygon(polygon)
    area = polygon_area(polygon)
    return CrackDetection(
        frame_index=frame_index,
        polygon=[(float(x), float(y)) for x, y in polygon],
        confidence=float(confidence),
        area=area,
        bbox=bbox,
        keypoint_indices=list(keypoint_indices),
        keypoint_points=[(float(x), float(y)) for x, y in keypoint_points] if keypoint_points else [],
        keypoint_descriptors=keypoint_descriptors.copy() if keypoint_descriptors is not None else None,
    )


# --- Final Deduplication System ------------------------------------------

ATOM_SIZE_RATIO_SMALL = 0.05  # 5% of frame size for small cracks
ATOM_SIZE_RATIO_LARGE = 0.15  # 15% of frame size for large cracks
SMALL_CRACK_THRESHOLD = 0.2  # 20% of frame size threshold
ATOM_MIN_SIZE_ABSOLUTE = 10  # Minimum atom size in pixels
ATOM_NEIGHBORS = 3
DEDUP_ANGLE_TOLERANCE = 24.0  # degrees (relaxed from 12.0 based on analysis)
DEDUP_DISTANCE_TOLERANCE = 0.35  # relative (relaxed from 0.2 based on analysis)
DEDUP_MATCH_THRESHOLD = 0.5  # minimum match score (relaxed from 0.7)
DEDUP_OVERLAP_THRESHOLD = 0.6  # bidirectional match threshold (relaxed from 0.8)
DEDUP_TEMPORAL_WINDOW = 10  # frames within which to compare tracks

# Multi-frame and positioning constants
DEDUP_POSITION_TOLERANCE_LOOSE = 200.0  # pixels, very loose positioning check
DEDUP_NEIGHBOR_FRAMES = 2  # number of neighbor frames to consider around best frame
DEDUP_LARGE_SIGNATURE_NEIGHBORS = 20  # larger signature size for robustness
DEDUP_POSITION_WEIGHT = 0.2  # weight for position consistency in final score


def _polygon_to_mask(polygon: Sequence[Tuple[float, float]], frame_shape: Tuple[int, int]) -> np.ndarray:
    height, width = frame_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    if len(polygon) < 3:
        return mask
    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _calculate_adaptive_atom_size(
    polygon: Sequence[Tuple[float, float]],
    frame_shape: Tuple[int, int]
) -> int:
    """Calculate adaptive atom size based on crack and frame dimensions."""
    if not polygon or len(polygon) < 3:
        height, width = frame_shape
        frame_size = min(height, width)
        return max(ATOM_MIN_SIZE_ABSOLUTE, int(frame_size * ATOM_SIZE_RATIO_SMALL))

    # Calculate crack bounding box
    xs = [pt[0] for pt in polygon]
    ys = [pt[1] for pt in polygon]
    crack_width = max(xs) - min(xs)
    crack_height = max(ys) - min(ys)
    crack_size = max(crack_width, crack_height)

    # Get frame reference size
    height, width = frame_shape
    frame_size = min(height, width)

    # Determine if crack is small or large relative to frame
    if crack_size < frame_size * SMALL_CRACK_THRESHOLD:
        # Small crack - use finer atoms for detail
        atom_ratio = ATOM_SIZE_RATIO_SMALL
    else:
        # Large crack - use coarser atoms for efficiency
        atom_ratio = ATOM_SIZE_RATIO_LARGE

    # Calculate final atom size with minimum floor
    atom_size = max(ATOM_MIN_SIZE_ABSOLUTE, int(frame_size * atom_ratio))

    return atom_size


def split_crack_into_atoms(
    polygon: Sequence[Tuple[float, float]],
    frame_shape: Tuple[int, int],
    track_id: int
) -> List[CrackAtom]:
    if not polygon or len(polygon) < 3:
        return []

    crack_mask = _polygon_to_mask(polygon, frame_shape)
    if not np.any(crack_mask):
        return []

    # Calculate adaptive atom size based on crack and frame dimensions
    grid_size = _calculate_adaptive_atom_size(polygon, frame_shape)
    min_atom_size = max(ATOM_MIN_SIZE_ABSOLUTE, grid_size // 2)  # Minimum size for component filtering

    atoms: List[CrackAtom] = []
    height, width = frame_shape

    # Generate grid cells for atomization
    for y in range(0, height, grid_size):
        for x in range(0, width, grid_size):
            x1 = min(x + grid_size, width)
            y1 = min(y + grid_size, height)

            # Extract cell mask
            cell_mask = crack_mask[y:y1, x:x1].copy()
            if not np.any(cell_mask):
                continue

            # Check if cell meets minimum size requirements
            cell_h, cell_w = cell_mask.shape
            if cell_h < min_atom_size or cell_w < min_atom_size:
                continue

            # Find connected components in this cell
            num_labels, labels = cv2.connectedComponents(cell_mask)

            for label in range(1, num_labels):
                component_mask = (labels == label).astype(np.uint8)
                area = float(np.sum(component_mask))
                if area < min_atom_size:
                    continue

                # Create full-frame mask for this atom
                full_mask = np.zeros(frame_shape, dtype=np.uint8)
                full_mask[y:y1, x:x1] = component_mask

                # Calculate centroid
                moments = cv2.moments(component_mask)
                if moments["m00"] == 0:
                    continue

                cx = moments["m10"] / moments["m00"] + x
                cy = moments["m01"] / moments["m00"] + y

                # Calculate bounding box in full frame coordinates
                contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue

                contour = max(contours, key=cv2.contourArea)
                bx, by, bw, bh = cv2.boundingRect(contour)
                bbox = (bx + x, by + y, bw, bh)

                atom = CrackAtom(
                    mask=full_mask,
                    centroid=(float(cx), float(cy)),
                    area=area,
                    bbox=bbox,
                    parent_track_id=track_id,
                    atom_index=len(atoms)
                )
                atoms.append(atom)

    return atoms


def build_atom_signature(
    atoms: List[CrackAtom],
    atom_index: int,
    k_neighbors: int = ATOM_NEIGHBORS
) -> Optional[AtomSignature]:
    if atom_index >= len(atoms) or not atoms:
        return None

    target_atom = atoms[atom_index]
    target_centroid = target_atom.centroid

    # Calculate angles and distances to all other atoms
    neighbor_data: List[Tuple[float, float, int]] = []  # (angle, distance, index)
    for i, atom in enumerate(atoms):
        if i == atom_index:
            continue
        other_centroid = atom.centroid
        dx = other_centroid[0] - target_centroid[0]
        dy = other_centroid[1] - target_centroid[1]

        dist = math.hypot(dx, dy)
        if dist < 1e-6:  # Skip atoms at same location
            continue

        angle = math.degrees(math.atan2(dy, dx))
        # Normalize angle to [0, 360)
        if angle < 0:
            angle += 360.0
        neighbor_data.append((angle, dist, i))

    if len(neighbor_data) < k_neighbors:
        # If we don't have enough neighbors, use what we have
        k_neighbors = len(neighbor_data)

    if k_neighbors == 0:
        return None

    # Sort by angle first (canonical ordering), then by distance for stability
    neighbor_data.sort(key=lambda x: (x[0], x[1]))

    # Take k neighbors using angular distribution to avoid clustering
    if len(neighbor_data) <= k_neighbors:
        selected_neighbors = neighbor_data
    else:
        # Distribute selection across angular space
        selected_neighbors = []
        angle_step = 360.0 / k_neighbors

        for i in range(k_neighbors):
            target_angle = i * angle_step
            # Find closest neighbor to this target angle
            best_idx = 0
            best_diff = float('inf')

            for j, (angle, dist, idx) in enumerate(neighbor_data):
                # Handle angle wraparound
                diff1 = abs(angle - target_angle)
                diff2 = abs(angle - target_angle + 360)
                diff3 = abs(angle - target_angle - 360)
                angle_diff = min(diff1, diff2, diff3)

                # Prefer closer angles, break ties with distance
                if angle_diff < best_diff or (abs(angle_diff - best_diff) < 1e-6 and dist < neighbor_data[best_idx][1]):
                    best_diff = angle_diff
                    best_idx = j

            if best_idx < len(neighbor_data):
                selected_neighbors.append(neighbor_data[best_idx])
                # Remove selected to avoid duplicates
                neighbor_data.pop(best_idx)

    # Sort selected neighbors by angle for consistent ordering
    selected_neighbors.sort(key=lambda x: x[0])

    # Extract final angles and distances
    angles: List[float] = []
    distances: List[float] = []

    for angle, dist, _ in selected_neighbors:
        angles.append(angle)
        distances.append(dist)

    # Normalize distances by median
    if distances:
        median_dist = sorted(distances)[len(distances) // 2]
        if median_dist > 0:
            normalized_distances = [d / median_dist for d in distances]
        else:
            normalized_distances = distances.copy()
    else:
        normalized_distances = []

    # Calculate area ratio
    total_area = sum(atom.area for atom in atoms)
    area_ratio = target_atom.area / total_area if total_area > 0 else 0.0

    atom_id = f"{target_atom.parent_track_id}:{atom_index}"

    return AtomSignature(
        atom_id=atom_id,
        centroid=target_centroid,
        neighbor_angles=angles,
        neighbor_distances=normalized_distances,
        area_ratio=area_ratio
    )


def build_multi_frame_signature(
    track: CrackTrack,
    frame_shape: Tuple[int, int],
    frame_span_map: Dict[int, List[Tuple[int, object]]],
    k_neighbors: int = DEDUP_LARGE_SIGNATURE_NEIGHBORS
) -> List[AtomSignature]:
    """
    Build signatures using multiple frames from a track for robustness.

    Returns list of signatures from different atoms across multiple frames.
    """
    best_span = select_best_frame(track, frame_shape)
    if not best_span:
        return []

    best_frame = best_span.frame
    neighbor_frames = _get_neighbor_frames(track, best_frame)

    all_signatures = []
    frame_weights = {}

    # Calculate frame weights (best frame gets highest weight)
    for frame_idx in neighbor_frames:
        if frame_idx == best_frame:
            frame_weights[frame_idx] = 1.0
        else:
            # Weight based on distance from best frame
            distance = abs(frame_idx - best_frame)
            frame_weights[frame_idx] = max(0.3, 1.0 - distance * 0.2)

    logger.debug(
        "Building multi-frame signature for track %d: frames %s (weights: %s)",
        track.crack_id, neighbor_frames, frame_weights
    )

    # Generate signatures for each frame
    for frame_idx in neighbor_frames:
        # Find the span for this frame
        frame_span = None
        for span in track.spans:
            if span.frame == frame_idx:
                frame_span = span
                break

        if not frame_span or not frame_span.polygon:
            continue

        # Generate frame-context atoms
        target_atoms, context_atoms = _generate_frame_context_atoms(
            track.crack_id, frame_span.polygon, frame_idx, frame_shape, frame_span_map
        )

        # Build signatures for target atoms in this frame
        for atom_idx in range(len(target_atoms)):
            signature = build_context_aware_signature(
                target_atoms, context_atoms, atom_idx, k_neighbors
            )
            if signature:
                # Add frame weight information to signature ID and set frame index
                signature.atom_id = f"{signature.atom_id}_f{frame_idx}_w{frame_weights[frame_idx]:.2f}"
                signature.frame_index = frame_idx
                all_signatures.append(signature)

    logger.debug(
        "Generated %d signatures across %d frames for track %d",
        len(all_signatures), len(neighbor_frames), track.crack_id
    )

    return all_signatures


def build_context_aware_signature(
    target_atoms: List[CrackAtom],
    context_atoms: List[CrackAtom],
    atom_index: int,
    k_neighbors: int = DEDUP_LARGE_SIGNATURE_NEIGHBORS
) -> Optional[AtomSignature]:
    """
    Build signature for target atom considering both target atoms and context atoms.

    This creates signatures that capture the spatial relationship of the target crack
    to ALL other cracks visible in the same frame.
    """
    if atom_index >= len(target_atoms) or not target_atoms:
        return None

    target_atom = target_atoms[atom_index]
    target_centroid = target_atom.centroid

    # Combine all atoms for relationship calculation
    all_atoms = target_atoms + context_atoms

    # Calculate angles and distances to all other atoms (both target and context)
    neighbor_data: List[Tuple[float, float, int, bool]] = []  # (angle, distance, index, is_context)

    for i, atom in enumerate(all_atoms):
        # Skip the target atom itself
        if i == atom_index and i < len(target_atoms):
            continue

        other_centroid = atom.centroid
        dx = other_centroid[0] - target_centroid[0]
        dy = other_centroid[1] - target_centroid[1]

        dist = math.hypot(dx, dy)
        if dist < 1e-6:  # Skip atoms at same location
            continue

        angle = math.degrees(math.atan2(dy, dx))
        # Normalize angle to [0, 360)
        if angle < 0:
            angle += 360.0

        # Mark whether this is a context atom
        is_context = i >= len(target_atoms)
        neighbor_data.append((angle, dist, i, is_context))

    if not neighbor_data:
        return None

    # Use angular distribution for stable neighbor selection
    selected_neighbors: List[Tuple[float, float, int, bool]] = []

    if len(neighbor_data) <= k_neighbors:
        selected_neighbors = neighbor_data
    else:
        # Distribute k neighbors across angular space
        angle_step = 360.0 / k_neighbors
        for i in range(k_neighbors):
            target_angle = i * angle_step

            # Find neighbor closest to this target angle
            best_idx = -1
            best_diff = float('inf')

            for j, (angle, dist, _, _) in enumerate(neighbor_data):
                # Calculate angular difference (accounting for wraparound)
                diff1 = abs(angle - target_angle)
                diff2 = abs(angle - target_angle + 360)
                diff3 = abs(angle - target_angle - 360)
                angle_diff = min(diff1, diff2, diff3)

                # Prefer closer angles, break ties with distance
                if angle_diff < best_diff or (abs(angle_diff - best_diff) < 1e-6 and dist < neighbor_data[best_idx][1]):
                    best_diff = angle_diff
                    best_idx = j

            if best_idx < len(neighbor_data):
                selected_neighbors.append(neighbor_data[best_idx])
                # Remove selected to avoid duplicates
                neighbor_data.pop(best_idx)

    # Sort selected neighbors by angle for consistent ordering
    selected_neighbors.sort(key=lambda x: x[0])

    # Extract final angles and distances
    angles: List[float] = []
    distances: List[float] = []

    for angle, dist, _, _ in selected_neighbors:
        angles.append(angle)
        distances.append(dist)

    # Normalize distances by median
    if distances:
        median_dist = sorted(distances)[len(distances) // 2]
        if median_dist > 0:
            normalized_distances = [d / median_dist for d in distances]
        else:
            normalized_distances = distances.copy()
    else:
        normalized_distances = []

    # Calculate area ratio relative to ALL atoms (target + context)
    total_area = sum(atom.area for atom in all_atoms)
    area_ratio = target_atom.area / total_area if total_area > 0 else 0.0

    atom_id = f"{target_atom.parent_track_id}:{atom_index}"
    logger.debug(
        "Built context-aware signature for atom %s with %d neighbors (area_ratio=%.3f)",
        atom_id, len(angles), area_ratio
    )
    # Extract neighbor visualization data
    neighbor_centroids = []
    neighbor_types = []
    neighbor_track_ids = []

    for angle, dist, atom_idx, is_context in selected_neighbors:
        if is_context:
            # Context atom (from different track)
            context_idx = atom_idx - len(target_atoms)
            neighbor_centroids.append(context_atoms[context_idx].centroid)
            neighbor_types.append(True)  # True = context atom
            neighbor_track_ids.append(context_atoms[context_idx].parent_track_id)
        else:
            # Target atom (from same track)
            neighbor_centroids.append(target_atoms[atom_idx].centroid)
            neighbor_types.append(False)  # False = target atom
            neighbor_track_ids.append(target_atoms[atom_idx].parent_track_id)

    signature = AtomSignature(
        atom_id=atom_id,
        centroid=target_centroid,
        neighbor_angles=angles,
        neighbor_distances=normalized_distances,
        area_ratio=area_ratio,
        neighbor_centroids=neighbor_centroids,
        neighbor_types=neighbor_types,
        neighbor_track_ids=neighbor_track_ids,
        target_atom_index=atom_index,
        all_target_atoms=target_atoms.copy(),
        all_context_atoms=context_atoms.copy()
    )
    
    logger.debug(signature)
    return signature


def calculate_position_consistency(
    centroid_a: Tuple[float, float],
    centroid_b: Tuple[float, float],
    max_distance: float = DEDUP_POSITION_TOLERANCE_LOOSE,
    frame_gap: int = 1,
    frame_shape: Tuple[int, int] = (400, 400)
) -> Tuple[float, float]:
    """
    Calculate position consistency score between two centroids with frame-aware tolerances.

    Args:
        centroid_a, centroid_b: Centroids to compare
        max_distance: Base max distance tolerance
        frame_gap: Number of frames between signatures
        frame_shape: (height, width) of frame for relative scaling

    Returns:
        (score, distance): score is 1.0 for identical positions,
                          decreasing to 0.0 at adjusted max_distance
    """
    dx = centroid_a[0] - centroid_b[0]
    dy = centroid_a[1] - centroid_b[1]
    distance = math.hypot(dx, dy)

    # Frame-aware tolerance: relax by frame gap and scale by frame size
    frame_diag = math.hypot(frame_shape[1], frame_shape[0])  # frame diagonal
    gap_multiplier = 1.0 + (frame_gap - 1) * 0.2  # 20% more tolerance per frame gap
    frame_scale = frame_diag / 566.0  # normalize to ~400x400 baseline (566 = sqrt(400^2 + 400^2))

    adjusted_max_distance = max_distance * gap_multiplier * frame_scale

    # Linear decay from 1.0 to 0.0 over adjusted_max_distance
    if distance >= adjusted_max_distance:
        score = 0.0
    else:
        score = 1.0 - (distance / adjusted_max_distance)

    return score, distance


def calculate_closest_point_distances(
    sig_a: AtomSignature,
    sig_b: AtomSignature,
    debug: bool = False,
    debug_file_logger: logging.Logger = None,
    frame_gap: int = 1,
    frame_shape: Tuple[int, int] = (400, 400)
) -> Tuple[float, float, float]:
    """
    Calculate closest point distance scoring between signatures.

    This computes:
    1. Target-to-target distance (centroid proximity)
    2. Context-to-context distances (how well context atoms align)
    3. Combined spatial coherence score

    Returns:
        (target_distance_score, context_coherence_score, combined_score)
    """
    # Target-to-target distance score
    target_dist = math.hypot(
        sig_a.centroid[0] - sig_b.centroid[0],
        sig_a.centroid[1] - sig_b.centroid[1]
    )

    # Frame-aware tolerance for target distance
    frame_diag = math.hypot(frame_shape[1], frame_shape[0])  # frame diagonal
    gap_multiplier = 1.0 + (frame_gap - 1) * 0.2  # 20% more tolerance per frame gap
    frame_scale = frame_diag / 566.0  # normalize to ~400x400 baseline

    # Base max distance (softer than position tolerance)
    base_max_distance = 300.0  # pixels
    max_reasonable_distance = base_max_distance * gap_multiplier * frame_scale
    target_distance_score = max(0.0, 1.0 - (target_dist / max_reasonable_distance))

    if debug:
        debug_msg = "  🎯 Target distance calculation:"
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        debug_msg = "    Centroid A: (%.1f, %.1f), Centroid B: (%.1f, %.1f)" % (
            sig_a.centroid[0], sig_a.centroid[1], sig_b.centroid[0], sig_b.centroid[1])
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        debug_msg = "    Target distance: %.1fpx, max: %.1fpx (gap×%.1f, scale×%.2f), score: %.3f" % (
            target_dist, max_reasonable_distance, gap_multiplier, frame_scale, target_distance_score)
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

    # Context coherence: find closest pairs between context atoms
    context_coherence_score = 0.0

    if debug:
        debug_msg = "  🔗 Context coherence calculation:"
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        atoms_a_str = "None" if not sig_a.all_context_atoms else f"{len(sig_a.all_context_atoms)} atoms"
        debug_msg = "    Context atoms A: %s" % atoms_a_str
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        atoms_b_str = "None" if not sig_b.all_context_atoms else f"{len(sig_b.all_context_atoms)} atoms"
        debug_msg = "    Context atoms B: %s" % atoms_b_str
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

    if (sig_a.all_context_atoms and sig_b.all_context_atoms and
        len(sig_a.all_context_atoms) > 0 and len(sig_b.all_context_atoms) > 0):

        total_distances = []

        if debug:
            debug_msg = "    Finding closest pairs between context atoms..."
            logger.debug(debug_msg)
            if debug_file_logger: debug_file_logger.debug(debug_msg)

        # For each context atom in A, find closest in B
        for i, atom_a in enumerate(sig_a.all_context_atoms):
            min_dist = float('inf')
            closest_atom_b = None
            for j, atom_b in enumerate(sig_b.all_context_atoms):
                dist = math.hypot(
                    atom_a.centroid[0] - atom_b.centroid[0],
                    atom_a.centroid[1] - atom_b.centroid[1]
                )
                if dist < min_dist:
                    min_dist = dist
                    closest_atom_b = j

            if min_dist != float('inf'):
                total_distances.append(min_dist)
                if debug:
                    debug_msg = "      A[%d] (%.1f,%.1f) -> B[%d] dist=%.1fpx" % (
                        i, atom_a.centroid[0], atom_a.centroid[1], closest_atom_b, min_dist)
                    logger.debug(debug_msg)
                    if debug_file_logger: debug_file_logger.debug(debug_msg)

        # For each context atom in B, find closest in A (bidirectional)
        for i, atom_b in enumerate(sig_b.all_context_atoms):
            min_dist = float('inf')
            closest_atom_a = None
            for j, atom_a in enumerate(sig_a.all_context_atoms):
                dist = math.hypot(
                    atom_a.centroid[0] - atom_b.centroid[0],
                    atom_a.centroid[1] - atom_b.centroid[1]
                )
                if dist < min_dist:
                    min_dist = dist
                    closest_atom_a = j

            if min_dist != float('inf'):
                total_distances.append(min_dist)
                if debug:
                    debug_msg = "      B[%d] (%.1f,%.1f) -> A[%d] dist=%.1fpx" % (
                        i, atom_b.centroid[0], atom_b.centroid[1], closest_atom_a, min_dist)
                    logger.debug(debug_msg)
                    if debug_file_logger: debug_file_logger.debug(debug_msg)

        if total_distances:
            avg_context_distance = sum(total_distances) / len(total_distances)
            # Frame-aware tolerance for context distance
            base_max_context_distance = 250.0  # pixels
            max_context_distance = base_max_context_distance * gap_multiplier * frame_scale
            context_coherence_score = max(0.0, 1.0 - (avg_context_distance / max_context_distance))

            if debug:
                debug_msg = "    📊 Context results: %d distances, avg=%.1fpx, max=%.1fpx, score=%.3f" % (
                    len(total_distances), avg_context_distance, max_context_distance, context_coherence_score)
                logger.debug(debug_msg)
                if debug_file_logger: debug_file_logger.debug(debug_msg)
        else:
            if debug:
                debug_msg = "    ❌ No valid distances found"
                logger.debug(debug_msg)
                if debug_file_logger: debug_file_logger.debug(debug_msg)
    else:
        if debug:
            has_a = sig_a.all_context_atoms and len(sig_a.all_context_atoms) > 0
            has_b = sig_b.all_context_atoms and len(sig_b.all_context_atoms) > 0
            debug_msg = "    ❌ Missing context atoms: A=%s, B=%s" % (has_a, has_b)
            logger.debug(debug_msg)
            if debug_file_logger: debug_file_logger.debug(debug_msg)

    # Combined score: weighted combination
    combined_score = target_distance_score * 0.4 + context_coherence_score * 0.6

    if debug:
        debug_msg = "  📋 Final spatial coherence scores:"
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        debug_msg = "    Target distance score: %.3f" % target_distance_score
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        debug_msg = "    Context coherence score: %.3f" % context_coherence_score
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

        debug_msg = "    Combined score: %.3f (%.1f%% target + %.1f%% context)" % (
            combined_score, 40.0, 60.0)
        logger.debug(debug_msg)
        if debug_file_logger: debug_file_logger.debug(debug_msg)

    return target_distance_score, context_coherence_score, combined_score


def match_atom_signatures(
    sig_a: AtomSignature,
    sig_b: AtomSignature,
    angle_tolerance: float = DEDUP_ANGLE_TOLERANCE,
    distance_tolerance: float = DEDUP_DISTANCE_TOLERANCE,
    verbose: bool = False
) -> float:
    # Handle different signature lengths gracefully
    if not sig_a.neighbor_angles or not sig_b.neighbor_angles:
        if verbose:
            logger.info("❌ Signature match failed: Empty neighbor data (A=%d, B=%d)",
                       len(sig_a.neighbor_angles) if sig_a.neighbor_angles else 0,
                       len(sig_b.neighbor_angles) if sig_b.neighbor_angles else 0)
        return 0.0

    # Use minimum length for comparison to handle partial occlusion
    min_neighbors = min(len(sig_a.neighbor_angles), len(sig_b.neighbor_angles))
    if min_neighbors == 0:
        if verbose:
            logger.info("❌ Signature match failed: No neighbors to compare")
        return 0.0

    # For each neighbor in the shorter signature, find the best match in the longer one
    shorter_sig = sig_a if len(sig_a.neighbor_angles) <= len(sig_b.neighbor_angles) else sig_b
    longer_sig = sig_b if len(sig_a.neighbor_angles) <= len(sig_b.neighbor_angles) else sig_a

    if verbose:
        logger.info("🔍 Comparing signatures: A=%s B=%s (using shorter=%d, longer=%d)",
                   sig_a.atom_id, sig_b.atom_id, len(shorter_sig.neighbor_angles), len(longer_sig.neighbor_angles))

    total_match_score = 0.0
    used_indices: Set[int] = set()
    neighbor_results = []  # Track detailed results for verbose logging

    # Match each neighbor in shorter signature to best available in longer signature
    for i in range(len(shorter_sig.neighbor_angles)):
        angle_short = shorter_sig.neighbor_angles[i]
        dist_short = shorter_sig.neighbor_distances[i]

        best_match_score = 0.0
        best_match_idx = -1
        best_angle_diff = float('inf')
        best_dist_diff = float('inf')
        all_candidates = []  # For verbose logging

        for j in range(len(longer_sig.neighbor_angles)):
            if j in used_indices:
                continue

            angle_long = longer_sig.neighbor_angles[j]
            dist_long = longer_sig.neighbor_distances[j]

            # Calculate angle difference (handle wraparound)
            angle_diff = abs(angle_short - angle_long)
            if angle_diff > 180:
                angle_diff = 360 - angle_diff

            # Calculate distance difference
            max_dist = max(dist_short, dist_long, 1e-6)
            dist_diff = abs(dist_short - dist_long) / max_dist

            # Calculate scores regardless of tolerance for logging
            angle_score = 1.0 - (angle_diff / angle_tolerance) if angle_tolerance > 0 else 0.0
            dist_score = 1.0 - (dist_diff / distance_tolerance) if distance_tolerance > 0 else 0.0
            match_score = (angle_score + dist_score) / 2.0

            all_candidates.append({
                'idx': j,
                'angle_diff': angle_diff,
                'dist_diff': dist_diff,
                'angle_within_tol': angle_diff <= angle_tolerance,
                'dist_within_tol': dist_diff <= distance_tolerance,
                'match_score': match_score,
                'angle_long': angle_long,
                'dist_long': dist_long
            })

            # Check if within tolerances
            if angle_diff <= angle_tolerance and dist_diff <= distance_tolerance:
                if match_score > best_match_score:
                    best_match_score = match_score
                    best_match_idx = j
                    best_angle_diff = angle_diff
                    best_dist_diff = dist_diff

        # Log detailed neighbor matching results
        if verbose:
            status = "✅ MATCHED" if best_match_score > 0.5 and best_match_idx >= 0 else "❌ NO MATCH"
            logger.info("  Neighbor %d (%.1f°, %.3f): %s", i, angle_short, dist_short, status)

            if best_match_idx >= 0:
                logger.info("    Best match: idx=%d, score=%.3f (angle_diff=%.1f°≤%.1f°, dist_diff=%.1f%%≤%.1f%%)",
                           best_match_idx, best_match_score, best_angle_diff, angle_tolerance,
                           best_dist_diff * 100, distance_tolerance * 100)
            else:
                # Show closest misses
                all_candidates.sort(key=lambda x: x['match_score'], reverse=True)
                for idx, candidate in enumerate(all_candidates[:3]):  # Show top 3 candidates
                    logger.info("    Candidate %d: idx=%d, angle_diff=%.1f°%s, dist_diff=%.1f%%%s, score=%.3f",
                               idx, candidate['idx'],
                               candidate['angle_diff'], "✅" if candidate['angle_within_tol'] else "❌",
                               candidate['dist_diff'] * 100, "✅" if candidate['dist_within_tol'] else "❌",
                               candidate['match_score'])

        neighbor_results.append({
            'neighbor_idx': i,
            'angle_short': angle_short,
            'dist_short': dist_short,
            'best_match_score': best_match_score,
            'best_match_idx': best_match_idx,
            'best_angle_diff': best_angle_diff,
            'best_dist_diff': best_dist_diff,
            'matched': best_match_score > 0.5 and best_match_idx >= 0
        })

        if best_match_score > 0.5 and best_match_idx >= 0:
            total_match_score += best_match_score
            used_indices.add(best_match_idx)

    # Calculate match ratio based on shorter signature
    neighbor_ratio = total_match_score / len(shorter_sig.neighbor_angles)

    # Factor in area ratio similarity
    area_diff = abs(sig_a.area_ratio - sig_b.area_ratio)
    area_bonus = max(0.0, 1.0 - area_diff * 2.0)

    # Penalty for significant size difference in signatures (indicates partial occlusion)
    size_ratio = min_neighbors / max(len(sig_a.neighbor_angles), len(sig_b.neighbor_angles))
    size_penalty = 0.9 + 0.1 * size_ratio  # Small penalty for mismatched sizes

    # Combine all factors
    final_score = (neighbor_ratio * 0.7 + area_bonus * 0.3) * size_penalty

    # Detailed scoring breakdown
    if verbose:
        matched_count = sum(1 for r in neighbor_results if r['matched'])
        logger.info("📊 Signature scoring breakdown:")
        logger.info("  Neighbors matched: %d/%d (%.1f%%)", matched_count, len(shorter_sig.neighbor_angles), matched_count * 100 / len(shorter_sig.neighbor_angles))
        logger.info("  Total match score: %.3f", total_match_score)
        logger.info("  Neighbor ratio: %.3f", neighbor_ratio)
        logger.info("  Area ratio A=%.3f, B=%.3f, diff=%.3f, bonus=%.3f", sig_a.area_ratio, sig_b.area_ratio, area_diff, area_bonus)
        logger.info("  Size ratio: %.3f (penalty=%.3f)", size_ratio, size_penalty)
        logger.info("  Final score: (%.3f*0.7 + %.3f*0.3) * %.3f = %.3f", neighbor_ratio, area_bonus, size_penalty, final_score)

        # Identify why score might be low
        issues = []
        if matched_count < len(shorter_sig.neighbor_angles) * 0.5:
            issues.append(f"Low neighbor matches ({matched_count}/{len(shorter_sig.neighbor_angles)})")
        if area_diff > 0.25:
            issues.append(f"Large area difference ({area_diff:.3f})")
        if size_ratio < 0.8:
            issues.append(f"Size mismatch ({size_ratio:.3f})")

        if issues:
            logger.info("  ⚠️  Potential issues: %s", ", ".join(issues))

    return min(1.0, max(0.0, final_score))


def match_atom_signatures_with_position(
    sig_a: AtomSignature,
    sig_b: AtomSignature,
    angle_tolerance: float = DEDUP_ANGLE_TOLERANCE,
    distance_tolerance: float = DEDUP_DISTANCE_TOLERANCE,
    position_weight: float = DEDUP_POSITION_WEIGHT,
    debug: bool = True,
    debug_file_logger: Optional[logging.Logger] = None,
    frame_shape: Tuple[int, int] = (400, 400)
) -> Tuple[float, Dict[str, float]]:
    """
    Enhanced signature matching that includes position consistency and debug info.

    Returns:
        (final_score, debug_info): Combined score and detailed breakdown
    """
    # Calculate relative relationship score with verbose logging
    relationship_score = match_atom_signatures(sig_a, sig_b, angle_tolerance, distance_tolerance, verbose=debug)

    # Calculate frame gap between signatures
    frame_gap = abs(sig_a.frame_index - sig_b.frame_index) if sig_a.frame_index >= 0 and sig_b.frame_index >= 0 else 1

    # Calculate position consistency with frame-aware tolerances
    position_score, position_distance = calculate_position_consistency(
        sig_a.centroid, sig_b.centroid, frame_gap=frame_gap, frame_shape=frame_shape
    )

    # Calculate closest point distance scoring with frame-aware tolerances
    target_dist_score, context_coherence_score, spatial_coherence_score = calculate_closest_point_distances(
        sig_a, sig_b, debug=debug, debug_file_logger=debug_file_logger,
        frame_gap=frame_gap, frame_shape=frame_shape
    )

    # Enhanced scoring: combine relationship, position, and spatial coherence
    # Weights: relationship=50%, position=20%, spatial_coherence=30%
    final_score = (
        relationship_score * 0.5 +
        position_score * 0.2 +
        spatial_coherence_score * 0.3
    )

    # Debug information
    debug_info = {
        'relationship_score': relationship_score,
        'position_score': position_score,
        'position_distance': position_distance,
        'target_distance_score': target_dist_score,
        'context_coherence_score': context_coherence_score,
        'spatial_coherence_score': spatial_coherence_score,
        'final_score': final_score,
        'position_weight_used': position_weight
    }

    def log_both(message, *args):
        """Log to both console and file."""
        logger.info(message, *args)
        if debug_file_logger:
            debug_file_logger.info(message, *args)

    if debug:
        log_both("🎯 Enhanced Multi-Component Scoring:")
        log_both("  Frame gap: %d frames (A:%d, B:%d)", frame_gap, sig_a.frame_index, sig_b.frame_index)
        log_both("  Relationship score: %.3f (angular/distance neighbor matching)", relationship_score)
        log_both("  Position score: %.3f (distance=%.1fpx)", position_score, position_distance)
        log_both("  Target distance score: %.3f", target_dist_score)
        log_both("  Context coherence score: %.3f", context_coherence_score)
        log_both("  Spatial coherence score: %.3f (combined target+context)", spatial_coherence_score)
        log_both("  Final weighted: %.3f*0.5 + %.3f*0.2 + %.3f*0.3 = %.3f",
                relationship_score, position_score, spatial_coherence_score, final_score)

        # Determine what's limiting the score
        if final_score < DEDUP_MATCH_THRESHOLD:
            limiting_factors = []
            if relationship_score < 0.6:
                limiting_factors.append(f"Low relationship score ({relationship_score:.3f})")
            if position_score < 0.5:
                limiting_factors.append(f"Low position score ({position_score:.3f})")
            if spatial_coherence_score < 0.5:
                limiting_factors.append(f"Low spatial coherence ({spatial_coherence_score:.3f})")

            log_both("  ❌ Below threshold (%.3f < %.3f): %s", final_score, DEDUP_MATCH_THRESHOLD,
                    ", ".join(limiting_factors) if limiting_factors else "Combined scoring")
        else:
            log_both("  ✅ Above threshold (%.3f ≥ %.3f) - MATCH!", final_score, DEDUP_MATCH_THRESHOLD)

    return final_score, debug_info


def match_crack_atoms(
    atoms_a: List[CrackAtom],
    atoms_b: List[CrackAtom],
    match_threshold: float = DEDUP_MATCH_THRESHOLD
) -> Tuple[Dict[int, int], float, float]:
    if not atoms_a or not atoms_b:
        return {}, 0.0, 0.0

    # Build signatures for all atoms
    signatures_a: List[Optional[AtomSignature]] = []
    signatures_b: List[Optional[AtomSignature]] = []

    for i in range(len(atoms_a)):
        sig = build_atom_signature(atoms_a, i)
        signatures_a.append(sig)

    for i in range(len(atoms_b)):
        sig = build_atom_signature(atoms_b, i)
        signatures_b.append(sig)

    # Find best matches between atoms
    matches: Dict[int, int] = {}  # atom_a_index -> atom_b_index
    used_b_indices: Set[int] = set()

    for i, sig_a in enumerate(signatures_a):
        if sig_a is None:
            continue

        best_match_idx = -1
        best_match_score = 0.0

        for j, sig_b in enumerate(signatures_b):
            if sig_b is None or j in used_b_indices:
                continue

            match_score = match_atom_signatures(sig_a, sig_b)
            if match_score >= match_threshold and match_score > best_match_score:
                best_match_score = match_score
                best_match_idx = j

        if best_match_idx >= 0:
            matches[i] = best_match_idx
            used_b_indices.add(best_match_idx)

    # Calculate match ratios
    match_ratio_a = len(matches) / len(atoms_a) if atoms_a else 0.0
    match_ratio_b = len(used_b_indices) / len(atoms_b) if atoms_b else 0.0

    logger.debug(
        "Atom matching: %d/%d atoms from A matched, %d/%d atoms from B matched",
        len(matches), len(atoms_a), len(used_b_indices), len(atoms_b)
    )

    return matches, match_ratio_a, match_ratio_b


def match_crack_atoms_context_aware(
    target_atoms_a: List[CrackAtom],
    context_atoms_a: List[CrackAtom],
    target_atoms_b: List[CrackAtom],
    context_atoms_b: List[CrackAtom],
    match_threshold: float = DEDUP_MATCH_THRESHOLD
) -> Tuple[Dict[int, int], float, float]:
    """
    Match atoms between two tracks using frame-context aware signatures.

    Only target atoms are matched, but signatures consider all atoms (target + context)
    from the same frame to provide spatial context.
    """
    if not target_atoms_a or not target_atoms_b:
        return {}, 0.0, 0.0

    # Build context-aware signatures for target atoms only
    signatures_a: List[Optional[AtomSignature]] = []
    signatures_b: List[Optional[AtomSignature]] = []

    for i in range(len(target_atoms_a)):
        sig = build_context_aware_signature(target_atoms_a, context_atoms_a, i)
        signatures_a.append(sig)

    for i in range(len(target_atoms_b)):
        sig = build_context_aware_signature(target_atoms_b, context_atoms_b, i)
        signatures_b.append(sig)

    # Find best matches between target atoms using context-aware signatures
    matches: Dict[int, int] = {}  # atom_a_index -> atom_b_index
    used_b_indices: Set[int] = set()

    for i, sig_a in enumerate(signatures_a):
        if sig_a is None:
            continue

        best_match_idx = -1
        best_match_score = 0.0

        for j, sig_b in enumerate(signatures_b):
            if sig_b is None or j in used_b_indices:
                continue

            match_score = match_atom_signatures(sig_a, sig_b)
            if match_score >= match_threshold and match_score > best_match_score:
                best_match_score = match_score
                best_match_idx = j

        if best_match_idx >= 0:
            matches[i] = best_match_idx
            used_b_indices.add(best_match_idx)

    # Calculate match ratios (only considering target atoms)
    match_ratio_a = len(matches) / len(target_atoms_a) if target_atoms_a else 0.0
    match_ratio_b = len(used_b_indices) / len(target_atoms_b) if target_atoms_b else 0.0

    logger.debug(
        "Context-aware atom matching: %d/%d target atoms from A matched, %d/%d target atoms from B matched (context: %d+%d atoms)",
        len(matches), len(target_atoms_a), len(used_b_indices), len(target_atoms_b),
        len(context_atoms_a), len(context_atoms_b)
    )

    return matches, match_ratio_a, match_ratio_b


def match_tracks_multi_frame(
    track_a: CrackTrack,
    track_b: CrackTrack,
    frame_shape: Tuple[int, int],
    frame_span_map: Dict[int, List[Tuple[int, object]]],
    match_threshold: float = DEDUP_MATCH_THRESHOLD,
    debug_file_logger: Optional[logging.Logger] = None,
    comparison_logger: Optional[logging.Logger] = None,
    track_a_id: Optional[int] = None,
    track_b_id: Optional[int] = None
) -> Tuple[float, float, Dict[str, object], bool]:
    """
    Match two tracks using multi-frame signatures with position validation.

    Returns:
        (ratio_a, ratio_b, debug_info, will_merge): Match ratios, detailed debug information, and merge decision
    """
    # Build multi-frame signatures for both tracks
    signatures_a = build_multi_frame_signature(track_a, frame_shape, frame_span_map)
    signatures_b = build_multi_frame_signature(track_b, frame_shape, frame_span_map)

    # Collect frame information for analysis
    frames_a = sorted(set(sig.frame_index for sig in signatures_a if sig.frame_index >= 0))
    frames_b = sorted(set(sig.frame_index for sig in signatures_b if sig.frame_index >= 0))

    if not signatures_a or not signatures_b:
        return 0.0, 0.0, {
            'error': 'No signatures generated',
            'signatures_a_count': len(signatures_a),
            'signatures_b_count': len(signatures_b)
        }

    logger.debug(
        "Multi-frame matching: track %d has %d signatures, track %d has %d signatures",
        track_a.crack_id, len(signatures_a), track_b.crack_id, len(signatures_b)
    )

    # Find best matches between signatures
    best_matches = []
    match_scores = []
    position_info = []
    frame_relationships = {}  # (frame_a, frame_b) -> [match_count, scores]

    for sig_a in signatures_a:
        best_score = 0.0
        best_debug = {}
        best_sig_b = None

        def log_both(message, *args):
            """Log to both console and file."""
            logger.info(message, *args)
            if debug_file_logger:
                debug_file_logger.info(message, *args)

        log_both("🔄 Testing signature %s against %d candidates:", sig_a.atom_id, len(signatures_b))

        for sig_b in signatures_b:
            log_both("  📝 Comparing %s vs %s:", sig_a.atom_id, sig_b.atom_id)
            score, debug_info = match_atom_signatures_with_position(
                sig_a, sig_b, debug=True, debug_file_logger=debug_file_logger,
                frame_shape=frame_shape
            )

            if score > best_score:
                best_score = score
                best_debug = debug_info
                best_sig_b = sig_b

        if best_score >= match_threshold and best_sig_b:
            best_matches.append((sig_a, best_sig_b, best_score))
            match_scores.append(best_score)
            position_info.append(best_debug)

            # Track frame relationships
            frame_a = sig_a.frame_index
            frame_b = best_sig_b.frame_index
            frame_pair = (frame_a, frame_b)

            if frame_pair not in frame_relationships:
                frame_relationships[frame_pair] = {'count': 0, 'scores': []}
            frame_relationships[frame_pair]['count'] += 1
            frame_relationships[frame_pair]['scores'].append(best_score)

    # Calculate overall match ratios
    ratio_a = len(best_matches) / len(signatures_a) if signatures_a else 0.0
    ratio_b = len(set(match[1].atom_id for match in best_matches)) / len(signatures_b) if signatures_b else 0.0

    # Calculate average scores for debug
    avg_relationship = sum(info['relationship_score'] for info in position_info) / len(position_info) if position_info else 0.0
    avg_position = sum(info['position_score'] for info in position_info) / len(position_info) if position_info else 0.0
    avg_distance = sum(info['position_distance'] for info in position_info) / len(position_info) if position_info else 0.0

    debug_info = {
        'signatures_a_count': len(signatures_a),
        'signatures_b_count': len(signatures_b),
        'best_matches_count': len(best_matches),
        'avg_relationship_score': avg_relationship,
        'avg_position_score': avg_position,
        'avg_position_distance': avg_distance,
        'match_scores': match_scores,
        'ratio_a': ratio_a,
        'ratio_b': ratio_b,
        'best_matches': best_matches,
        'signatures_a': signatures_a,
        'signatures_b': signatures_b,
        'shape_similarity': 0.0  # Will be updated after shape calculation
    }

    def log_both(message, *args):
        """Log to console, main debug file, and comparison file."""
        logger.info(message, *args)
        if debug_file_logger:
            debug_file_logger.info(message, *args)
        if comparison_logger:
            comparison_logger.info(message, *args)

    # Get best frame information for context
    best_span_a = select_best_frame(track_a, frame_shape)
    best_span_b = select_best_frame(track_b, frame_shape)
    best_frame_a = best_span_a.frame if best_span_a else -1
    best_frame_b = best_span_b.frame if best_span_b else -1
    frame_gap = abs(best_frame_a - best_frame_b) if best_frame_a >= 0 and best_frame_b >= 0 else 0

    # Use provided track IDs or fall back to crack_id
    display_track_a_id = track_a_id if track_a_id is not None else track_a.crack_id
    display_track_b_id = track_b_id if track_b_id is not None else track_b.crack_id

    log_both("🏁 Multi-frame matching results for TRACK %d vs TRACK %d:", display_track_a_id, display_track_b_id)
    log_both("  Track A (ID: %d): Best frame %d, signatures from frames %s", display_track_a_id, best_frame_a, frames_a)
    log_both("  Track B (ID: %d): Best frame %d, signatures from frames %s", display_track_b_id, best_frame_b, frames_b)
    log_both("  Frame gap: %d frames (%d → %d)", frame_gap, best_frame_a, best_frame_b)
    log_both("  Best matches found: %d (threshold=%.3f)", len(best_matches), match_threshold)
    log_both("  Match ratio A: %.1f%% (%d/%d signatures matched)", ratio_a * 100, len(best_matches), len(signatures_a))
    log_both("  Match ratio B: %.1f%% (%d/%d signatures matched)", ratio_b * 100,
             len(set(match[1].atom_id for match in best_matches)), len(signatures_b))
    log_both("  Average relationship score: %.3f", avg_relationship)
    log_both("  Average position score: %.3f (avg distance: %.1fpx)", avg_position, avg_distance)

    # Add frame relationship analysis
    if frame_relationships and len(best_matches) > 0:
        log_both("  Frame relationships in matches:")

        # Sort frame pairs by match count (descending)
        sorted_frame_pairs = sorted(frame_relationships.items(),
                                   key=lambda x: x[1]['count'], reverse=True)

        total_matches = len(best_matches)
        for (frame_a, frame_b), data in sorted_frame_pairs[:5]:  # Show top 5 relationships
            count = data['count']
            avg_score = sum(data['scores']) / len(data['scores']) if data['scores'] else 0.0
            percentage = (count / total_matches) * 100
            log_both("    • Frame %d→%d: %d matches (%.1f%%, avg score: %.3f)",
                    frame_a, frame_b, count, percentage, avg_score)

        # Analysis of temporal patterns
        unique_frame_pairs = len(frame_relationships)
        if unique_frame_pairs > 1:
            log_both("  Cross-frame spread: %d frame pairs (indicates temporal robustness)", unique_frame_pairs)
        else:
            log_both("  Single frame pair: matches concentrated in one temporal alignment")

        # Check if best frames are the primary contributors
        best_frame_pair = (best_frame_a, best_frame_b)
        if best_frame_pair in frame_relationships:
            best_frame_matches = frame_relationships[best_frame_pair]['count']
            best_frame_percentage = (best_frame_matches / total_matches) * 100
            log_both("  Primary temporal alignment: %d→%d contributes %.1f%% of matches",
                    best_frame_a, best_frame_b, best_frame_percentage)
        else:
            log_both("  Primary temporal alignment: Best frames (%d→%d) not directly matched",
                    best_frame_a, best_frame_b)

    # Detailed deduplication rule analysis
    # Require both overlap thresholds AND minimum relationship score AND shape similarity (for 1-to-1 cases)
    min_relationship_score = 0.5
    min_shape_similarity = 0.7

    # Calculate shape similarity for 1-to-1 track comparisons
    shape_similarity = 0.0
    if best_span_a and best_span_b and best_span_a.polygon and best_span_b.polygon:
        shape_similarity = calculate_shape_similarity(best_span_a.polygon, best_span_b.polygon)
        log_both("  Shape similarity analysis: %.3f (threshold=%.3f)", shape_similarity, min_shape_similarity)
    else:
        log_both("  Shape similarity analysis: SKIPPED (missing polygon data)")

    # Update debug info with calculated shape similarity
    debug_info['shape_similarity'] = shape_similarity

    will_merge = (ratio_a >= DEDUP_OVERLAP_THRESHOLD and
                  ratio_b >= DEDUP_OVERLAP_THRESHOLD and
                  avg_relationship >= min_relationship_score and
                  shape_similarity >= min_shape_similarity)

    if will_merge:
        # Get track scores for merge decision preview
        best_span_a = select_best_frame(track_a, frame_shape)
        best_span_b = select_best_frame(track_b, frame_shape)
        score_a = best_span_a.score if best_span_a else 0.0
        score_b = best_span_b.score if best_span_b else 0.0

        if score_a >= score_b:
            log_both("  Deduplication decision: ✅ WILL MERGE (Track %d → Track %d)", display_track_b_id, display_track_a_id)
        else:
            log_both("  Deduplication decision: ✅ WILL MERGE (Track %d → Track %d)", display_track_a_id, display_track_b_id)
    else:
        log_both("  Deduplication decision: ❌ WILL NOT MERGE")

    if not will_merge:
        reasons = []
        if ratio_a < DEDUP_OVERLAP_THRESHOLD:
            reasons.append(f"Ratio A too low ({ratio_a:.1%} < {DEDUP_OVERLAP_THRESHOLD:.1%})")
        if ratio_b < DEDUP_OVERLAP_THRESHOLD:
            reasons.append(f"Ratio B too low ({ratio_b:.1%} < {DEDUP_OVERLAP_THRESHOLD:.1%})")
        if avg_relationship < min_relationship_score:
            reasons.append(f"Relationship score too low ({avg_relationship:.3f} < {min_relationship_score:.3f})")
        if shape_similarity < min_shape_similarity:
            reasons.append(f"Shape similarity too low ({shape_similarity:.3f} < {min_shape_similarity:.3f})")

        log_both("  Blocking factors: %s", ", ".join(reasons))

        # Show how close we are to the thresholds
        ratio_a_gap = DEDUP_OVERLAP_THRESHOLD - ratio_a
        ratio_b_gap = DEDUP_OVERLAP_THRESHOLD - ratio_b
        relationship_gap = min_relationship_score - avg_relationship
        shape_gap = min_shape_similarity - shape_similarity
        log_both("  Gap to merge: A needs %.1f%% more, B needs %.1f%% more, relationship needs %.3f more, shape needs %.3f more",
                max(0, ratio_a_gap * 100), max(0, ratio_b_gap * 100), max(0, relationship_gap), max(0, shape_gap))

    logger.debug(
        "Multi-frame result: %d/%d signatures matched (ratios: A=%.1f%%, B=%.1f%%), avg_rel=%.3f, avg_pos=%.3f (%.1fpx)",
        len(best_matches), max(len(signatures_a), len(signatures_b)),
        ratio_a * 100, ratio_b * 100, avg_relationship, avg_position, avg_distance
    )

    return ratio_a, ratio_b, debug_info, will_merge


def _subtract_overlapping_atoms(
    polygon: List[Tuple[float, float]],
    overlapping_atom_indices: List[int],
    all_atoms: List[CrackAtom],
    frame_shape: Tuple[int, int]
) -> List[Tuple[float, float]]:
    if not overlapping_atom_indices or not all_atoms:
        return polygon

    # Create mask of current polygon
    current_mask = _polygon_to_mask(polygon, frame_shape)

    # Create mask of overlapping atoms to subtract
    subtract_mask = np.zeros(frame_shape, dtype=np.uint8)
    for atom_idx in overlapping_atom_indices:
        if atom_idx < len(all_atoms):
            subtract_mask = np.logical_or(subtract_mask, all_atoms[atom_idx].mask)

    # Subtract overlapping atoms
    result_mask = np.logical_and(current_mask, ~subtract_mask).astype(np.uint8)

    if not np.any(result_mask):
        return []

    # Convert back to polygon
    contours, _ = cv2.findContours(result_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    # Take largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < MIN_POLY_AREA:
        return []

    # Simplify and convert to polygon
    simplified = cv2.approxPolyDP(largest_contour, 2.0, True)
    if simplified.shape[0] < 3:
        return []

    polygon_points = simplified.squeeze(axis=1).astype(float).tolist()
    return [(float(x), float(y)) for x, y in polygon_points]


def _get_neighbor_frames(
    track: CrackTrack,
    best_frame: int,
    max_neighbors: int = DEDUP_NEIGHBOR_FRAMES
) -> List[int]:
    """Get available neighbor frames around the best frame."""
    available_frames = [span.frame for span in track.spans]
    available_frames = sorted(set(available_frames))

    # Find best frame index in the sorted list
    try:
        best_idx = available_frames.index(best_frame)
    except ValueError:
        return [best_frame]  # Fallback if best frame not found

    # Collect neighbor frames symmetrically around best frame
    neighbor_frames = [best_frame]  # Always include best frame

    # Add frames before and after
    for offset in range(1, max_neighbors + 1):
        # Add frame before
        before_idx = best_idx - offset
        if before_idx >= 0:
            neighbor_frames.append(available_frames[before_idx])

        # Add frame after
        after_idx = best_idx + offset
        if after_idx < len(available_frames):
            neighbor_frames.append(available_frames[after_idx])

        # Stop if we have enough frames
        if len(neighbor_frames) >= max_neighbors + 1:  # +1 for best frame
            break

    return sorted(neighbor_frames)


def _generate_frame_context_atoms(
    target_track_id: int,
    target_polygon: List[Tuple[float, float]],
    frame_index: int,
    frame_shape: Tuple[int, int],
    frame_span_map: Dict[int, List[Tuple[int, object]]]
) -> Tuple[List[CrackAtom], List[CrackAtom]]:
    """
    Generate atoms for target crack and all context cracks in the same frame.

    Returns:
        (target_atoms, context_atoms): Atoms from target crack and all other cracks in frame
    """
    target_atoms = split_crack_into_atoms(target_polygon, frame_shape, target_track_id)
    context_atoms = []

    # Get all spans in this frame
    frame_spans = frame_span_map.get(frame_index, [])

    for track_id, span in frame_spans:
        # Skip the target track itself
        if track_id == target_track_id:
            continue

        # Generate atoms for this context track
        if hasattr(span, 'polygon') and span.polygon:
            context_track_atoms = split_crack_into_atoms(span.polygon, frame_shape, track_id)
            context_atoms.extend(context_track_atoms)

    logger.debug(
        "Frame %d context: target track %d has %d atoms, %d context atoms from %d other tracks",
        frame_index, target_track_id, len(target_atoms), len(context_atoms),
        len([tid for tid, _ in frame_spans if tid != target_track_id])
    )

    return target_atoms, context_atoms


def _setup_debug_file_logger(debug_dir: Path) -> logging.Logger:
    """Set up a dedicated file logger for deduplication debug output."""
    # Create debug logger
    debug_logger = logging.getLogger('dedup_debug')
    debug_logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    for handler in debug_logger.handlers[:]:
        debug_logger.removeHandler(handler)

    # Create file handler
    log_file = debug_dir / "deduplication_debug.log"
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s: %(message)s',
                                 datefmt='%H:%M:%S')
    file_handler.setFormatter(formatter)

    # Add handler to logger
    debug_logger.addHandler(file_handler)
    debug_logger.propagate = False  # Don't propagate to root logger

    return debug_logger


def _setup_merge_comparison_logger(debug_dir: Path, track_a_id: int, track_b_id: int) -> logging.Logger:
    """Set up a dedicated file logger for individual merge comparison."""
    # Create unique logger name
    logger_name = f'merge_comparison_{track_a_id}_vs_{track_b_id}'
    comparison_logger = logging.getLogger(logger_name)
    comparison_logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    for handler in comparison_logger.handlers[:]:
        comparison_logger.removeHandler(handler)

    # Create file handler for this specific comparison
    log_file = debug_dir / f"merge_comparison_track_{track_a_id}_vs_{track_b_id}.log"
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s: %(message)s',
                                 datefmt='%H:%M:%S')
    file_handler.setFormatter(formatter)

    # Add handler to logger
    comparison_logger.addHandler(file_handler)
    comparison_logger.propagate = False  # Don't propagate to root logger

    return comparison_logger


def _setup_process_logger(debug_dir: Path, process_name: str, identifier: str = "") -> logging.Logger:
    """Set up a dedicated file logger for a specific merging process."""
    # Create unique logger name
    if identifier:
        logger_name = f'{process_name}_{identifier}'
        log_filename = f"{process_name}_{identifier}.log"
    else:
        logger_name = process_name
        log_filename = f"{process_name}.log"

    process_logger = logging.getLogger(logger_name)
    process_logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    for handler in process_logger.handlers[:]:
        process_logger.removeHandler(handler)

    # Create file handler for this process
    log_file = debug_dir / log_filename
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s: %(message)s',
                                 datefmt='%H:%M:%S')
    file_handler.setFormatter(formatter)

    # Add handler to logger
    process_logger.addHandler(file_handler)
    process_logger.propagate = False  # Don't propagate to root logger

    return process_logger


def deduplicate_tracks_final(
    tracks: Dict[int, CrackTrack],
    frame_shape: Tuple[int, int],
    overlap_threshold: float = DEDUP_OVERLAP_THRESHOLD,
    run_dir: Optional[Path] = None,
    frame_span_map: Optional[Dict[int, List[Tuple[int, object]]]] = None
) -> Dict[int, CrackTrack]:
    if len(tracks) <= 1:
        return tracks

    logger.info("Starting final atom-based deduplication on %d tracks", len(tracks))

    # Extract best frames and create frame-context atom representations
    track_atoms: Dict[int, List[CrackAtom]] = {}  # Target track atoms only
    track_context_atoms: Dict[int, List[CrackAtom]] = {}  # Context atoms from same frame
    track_scores: Dict[int, float] = {}
    track_best_frames: Dict[int, int] = {}

    for track_id, track in tracks.items():
        best_span = select_best_frame(track, frame_shape)
        if best_span is None or not best_span.polygon:
            continue

        track_scores[track_id] = best_span.score
        track_best_frames[track_id] = best_span.frame

        # Use frame-context approach if frame_span_map is available
        if frame_span_map is not None:
            target_atoms, context_atoms = _generate_frame_context_atoms(
                track_id, best_span.polygon, best_span.frame, frame_shape, frame_span_map
            )
            if target_atoms:
                track_atoms[track_id] = target_atoms
                track_context_atoms[track_id] = context_atoms
                logger.debug(
                    "Track %d: generated %d target atoms + %d context atoms from frame %d (score=%.2f)",
                    track_id, len(target_atoms), len(context_atoms), best_span.frame, best_span.score
                )
        else:
            # Fallback to single-track atoms if no frame data
            atoms = split_crack_into_atoms(best_span.polygon, frame_shape, track_id)
            if atoms:
                track_atoms[track_id] = atoms
                track_context_atoms[track_id] = []
                logger.debug(
                    "Track %d: generated %d atoms from best frame (score=%.2f, no frame context)",
                    track_id, len(atoms), best_span.score
                )

    if len(track_atoms) <= 1:
        logger.info("Deduplication skipped: insufficient tracks with valid atoms")
        return tracks

    # Setup atom visualization debug directory and file logging
    debug_dir = None
    debug_file_logger = None
    if run_dir:
        debug_dir = _create_atom_debug_dir(run_dir)
        logger.info("Atom debug visualizations will be saved to: %s", debug_dir)

        # Set up debug file logging
        debug_file_logger = _setup_debug_file_logger(debug_dir)
        debug_file_logger.info("=== DEDUPLICATION DEBUG LOG ===")
        debug_file_logger.info("Input: %d tracks", len(tracks))
        debug_file_logger.info("Frame shape: %dx%d", frame_shape[1], frame_shape[0])
        debug_file_logger.info("Overlap threshold: %.1f%%", overlap_threshold * 100)
        debug_file_logger.info("Match threshold: %.3f", DEDUP_MATCH_THRESHOLD)
        debug_file_logger.info("Angle tolerance: %.1f°", DEDUP_ANGLE_TOLERANCE)
        debug_file_logger.info("Distance tolerance: %.1f%%", DEDUP_DISTANCE_TOLERANCE * 100)
        debug_file_logger.info("")

        logger.info("📝 Detailed debug log will be saved to: %s/deduplication_debug.log", debug_dir)

        # Create individual track atom visualizations
        for track_id, atoms in track_atoms.items():
            best_span = select_best_frame(tracks[track_id], frame_shape)
            if best_span:
                _visualize_single_track_atoms(
                    atoms, track_id, best_span.frame, best_span.polygon,
                    frame_shape, debug_dir, "best_frame"
                )

        # Create neighbor relationship visualizations for each track
        if frame_span_map is not None:
            for track_id in track_atoms.keys():
                # Build signatures to visualize neighbor relationships
                signatures = build_multi_frame_signature(tracks[track_id], frame_shape, frame_span_map)
                if signatures:
                    _visualize_neighbor_relationships(
                        signatures, track_id, frame_shape, debug_dir, "multi_frame"
                    )

    # Group tracks by best frame for temporal window comparison
    frame_groups: Dict[int, List[int]] = defaultdict(list)

    for track_id in track_atoms.keys():
        best_frame = track_best_frames[track_id]
        frame_groups[best_frame].append(track_id)

    logger.info(
        "Temporal grouping: %d tracks distributed across %d frames",
        len(track_atoms), len(frame_groups)
    )

    # Compare tracks within temporal windows - avoid duplicate comparisons
    tracks_to_remove: Set[int] = set()
    tracks_to_modify: Dict[int, List[Tuple[float, float]]] = {}  # track_id -> new_polygon
    comparison_count = 0

    # Get all unique track pairs that are within temporal window
    track_pairs = []
    for track_a_id in track_atoms.keys():
        for track_b_id in track_atoms.keys():
            if track_a_id >= track_b_id:  # Avoid duplicates and self-comparison
                continue

            frame_a = track_best_frames[track_a_id]
            frame_b = track_best_frames[track_b_id]

            # Check if frames are within temporal window
            if abs(frame_a - frame_b) <= DEDUP_TEMPORAL_WINDOW:
                track_pairs.append((track_a_id, track_b_id))

    logger.info(
        "Found %d track pairs within temporal window of %d frames",
        len(track_pairs), DEDUP_TEMPORAL_WINDOW
    )

    for track_a_id, track_b_id in track_pairs:
        # Note: Continue comparing even if tracks are marked for removal to get complete analysis

        atoms_a = track_atoms[track_a_id]
        atoms_b = track_atoms[track_b_id]
        context_atoms_a = track_context_atoms[track_a_id]
        context_atoms_b = track_context_atoms[track_b_id]
        score_a = track_scores[track_a_id]
        score_b = track_scores[track_b_id]

        best_frame_a = track_best_frames[track_a_id]
        best_frame_b = track_best_frames[track_b_id]

        # Set up individual merge comparison logger for this pair
        comparison_logger = None
        if debug_dir:
            comparison_logger = _setup_merge_comparison_logger(debug_dir, track_a_id, track_b_id)
            comparison_logger.info("=== MERGE COMPARISON: TRACK %d vs TRACK %d ===", track_a_id, track_b_id)
            comparison_logger.info("Track %d: %d atoms, best frame %d, score %.2f",
                                 track_a_id, len(atoms_a), best_frame_a, score_a)
            comparison_logger.info("Track %d: %d atoms, best frame %d, score %.2f",
                                 track_b_id, len(atoms_b), best_frame_b, score_b)
            comparison_logger.info("")

        # Add section header to main debug log
        if debug_file_logger:
            debug_file_logger.info("")
            debug_file_logger.info("=" * 80)
            debug_file_logger.info("COMPARING TRACK %d vs TRACK %d", track_a_id, track_b_id)
            debug_file_logger.info("=" * 80)

        # Use multi-frame signature matching with position validation
        ratio_a, ratio_b, match_debug, will_merge = match_tracks_multi_frame(
            tracks[track_a_id], tracks[track_b_id], frame_shape, frame_span_map,
            debug_file_logger=debug_file_logger,
            comparison_logger=comparison_logger,
            track_a_id=track_a_id, track_b_id=track_b_id
        )
        comparison_count += 1

        logger.debug(
            "Multi-frame comparison tracks %d vs %d: %.1f%% of A matched, %.1f%% of B matched "
            "(rel=%.3f, pos=%.3f, dist=%.1fpx, %d/%d sigs)",
            track_a_id, track_b_id, ratio_a * 100, ratio_b * 100,
            match_debug.get('avg_relationship_score', 0.0),
            match_debug.get('avg_position_score', 0.0),
            match_debug.get('avg_position_distance', 0.0),
            match_debug.get('best_matches_count', 0),
            max(match_debug.get('signatures_a_count', 0), match_debug.get('signatures_b_count', 0))
        )

        # Create dummy matches dict for compatibility with visualization and rules
        # (The actual matching is done by multi-frame signatures now)
        matches = {}

        # Create visualization for this comparison (using best frame atoms for compatibility)
        if debug_dir:
            # Get atoms for visualization
            best_span_a = select_best_frame(tracks[track_a_id], frame_shape)
            best_span_b = select_best_frame(tracks[track_b_id], frame_shape)

            if best_span_a and best_span_b:
                vis_atoms_a, vis_context_a = _generate_frame_context_atoms(
                    track_a_id, best_span_a.polygon, best_frame_a, frame_shape, frame_span_map
                )
                vis_atoms_b, vis_context_b = _generate_frame_context_atoms(
                    track_b_id, best_span_b.polygon, best_frame_b, frame_shape, frame_span_map
                )

                _visualize_multi_frame_comparison(
                    vis_atoms_a, vis_atoms_b, track_a_id, track_b_id,
                    best_frame_a, best_frame_b, ratio_a, ratio_b, match_debug,
                    frame_shape, debug_dir, vis_context_a, vis_context_b
                )

                # Create detailed signature comparison visualization
                if 'best_matches' in match_debug and match_debug['best_matches']:
                    _visualize_signature_comparison(
                        match_debug['signatures_a'], match_debug['signatures_b'],
                        track_a_id, track_b_id, match_debug['best_matches'],
                        frame_shape, debug_dir
                    )

                # Create polar angular distribution analysis
                if 'signatures_a' in match_debug and 'signatures_b' in match_debug:
                    _visualize_polar_signature_analysis(
                        match_debug['signatures_a'], match_debug['signatures_b'],
                        track_a_id, track_b_id, debug_dir
                    )

                # Create threshold sensitivity analysis (especially important for non-matches)
                if 'signatures_a' in match_debug and 'signatures_b' in match_debug:
                    _create_threshold_sensitivity_analysis(
                        match_debug['signatures_a'], match_debug['signatures_b'],
                        track_a_id, track_b_id, debug_dir
                    )

        # Apply deduplication rules based on new multi-frame decision
        if will_merge:
            # The new logic has determined these tracks should merge
            # Remove the lower scoring track (same as old Rule 1)
            if score_a >= score_b:
                tracks_to_remove.add(track_b_id)
                merge_message = "✅ MERGE EXECUTED: Removing track %d (score=%.2f) - duplicate of track %d (score=%.2f)"
                logger.info(merge_message, track_b_id, score_b, track_a_id, score_a)
                if debug_file_logger:
                    debug_file_logger.info(merge_message, track_b_id, score_b, track_a_id, score_a)
                if comparison_logger:
                    comparison_logger.info(merge_message, track_b_id, score_b, track_a_id, score_a)
                    comparison_logger.info("FINAL DECISION: MERGE - Track %d will be removed", track_b_id)
            else:
                tracks_to_remove.add(track_a_id)
                merge_message = "✅ MERGE EXECUTED: Removing track %d (score=%.2f) - duplicate of track %d (score=%.2f)"
                logger.info(merge_message, track_a_id, score_a, track_b_id, score_b)
                if debug_file_logger:
                    debug_file_logger.info(merge_message, track_a_id, score_a, track_b_id, score_b)
                if comparison_logger:
                    comparison_logger.info(merge_message, track_a_id, score_a, track_b_id, score_b)
                    comparison_logger.info("FINAL DECISION: MERGE - Track %d will be removed", track_a_id)
        else:
            # The new logic determined these tracks should NOT merge
            # No action needed - tracks remain separate
            no_merge_message = "❌ NO MERGE: Tracks %d and %d remain separate"
            if debug_file_logger:
                debug_file_logger.info(no_merge_message, track_a_id, track_b_id)
            if comparison_logger:
                comparison_logger.info(no_merge_message, track_a_id, track_b_id)
                comparison_logger.info("FINAL DECISION: NO MERGE - Both tracks remain separate")

    # Apply modifications
    result_tracks = tracks.copy()

    # Remove duplicate tracks
    for track_id in tracks_to_remove:
        if track_id in result_tracks:
            del result_tracks[track_id]
            logger.debug("Removed track %d", track_id)

    # Modify tracks with partial overlaps
    for track_id, new_polygon in tracks_to_modify.items():
        if track_id in result_tracks and track_id not in tracks_to_remove:
            track = result_tracks[track_id]
            best_span = select_best_frame(track, frame_shape)
            if best_span:
                # Update the best span's polygon
                best_span.polygon = new_polygon
                best_span.area = polygon_area(new_polygon)
                best_span.bbox = bbox_from_polygon(new_polygon)
                logger.debug("Modified track %d polygon", track_id)

    removed_count = len(tracks_to_remove)
    modified_count = len([tid for tid in tracks_to_modify.keys() if tid not in tracks_to_remove])

    logger.info(
        "Final deduplication complete: %d comparisons made, %d tracks removed, %d tracks modified, %d tracks remaining",
        comparison_count, removed_count, modified_count, len(result_tracks)
    )

    # Add final summary to debug log
    if debug_file_logger:
        debug_file_logger.info("")
        debug_file_logger.info("=" * 80)
        debug_file_logger.info("FINAL DEDUPLICATION SUMMARY")
        debug_file_logger.info("=" * 80)
        debug_file_logger.info("Input tracks: %d", len(tracks))
        debug_file_logger.info("Tracks removed: %d", removed_count)
        debug_file_logger.info("Tracks modified: %d", modified_count)
        debug_file_logger.info("Tracks remaining: %d", len(result_tracks))
        debug_file_logger.info("Removed track IDs: %s", sorted(tracks_to_remove))
        debug_file_logger.info("Modified track IDs: %s", sorted(tracks_to_modify.keys()))
        debug_file_logger.info("Remaining track IDs: %s", sorted(result_tracks.keys()))
        debug_file_logger.info("Total comparisons made: %d", comparison_count)
        debug_file_logger.info("")
        debug_file_logger.info("Debug log completed successfully!")

        # Close the file handler
        for handler in debug_file_logger.handlers:
            handler.close()

    return result_tracks
