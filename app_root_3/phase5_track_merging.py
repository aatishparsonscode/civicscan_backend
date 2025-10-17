"""
Phase 5: Iterative track merging for reducing fragmentation.

Merges tracks separated by gaps (≤10 frames) using pixel overlap detection
with existing keypoint matching and dense flow infrastructure.
"""
import os
import json
import shutil
import numpy as np
from typing import Dict, List, Tuple, Set, Optional, Any
from collections import defaultdict
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import psutil
from resource_monitor import PhaseResourceTracker

from config import (
    MAX_MERGE_GAP_FRAMES, MIN_OVERLAP_PIXELS_FOR_MERGE,
    ENABLE_TRACK_MERGING, MERGE_PROVENANCE_LOGGING,
    REQUIRE_CHAINED_FLOW_FOR_GAP, MIN_OVERLAP_RATIO_FOR_MERGE,
    NO_RECOMPUTE_KEYPOINTS_IN_PHASE5, FLOW_PIXEL_SUBSAMPLE_FRAC,
    ROI_AREA_MULTIPLIER, ROI_MAX_AREA_FRAC, ROI_MIN_SIZE,
    FLOW_MIN_NZ_RATIO, FLOW_MIN_MED_FLOW_MAG, FLOW_MIN_CENTROID_SHIFT,
    # Second pass projection-based merging
    ENABLE_GLOBAL_PROJECTION_MERGE, MAX_AGGREGATION_SPAN,
    OCCUPANCY_DECAY_ALPHA, MIN_GLOBAL_IOU, MIN_GLOBAL_COVERAGE,
    PROJECTION_VIZ,
    PHASE5_CLASS_POLICY
)
from schemas import load_json, save_json, CrackTrack
from phase4_tracking import CrackTracker
from phase3_keypoints import find_keypoint_pairs_between_frames
from phase3_5_dense_flow import DenseOpticalFlowEstimator
from utils import rasterize_polygon, draw_keypoint_overlay, should_save_debug_outputs
import cv2

logger = logging.getLogger(__name__)


class TrackMerger:
    """Handles iterative merging of fragmented tracks."""

    def __init__(self, enable_visualizations: bool = True, dense_flow_dir: Optional[str] = None):
        """Initialize the track merger."""
        self.tracker = CrackTracker()
        self.dense_flow_estimator = DenseOpticalFlowEstimator()
        self.temp_cache = {}  # Cache for generated keypoints/flows during merge session
        self.enable_visualizations = enable_visualizations and should_save_debug_outputs()
        self.viz_dir: Optional[str] = None
        self.dense_flow_dir = dense_flow_dir
        self.merge_statistics = {
            'total_passes': 0,
            'total_merges': 0,
            'tracks_before': 0,
            'tracks_after': 0,
            'merge_history': []
        }

    @staticmethod
    def _format_bytes(num_bytes: float) -> str:
        units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
        value = float(num_bytes)
        for unit in units:
            if abs(value) < 1024.0:
                return f"{value:.1f}{unit}"
            value /= 1024.0
        return f"{value:.1f}EiB"

    def _log_system_stats(self, label: str) -> None:
        """Log current CPU and memory usage for debugging high-resource phases."""
        try:
            vm = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=None)
            logger.info(
                "[Phase5][SYS] %s CPU %.1f%% | RAM %s/%s (%.1f%%)",
                label,
                cpu_percent,
                self._format_bytes(vm.used),
                self._format_bytes(vm.total),
                vm.percent,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("[Phase5][SYS] Failed to log system stats (%s): %s", label, exc)

    # -------------------- Helpers: track/frame utilities --------------------
    def _list_track_frame_ids(self, track_data: Dict) -> List[int]:
        if isinstance(track_data.get('frames'), list):
            return sorted([int(f['frame_id']) for f in track_data['frames']])
        else:
            return sorted([int(fid) for fid in track_data.get('frames', {}).keys()])

    def _compute_reference_frame(self, frames_a: List[int], frames_b: List[int]) -> int:
        set_a, set_b = set(frames_a), set(frames_b)
        inter = sorted(set_a.intersection(set_b))
        if inter:
            # median of intersection
            idx = len(inter) // 2
            return inter[idx]
        # else median of union
        union_sorted = sorted(set_a.union(set_b))
        idx = len(union_sorted) // 2
        return union_sorted[idx]

    def _rasterize_track_frame_pixels(self, track_data: Dict, frame_id: int, image_shape: Tuple[int, int]) -> Set[Tuple[int, int]]:
        pixels = set()
        polygons = self._get_frame_polygons(track_data, frame_id)
        for poly_data in polygons:
            poly_mask = rasterize_polygon(poly_data['polygon'], image_shape)
            ys, xs = np.where(poly_mask > 0)
            if len(xs) == 0:
                continue
            pts = {(int(x), int(y)) for x, y in zip(xs, ys)}
            pixels.update(pts)
        return pixels

    def _subsample_pixels(self, pixels: Set[Tuple[int, int]], image_shape: Tuple[int, int]) -> Set[Tuple[int, int]]:
        if not pixels:
            return set()
        max_samples = int(image_shape[0] * image_shape[1] * FLOW_PIXEL_SUBSAMPLE_FRAC)
        if max_samples > 0 and len(pixels) > max_samples:
            pixels_list = list(pixels)
            step = max(1, len(pixels_list) // max_samples)
            return set(pixels_list[::step])
        return pixels

    def _generate_flow_for_hop(self, src_f: int, dst_f: int, frames_dir: str,
                                current_pixels: Set[Tuple[int, int]]) -> Tuple[Optional[Dict], int]:
        """Return (dense_flow_data, keypoint_count). Applies direction sanity guard."""
        dense_flow_data = None
        keypoint_matches = None

        # Prefer precomputed
        if self.dense_flow_dir:
            dense_flow_data = self.tracker.load_dense_flow_cached(src_f, dst_f, self.dense_flow_dir)
            if dense_flow_data is not None:
                logger.debug(f"[Phase5][FLOW][CACHE] Using precomputed flow {src_f}→{dst_f}")

        # Else use cached keypoints (possibly on-demand recompute if policy allows)
        if dense_flow_data is None:
            keypoint_matches = self.generate_keypoints_on_demand(src_f, dst_f, frames_dir)
            if not keypoint_matches:
                return None, 0
            dense_flow_data = self.generate_dense_flow_on_demand(src_f, dst_f, frames_dir, keypoint_matches)
            if not dense_flow_data:
                return None, len(keypoint_matches or [])

        # Direction sanity: compare median kp motion vs median flow
        try:
            # only if we have keypoints (load if needed)
            if keypoint_matches is None:
                keypoint_matches = self.generate_keypoints_on_demand(src_f, dst_f, frames_dir)

            kp_dx = kp_dy = None
            if keypoint_matches:
                dxs = [m[1][0] - m[0][0] for m in keypoint_matches]
                dys = [m[1][1] - m[0][1] for m in keypoint_matches]
                if dxs and dys:
                    kp_dx = float(np.median(np.array(dxs)))
                    kp_dy = float(np.median(np.array(dys)))

            flow_arr = dense_flow_data.get('flow_array', None)
            flow_dx = flow_dy = None
            if flow_arr is not None and flow_arr.size > 0:
                nz_mask = np.any(flow_arr != 0, axis=2)
                if np.any(nz_mask):
                    flow_dx = float(np.median(flow_arr[nz_mask, 0]))
                    flow_dy = float(np.median(flow_arr[nz_mask, 1]))

            if (kp_dx is not None and kp_dy is not None and flow_dx is not None and flow_dy is not None):
                dot = kp_dx * flow_dx + kp_dy * flow_dy
                kp_mag = (kp_dx ** 2 + kp_dy ** 2) ** 0.5
                flow_mag = (flow_dx ** 2 + flow_dy ** 2) ** 0.5
                # Flow inversion guard removed to preserve correct motion for independently moving objects
        except Exception as e:
            logger.debug(f"[Phase5][FLOW][GUARD] Direction check failed {src_f}→{dst_f}: {e}")

        return dense_flow_data, len(keypoint_matches or [])

    def _chain_map_pixels(self, src_f: int, dst_f: int, pixels: Set[Tuple[int, int]], frames_dir: str,
                          image_shape: Tuple[int, int]) -> Tuple[Set[Tuple[int, int]], Dict[str, Any]]:
        """Chain map pixels across consecutive frames to reach dst_f. Returns (mapped_pixels, meta)."""
        meta = {
            'hops': [],
            'failed': False,
            'keypoints_total': 0
        }
        if src_f == dst_f:
            return set(pixels), meta

        step = 1 if dst_f > src_f else -1
        current_pixels = set(pixels)

        for f in range(src_f, dst_f, step):
            hop_src, hop_dst = f, f + step
            flow_data, kp_count = self._generate_flow_for_hop(hop_src, hop_dst, frames_dir, current_pixels)
            if not flow_data:
                meta['failed'] = True
                meta['hops'].append({'src': hop_src, 'dst': hop_dst, 'status': 'no_flow'})
                break

            # Low-signal filtering measured on current pixel set
            try:
                arr = flow_data['flow_array']
                if not current_pixels:
                    meta['failed'] = True
                    meta['hops'].append({'src': hop_src, 'dst': hop_dst, 'status': 'no_pixels'})
                    break
                px = np.array(list(current_pixels), dtype=np.int32)
                xs, ys = px[:, 0], px[:, 1]
                H, W = image_shape
                valid = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                xs = xs[valid]
                ys = ys[valid]
                if len(xs) == 0:
                    meta['failed'] = True
                    meta['hops'].append({'src': hop_src, 'dst': hop_dst, 'status': 'no_valid'})
                    break
                # Build ROI around current pixels (similar to gap logic) and densify inside ROI
                try:
                    x_min, x_max = int(xs.min()), int(xs.max())
                    y_min, y_max = int(ys.min()), int(ys.max())
                    w_bbox = max(1, x_max - x_min + 1)
                    h_bbox = max(1, y_max - y_min + 1)
                    cx = (x_min + x_max) / 2.0
                    cy = (y_min + y_max) / 2.0
                    s = float(np.sqrt(max(1.0, ROI_AREA_MULTIPLIER)))
                    w_exp = max(ROI_MIN_SIZE, int(min(W, s * w_bbox)))
                    h_exp = max(ROI_MIN_SIZE, int(min(H, s * h_bbox)))
                    x0 = max(0, int(cx - w_exp / 2))
                    y0 = max(0, int(cy - h_exp / 2))
                    x1 = min(W, x0 + w_exp)
                    y1 = min(H, y0 + h_exp)
                    roi_area = (x1 - x0) * (y1 - y0)
                    if roi_area > ROI_MAX_AREA_FRAC * (W * H):
                        x0, y0, x1, y1 = 0, 0, W, H
                except Exception:
                    x0 = y0 = 0
                    x1, y1 = W, H

                # Densify flow inside ROI
                try:
                    flow_arr = arr
                    flow_roi = flow_arr[y0:y1, x0:x1, :].copy()
                    valid_mask = np.any(flow_roi != 0, axis=2)
                    roi_h, roi_w = flow_roi.shape[:2]
                    valid_count = int(np.count_nonzero(valid_mask))
                    invalid_count = roi_h * roi_w - valid_count
                    if logger.isEnabledFor(logging.DEBUG):
                        roi_pairs = valid_count * max(invalid_count, 0)
                        logger.debug(
                            "[Phase5][FLOW][ROI] %06d→%06d roi=%dx%d valid:%d invalid:%d pairs:%d",
                            hop_src,
                            hop_dst,
                            roi_w,
                            roi_h,
                            valid_count,
                            invalid_count,
                            roi_pairs,
                        )
                    if invalid_count > 0 and valid_count > 0:
                        flow_roi_dense = self.dense_flow_estimator.fill_flow_gaps(flow_roi, valid_mask)
                    else:
                        flow_roi_dense = flow_roi
                    flow_arr_dense = flow_arr.copy()
                    flow_arr_dense[y0:y1, x0:x1, :] = flow_roi_dense
                    flow_data = { **flow_data, 'flow_array': flow_arr_dense }
                except Exception:
                    pass

                # Recompute stats using densified flow
                vecs = flow_data['flow_array'][ys, xs]
                mags = np.sqrt(vecs[:, 0]**2 + vecs[:, 1]**2)
                nz_ratio = float(np.mean((np.abs(vecs[:, 0]) + np.abs(vecs[:, 1])) > 0))
                med_mag = float(np.median(mags)) if len(mags) else 0.0

                # centroid shift using mapped pixels
                mapped = self.tracker.map_pixels_via_dense_flow(set(zip(xs, ys)), flow_data)
                if not mapped:
                    meta['failed'] = True
                    meta['hops'].append({'src': hop_src, 'dst': hop_dst, 'status': 'map_empty'})
                    break
                mp = np.array(list(mapped), dtype=np.float32)
                c0 = (float(np.mean(xs)), float(np.mean(ys)))
                c1 = (float(np.mean(mp[:, 0])), float(np.mean(mp[:, 1])))
                centroid_shift = ((c1[0]-c0[0])**2 + (c1[1]-c0[1])**2) ** 0.5

                meta['hops'].append({
                    'src': hop_src, 'dst': hop_dst,
                    'keypoints': kp_count,
                    'nz_ratio': nz_ratio,
                    'median_flow_mag': med_mag,
                    'centroid_shift': centroid_shift,
                })

                # Relaxed drop rule: only drop if ALL signals are weak
                if (nz_ratio < FLOW_MIN_NZ_RATIO and
                    med_mag < FLOW_MIN_MED_FLOW_MAG and
                    centroid_shift < FLOW_MIN_CENTROID_SHIFT):
                    meta['failed'] = True
                    meta['hops'][-1]['status'] = 'low_signal_drop'
                    break

                # Accept hop
                current_pixels = mapped
                meta['keypoints_total'] += kp_count
            except Exception as e:
                meta['failed'] = True
                meta['hops'].append({'src': hop_src, 'dst': hop_dst, 'status': f'error:{e}'})
                break

        # If we did not complete all hops successfully to reach dst_f, drop this frame's contribution entirely.
        if meta['failed']:
            return set(), meta
        return set(current_pixels), meta

    # -------------------- Projection aggregation + overlap --------------------
    def aggregate_track_to_reference(self, track_data: Dict, track_id: int, ref_frame: int,
                                     frames_dir: str, image_shape: Tuple[int, int]) -> Dict[str, Any]:
        frames = self._list_track_frame_ids(track_data)
        # limit to window around ref to reduce drift
        frames_window = [f for f in frames if abs(f - ref_frame) <= MAX_AGGREGATION_SPAN]
        if not frames_window:
            frames_window = frames

        union_pixels = set()
        per_frame_counts = {}
        per_frame_pixels: Dict[int, Set[Tuple[int, int]]] = {}
        details = []

        for f in frames_window:
            # collect pixels for all polygons in frame f
            frame_pixels = self._rasterize_track_frame_pixels(track_data, f, image_shape)
            if not frame_pixels:
                continue
            frame_pixels = self._subsample_pixels(frame_pixels, image_shape)

            if f == ref_frame:
                mapped, meta = frame_pixels, {'hops': [], 'failed': False, 'keypoints_total': 0}
            else:
                mapped, meta = self._chain_map_pixels(f, ref_frame, frame_pixels, frames_dir, image_shape)

            if meta.get('failed'):
                logger.info(f"[Phase5][2nd][DROP] Track {track_id} frame {f} → ref {ref_frame}: dropped (chain_failed)")

            per_frame_counts[f] = len(mapped)
            details.append({'frame': f, 'mapped_count': len(mapped), 'meta': meta})

            if mapped:
                union_pixels.update(mapped)
                per_frame_pixels[f] = mapped

        # Also record current polygons at ref if present
        current_ref_pixels = self._rasterize_track_frame_pixels(track_data, ref_frame, image_shape)

        return {
            'track_id': track_id,
            'ref_frame': ref_frame,
            'pixels': union_pixels,
            'current_ref_pixels': current_ref_pixels,
            'contrib_frames': frames_window,
            'per_frame_counts': per_frame_counts,
            'per_frame_pixels': per_frame_pixels,
            'details': details
        }

    @staticmethod
    def _compute_iou_and_coverage(pixA: Set[Tuple[int, int]], pixB: Set[Tuple[int, int]]) -> Tuple[float, float, float]:
        if not pixA or not pixB:
            return 0.0, 0.0, 0.0
        inter = len(pixA.intersection(pixB))
        union = len(pixA.union(pixB))
        iou = inter / union if union > 0 else 0.0
        covA = inter / len(pixA) if len(pixA) > 0 else 0.0
        covB = inter / len(pixB) if len(pixB) > 0 else 0.0
        return iou, covA, covB

    # -------------------- Visualizations for projection --------------------
    def _overlay_pixels(self, base_img: np.ndarray, pixels: Set[Tuple[int, int]], color: Tuple[int, int, int], alpha: float = 0.35) -> np.ndarray:
        if not pixels:
            return base_img.copy()
        overlay = base_img.copy()
        mask = np.zeros(base_img.shape[:2], dtype=np.uint8)
        for x, y in pixels:
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                mask[y, x] = 255
        color_img = np.full_like(base_img, color)
        overlay[mask > 0] = cv2.addWeighted(overlay, 1.0 - alpha, color_img, alpha, 0)[mask > 0]
        return overlay

    def visualize_track_projection(self, track_info: Dict[str, Any], frames_dir: str, out_dir: str,
                                   label_color: Tuple[int, int, int]) -> None:
        if not self.enable_visualizations:
            return

        try:
            os.makedirs(out_dir, exist_ok=True)
            ref = track_info['ref_frame']
            frame_path = os.path.join(frames_dir, f"frame_{ref:06d}.png")
            img = cv2.imread(frame_path)
            if img is None:
                return

            # Overlay projected pixels
            projected = self._overlay_pixels(img, track_info['pixels'], label_color, alpha=0.35)

            # If we have current ref pixels, overlay them with brighter color (white)
            if track_info['current_ref_pixels']:
                projected = self._overlay_pixels(projected, track_info['current_ref_pixels'], (255, 255, 255), alpha=0.6)

            # Put text info
            txt = f"Track {track_info['track_id']} at ref {ref} | proj:{len(track_info['pixels'])} cur:{len(track_info['current_ref_pixels'])}"
            cv2.putText(projected, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(out_dir, f"track_{track_info['track_id']:06d}_ref_{ref:06d}.png"), projected)
        except Exception as e:
            logger.debug(f"[Phase5][VIZ] Failed projection viz for track {track_info.get('track_id')}: {e}")

    def visualize_combined_projection(self, ref: int, frames_dir: str, out_dir: str,
                                      A_pixels: Set[Tuple[int, int]], B_pixels: Set[Tuple[int, int]],
                                      A_id: int, B_id: int) -> None:
        if not self.enable_visualizations:
            return

        try:
            os.makedirs(out_dir, exist_ok=True)
            frame_path = os.path.join(frames_dir, f"frame_{ref:06d}.png")
            img = cv2.imread(frame_path)
            if img is None:
                return
            base = img.copy()
            base = self._overlay_pixels(base, A_pixels, (0, 255, 0), alpha=0.35)
            base = self._overlay_pixels(base, B_pixels, (0, 0, 255), alpha=0.35)
            inter = A_pixels.intersection(B_pixels)
            if inter:
                base = self._overlay_pixels(base, inter, (0, 255, 255), alpha=0.7)
            iou, covA, covB = self._compute_iou_and_coverage(A_pixels, B_pixels)
            txt = f"A:{A_id} B:{B_id} ref:{ref} IoU:{iou:.3f} covA:{covA:.3f} covB:{covB:.3f}"
            cv2.putText(base, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(os.path.join(out_dir, f"pair_{A_id:06d}_{B_id:06d}_ref_{ref:06d}.png"), base)
        except Exception as e:
            logger.debug(f"[Phase5][VIZ] Failed combined viz for tracks {A_id},{B_id}: {e}")

    def visualize_track_projection_by_frame(self, track_info: Dict[str, Any], frames_dir: str, out_dir: str) -> None:
        """Create overlay where each contributing frame's projected pixels are a distinct color."""
        if not self.enable_visualizations:
            return

        try:
            os.makedirs(out_dir, exist_ok=True)
            ref = track_info['ref_frame']
            frame_path = os.path.join(frames_dir, f"frame_{ref:06d}.png")
            img = cv2.imread(frame_path)
            if img is None:
                return

            # Build a color palette for frames
            contrib_frames = sorted(track_info.get('per_frame_pixels', {}).keys())
            n = max(len(contrib_frames), 1)
            def color_for_idx(i: int, total: int) -> Tuple[int, int, int]:
                # HSV to BGR: spread hues
                hue = int(180 * (i / max(total, 1)))
                hsv = np.uint8([[[hue, 200, 255]]])
                bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0,0,:].tolist()
                return (int(bgr[0]), int(bgr[1]), int(bgr[2]))

            overlay = img.copy()
            # Overlay each frame's projected pixels with its color
            for idx, f in enumerate(contrib_frames):
                pix = track_info['per_frame_pixels'].get(f, set())
                if not pix:
                    continue
                overlay = self._overlay_pixels(overlay, pix, color_for_idx(idx, n), alpha=0.4)

            # Overlay current ref pixels in white for contrast
            if track_info['current_ref_pixels']:
                overlay = self._overlay_pixels(overlay, track_info['current_ref_pixels'], (255, 255, 255), alpha=0.7)

            # Legend: list first few frames and counts
            legend_items = []
            for idx, f in enumerate(contrib_frames[:8]):
                cnt = track_info['per_frame_counts'].get(f, 0)
                legend_items.append(f"{f}:{cnt}")
            legend = " | ".join(legend_items)
            txt = f"Track {track_info['track_id']} @ref {ref} | frames: {len(contrib_frames)}"
            cv2.putText(overlay, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 3)
            cv2.putText(overlay, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
            if legend:
                cv2.putText(overlay, legend, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 3)
                cv2.putText(overlay, legend, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

            out_path = os.path.join(out_dir, f"track_{track_info['track_id']:06d}_ref_{ref:06d}_by_frame.png")
            cv2.imwrite(out_path, overlay)
        except Exception as e:
            logger.debug(f"[Phase5][VIZ] Failed by-frame projection viz for track {track_info.get('track_id')}: {e}")

    # -------------------- Second pass: projection-based merging --------------------
    def merge_tracks_by_global_projection(self, source_tracks_dir: str, frames_dir: str,
                                          output_tracks_dir2: str = "tracks_post_merge_2") -> None:
        if not ENABLE_GLOBAL_PROJECTION_MERGE:
            logger.info("[Phase5][2nd] Global projection merge disabled by config")
            return

        # Prepare output dir by copying source
        try:
            if os.path.exists(output_tracks_dir2):
                shutil.rmtree(output_tracks_dir2)
            shutil.copytree(source_tracks_dir, output_tracks_dir2)
            logger.info(f"[Phase5][2nd][IO] Copied {source_tracks_dir} -> {output_tracks_dir2}")
        except Exception as e:
            logger.warning(f"[Phase5][2nd][IO] Failed to prepare {output_tracks_dir2}: {e}")
            output_tracks_dir2 = source_tracks_dir

        # Visualization base inside tracks_post_merge_2
        viz_dir2 = os.path.join(output_tracks_dir2, "visualizations", "projections") if PROJECTION_VIZ else None
        if viz_dir2:
            os.makedirs(viz_dir2, exist_ok=True)

        # Load tracks from new dir
        tracks = self.load_existing_tracks(output_tracks_dir2)
        if len(tracks) < 2:
            logger.info("[Phase5][2nd] Fewer than 2 tracks; skipping projection merge")
            return

        # Get image shape from a ref frame (use frame 1 if exists)
        # We'll defer loading per pair via ref frame path

        # Build candidate pairs near in time
        ids = sorted(tracks.keys())
        candidates = []
        for i, a_id in enumerate(ids):
            for b_id in ids[i+1:]:
                a_start, a_end = self.get_track_frame_range(tracks[a_id])
                b_start, b_end = self.get_track_frame_range(tracks[b_id])
                # Skip if far apart temporally
                gap = 0
                if a_end < b_start:
                    gap = b_start - a_end
                elif b_end < a_start:
                    gap = a_start - b_end
                else:
                    gap = 0  # overlap
                if gap > (MAX_MERGE_GAP_FRAMES + MAX_AGGREGATION_SPAN + 1):
                    continue
                candidates.append((a_id, b_id))

        logger.info(f"[Phase5][2nd] Projection candidates: {len(candidates)}")

        # Evaluate candidates
        scored = []
        for a_id, b_id in candidates:
            # Class gating before heavy work
            class_a = self.get_track_class_label(tracks[a_id])
            class_b = self.get_track_class_label(tracks[b_id])
            if PHASE5_CLASS_POLICY == 'strict':
                if (class_a == 'unknown') or (class_b == 'unknown') or (class_a != class_b):
                    logger.debug(f"[Phase5][2nd][CLASS] Skip A={a_id}({class_a}) B={b_id}({class_b})")
                    continue
            elif PHASE5_CLASS_POLICY == 'allow_unknown':
                if not (class_a == class_b or class_a == 'unknown' or class_b == 'unknown'):
                    logger.debug(f"[Phase5][2nd][CLASS] Skip A={a_id}({class_a}) B={b_id}({class_b})")
                    continue
            frames_a = self._list_track_frame_ids(tracks[a_id])
            frames_b = self._list_track_frame_ids(tracks[b_id])
            ref = self._compute_reference_frame(frames_a, frames_b)
            frame_path = os.path.join(frames_dir, f"frame_{ref:06d}.png")
            img = cv2.imread(frame_path)
            if img is None:
                logger.debug(f"[Phase5][2nd][IO] Missing frame for ref: {frame_path}")
                continue
            image_shape = img.shape[:2]

            # Aggregate both tracks to ref
            aggA = self.aggregate_track_to_reference(tracks[a_id], a_id, ref, frames_dir, image_shape)
            aggB = self.aggregate_track_to_reference(tracks[b_id], b_id, ref, frames_dir, image_shape)

            # Detailed logs
            logger.info(f"[Phase5][2nd][PROJ] A:{a_id}→ref:{ref} frames:{len(aggA['contrib_frames'])} proj_pixels:{len(aggA['pixels'])} cur_ref:{len(aggA['current_ref_pixels'])}")
            logger.info(f"[Phase5][2nd][PROJ] B:{b_id}→ref:{ref} frames:{len(aggB['contrib_frames'])} proj_pixels:{len(aggB['pixels'])} cur_ref:{len(aggB['current_ref_pixels'])}")
            logger.debug(f"[Phase5][2nd][PROJ] A per-frame counts: {aggA['per_frame_counts']}")
            logger.debug(f"[Phase5][2nd][PROJ] B per-frame counts: {aggB['per_frame_counts']}")

            iou, covA, covB = self._compute_iou_and_coverage(aggA['pixels'], aggB['pixels'])
            should_merge = (iou >= MIN_GLOBAL_IOU) or (min(covA, covB) >= MIN_GLOBAL_COVERAGE)

            scored.append({
                'a_id': a_id, 'b_id': b_id, 'ref': ref,
                'iou': iou, 'covA': covA, 'covB': covB,
                'should_merge': should_merge,
                'aggA': aggA, 'aggB': aggB
            })

            # Visuals per pair
            if viz_dir2:
                pair_dir = os.path.join(viz_dir2, f"track_pair_{a_id:06d}_{b_id:06d}", f"ref_{ref:06d}")
                os.makedirs(pair_dir, exist_ok=True)
                # Individual
                self.visualize_track_projection(aggA, frames_dir, os.path.join(pair_dir, "A"), (0, 255, 0))
                self.visualize_track_projection(aggB, frames_dir, os.path.join(pair_dir, "B"), (0, 0, 255))
                # Per-frame colored overlays
                self.visualize_track_projection_by_frame(aggA, frames_dir, os.path.join(pair_dir, "A_by_frame"))
                self.visualize_track_projection_by_frame(aggB, frames_dir, os.path.join(pair_dir, "B_by_frame"))
                # Combined
                self.visualize_combined_projection(ref, frames_dir, pair_dir, aggA['pixels'], aggB['pixels'], a_id, b_id)

        # Sort by strongest evidence
        scored.sort(key=lambda s: (max(s['iou'], min(s['covA'], s['covB'])), s['iou']), reverse=True)

        # Greedy merge non-conflicting
        merged = set()
        merges_count = 0
        for s in scored:
            a_id, b_id = s['a_id'], s['b_id']
            if not s['should_merge']:
                continue
            if a_id in merged or b_id in merged:
                continue
            # Execute merge: keep lower ID as target for consistency
            target, source = (a_id, b_id) if a_id < b_id else (b_id, a_id)
            if target not in tracks or source not in tracks:
                continue

            # Execute and log
            self.execute_merge(tracks, target, source, output_tracks_dir2)

            if MERGE_PROVENANCE_LOGGING:
                class_a = self.get_track_class_label(tracks[target]) if target in tracks else 'unknown'
                class_b = self.get_track_class_label(tracks[source]) if source in tracks else 'unknown'
                self.merge_statistics['merge_history'][-1].update({
                    'merge_type': 'global_projection',
                    'ref_frame': s['ref'],
                    'iou': s['iou'],
                    'coverageA': s['covA'],
                    'coverageB': s['covB'],
                    'class_a': class_a,
                    'class_b': class_b
                })

            logger.info(f"[Phase5][2nd] ✓ MERGED tracks {target}←{source} via global projection: IoU {s['iou']:.3f} covA {s['covA']:.3f} covB {s['covB']:.3f}")
            merged.add(target)
            merged.add(source)
            merges_count += 1

        logger.info(f"[Phase5][2nd] Projection merges executed: {merges_count}")
        # Update stats
        self.merge_statistics['tracks_after'] = len(tracks)

    def load_existing_tracks(self, tracks_dir: str) -> Dict[int, Dict]:
        """
        Load all existing track data from the tracks directory.

        Args:
            tracks_dir: Directory containing track subdirectories

        Returns:
            Dictionary mapping track_id -> track_data
        """
        tracks = {}

        if not os.path.exists(tracks_dir):
            logger.warning(f"[Phase5][IO] Tracks directory not found: {tracks_dir}")
            return tracks

        for track_dirname in os.listdir(tracks_dir):
            if not track_dirname.startswith("crack_"):
                continue

            track_id = int(track_dirname.split("_")[1])
            track_path = os.path.join(tracks_dir, track_dirname, "track.json")

            if os.path.exists(track_path):
                track_data = load_json(track_path)
                if track_data and 'frames' in track_data:
                    tracks[track_id] = track_data
                    logger.debug(f"[Phase5][DATA] Loaded track {track_id} with {len(track_data['frames'])} frames")

        logger.info(f"[Phase5][DATA] Loaded {len(tracks)} existing tracks")
        return tracks

    def get_track_class_label(self, track_data: Dict) -> str:
        # Prefer explicit class_label
        cls = track_data.get('class_label') or track_data.get('class')
        if cls:
            return cls
        # Majority vote fallback from per-frame classes
        frames = track_data.get('frames', {})
        counts = {}
        if isinstance(frames, list):
            for fobj in frames:
                for c in fobj.get('polygon_classes', []) or []:
                    if c is None:
                        continue
                    counts[c] = counts.get(c, 0) + 1
        elif isinstance(frames, dict):
            for _, entry in frames.items():
                if isinstance(entry, list) and entry and isinstance(entry[0], dict) and 'class' in entry[0]:
                    for obj in entry:
                        c = obj.get('class') or obj.get('class_name')
                        if c is None:
                            continue
                        counts[c] = counts.get(c, 0) + 1
        if counts:
            filtered = {k: v for k, v in counts.items() if k != 'unknown'}
            if filtered:
                return max(filtered.items(), key=lambda kv: kv[1])[0]
            return max(counts.items(), key=lambda kv: kv[1])[0]
        return 'unknown'

    def get_track_frame_range(self, track_data: Dict) -> Tuple[int, int]:
        """
        Get the frame range (start, end) for a track.

        Args:
            track_data: Track data dictionary

        Returns:
            Tuple of (start_frame, end_frame)
        """
        if isinstance(track_data['frames'], list):
            # Track format: frames = [{"frame_id": X, "polygons": [...]}]
            frame_ids = [frame_obj['frame_id'] for frame_obj in track_data['frames']]
        else:
            # Track format: frames = {"frame_id": [...]}
            frame_ids = [int(fid) for fid in track_data['frames'].keys()]
        return min(frame_ids), max(frame_ids)

    def _track_has_frame(self, track_data: Dict, frame_id: int) -> bool:
        """
        Check if track has data for the given frame ID.

        Args:
            track_data: Track data dictionary
            frame_id: Frame ID to check

        Returns:
            True if track has data for this frame
        """
        if isinstance(track_data['frames'], list):
            return any(frame_obj['frame_id'] == frame_id for frame_obj in track_data['frames'])
        else:
            return str(frame_id) in track_data['frames']

    def _get_frame_polygons(self, track_data: Dict, frame_id: int) -> List[Dict]:
        """
        Get polygons for a specific frame from track data.

        Args:
            track_data: Track data dictionary
            frame_id: Frame ID to get polygons for

        Returns:
            List of polygon data dictionaries
        """
        if isinstance(track_data['frames'], list):
            for frame_obj in track_data['frames']:
                if frame_obj['frame_id'] == frame_id:
                    # Convert polygon format to match expected structure
                    polygons = []
                    for poly_coords in frame_obj['polygons']:
                        polygons.append({
                            'polygon': poly_coords,
                            'id': f"poly_{frame_id}_{len(polygons)}"
                        })
                    return polygons
            return []
        else:
            return track_data['frames'][str(frame_id)]

    def generate_keypoints_on_demand(self, frame_a_id: int, frame_b_id: int,
                                   frames_dir: str, keypoint_traces_dir: str = "keypoint_traces") -> Optional[List[Tuple]]:
        """
        Generate keypoint matches between any two frames, using existing pairs when available
        or extracting and matching keypoints on-the-fly for non-sequential frames.

        Args:
            frame_a_id: Source frame ID
            frame_b_id: Target frame ID
            frames_dir: Directory containing frame images
            keypoint_traces_dir: Directory containing keypoint trace data from Phase 3

        Returns:
            List of keypoint matches or None if generation failed
        """
        cache_key = f"keypoints_{frame_a_id}_{frame_b_id}"
        if cache_key in self.temp_cache:
            return self.temp_cache[cache_key]

        logger.debug(f"[Phase5][PAIRS] Generating/Loading keypoints for frames {frame_a_id}→{frame_b_id}")

        # First, try to load existing sequential pair file from Phase 3 (both naming styles)
        pairs_dir = os.path.join(keypoint_traces_dir, "pairs")
        pair_candidates = [
            os.path.join(pairs_dir, f"{frame_a_id:06d}_{frame_b_id:06d}.json"),
            os.path.join(pairs_dir, f"pair_{frame_a_id:06d}_{frame_b_id:06d}.json"),
        ]
        for pair_path in pair_candidates:
            if os.path.exists(pair_path):
                try:
                    pair_data = load_json(pair_path)
                    if pair_data and 'matches' in pair_data:
                        matches = []
                        for match in pair_data['matches']:
                            kp_a_pt = (match['kp_A']['x'], match['kp_A']['y'])
                            kp_b_pt = (match['kp_B']['x'], match['kp_B']['y'])
                            distance = match['quality']['dist']
                            matches.append((kp_a_pt, kp_b_pt, distance))

                        logger.debug(f"[Phase5][PAIRS][CACHE] Loaded {len(matches)} cached keypoint matches ({os.path.basename(pair_path)}) for {frame_a_id}→{frame_b_id}")
                        self.temp_cache[cache_key] = matches
                        return matches
                except Exception as e:
                    logger.warning(f"[Phase5][PAIRS][CACHE] Failed to load cached keypoints from {pair_path}: {e}")

        # Fallback: try reverse cached pair (frame_b→frame_a) and swap keypoints
        rev_pair_candidates = [
            os.path.join(pairs_dir, f"{frame_b_id:06d}_{frame_a_id:06d}.json"),
            os.path.join(pairs_dir, f"pair_{frame_b_id:06d}_{frame_a_id:06d}.json"),
        ]
        for rev_path in rev_pair_candidates:
            if os.path.exists(rev_path):
                try:
                    pair_data = load_json(rev_path)
                    if pair_data and 'matches' in pair_data:
                        matches = []
                        for match in pair_data['matches']:
                            # Swap A/B to construct forward a→b matches from reverse cache
                            kp_a_pt = (match['kp_B']['x'], match['kp_B']['y'])
                            kp_b_pt = (match['kp_A']['x'], match['kp_A']['y'])
                            distance = match['quality']['dist']
                            matches.append((kp_a_pt, kp_b_pt, distance))

                        logger.info(f"[Phase5][PAIRS][CACHE][REVERSE] Using reversed cached keypoints ({os.path.basename(rev_path)}) for {frame_a_id}→{frame_b_id}")
                        self.temp_cache[cache_key] = matches
                        return matches
                except Exception as e:
                    logger.warning(f"[Phase5][PAIRS][CACHE][REVERSE] Failed to load reversed cached keypoints from {rev_path}: {e}")

        # If no existing pair file, optionally extract and match keypoints on-the-fly
        if NO_RECOMPUTE_KEYPOINTS_IN_PHASE5:
            logger.info(f"[Phase5][PAIRS][SKIP] No cached keypoints for {frame_a_id}→{frame_b_id}; skipping recompute by policy")
            self.temp_cache[cache_key] = None
            return None

        logger.debug(f"[Phase5][PAIRS][RECOMPUTE] Extracting and matching keypoints on-the-fly for frames {frame_a_id}→{frame_b_id}")

        # Load frame images
        frame_a_path = os.path.join(frames_dir, f"frame_{frame_a_id:06d}.png")
        frame_b_path = os.path.join(frames_dir, f"frame_{frame_b_id:06d}.png")

        image_a = cv2.imread(frame_a_path, cv2.IMREAD_GRAYSCALE)
        image_b = cv2.imread(frame_b_path, cv2.IMREAD_GRAYSCALE)

        if image_a is None or image_b is None:
            logger.warning(f"[Phase5][IO] Could not load frame pair: {frame_a_path}, {frame_b_path}")
            self.temp_cache[cache_key] = None
            return None

        try:
            # Extract keypoint matches using Phase 3 logic
            result = find_keypoint_pairs_between_frames(image_a, image_b, frame_a_id, frame_b_id)

            # Extract matches in simple format for dense flow
            matches = []
            for kp_a, kp_b, distance, (scale, filter_type) in result["inlier_matches"]:
                matches.append((kp_a.pt, kp_b.pt, distance))

            logger.info(f"[Phase5][PAIRS][RECOMPUTE] Recomputed {len(matches)} keypoint matches for {frame_a_id}→{frame_b_id}")

            self.temp_cache[cache_key] = matches
            return matches

        except Exception as e:
            logger.warning(f"[Phase5][PAIRS][RECOMPUTE] On-the-fly keypoint generation failed for {frame_a_id}→{frame_b_id}: {e}")
            self.temp_cache[cache_key] = None
            return None

    def generate_dense_flow_on_demand(self, frame_a_id: int, frame_b_id: int,
                                    frames_dir: str, matches: List[Tuple]) -> Optional[Dict]:
        """
        Generate dense flow on-demand for gap frame pairs.

        Args:
            frame_a_id: Source frame ID
            frame_b_id: Target frame ID
            frames_dir: Directory containing frame images
            matches: Keypoint matches from generate_keypoints_on_demand

        Returns:
            Dense flow data dictionary or None if generation failed
        """
        cache_key = f"flow_{frame_a_id}_{frame_b_id}"
        if cache_key in self.temp_cache:
            return self.temp_cache[cache_key]

        if not matches:
            logger.debug(f"[Phase5][FLOW] No keypoint matches available for dense flow {frame_a_id}→{frame_b_id}")
            self.temp_cache[cache_key] = None
            return None

        logger.debug(f"[Phase5][FLOW] Generating dense flow on-demand for frames {frame_a_id}→{frame_b_id}")

        # Load frame to get image dimensions
        frame_a_path = os.path.join(frames_dir, f"frame_{frame_a_id:06d}.png")
        image_a = cv2.imread(frame_a_path)
        if image_a is None:
            logger.warning(f"[Phase5][IO][FLOW] Could not load frame for flow generation: {frame_a_path}")
            self.temp_cache[cache_key] = None
            return None

        image_shape = image_a.shape[:2]  # (H, W)

        try:
            # Convert matches (coords) to estimator's expected format with cv2.KeyPoint objects
            # Incoming 'matches' are [((x1,y1), (x2,y2), distance), ...]
            flow_matches = []
            for (x1, y1), (x2, y2), distance in matches:
                kp_a = cv2.KeyPoint(x=float(x1), y=float(y1), size=10.0)
                kp_b = cv2.KeyPoint(x=float(x2), y=float(y2), size=10.0)
                # scale_filter placeholder; estimator doesn't use it
                flow_matches.append((kp_a, kp_b, float(distance), (1.0, "reconstructed")))

            # Generate dense flow using Phase 3.5 logic
            dense_flow_array, patches_data = self.dense_flow_estimator.estimate_dense_flow(
                flow_matches, image_shape
            )

            flow_data = {
                'flow_array': dense_flow_array,
                'image_height': image_shape[0],
                'image_width': image_shape[1],
                'keypoint_count': len(matches)
            }

            logger.debug(f"[Phase5][FLOW] Generated dense flow for {frame_a_id}→{frame_b_id} "
                        f"(shape: {dense_flow_array.shape}, {len(matches)} keypoints)")

            self.temp_cache[cache_key] = flow_data
            return flow_data

        except Exception as e:
            logger.warning(f"[Phase5][FLOW] Dense flow generation failed for {frame_a_id}→{frame_b_id}: {e}")
            self.temp_cache[cache_key] = None
            return None

    def find_merge_candidates(self, tracks: Dict[int, Dict]) -> List[Tuple[int, int, int]]:
        """
        Find all potential GAP track pairs that could be merged.

        Args:
            tracks: Dictionary of track_id -> track_data

        Returns:
            List of (track_A_id, track_B_id, gap_frames) tuples
        """
        candidates = []
        track_ids = sorted(tracks.keys())

        for i, track_a_id in enumerate(track_ids):
            for track_b_id in track_ids[i+1:]:
                track_a = tracks[track_a_id]
                track_b = tracks[track_b_id]

                # Class gating
                class_a = self.get_track_class_label(track_a)
                class_b = self.get_track_class_label(track_b)
                if PHASE5_CLASS_POLICY == 'strict':
                    if (class_a == 'unknown') or (class_b == 'unknown') or (class_a != class_b):
                        logger.debug(f"[Phase5][CLASS] Skip pair {track_a_id}-{track_b_id} (A:{class_a}, B:{class_b})")
                        continue
                elif PHASE5_CLASS_POLICY == 'allow_unknown':
                    if not (class_a == class_b or class_a == 'unknown' or class_b == 'unknown'):
                        logger.debug(f"[Phase5][CLASS] Skip pair {track_a_id}-{track_b_id} (A:{class_a}, B:{class_b})")
                        continue

                a_start, a_end = self.get_track_frame_range(track_a)
                b_start, b_end = self.get_track_frame_range(track_b)

                # Check if A ends before B starts (with gap <= MAX_MERGE_GAP_FRAMES)
                if a_end < b_start:
                    gap = b_start - a_end - 1
                    if 0 <= gap <= MAX_MERGE_GAP_FRAMES:
                        candidates.append((track_a_id, track_b_id, gap))

                # Check if B ends before A starts (with gap <= MAX_MERGE_GAP_FRAMES)
                elif b_end < a_start:
                    gap = a_start - b_end - 1
                    if 0 <= gap <= MAX_MERGE_GAP_FRAMES:
                        candidates.append((track_b_id, track_a_id, gap))

        logger.info(f"[Phase5][ALGO] Found {len(candidates)} gap candidates")
        return candidates

    def calculate_pixel_overlap_with_permutation_testing(self, track_a: Dict, track_b: Dict,
                                                       track_a_id: int, track_b_id: int,
                                                       frames_dir: str) -> Dict[str, Any]:
        """
        Calculate pixel overlap between track A and B using complete permutation testing.

        Args:
            track_a: Track A data
            track_b: Track B data
            track_a_id: Track A ID
            track_b_id: Track B ID
            frames_dir: Directory containing frame images

        Returns:
            Dictionary with overlap results and metadata
        """
        a_start, a_end = self.get_track_frame_range(track_a)
        b_start, b_end = self.get_track_frame_range(track_b)

        # Get the last 1-2 frames of track A
        a_frames = []
        for frame_id in [a_end - 1, a_end]:
            if self._track_has_frame(track_a, frame_id):
                a_frames.append(frame_id)

        # Get the first 1-2 frames of track B
        b_frames = []
        for frame_id in [b_start, b_start + 1]:
            if self._track_has_frame(track_b, frame_id):
                b_frames.append(frame_id)

        # Test all permutations and collect results
        permutation_results = []
        total_overlap = 0
        successful_overlaps = 0
        max_overlap_px = 0
        max_overlap_ratio = 0.0

        for a_frame in a_frames:
            for b_frame in b_frames:
                result = self._calculate_frame_pair_overlap_with_metadata(
                    track_a, track_b, a_frame, b_frame, frames_dir
                )
                # Summarize permutation outcome
                summary = result.get('chain_summary', '')
                logger.info(
                    f"[Phase5][ALGO][PERM] {a_frame:06d}→{b_frame:06d} overlap:{result['overlap_pixels']} "
                    f"ratio:{result.get('overlap_ratio_b', 0.0):.4f} method:{result.get('processing_method','')} {summary}"
                )
                permutation_results.append(result)

                valid = (result['processing_method'] == 'dense_flow_chained') if REQUIRE_CHAINED_FLOW_FOR_GAP else True
                if valid and result['overlap_pixels'] > 0:
                    total_overlap += result['overlap_pixels']
                    successful_overlaps += 1
                    max_overlap_px = max(max_overlap_px, result['overlap_pixels'])
                    max_overlap_ratio = max(max_overlap_ratio, result.get('overlap_ratio_b', 0.0))

        # Calculate merge confidence
        total_permutations = len(permutation_results)
        confidence = "none"
        if successful_overlaps > 0:
            if successful_overlaps == total_permutations:
                confidence = "high"
            elif successful_overlaps >= total_permutations // 2:
                confidence = "medium"
            else:
                confidence = "low"

        # Loosened: allow merge if either threshold passes
        passes_thresholds = (
            max_overlap_px >= MIN_OVERLAP_PIXELS_FOR_MERGE or
            max_overlap_ratio >= MIN_OVERLAP_RATIO_FOR_MERGE
        )

        return {
            'should_merge': passes_thresholds,
            'total_overlap_pixels': total_overlap,
            'successful_permutations': successful_overlaps,
            'total_permutations': total_permutations,
            'confidence': confidence,
            'permutation_results': permutation_results,
            'max_overlap': max_overlap_px,
            'max_overlap_ratio': max_overlap_ratio
        }

    def _calculate_frame_pair_overlap_with_metadata(self, track_a: Dict, track_b: Dict,
                                                  a_frame: int, b_frame: int,
                                                  frames_dir: str) -> Dict[str, Any]:
        """
        Calculate pixel overlap between specific frames with complete metadata.

        Args:
            track_a: Track A data
            track_b: Track B data
            a_frame: Frame ID from track A
            b_frame: Frame ID from track B
            frames_dir: Directory containing frame images

        Returns:
            Dictionary with overlap results and processing metadata
        """
        result = {
            'a_frame': a_frame,
            'b_frame': b_frame,
            'overlap_pixels': 0,
            'pixels_a_count': 0,
            'pixels_b_count': 0,
            'mapped_pixels_a_count': 0,
            'keypoint_matches': 0,
            'flow_quality': 'none',
            'processing_method': 'direct_comparison'
        }

        # Get polygons from both frames
        a_polygons = self._get_frame_polygons(track_a, a_frame)
        b_polygons = self._get_frame_polygons(track_b, b_frame)

        if not a_polygons or not b_polygons:
            logger.debug(f"[Phase5][ALGO] No polygons found for frame pair {a_frame}→{b_frame}")
            return result

        # Load frame image to get dimensions
        frame_path = os.path.join(frames_dir, f"frame_{a_frame:06d}.png")
        if not os.path.exists(frame_path):
            logger.warning(f"[Phase5][IO] Frame image not found: {frame_path}")
            return result

        frame_image = cv2.imread(frame_path)
        if frame_image is None:
            logger.warning(f"[Phase5][IO] Could not load frame image: {frame_path}")
            return result

        image_shape = frame_image.shape[:2]  # (H, W)

        # Rasterize polygons from track A
        pixels_a = set()
        for poly_data in a_polygons:
            poly_mask = rasterize_polygon(poly_data['polygon'], image_shape)
            y_coords, x_coords = np.where(poly_mask > 0)
            poly_pixels = {(int(x), int(y)) for x, y in zip(x_coords, y_coords)}
            pixels_a.update(poly_pixels)

        result['pixels_a_count'] = len(pixels_a)

        # Optional subsampling of A pixels based on frame area to speed mapping
        max_samples = int(image_shape[0] * image_shape[1] * FLOW_PIXEL_SUBSAMPLE_FRAC)
        if max_samples > 0 and len(pixels_a) > max_samples:
            pixels_list = list(pixels_a)
            step = max(1, len(pixels_list) // max_samples)
            subsampled = set(pixels_list[::step])
            logger.debug(f"[Phase5][ALGO] Subsampled A pixels {len(pixels_a)}→{len(subsampled)} (step={step}, frac={FLOW_PIXEL_SUBSAMPLE_FRAC})")
            pixels_a = subsampled

        # Map pixels from A to B; for gaps, chain consecutive flows A→A+1→…→B
        mapped_pixels_a = pixels_a
        if a_frame != b_frame:
            step = 1 if b_frame > a_frame else -1
            current_pixels = pixels_a
            total_keypoints = 0
            chaining_failed = False

            visual_steps: List[Tuple[int, Set[Tuple[int, int]]]] = []
            for f in range(a_frame, b_frame, step):
                src_f, dst_f = f, f + step
                dense_flow_data = None

                # 1) Prefer precomputed dense flow if available
                if self.dense_flow_dir:
                    dense_flow_data = self.tracker.load_dense_flow_cached(src_f, dst_f, self.dense_flow_dir)
                    if dense_flow_data is not None:
                        logger.debug(f"[Phase5][FLOW][CACHE] Using precomputed flow for {src_f}→{dst_f}")

                # 2) If no precomputed flow, use keypoints (prefer cached pair JSON) and generate
                keypoint_matches = None
                if dense_flow_data is None:
                    keypoint_matches = self.generate_keypoints_on_demand(src_f, dst_f, frames_dir)
                    if not keypoint_matches:
                        logger.info(f"[Phase5][FLOW][MISS] No precomputed flow and no cached keypoints for {src_f}→{dst_f}; chaining failed")
                        chaining_failed = True
                        break
                    total_keypoints += len(keypoint_matches)

                    dense_flow_data = self.generate_dense_flow_on_demand(src_f, dst_f, frames_dir, keypoint_matches)
                    if not dense_flow_data:
                        logger.info(f"[Phase5][FLOW] Failed to generate flow from cached keypoints for {src_f}→{dst_f}; chaining failed")
                        chaining_failed = True
                        break

                # 2.5) Direction sanity guard: compare median keypoint motion vs median flow
                try:
                    # Load matches for sanity if not already fetched
                    if keypoint_matches is None:
                        keypoint_matches = self.generate_keypoints_on_demand(src_f, dst_f, frames_dir)

                    kp_dx = kp_dy = None
                    if keypoint_matches:
                        dxs = [m[1][0] - m[0][0] for m in keypoint_matches]
                        dys = [m[1][1] - m[0][1] for m in keypoint_matches]
                        if dxs and dys:
                            kp_dx = float(np.median(np.array(dxs)))
                            kp_dy = float(np.median(np.array(dys)))

                    flow_arr = dense_flow_data.get('flow_array', None)
                    flow_dx = flow_dy = None
                    if flow_arr is not None and flow_arr.size > 0:
                        nz_mask = np.any(flow_arr != 0, axis=2)
                        if np.any(nz_mask):
                            flow_dx = float(np.median(flow_arr[nz_mask, 0]))
                            flow_dy = float(np.median(flow_arr[nz_mask, 1]))

                    # Flow inversion guard removed to preserve correct motion for independently moving objects
                    if (kp_dx is not None and kp_dy is not None and flow_dx is not None and flow_dy is not None):
                        dot = kp_dx * flow_dx + kp_dy * flow_dy
                        kp_mag = (kp_dx ** 2 + kp_dy ** 2) ** 0.5
                        flow_mag = (flow_dx ** 2 + flow_dy ** 2) ** 0.5
                except Exception as e:
                    logger.debug(f"[Phase5][FLOW][GUARD] Direction sanity check failed for {src_f}→{dst_f}: {e}")

                # Build ROI from current pixel set by expanding bbox area conservatively
                try:
                    H_full, W_full = image_shape
                    if len(current_pixels) > 0:
                        xs = np.array([p[0] for p in current_pixels], dtype=np.int32)
                        ys = np.array([p[1] for p in current_pixels], dtype=np.int32)
                        x_min, x_max = int(xs.min()), int(xs.max())
                        y_min, y_max = int(ys.min()), int(ys.max())
                        w_bbox = max(1, x_max - x_min + 1)
                        h_bbox = max(1, y_max - y_min + 1)
                        cx = (x_min + x_max) / 2.0
                        cy = (y_min + y_max) / 2.0
                        s = float(np.sqrt(max(1.0, ROI_AREA_MULTIPLIER)))
                        w_exp = max(ROI_MIN_SIZE, int(min(W_full, s * w_bbox)))
                        h_exp = max(ROI_MIN_SIZE, int(min(H_full, s * h_bbox)))
                        x0 = max(0, int(cx - w_exp / 2))
                        y0 = max(0, int(cy - h_exp / 2))
                        x1 = min(W_full, x0 + w_exp)
                        y1 = min(H_full, y0 + h_exp)
                        # Cap ROI area
                        roi_area = (x1 - x0) * (y1 - y0)
                        if roi_area > ROI_MAX_AREA_FRAC * (W_full * H_full):
                            x0, y0, x1, y1 = 0, 0, W_full, H_full
                        logger.debug(f"[Phase5][ROI] {src_f:06d}→{dst_f:06d} bbox=({w_bbox},{h_bbox}) s={s:.3f} roi=({x0},{y0})-({x1},{y1}) area%={(roi_area/(W_full*H_full))*100:.1f}")
                    else:
                        x0 = y0 = 0
                        y1, x1 = image_shape
                except Exception as e:
                    x0 = y0 = 0
                    y1, x1 = image_shape
                    logger.debug(f"[Phase5][ROI] Failed to compute ROI for {src_f}→{dst_f}: {e}")

                # Densify flow before mapping so more pixels see non-zero vectors (Phase 5 only), inside ROI
                try:
                    flow_arr = dense_flow_data.get('flow_array', None)
                    pre_nz_ratio = pre_med_dx = pre_med_dy = 0.0
                    coords = None
                    if flow_arr is not None and len(current_pixels) > 0:
                        # Subsample pixels to limit cost
                        sample = list(current_pixels)
                        if len(sample) > 2000:
                            sample = sample[:: max(1, len(sample)//2000) ]
                        coords = np.array(sample, dtype=np.int32)
                        x = coords[:, 0]
                        y = coords[:, 1]
                        H, W = flow_arr.shape[:2]
                        inb = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                        if np.any(inb):
                            vx_pre = flow_arr[y[inb], x[inb], 0]
                            vy_pre = flow_arr[y[inb], x[inb], 1]
                            nz_pre = (np.abs(vx_pre) + np.abs(vy_pre)) > 0
                            pre_nz_ratio = float(np.mean(nz_pre)) if nz_pre.size else 0.0
                            pre_med_dx = float(np.median(vx_pre[nz_pre])) if np.any(nz_pre) else 0.0
                            pre_med_dy = float(np.median(vy_pre[nz_pre])) if np.any(nz_pre) else 0.0

                        # Fill gaps using nearest neighbor from valid vectors
                        # Restrict to ROI for densification
                        flow_roi = flow_arr[y0:y1, x0:x1, :].copy()
                        valid_mask = np.any(flow_roi != 0, axis=2)
                        roi_h, roi_w = flow_roi.shape[:2]
                        valid_count = int(np.count_nonzero(valid_mask))
                        invalid_count = roi_h * roi_w - valid_count
                        if logger.isEnabledFor(logging.DEBUG):
                            roi_pairs = valid_count * max(invalid_count, 0)
                            logger.debug(
                                "[Phase5][FLOW][ROI] %06d→%06d roi=%dx%d valid:%d invalid:%d pairs:%d",
                                src_f,
                                dst_f,
                                roi_w,
                                roi_h,
                                valid_count,
                                invalid_count,
                                roi_pairs,
                            )
                        if invalid_count > 0 and valid_count > 0:
                            flow_roi_dense = self.dense_flow_estimator.fill_flow_gaps(flow_roi, valid_mask)
                        else:
                            flow_roi_dense = flow_roi
                        flow_arr_dense = flow_arr.copy()
                        flow_arr_dense[y0:y1, x0:x1, :] = flow_roi_dense
                        dense_flow_data = { **dense_flow_data, 'flow_array': flow_arr_dense }

                        # Post-densification stats at same coords
                        if np.any(inb):
                            vx_post = flow_arr_dense[y[inb], x[inb], 0]
                            vy_post = flow_arr_dense[y[inb], x[inb], 1]
                            nz_post = (np.abs(vx_post) + np.abs(vy_post)) > 0
                            post_nz_ratio = float(np.mean(nz_post)) if nz_post.size else 0.0
                            post_med_dx = float(np.median(vx_post[nz_post])) if np.any(nz_post) else 0.0
                            post_med_dy = float(np.median(vy_post[nz_post])) if np.any(nz_post) else 0.0
                        else:
                            post_nz_ratio = post_med_dx = post_med_dy = 0.0

                        logger.debug(
                            f"[Phase5][FLOW][DENSIFY] {src_f:06d}→{dst_f:06d} nz_ratio {pre_nz_ratio:.3f}→{post_nz_ratio:.3f} "
                            f"med_flow ({pre_med_dx:.2f},{pre_med_dy:.2f})→({post_med_dx:.2f},{post_med_dy:.2f})"
                        )
                    else:
                        coords = np.zeros((0,2), dtype=np.int32)
                        post_nz_ratio = post_med_dx = post_med_dy = 0.0
                except Exception as e:
                    coords = np.zeros((0,2), dtype=np.int32)
                    post_nz_ratio = post_med_dx = post_med_dy = 0.0
                    logger.debug(f"[Phase5][FLOW][DENSIFY] Failed for {src_f}→{dst_f}: {e}")

                # Compute step diagnostics (median flow, non-zero ratio) on same subsample after densify
                try:
                    flow_arr = dense_flow_data.get('flow_array', None)
                    if flow_arr is not None and (coords is not None) and coords.size:
                        x = coords[:, 0]
                        y = coords[:, 1]
                        H, W = flow_arr.shape[:2]
                        inb = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                        if np.any(inb):
                            vx = flow_arr[y[inb], x[inb], 0]
                            vy = flow_arr[y[inb], x[inb], 1]
                            nz = (np.abs(vx) + np.abs(vy)) > 0
                            nz_ratio = float(np.mean(nz)) if nz.size else 0.0
                            med_dx = float(np.median(vx[nz])) if np.any(nz) else 0.0
                            med_dy = float(np.median(vy[nz])) if np.any(nz) else 0.0
                        else:
                            nz_ratio, med_dx, med_dy = 0.0, 0.0, 0.0
                    else:
                        nz_ratio, med_dx, med_dy = 0.0, 0.0, 0.0
                except Exception as e:
                    nz_ratio, med_dx, med_dy = 0.0, 0.0, 0.0
                    logger.debug(f"[Phase5][FLOW][STEP] Failed diagnostics for {src_f}→{dst_f}: {e}")

                # Compute centroid before mapping
                try:
                    if len(current_pixels) > 0:
                        coords_full = np.array(list(current_pixels), dtype=np.float32)
                        cx_before = float(np.mean(coords_full[:, 0]))
                        cy_before = float(np.mean(coords_full[:, 1]))
                    else:
                        cx_before = cy_before = 0.0
                except Exception:
                    cx_before = cy_before = 0.0

                # Map pixels for this hop (after densification)
                current_pixels = self.tracker.map_pixels_via_dense_flow(current_pixels, dense_flow_data)
                if not current_pixels:
                    logger.debug(f"[Phase5][FLOW] Mapping collapsed to empty at step {src_f}→{dst_f}")
                    break

                # Compute centroid after mapping and displacement
                try:
                    coords_after = np.array(list(current_pixels), dtype=np.float32)
                    cx_after = float(np.mean(coords_after[:, 0])) if coords_after.size else 0.0
                    cy_after = float(np.mean(coords_after[:, 1])) if coords_after.size else 0.0
                    cdx = cx_after - cx_before
                    cdy = cy_after - cy_before
                except Exception:
                    cdx = cdy = 0.0

                logger.info(
                    f"[Phase5][FLOW][STEP] {src_f:06d}→{dst_f:06d} px:{len(coords) if 'coords' in locals() else 0} "
                    f"nz_ratio:{nz_ratio:.3f} med_flow:({med_dx:.2f},{med_dy:.2f}) centroid_shift:({cdx:.2f},{cdy:.2f})"
                )

                # Low-signal hop filtering: drop permutation if hop carries almost no motion
                try:
                    med_flow_mag = float(np.hypot(med_dx, med_dy))
                    centroid_mag = float(np.hypot(cdx, cdy))
                except Exception:
                    med_flow_mag = centroid_mag = 0.0

                if (
                    nz_ratio < FLOW_MIN_NZ_RATIO and
                    med_flow_mag < FLOW_MIN_MED_FLOW_MAG and
                    centroid_mag < FLOW_MIN_CENTROID_SHIFT
                ):
                    logger.info(
                        f"[Phase5][FLOW][WEAK] {src_f:06d}→{dst_f:06d} insufficient motion "
                        f"(nz_ratio<{FLOW_MIN_NZ_RATIO}, med_flow_mag<{FLOW_MIN_MED_FLOW_MAG}, centroid<{FLOW_MIN_CENTROID_SHIFT}); dropping permutation"
                    )
                    chaining_failed = True
                    break
                # record subsampled pixels for visual
                if self.enable_visualizations and self.viz_dir:
                    visual_steps.append((dst_f, set(list(current_pixels)[::10])))

            if not chaining_failed and current_pixels is not None and len(current_pixels) > 0:
                mapped_pixels_a = current_pixels
                result['processing_method'] = 'dense_flow_chained'
                result['flow_quality'] = 'generated'
                result['keypoint_matches'] = total_keypoints
                if self.enable_visualizations and self.viz_dir and visual_steps:
                    try:
                        self.visualize_gap_chaining(a_frame, b_frame, frames_dir, visual_steps)
                    except Exception as e:
                        logger.debug(f"[Phase5][VIZ] Gap chaining visualization failed for {a_frame}→{b_frame}: {e}")
            else:
                if REQUIRE_CHAINED_FLOW_FOR_GAP:
                    mapped_pixels_a = set()
                    result['processing_method'] = 'no_flow_skip'
                    result['flow_quality'] = 'none'
                    logger.debug(f"[Phase5][ALGO][STRICT] Skipping direct comparison for {a_frame}→{b_frame} due to missing chain")

        result['mapped_pixels_a_count'] = len(mapped_pixels_a)

        # Rasterize polygons from track B
        pixels_b = set()
        for poly_data in b_polygons:
            poly_mask = rasterize_polygon(poly_data['polygon'], image_shape)
            y_coords, x_coords = np.where(poly_mask > 0)
            poly_pixels = {(int(x), int(y)) for x, y in zip(x_coords, y_coords)}
            pixels_b.update(poly_pixels)

        result['pixels_b_count'] = len(pixels_b)

        # Calculate overlap
        overlap_pixels = mapped_pixels_a.intersection(pixels_b)
        result['overlap_pixels'] = len(overlap_pixels)
        result['overlap_ratio_b'] = (len(overlap_pixels) / max(len(pixels_b), 1)) if len(pixels_b) > 0 else 0.0

        logger.debug(f"[Phase5][ALGO] Frame pair {a_frame}→{b_frame}: {result['overlap_pixels']} pixels overlap "
                    f"(A:{result['pixels_a_count']}, mapped_A:{result['mapped_pixels_a_count']}, "
                    f"B:{result['pixels_b_count']}, keypoints:{result['keypoint_matches']}, "
                    f"method:{result['processing_method']})")

        return result

    def calculate_temporal_spatial_continuity(self, track_a: Dict, track_b: Dict,
                                             track_a_id: int, track_b_id: int,
                                             frames_dir: str) -> Dict[str, Any]:
        """
        Calculate spatial continuity between temporally overlapping tracks.

        Analyzes whether pixels from track A in frame N flow to where track B's
        pixels are in frame N+1, indicating they're the same crack structure.

        Args:
            track_a: Track A data
            track_b: Track B data
            track_a_id: Track A ID
            track_b_id: Track B ID
            frames_dir: Directory containing frame images

        Returns:
            Dictionary with spatial continuity results
        """
        a_start, a_end = self.get_track_frame_range(track_a)
        b_start, b_end = self.get_track_frame_range(track_b)

        # Find overlapping frame range
        overlap_start = max(a_start, b_start)
        overlap_end = min(a_end, b_end)

        if overlap_end < overlap_start:
            return {
                'should_merge': False,
                'continuity_score': 0.0,
                'analysis_frames': 0,
                'bidirectional_flow_matches': [],
                'reason': 'no_temporal_overlap'
            }

        # Analyze spatial flow across overlapping frames
        flow_analyses = []
        total_continuity_score = 0.0
        successful_analyses = 0

        for frame_n in range(overlap_start, min(overlap_end, overlap_start + MAX_SPATIAL_MERGE_FRAME_SPAN - 1)):
            frame_n_plus_1 = frame_n + 1

            # Skip if either track doesn't have data for these frames
            if (not self._track_has_frame(track_a, frame_n) or
                not self._track_has_frame(track_a, frame_n_plus_1) or
                not self._track_has_frame(track_b, frame_n) or
                not self._track_has_frame(track_b, frame_n_plus_1)):
                continue

            # Analyze bidirectional flow:
            # 1. Do A's pixels in frame N flow to where B's pixels are in frame N+1?
            # 2. Do B's pixels in frame N flow to where A's pixels are in frame N+1?

            flow_a_to_b = self._analyze_directional_flow(
                track_a, track_b, frame_n, frame_n_plus_1, frames_dir, "A→B"
            )

            flow_b_to_a = self._analyze_directional_flow(
                track_b, track_a, frame_n, frame_n_plus_1, frames_dir, "B→A"
            )

            # Calculate combined continuity score for this frame pair
            frame_continuity = max(flow_a_to_b['flow_overlap_ratio'], flow_b_to_a['flow_overlap_ratio'])

            if frame_continuity > 0:
                total_continuity_score += frame_continuity
                successful_analyses += 1

                flow_analyses.append({
                    'frame_n': frame_n,
                    'frame_n_plus_1': frame_n_plus_1,
                    'flow_a_to_b': flow_a_to_b,
                    'flow_b_to_a': flow_b_to_a,
                    'combined_score': frame_continuity
                })

        # Calculate overall continuity score
        avg_continuity_score = total_continuity_score / max(successful_analyses, 1)
        should_merge = (successful_analyses > 0 and
                       avg_continuity_score >= MIN_SPATIAL_CONTINUITY_THRESHOLD)

        logger.debug(f"Spatial continuity {track_a_id}↔{track_b_id}: "
                    f"{avg_continuity_score:.3f} score, {successful_analyses} analyses")

        return {
            'should_merge': should_merge,
            'continuity_score': avg_continuity_score,
            'analysis_frames': successful_analyses,
            'bidirectional_flow_matches': flow_analyses,
            'reason': 'spatial_continuity_analysis'
        }

    def _analyze_directional_flow(self, track_source: Dict, track_target: Dict,
                                frame_n: int, frame_n_plus_1: int, frames_dir: str,
                                direction: str) -> Dict[str, Any]:
        """
        Analyze flow from source track pixels in frame N to target track pixels in frame N+1.

        Args:
            track_source: Source track data
            track_target: Target track data
            frame_n: Source frame
            frame_n_plus_1: Target frame
            frames_dir: Directory containing frame images
            direction: Description for logging (e.g., "A→B")

        Returns:
            Flow analysis results
        """
        result = {
            'direction': direction,
            'source_pixels': 0,
            'target_pixels': 0,
            'mapped_pixels': 0,
            'flow_overlap_pixels': 0,
            'flow_overlap_ratio': 0.0,
            'keypoint_matches': 0
        }

        # Load frame image to get dimensions
        frame_path = os.path.join(frames_dir, f"frame_{frame_n:06d}.png")
        if not os.path.exists(frame_path):
            return result

        frame_image = cv2.imread(frame_path)
        if frame_image is None:
            return result

        image_shape = frame_image.shape[:2]

        # Get source pixels from frame N
        source_polygons = self._get_frame_polygons(track_source, frame_n)
        source_pixels = set()
        for poly_data in source_polygons:
            poly_mask = rasterize_polygon(poly_data['polygon'], image_shape)
            y_coords, x_coords = np.where(poly_mask > 0)
            poly_pixels = {(int(x), int(y)) for x, y in zip(x_coords, y_coords)}
            source_pixels.update(poly_pixels)

        result['source_pixels'] = len(source_pixels)

        if not source_pixels:
            return result

        # Map source pixels to frame N+1 using dense flow
        keypoint_matches = self.generate_keypoints_on_demand(frame_n, frame_n_plus_1, frames_dir)
        if keypoint_matches:
            result['keypoint_matches'] = len(keypoint_matches)

            dense_flow_data = self.generate_dense_flow_on_demand(
                frame_n, frame_n_plus_1, frames_dir, keypoint_matches
            )

            if dense_flow_data:
                mapped_source_pixels = self.tracker.map_pixels_via_dense_flow(
                    source_pixels, dense_flow_data
                )
                result['mapped_pixels'] = len(mapped_source_pixels)
            else:
                mapped_source_pixels = source_pixels  # Fallback to no flow
        else:
            mapped_source_pixels = source_pixels  # Fallback to no flow

        # Get target pixels from frame N+1
        target_polygons = self._get_frame_polygons(track_target, frame_n_plus_1)
        target_pixels = set()
        for poly_data in target_polygons:
            poly_mask = rasterize_polygon(poly_data['polygon'], image_shape)
            y_coords, x_coords = np.where(poly_mask > 0)
            poly_pixels = {(int(x), int(y)) for x, y in zip(x_coords, y_coords)}
            target_pixels.update(poly_pixels)

        result['target_pixels'] = len(target_pixels)

        # Calculate overlap between mapped source and target pixels
        if target_pixels:
            overlap_pixels = mapped_source_pixels.intersection(target_pixels)
            result['flow_overlap_pixels'] = len(overlap_pixels)
            result['flow_overlap_ratio'] = len(overlap_pixels) / len(target_pixels)

        return result

    def create_visualization_directories(self, output_dir: str = "phase5_visualizations") -> str:
        """
        Create directories for Phase 5 visualizations.

        Args:
            output_dir: Base output directory for visualizations

        Returns:
            Path to the created visualization directory
        """
        viz_dirs = [
            output_dir,
            os.path.join(output_dir, "merge_candidates"),
            os.path.join(output_dir, "spatial_continuity"),
            os.path.join(output_dir, "before_after"),
            os.path.join(output_dir, "flow_analysis"),
            os.path.join(output_dir, "keypoints")
        ]

        for viz_dir in viz_dirs:
            os.makedirs(viz_dir, exist_ok=True)

        return output_dir

    def visualize_keypoint_matches(self, frame_a_id: int, frame_b_id: int,
                                   frames_dir: str, viz_dir: str) -> None:
        """
        Create keypoint pairing overlays for a given frame pair, similar to Phase 3.

        Saves two images: overlay of A with vectors to B points, and overlay of B with corresponding points.

        Args:
            frame_a_id: First frame ID
            frame_b_id: Second frame ID
            frames_dir: Directory containing frames
            viz_dir: Base visualization directory
        """
        if not self.enable_visualizations:
            return

        # Get or compute matches
        matches = self.generate_keypoints_on_demand(frame_a_id, frame_b_id, frames_dir)
        if not matches:
            return

        # Split into coordinate lists
        keypoints_A = [m[0] for m in matches]
        keypoints_B = [m[1] for m in matches]

        # Load color images
        frame_A_path = os.path.join(frames_dir, f"frame_{frame_a_id:06d}.png")
        frame_B_path = os.path.join(frames_dir, f"frame_{frame_b_id:06d}.png")
        img_A = cv2.imread(frame_A_path)
        img_B = cv2.imread(frame_B_path)
        if img_A is None or img_B is None:
            return

        # Build overlays
        overlay_A = draw_keypoint_overlay(img_A, keypoints_A, keypoints_B, is_frame_A=True)
        overlay_B = draw_keypoint_overlay(img_B, keypoints_A, keypoints_B, is_frame_A=False)

        # Save
        out_dir = os.path.join(viz_dir, "keypoints")
        os.makedirs(out_dir, exist_ok=True)
        out_A = os.path.join(out_dir, f"kp_{frame_a_id:06d}_{frame_b_id:06d}_overlay_A.png")
        out_B = os.path.join(out_dir, f"kp_{frame_a_id:06d}_{frame_b_id:06d}_overlay_B.png")
        cv2.imwrite(out_A, overlay_A)
        cv2.imwrite(out_B, overlay_B)

    def visualize_merge_candidates(self, track_a: Dict, track_b: Dict, track_a_id: int, track_b_id: int,
                                 frames_dir: str, viz_dir: str) -> None:
        """
        Create visualization overlays showing merge candidate tracks.

        Args:
            track_a: Track A data
            track_b: Track B data
            track_a_id: Track A ID
            track_b_id: Track B ID
            frames_dir: Directory containing frame images
            viz_dir: Visualization output directory
        """
        if not self.enable_visualizations:
            return

        a_start, a_end = self.get_track_frame_range(track_a)
        b_start, b_end = self.get_track_frame_range(track_b)

        # GAP: Show last frame of A and first frame of B
        frames_to_viz = [(a_end, track_a, f"track_{track_a_id}_end"),
                         (b_start, track_b, f"track_{track_b_id}_start")]

        # Visualize keypoints per-hop along the chain (a_end→a_end+1→…→b_start)
        if b_start == a_end + 1:
            # Consecutive; single overlay
            self.visualize_keypoint_matches(a_end, b_start, frames_dir, viz_dir)
        elif b_start > a_end + 1:
            # Multiple hops; render for each consecutive step
            for f in range(a_end, b_start):
                self.visualize_keypoint_matches(f, f + 1, frames_dir, viz_dir)

        for frame_id, track_data, label in frames_to_viz:
            if not self._track_has_frame(track_data, frame_id):
                continue

            # Load frame image
            frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
            frame_image = cv2.imread(frame_path)
            if frame_image is None:
                continue

            # Create overlay
            overlay = frame_image.copy()

            # Get polygons for this frame
            polygons = self._get_frame_polygons(track_data, frame_id)

            # Draw polygons with distinct colors
            color = (0, 255, 0) if "track_a" in label else (0, 0, 255)  # Green for A, Red for B

            for poly_data in polygons:
                poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                cv2.polylines(overlay, [poly_points], isClosed=True, color=color, thickness=2)
                cv2.fillPoly(overlay, [poly_points], color + (50,))  # Semi-transparent fill

            # Add text labels
            cv2.putText(overlay, f"Track {track_a_id if 'track_a' in label else track_b_id}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(overlay, f"Frame {frame_id}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(overlay, f"GAP Candidate", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Save overlay
            output_path = os.path.join(viz_dir, "merge_candidates",
                                     f"{track_a_id:03d}_{track_b_id:03d}_GAP_{label}_frame_{frame_id:06d}.png")
            cv2.imwrite(output_path, overlay)

    def visualize_spatial_continuity_flow(self, track_a: Dict, track_b: Dict, track_a_id: int, track_b_id: int,
                                        flow_analysis: Dict, frames_dir: str, viz_dir: str) -> None:
        """
        Visualize spatial continuity flow analysis between overlapping tracks.

        Args:
            track_a: Track A data
            track_b: Track B data
            track_a_id: Track A ID
            track_b_id: Track B ID
            flow_analysis: Flow analysis results from calculate_temporal_spatial_continuity
            frames_dir: Directory containing frame images
            viz_dir: Visualization output directory
        """
        if not self.enable_visualizations or not flow_analysis.get('bidirectional_flow_matches'):
            return

        for flow_data in flow_analysis['bidirectional_flow_matches']:
            frame_n = flow_data['frame_n']
            frame_n_plus_1 = flow_data['frame_n_plus_1']

            # Create side-by-side visualization
            frame_n_path = os.path.join(frames_dir, f"frame_{frame_n:06d}.png")
            frame_n_plus_1_path = os.path.join(frames_dir, f"frame_{frame_n_plus_1:06d}.png")

            img_n = cv2.imread(frame_n_path)
            img_n_plus_1 = cv2.imread(frame_n_plus_1_path)

            if img_n is None or img_n_plus_1 is None:
                continue

            # Create side-by-side layout
            height, width = img_n.shape[:2]
            combined = np.zeros((height, width * 2, 3), dtype=np.uint8)
            combined[:, :width] = img_n
            combined[:, width:] = img_n_plus_1

            # Draw track A polygons in frame N (left side)
            if self._track_has_frame(track_a, frame_n):
                a_polygons = self._get_frame_polygons(track_a, frame_n)
                for poly_data in a_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(0, 255, 0), thickness=2)

            # Draw track B polygons in frame N (left side)
            if self._track_has_frame(track_b, frame_n):
                b_polygons = self._get_frame_polygons(track_b, frame_n)
                for poly_data in b_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(0, 0, 255), thickness=2)

            # Draw track A polygons in frame N+1 (right side)
            if self._track_has_frame(track_a, frame_n_plus_1):
                a_polygons = self._get_frame_polygons(track_a, frame_n_plus_1)
                for poly_data in a_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    poly_points[:, 0] += width  # Shift to right side
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(0, 255, 0), thickness=2)

            # Draw track B polygons in frame N+1 (right side)
            if self._track_has_frame(track_b, frame_n_plus_1):
                b_polygons = self._get_frame_polygons(track_b, frame_n_plus_1)
                for poly_data in b_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    poly_points[:, 0] += width  # Shift to right side
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(0, 0, 255), thickness=2)

            # Add dividing line
            cv2.line(combined, (width, 0), (width, height), (255, 255, 255), 2)

            # Add annotations
            cv2.putText(combined, f"Frame {frame_n}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(combined, f"Frame {frame_n_plus_1}", (width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(combined, f"Track {track_a_id} (Green)", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(combined, f"Track {track_b_id} (Red)", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Add flow scores
            flow_a_to_b = flow_data['flow_a_to_b']
            flow_b_to_a = flow_data['flow_b_to_a']
            cv2.putText(combined, f"A→B: {flow_a_to_b['flow_overlap_ratio']:.3f}",
                       (10, height - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(combined, f"B→A: {flow_b_to_a['flow_overlap_ratio']:.3f}",
                       (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(combined, f"Combined: {flow_data['combined_score']:.3f}",
                       (width + 10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # Save visualization
            output_path = os.path.join(viz_dir, "spatial_continuity",
                                     f"flow_{track_a_id:03d}_{track_b_id:03d}_frames_{frame_n:06d}_{frame_n_plus_1:06d}.png")
            cv2.imwrite(output_path, combined)

    def visualize_gap_chaining(self, a_frame: int, b_frame: int, frames_dir: str,
                               visual_steps: List[Tuple[int, Set[Tuple[int, int]]]]) -> None:
        """Create step-by-step overlays showing forecasted mapped pixels across the gap."""
        if not self.viz_dir:
            return
        out_dir = os.path.join(self.viz_dir, "flow_analysis")
        os.makedirs(out_dir, exist_ok=True)
        for dst_f, pixels in visual_steps:
            frame_path = os.path.join(frames_dir, f"frame_{dst_f:06d}.png")
            img = cv2.imread(frame_path)
            if img is None:
                continue
            overlay = img.copy()
            for (x, y) in pixels:
                if 0 <= y < overlay.shape[0] and 0 <= x < overlay.shape[1]:
                    overlay[y, x] = (255, 255, 0)
            cv2.putText(overlay, f"Gap chain {a_frame:06d}->{b_frame:06d} step {dst_f:06d}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
            cv2.putText(overlay, f"Gap chain {a_frame:06d}->{b_frame:06d} step {dst_f:06d}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            out_path = os.path.join(out_dir, f"gap_chain_{a_frame:06d}_{b_frame:06d}_step_{dst_f:06d}.png")
            cv2.imwrite(out_path, overlay)

    def visualize_before_after_merge(self, track_a: Dict, track_b: Dict, merged_track: Dict,
                                   track_a_id: int, track_b_id: int, frames_dir: str, viz_dir: str) -> None:
        """
        Create before/after visualization showing tracks before and after merge.

        Args:
            track_a: Original track A data
            track_b: Original track B data
            merged_track: Merged track data
            track_a_id: Track A ID
            track_b_id: Track B ID
            frames_dir: Directory containing frame images
            viz_dir: Visualization output directory
        """
        if not self.enable_visualizations:
            return

        # Get frame ranges
        a_start, a_end = self.get_track_frame_range(track_a)
        b_start, b_end = self.get_track_frame_range(track_b)
        merged_start, merged_end = self.get_track_frame_range(merged_track)

        # Create visualization for representative frames
        sample_frames = [merged_start, (merged_start + merged_end) // 2, merged_end]

        for frame_id in sample_frames:
            frame_path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
            frame_image = cv2.imread(frame_path)
            if frame_image is None:
                continue

            height, width = frame_image.shape[:2]

            # Create triple layout: Original A | Original B | Merged
            combined = np.zeros((height, width * 3, 3), dtype=np.uint8)
            combined[:, :width] = frame_image.copy()           # Left: Track A
            combined[:, width:width*2] = frame_image.copy()    # Center: Track B
            combined[:, width*2:] = frame_image.copy()         # Right: Merged

            # Draw original track A (left)
            if self._track_has_frame(track_a, frame_id):
                a_polygons = self._get_frame_polygons(track_a, frame_id)
                for poly_data in a_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(0, 255, 0), thickness=2)
                    cv2.fillPoly(combined, [poly_points], (0, 255, 0, 50))

            # Draw original track B (center)
            if self._track_has_frame(track_b, frame_id):
                b_polygons = self._get_frame_polygons(track_b, frame_id)
                for poly_data in b_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    poly_points[:, 0] += width  # Shift to center
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(0, 0, 255), thickness=2)
                    cv2.fillPoly(combined, [poly_points], (0, 0, 255, 50))

            # Draw merged track (right)
            if self._track_has_frame(merged_track, frame_id):
                merged_polygons = self._get_frame_polygons(merged_track, frame_id)
                for poly_data in merged_polygons:
                    poly_points = np.array(poly_data['polygon'], dtype=np.int32)
                    poly_points[:, 0] += width * 2  # Shift to right
                    cv2.polylines(combined, [poly_points], isClosed=True, color=(255, 255, 0), thickness=2)
                    cv2.fillPoly(combined, [poly_points], (255, 255, 0, 50))

            # Add dividing lines
            cv2.line(combined, (width, 0), (width, height), (255, 255, 255), 2)
            cv2.line(combined, (width*2, 0), (width*2, height), (255, 255, 255), 2)

            # Add labels
            cv2.putText(combined, f"Track {track_a_id}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, f"Track {track_b_id}", (width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(combined, f"Merged Track {track_a_id}", (width*2 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            cv2.putText(combined, f"Frame {frame_id}", (width + 10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Save visualization
            output_path = os.path.join(viz_dir, "before_after",
                                     f"merge_{track_a_id:03d}_{track_b_id:03d}_frame_{frame_id:06d}.png")
            cv2.imwrite(output_path, combined)

    def execute_merge(self, tracks: Dict[int, Dict], track_a_id: int, track_b_id: int,
                     tracks_dir: str) -> None:
        """
        Merge track B into track A and update file system.

        Args:
            tracks: Dictionary of all tracks (will be modified)
            track_a_id: Target track ID (lower ID, will keep)
            track_b_id: Source track ID (higher ID, will be deleted)
            tracks_dir: Directory containing track subdirectories
        """
        # Ensure A has lower ID (target), B has higher ID (source)
        if track_a_id > track_b_id:
            track_a_id, track_b_id = track_b_id, track_a_id

        track_a = tracks[track_a_id]
        track_b = tracks[track_b_id]

        logger.info(f"Merging track {track_b_id} into track {track_a_id}")

        # Merge frame data
        if isinstance(track_a['frames'], list) and isinstance(track_b['frames'], list):
            # Both tracks use list format
            # Create a frame_id -> frame_obj mapping for track_a
            a_frame_map = {frame_obj['frame_id']: frame_obj for frame_obj in track_a['frames']}

            # Merge track_b frames
            for b_frame_obj in track_b['frames']:
                frame_id = b_frame_obj['frame_id']
                if frame_id not in a_frame_map:
                    # Frame doesn't exist in track_a, add it
                    track_a['frames'].append(b_frame_obj)
                else:
                    # Frame exists in both, combine polygons
                    a_frame_map[frame_id]['polygons'].extend(b_frame_obj['polygons'])
        else:
            # Handle mixed or dict formats (fallback)
            for frame_id_str, frame_polygons in track_b['frames'].items():
                if frame_id_str not in track_a['frames']:
                    track_a['frames'][frame_id_str] = frame_polygons
                else:
                    track_a['frames'][frame_id_str].extend(frame_polygons)

        # Update metadata
        start_frame, end_frame = self.get_track_frame_range(track_a)
        track_a['start_frame'] = start_frame
        track_a['end_frame'] = end_frame
        track_a['total_frames'] = len(track_a['frames'])

        # Update provenance
        if 'merged_from' not in track_a:
            track_a['merged_from'] = []
        track_a['merged_from'].append(track_b_id)

        if 'merged_from' in track_b:
            track_a['merged_from'].extend(track_b['merged_from'])

        # Update tracks dictionary
        del tracks[track_b_id]

        # Update file system
        track_a_dir = os.path.join(tracks_dir, f"crack_{track_a_id:06d}")
        track_b_dir = os.path.join(tracks_dir, f"crack_{track_b_id:06d}")

        # Save updated track A
        track_a_path = os.path.join(track_a_dir, "track.json")
        save_json(track_a, track_a_path)

        # Remove track B directory
        if os.path.exists(track_b_dir):
            shutil.rmtree(track_b_dir)
            logger.debug(f"Removed directory: {track_b_dir}")

        # Record merge
        if MERGE_PROVENANCE_LOGGING:
            self.merge_statistics['merge_history'].append({
                'target_track': track_a_id,
                'source_track': track_b_id,
                'pass_number': self.merge_statistics['total_passes'] + 1
            })

        self.merge_statistics['total_merges'] += 1

    def _score_and_merge_candidates(
        self,
        tracks: Dict[int, Dict],
        candidates: List[Tuple[int, int, int]],
        frames_dir: str,
        tracks_dir: str,
        viz_dir: Optional[str],
        pass_number: int,
        current_gap: int,
    ) -> int:
        """Score candidate pairs for a specific gap and execute merges. Returns number of merges."""
        if not candidates:
            return 0

        candidate_gap_map = {(c[0], c[1]): c[2] for c in candidates}

        scored_candidates: List[Dict[str, Any]] = []

        logger.info(
            "[Phase5][ALGO]   Gap %d: evaluating %d candidates",
            current_gap,
            len(candidates),
        )

        def record_analysis(result_track_a_id: int, result_track_b_id: int, analysis_result: Dict[str, Any]) -> None:
            gap_val = candidate_gap_map.get((result_track_a_id, result_track_b_id))
            if gap_val is None:
                gap_val = candidate_gap_map.get((result_track_b_id, result_track_a_id), current_gap)

            logger.debug(
                "[Phase5][ALGO][PERM] gap=%d overlap:%d ratio:%.4f confidence:%s",
                gap_val,
                analysis_result.get("total_overlap_pixels", 0),
                analysis_result.get("max_overlap_ratio", 0.0),
                analysis_result.get("confidence"),
            )

            if analysis_result.get("should_merge"):
                scored_candidates.append({
                    'track_a_id': result_track_a_id,
                    'track_b_id': result_track_b_id,
                    'gap': gap_val,
                    'analysis_data': analysis_result
                })

        worker_env = os.environ.get("CIVICSCAN_PHASE5_WORKERS")
        if worker_env:
            try:
                requested_workers = int(worker_env)
            except ValueError:
                requested_workers = 0
            max_workers = max(1, requested_workers)
        else:
            cpu_default = max(1, os.cpu_count() or 1)
            throttled_workers = max(1, cpu_default - 3)
            max_workers = min(len(candidates), throttled_workers)
            logger.info(
                "[Phase5][ALGO]   Gap %d worker throttle: cpu_count=%d -> max_workers=%d",
                current_gap,
                cpu_default,
                max_workers,
            )

        if max_workers <= 1:
            for track_a_id, track_b_id, gap in candidates:
                logger.debug(f"[Phase5][ALGO]   (gap {gap}) Evaluating candidate {track_a_id}↔{track_b_id}")

                if viz_dir:
                    self.visualize_merge_candidates(
                        tracks[track_a_id], tracks[track_b_id], track_a_id, track_b_id,
                        frames_dir, viz_dir
                    )

                analysis_result = self.calculate_pixel_overlap_with_permutation_testing(
                    tracks[track_a_id], tracks[track_b_id],
                    track_a_id, track_b_id, frames_dir
                )

                record_analysis(track_a_id, track_b_id, analysis_result)
        else:
            logger.info(f"[Phase5][ALGO]   Using {max_workers} workers for gap {current_gap}")
            tasks = []
            for track_a_id, track_b_id, gap in candidates:
                logger.debug(f"[Phase5][ALGO]   (gap {gap}) Evaluating candidate {track_a_id}↔{track_b_id}")

                if viz_dir:
                    self.visualize_merge_candidates(
                        tracks[track_a_id], tracks[track_b_id], track_a_id, track_b_id,
                        frames_dir, viz_dir
                    )

                tasks.append((
                    tracks[track_a_id],
                    tracks[track_b_id],
                    track_a_id,
                    track_b_id,
                    frames_dir,
                    self.dense_flow_dir,
                ))

            pending_payloads = {(payload[2], payload[3]): payload for payload in tasks}
            fallback_due_to_pool = False

            try:
                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    future_map = {
                        executor.submit(_score_merge_candidate_task, payload): (payload[2], payload[3])
                        for payload in tasks
                    }

                    for future in as_completed(future_map):
                        track_a_id, track_b_id = future_map[future]
                        try:
                            result_track_a_id, result_track_b_id, analysis_result = future.result()
                            record_analysis(result_track_a_id, result_track_b_id, analysis_result)
                            pending_payloads.pop((result_track_a_id, result_track_b_id), None)
                        except Exception as exc:  # noqa: BLE001
                            logger.error(
                                "[Phase5][ALGO]   Worker failed for candidate %d↔%d: %s",
                                track_a_id,
                                track_b_id,
                                exc,
                            )
                            if isinstance(exc, BrokenProcessPool):
                                fallback_due_to_pool = True
                                break
            except BrokenProcessPool as exc:
                logger.warning("[Phase5][ALGO]   Process pool unusable: %s", exc)
                fallback_due_to_pool = True

            if fallback_due_to_pool and pending_payloads:
                logger.warning(
                    "[Phase5][ALGO]   Falling back to inline scoring for %d remaining candidates",
                    len(pending_payloads),
                )
                for (track_a_id, track_b_id), payload in pending_payloads.items():
                    try:
                        _, _, analysis_result = _score_merge_candidate_task(payload)
                        record_analysis(track_a_id, track_b_id, analysis_result)
                    except Exception as exc:  # noqa: BLE001
                        logger.error(
                            "[Phase5][ALGO]   Inline fallback failed for candidate %d↔%d: %s",
                            track_a_id,
                            track_b_id,
                            exc,
                        )

        if not scored_candidates:
            logger.info("[Phase5][ALGO]   Gap %d produced no mergeable matches", current_gap)
            return 0

        scored_candidates.sort(key=lambda c: c['analysis_data'].get('total_overlap_pixels', 0), reverse=True)

        merged_tracks = set()
        merges_this_gap = 0

        for candidate in scored_candidates:
            track_a_id = candidate['track_a_id']
            track_b_id = candidate['track_b_id']
            analysis_data = candidate['analysis_data']

            if track_a_id in merged_tracks or track_b_id in merged_tracks:
                continue

            original_track_a = tracks[track_a_id].copy()
            original_track_b = tracks[track_b_id].copy()

            merge_metadata = {
                'merge_type': 'gap_based',
                'merge_confidence': analysis_data['confidence'],
                'total_overlap_pixels': analysis_data['total_overlap_pixels'],
                'successful_permutations': analysis_data['successful_permutations'],
                'total_permutations': analysis_data['total_permutations'],
                'gap_frames': candidate['gap'],
                'permutation_details': analysis_data['permutation_results']
            }

            log_msg = (f"✓ MERGED tracks {track_a_id}←{track_b_id} (gap {candidate['gap']}) "
                       f"overlap: {analysis_data['total_overlap_pixels']} pixels, "
                       f"confidence: {analysis_data['confidence']}, "
                       f"permutations: {analysis_data['successful_permutations']}/{analysis_data['total_permutations']}")

            self.execute_merge(tracks, track_a_id, track_b_id, tracks_dir)

            if viz_dir:
                self.visualize_before_after_merge(
                    original_track_a, original_track_b, tracks[track_a_id],
                    track_a_id, track_b_id, frames_dir, viz_dir
                )

            merged_tracks.add(track_a_id)
            merged_tracks.add(track_b_id)
            merges_this_gap += 1

            logger.info(log_msg)

            if MERGE_PROVENANCE_LOGGING and self.merge_statistics['merge_history']:
                class_a = self.get_track_class_label(original_track_a)
                class_b = self.get_track_class_label(original_track_b)
                merge_metadata.update({'class_a': class_a, 'class_b': class_b})
                self.merge_statistics['merge_history'][-1].update(merge_metadata)

        if merges_this_gap == 0:
            logger.info(f"[Phase5][ALGO]   Gap {current_gap} produced no merges after scoring")
        else:
            logger.info(f"[Phase5] Gap {current_gap}: executed {merges_this_gap} merges")

        return merges_this_gap

    def merge_tracks_iteratively(self, tracks_dir: str, frames_dir: str, output_tracks_dir: str = "tracks_post_merge", dense_flow_dir: Optional[str] = None, resource_tracker: Optional["PhaseResourceTracker"] = None) -> Dict[str, Any]:
        """
        Execute iterative track merging until convergence.

        Args:
            tracks_dir: Directory containing track subdirectories
            frames_dir: Directory containing frame images
            dense_flow_dir: Optional directory containing dense flow data

        Returns:
            Dictionary with merge statistics
        """
        if not ENABLE_TRACK_MERGING:
            logger.info("Track merging disabled in configuration")
            if resource_tracker:
                resource_tracker.record()
            return {"merging_disabled": True}

        logger.info(f"[Phase5] Starting iterative track merging (source: {tracks_dir}, output: {output_tracks_dir})")
        if resource_tracker:
            resource_tracker.record()
        # Remember dense flow directory for optional precomputed usage
        if dense_flow_dir:
            self.dense_flow_dir = dense_flow_dir

        # Prepare output directory: copy source tracks so Phase 4 outputs remain untouched
        try:
            if output_tracks_dir != tracks_dir:
                if os.path.exists(output_tracks_dir):
                    shutil.rmtree(output_tracks_dir)
                shutil.copytree(tracks_dir, output_tracks_dir)
                logger.info(f"[Phase5][IO] Copied {tracks_dir} -> {output_tracks_dir}")
        except Exception as e:
            logger.warning(f"[Phase5][IO] Failed to prepare {output_tracks_dir} (falling back to in-place merge): {e}")
            output_tracks_dir = tracks_dir

        # Create visualization directories
        viz_dir = None
        if self.enable_visualizations:
            viz_dir = self.create_visualization_directories()
            self.viz_dir = viz_dir
            logger.info(f"[Phase5][VIZ] Visualizations will be saved to: {viz_dir}")

        # Load existing tracks
        tracks = self.load_existing_tracks(output_tracks_dir)
        self.merge_statistics['tracks_before'] = len(tracks)

        if len(tracks) < 2:
            logger.info("[Phase5][ALGO] Less than 2 tracks found, no merging needed")
            if resource_tracker:
                resource_tracker.record()
            return self.merge_statistics

        # Log initial track summary
        logger.info(f"[Phase5] === PHASE 5 TRACK MERGING STARTED ===")
        logger.info(f"[Phase5] Initial tracks: {len(tracks)}")
        for track_id, track_data in tracks.items():
            start_frame, end_frame = self.get_track_frame_range(track_data)
            logger.info(f"[Phase5]   Track {track_id}: frames {start_frame}-{end_frame} ({end_frame-start_frame+1} frames)")

        # Iterative merging
        pass_number = 0
        while True:
            pass_number += 1
            self.merge_statistics['total_passes'] = pass_number

            logger.info(f"[Phase5] Merge pass {pass_number}: {len(tracks)} tracks")
            self._log_system_stats(f"Pass {pass_number} start")
            if resource_tracker:
                resource_tracker.record()

            # Find merge candidates
            candidates = self.find_merge_candidates(tracks)
            if not candidates:
                logger.info(f"[Phase5][ALGO] No merge candidates found in pass {pass_number}")
                break

            gap_buckets: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
            for candidate in candidates:
                gap_buckets[candidate[2]].append(candidate)

            gaps_in_order = sorted(gap_buckets.keys())
            merged_in_pass = False
            processed_gap = None

            self._log_system_stats(f"Pass {pass_number} pre-scan")

            for gap_value in gaps_in_order:
                processed_gap = gap_value
                merges_this_gap = self._score_and_merge_candidates(
                    tracks,
                    gap_buckets[gap_value],
                    frames_dir,
                    output_tracks_dir,
                    viz_dir,
                    pass_number,
                    gap_value,
                )

                if merges_this_gap > 0:
                    merged_in_pass = True
                    if resource_tracker:
                        resource_tracker.record()
                    break

            self._log_system_stats(f"Pass {pass_number} post-scan")

            if not merged_in_pass:
                logger.info(f"[Phase5][ALGO] No merges executed in pass {pass_number}")
                break

            logger.info(f"[Phase5] Pass {pass_number}: merges executed for gap {processed_gap}")

        # After gap-based merging, run second pass projection-based merging
        try:
            self.merge_tracks_by_global_projection(output_tracks_dir, frames_dir, output_tracks_dir2="tracks_post_merge_2")
        except Exception as e:
            logger.warning(f"[Phase5][2nd] Projection-based merging failed: {e}")

        # Reload final tracks for summary (prefer second pass output if exists)
        final_tracks_dir = "tracks_post_merge_2" if os.path.exists("tracks_post_merge_2") else output_tracks_dir
        final_tracks = self.load_existing_tracks(final_tracks_dir)
        self.merge_statistics['tracks_after'] = len(final_tracks)

        # Generate comprehensive final summary
        self._log_final_merge_summary(final_tracks, viz_dir)

        # Clean up temporary cache
        cache_size = len(self.temp_cache)
        self.temp_cache.clear()
        logger.debug(f"[Phase5][CACHE] Cleared temporary cache ({cache_size} entries)")

        if resource_tracker:
            resource_tracker.record()
        return self.merge_statistics

    def _log_final_merge_summary(self, tracks: Dict[int, Dict], viz_dir: Optional[str]) -> None:
        """
        Log comprehensive final summary of merge results.

        Args:
            tracks: Final track dictionary after merging
            viz_dir: Visualization directory path if enabled
        """
        logger.info(f"[Phase5] === PHASE 5 TRACK MERGING COMPLETE ===")
        logger.info(f"[Phase5] Tracks before merging: {self.merge_statistics['tracks_before']}")
        logger.info(f"[Phase5] Tracks after merging:  {self.merge_statistics['tracks_after']}")
        logger.info(f"[Phase5] Total merges executed: {self.merge_statistics['total_merges']}")
        logger.info(f"[Phase5] Merge passes required: {self.merge_statistics['total_passes']}")

        reduction_count = self.merge_statistics['tracks_before'] - self.merge_statistics['tracks_after']
        reduction_pct = (reduction_count / max(self.merge_statistics['tracks_before'], 1)) * 100
        logger.info(f"[Phase5] Track count reduction:  {reduction_count} tracks ({reduction_pct:.1f}%)")

        if self.merge_statistics['merge_history']:
            gap_merges = [m for m in self.merge_statistics['merge_history'] if m.get('merge_type') == 'gap_based']
            spatial_merges = [m for m in self.merge_statistics['merge_history'] if m.get('merge_type') == 'spatial_continuity']
            projection_merges = [m for m in self.merge_statistics['merge_history'] if m.get('merge_type') == 'global_projection']

            logger.info(f"[Phase5] Merge types: {len(gap_merges)} gap-based, {len(projection_merges)} projection-based, {len(spatial_merges)} spatial-continuity")

            if gap_merges:
                pairs = ", ".join([f"{m.get('target_track')}←{m.get('source_track')}" for m in gap_merges])
                logger.info(f"[Phase5]   GAP merges: {pairs}")
            if projection_merges:
                pairs = ", ".join([f"{m.get('target_track')}←{m.get('source_track')}" for m in projection_merges])
                logger.info(f"[Phase5]   Projection merges: {pairs}")
            if spatial_merges:
                pairs = ", ".join([f"{m.get('target_track')}←{m.get('source_track')}" for m in spatial_merges])
                logger.info(f"[Phase5]   Spatial-continuity merges: {pairs}")

            # Class distribution summary for merged pairs
            class_counts = {}
            mismatch_pairs = []
            unknown_pairs = 0
            for m in self.merge_statistics['merge_history']:
                ca = m.get('class_a', 'unknown')
                cb = m.get('class_b', 'unknown')
                if ca == 'unknown' or cb == 'unknown':
                    unknown_pairs += 1
                if ca != cb:
                    mismatch_pairs.append((m.get('target_track'), ca, m.get('source_track'), cb))
                # Count by agreed class when equal
                if ca == cb:
                    class_counts[ca] = class_counts.get(ca, 0) + 1

            if class_counts:
                dist = ", ".join([f"{k}:{v}" for k, v in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))])
                logger.info(f"[Phase5]   Merge classes: {dist} (unknown_pairs={unknown_pairs})")
            else:
                logger.info(f"[Phase5]   Merge classes: none (unknown_pairs={unknown_pairs})")

            if mismatch_pairs:
                logger.warning(f"[Phase5][CLASS] Mismatch merges (policy may allow unknown): {len(mismatch_pairs)}")
                # Log first few examples
                preview = ", ".join([f"{t}({ca})←{s}({cb})" for (t, ca, s, cb) in mismatch_pairs[:5]])
                logger.warning(f"[Phase5][CLASS]   Examples: {preview}")

        # Log final track summary
        logger.info(f"[Phase5] Final track summary:")
        for track_id, track_data in tracks.items():
            start_frame, end_frame = self.get_track_frame_range(track_data)
            total_frames = end_frame - start_frame + 1
            merged_from = track_data.get('merged_from', [])
            merged_info = f" (merged from {merged_from})" if merged_from else ""
            logger.info(f"[Phase5]   Track {track_id}: frames {start_frame}-{end_frame} ({total_frames} frames){merged_info}")

        if viz_dir:
            logger.info(f"[Phase5][VIZ] Visualizations saved to: {viz_dir}")
            logger.info(f"[Phase5][VIZ]   - merge_candidates/: Individual candidate visualizations")
            logger.info(f"[Phase5][VIZ]   - flow_analysis/: Gap chaining forecast overlays")
            logger.info(f"[Phase5][VIZ]   - before_after/: Merge comparison visualizations")

        # Save detailed statistics to JSON
        if viz_dir:
            stats_path = os.path.join(viz_dir, "merge_statistics.json")
            save_json(self.merge_statistics, stats_path)
            logger.info(f"[Phase5]   - merge_statistics.json: Detailed merge statistics")

        logger.info(f"[Phase5] ============================================")


def _score_merge_candidate_task(payload: Tuple[Dict, Dict, int, int, str, Optional[str]]) -> Tuple[int, int, Dict[str, Any]]:
    """Process-pool helper to evaluate a single merge candidate."""
    track_a, track_b, track_a_id, track_b_id, frames_dir, dense_flow_dir = payload

    merger = TrackMerger(enable_visualizations=False, dense_flow_dir=dense_flow_dir)
    analysis_result = merger.calculate_pixel_overlap_with_permutation_testing(
        track_a,
        track_b,
        track_a_id,
        track_b_id,
        frames_dir,
    )

    return track_a_id, track_b_id, analysis_result


def merge_fragmented_tracks(tracks_dir: str = "tracks",
                           frames_dir: str = "video_frames",
                           dense_flow_dir: str = None,
                           output_tracks_dir: str = "tracks_post_merge") -> Dict[str, Any]:
    """
    Main entry point for Phase 5 track merging.

    Args:
        tracks_dir: Directory containing track subdirectories from Phase 4
        frames_dir: Directory containing frame images
        dense_flow_dir: Optional directory (unused - flow generated on-demand)

    Returns:
        Dictionary with merge statistics
    """
    with PhaseResourceTracker("phase5", logger) as tracker:
        merger = TrackMerger(dense_flow_dir=dense_flow_dir)
        result = merger.merge_tracks_iteratively(tracks_dir, frames_dir, output_tracks_dir, dense_flow_dir=dense_flow_dir, resource_tracker=tracker)
        return result
