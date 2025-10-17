"""
Phase 6: Select the best frame per track after merging.

Scoring per frame (per track):
- Combine polygons in that frame for the track:
  - total_area_norm = sum(polygon_area) / frame_area
  - avg_confidence = mean(polygon.score) if available (else 0.0)
  - edge_bonus = 1 if no polygon is within PHASE6_EDGE_TOL_FRAC of the image edge, else 0
- Score = w_area * total_area_norm + w_conf * avg_confidence + w_edge * edge_bonus

Outputs:
- Visualization per track: best frame image with track polygons overlaid and score components text
- JSON per track with components, and a summary JSON across all tracks
"""
import os
import json
import logging
import cv2
import numpy as np
from typing import Dict, Any, List, Tuple, Set, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

from resource_monitor import PhaseResourceTracker

from config import (
    PHASE6_EDGE_TOL_FRAC, PHASE6_AREA_WEIGHT, PHASE6_CONF_WEIGHT, PHASE6_EDGE_WEIGHT
)
from schemas import load_json, save_json
from utils import draw_polygon_overlay, bbox_of_polygon, compute_polygon_iou, should_save_debug_outputs
from phase5_track_merging import TrackMerger

logger = logging.getLogger(__name__)


def _polygon_area(poly: List[List[float]]) -> float:
    if not poly or len(poly) < 3:
        return 0.0
    pts = np.array(poly, dtype=np.float32)
    try:
        return float(cv2.contourArea(pts))
    except Exception:
        return 0.0


def _near_edge(poly: List[List[float]], image_shape: Tuple[int, int], tol_frac: float) -> bool:
    H, W = image_shape
    tol_x = tol_frac * W
    tol_y = tol_frac * H
    # Use bbox check for speed
    x_min, y_min, x_max, y_max = bbox_of_polygon(poly)
    if x_min <= tol_x or y_min <= tol_y:
        return True
    if x_max >= (W - tol_x) or y_max >= (H - tol_y):
        return True
    return False


def _normalize_scores(area_sum: float, frame_area: float) -> float:
    if frame_area <= 0:
        return 0.0
    return max(0.0, min(1.0, area_sum / frame_area))


def _get_frame_image_shape(frames_dir: str, frame_id: int) -> Tuple[int, int]:
    path = os.path.join(frames_dir, f"frame_{frame_id:06d}.png")
    img = cv2.imread(path)
    if img is None:
        return (0, 0)
    return img.shape[:2]


def _collect_polygons_for_frame(track_data: Dict[str, Any], frame_id: int) -> List[Dict[str, Any]]:
    frames = track_data.get('frames')
    if isinstance(frames, list):
        # frames as list of objects {frame_id, polygons: [ [x,y], ... ] }
        for fobj in frames:
            if int(fobj.get('frame_id')) == int(frame_id):
                # Convert to dicts with polygon points
                polygons = []
                for poly_coords in fobj.get('polygons', []):
                    polygons.append({'polygon': poly_coords, 'score': fobj.get('score', 0.0)})
                return polygons
        return []
    elif isinstance(frames, dict):
        return frames.get(str(frame_id), [])
    return []


def _process_track_directory(track_dir_name: str,
                             tracks_dir: str,
                             frames_dir: str,
                             output_dir: str,
                             save_debug: bool) -> Optional[Tuple[int, Dict[str, Any]]]:
    """Process a single track directory and return the computed metadata."""
    if not track_dir_name.startswith('crack_'):
        return None

    parts = track_dir_name.split('_', 1)
    if len(parts) != 2:
        return None

    track_id_str = parts[1]
    try:
        track_id = int(track_id_str)
    except Exception:
        return None

    track_json_path = os.path.join(tracks_dir, track_dir_name, 'track.json')
    if not os.path.exists(track_json_path):
        return None

    try:
        track_data = load_json(track_json_path)
    except Exception:
        return None

    frames_field = track_data.get('frames', {})
    if isinstance(frames_field, list):
        frame_ids = [int(f.get('frame_id')) for f in frames_field if 'frame_id' in f]
    elif isinstance(frames_field, dict):
        frame_ids = [int(fid) for fid in frames_field.keys()]
    else:
        frame_ids = []
    frame_ids = sorted(set(frame_ids))

    best = {
        'frame_id': None,
        'score': -1.0,
        'area_norm': 0.0,
        'avg_conf': 0.0,
        'edge_bonus': 0.0,
        'total_area_px': 0.0
    }

    per_frame_scores: Dict[int, Dict[str, Any]] = {}

    for fid in frame_ids:
        image_shape = _get_frame_image_shape(frames_dir, fid)
        polys = _collect_polygons_for_frame(track_data, fid)
        metrics = _score_frame(polys, image_shape)
        per_frame_scores[fid] = metrics

        if metrics['score'] > best['score']:
            best = {
                'frame_id': fid,
                **metrics
            }

    current_polys_list: List[Dict[str, Any]] = []
    extra_polys_coords: List[List[Tuple[int, int]]] = []
    augmented_polys: List[List[Any]] = []
    current_with_class: List[Dict[str, Any]] = []
    extras_with_class: List[Dict[str, Any]] = []
    combined_with_class: List[Dict[str, Any]] = []
    final_polys_coords: List[List[Tuple[int, int]]] = []
    final_with_class: List[Dict[str, Any]] = []

    if best['frame_id'] is not None:
        ref_fid = best['frame_id']
        img_path = os.path.join(frames_dir, f"frame_{ref_fid:06d}.png")
        img = cv2.imread(img_path)
        H, W = (img.shape[0], img.shape[1]) if img is not None else (0, 0)

        current_polys = _collect_polygons_for_frame(track_data, ref_fid)
        current_polys_list = [{'polygon': p.get('polygon', []), 'score': p.get('score', 0.0)} for p in current_polys]

        raw_path = os.path.join("raw_detections", f"frame_{ref_fid:06d}.json")
        raw_polys_with_class: List[Dict[str, Any]] = []
        if os.path.exists(raw_path):
            try:
                raw_data = load_json(raw_path)
                for det in raw_data.get('detections', []):
                    raw_polys_with_class.append({
                        'polygon': det.get('polygon', []),
                        'class': det.get('class', 'unknown'),
                        'score': det.get('score', 0.0)
                    })
            except Exception:
                raw_polys_with_class = []

        def assign_class_for_polygon(poly_coords: List[List[float]]) -> str:
            """Match a polygon to raw detections via IoU and return class label (or 'unknown')."""
            if not raw_polys_with_class or not poly_coords:
                return 'unknown'
            best_cls = 'unknown'
            best_iou = 0.0
            for r in raw_polys_with_class:
                iou = compute_polygon_iou(poly_coords, r.get('polygon', []))
                if iou > best_iou:
                    best_iou = iou
                    best_cls = r.get('class', 'unknown')
            return best_cls if best_iou >= 0.1 else 'unknown'

        if img is not None and save_debug:
            overlay_current = draw_polygon_overlay(img, current_polys_list)
            txt1 = f"Track {track_id:06d} | Frame {ref_fid:06d} (current)"
            txt2 = (f"Score={best['score']:.4f} | area_norm={best['area_norm']:.3f} "
                    f"avg_conf={best['avg_conf']:.3f} edge={int(best['edge_bonus'])}")
            cv2.putText(overlay_current, txt1, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
            cv2.putText(overlay_current, txt1, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(overlay_current, txt2, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
            cv2.putText(overlay_current, txt2, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            out_img_cur = os.path.join(output_dir, f"crack_{track_id:06d}_best_current.png")
            cv2.imwrite(out_img_cur, overlay_current)

        merger = TrackMerger(enable_visualizations=False)
        dense_flow_dir = os.path.join("keypoint_traces", "dense_flow")
        if os.path.exists(dense_flow_dir):
            merger.dense_flow_dir = dense_flow_dir

        image_shape = (H, W)
        agg = merger.aggregate_track_to_reference(track_data, track_id, ref_fid, frames_dir, image_shape)
        union_pixels: Set[Tuple[int, int]] = agg.get('pixels', set())
        current_pixels: Set[Tuple[int, int]] = agg.get('current_ref_pixels', set())

        def pixels_to_mask(pix: Set[Tuple[int, int]], shape: Tuple[int, int]) -> np.ndarray:
            M = np.zeros(shape, dtype=np.uint8)
            for x, y in pix:
                if 0 <= y < shape[0] and 0 <= x < shape[1]:
                    M[y, x] = 255
            return M

        M_union = pixels_to_mask(union_pixels, (H, W)) if H > 0 and W > 0 else np.zeros((0, 0), dtype=np.uint8)
        M_current = pixels_to_mask(current_pixels, (H, W)) if H > 0 and W > 0 else np.zeros((0, 0), dtype=np.uint8)

        if H > 0 and W > 0:
            M_current_poly = np.zeros((H, W), dtype=np.uint8)
            for p in current_polys_list:
                pts = np.array(p['polygon'], dtype=np.int32)
                if pts.size:
                    cv2.fillPoly(M_current_poly, [pts], 255)
            M_current = np.maximum(M_current, M_current_poly)

        M_extra = cv2.subtract(M_union, M_current) if M_union.size and M_current.size else np.zeros_like(M_union)

        extra_polys_coords_all: List[List[Tuple[int, int]]] = []
        if M_extra.size:
            contours, _ = cv2.findContours(M_extra, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                if cv2.contourArea(cnt) <= 0:
                    continue
                extra_polys_coords_all.append([(int(pt[0][0]), int(pt[0][1])) for pt in cnt])

        extra_polys_coords = []
        if extra_polys_coords_all:
            num_labels_cur, _ = cv2.connectedComponents((M_current > 0).astype(np.uint8), connectivity=8)
            comps_current = max(0, num_labels_cur - 1)

            cur_pts_list = [np.array(p['polygon'], dtype=np.int32) for p in current_polys_list if p.get('polygon')]
            cur_areas = []
            cur_centroids = []
            for pts in cur_pts_list:
                try:
                    cur_areas.append(float(cv2.contourArea(pts)))
                except Exception:
                    cur_areas.append(0.0)
                M = cv2.moments(pts)
                if M['m00'] != 0:
                    cx = M['m10'] / M['m00']
                    cy = M['m01'] / M['m00']
                else:
                    if pts.ndim == 3 and pts.shape[1] > 0:
                        cx = float(np.mean(pts[:, 0, 0]))
                        cy = float(np.mean(pts[:, 0, 1]))
                    else:
                        cx = cy = 0.0
                cur_centroids.append((cx, cy))

            def nearest_current_area(cnt_pts: np.ndarray) -> float:
                if not cur_areas:
                    return 0.0
                Mms = cv2.moments(cnt_pts)
                if Mms['m00'] != 0:
                    ex = Mms['m10'] / Mms['m00']
                    ey = Mms['m01'] / Mms['m00']
                else:
                    if cnt_pts.ndim == 3 and cnt_pts.shape[1] > 0:
                        ex = float(np.mean(cnt_pts[:, 0, 0]))
                        ey = float(np.mean(cnt_pts[:, 0, 1]))
                    else:
                        ex = ey = 0.0
                dists = [np.hypot(ex - cx, ey - cy) for (cx, cy) in cur_centroids] if cur_centroids else []
                if not dists:
                    return 0.0
                idx = int(np.argmin(np.array(dists)))
                return cur_areas[idx] if 0 <= idx < len(cur_areas) else 0.0

            M_extras_filtered = np.zeros((H, W), dtype=np.uint8)
            for poly in extra_polys_coords_all:
                pts = np.array(poly, dtype=np.int32)
                M_e = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(M_e, [pts], 255)
                num_labels_after, _ = cv2.connectedComponents(((M_current | M_e) > 0).astype(np.uint8), connectivity=8)
                comps_after = max(0, num_labels_after - 1)
                bridges = comps_after < comps_current

                try:
                    extra_area = float(cv2.contourArea(pts))
                except Exception:
                    extra_area = 0.0
                base_area = nearest_current_area(pts)
                significant = (base_area > 0 and (extra_area >= 0.1 * base_area))

                if bridges or significant:
                    extra_polys_coords.append(poly)
                    cv2.fillPoly(M_extras_filtered, [pts], 255)
        else:
            M_extras_filtered = np.zeros((H, W), dtype=np.uint8)

        augmented_polys = [p['polygon'] for p in current_polys_list]
        augmented_polys.extend(extra_polys_coords)

        current_with_class = []
        for p in current_polys_list:
            cls = assign_class_for_polygon(p['polygon'])
            current_with_class.append({'polygon': p['polygon'], 'class': cls, 'score': p.get('score', 0.0)})

        cls_counts: Dict[str, int] = {}
        for obj in current_with_class:
            cls_counts[obj['class']] = cls_counts.get(obj['class'], 0) + 1
        majority_class = max(cls_counts, key=cls_counts.get) if cls_counts else 'unknown'

        extras_with_class = []
        for poly in extra_polys_coords:
            cls = assign_class_for_polygon(poly)
            if cls == 'unknown':
                cls = majority_class
            extras_with_class.append({'polygon': poly, 'class': cls})

        combined_with_class = current_with_class + extras_with_class

        if img is not None and extra_polys_coords and save_debug:
            overlay_extras = img.copy()
            extra_color = (0, 255, 255)
            for poly in extra_polys_coords:
                pts = np.array(poly, dtype=np.int32)
                mask = np.zeros(overlay_extras.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                overlay_extras[mask > 0] = cv2.addWeighted(
                    overlay_extras, 0.6,
                    np.full_like(overlay_extras, extra_color), 0.4, 0
                )[mask > 0]
                cv2.polylines(overlay_extras, [pts], isClosed=True, color=(255, 255, 255),
                              thickness=max(1, W // 1000 if W > 0 else 2))
            txt_ex = f"Track {track_id:06d} | Frame {ref_fid:06d} (projected extras only)"
            cv2.putText(overlay_extras, txt_ex, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
            cv2.putText(overlay_extras, txt_ex, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            out_img_ex = os.path.join(output_dir, f"crack_{track_id:06d}_best_extras.png")
            cv2.imwrite(out_img_ex, overlay_extras)

        if img is not None and save_debug:
            overlay_aug = draw_polygon_overlay(
                img,
                [{'polygon': poly, 'score': 0.0} for poly in [p['polygon'] for p in current_polys_list]]
            )
            if extra_polys_coords:
                extra_color = (0, 255, 255)
                overlay_aug2 = overlay_aug.copy()
                for poly in extra_polys_coords:
                    pts = np.array(poly, dtype=np.int32)
                    mask = np.zeros(overlay_aug2.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(mask, [pts], 255)
                    overlay_aug2[mask > 0] = cv2.addWeighted(
                        overlay_aug2, 0.6,
                        np.full_like(overlay_aug2, extra_color), 0.4, 0
                    )[mask > 0]
                    cv2.polylines(overlay_aug2, [pts], isClosed=True, color=(255, 255, 255),
                                  thickness=max(1, W // 1000 if W > 0 else 2))
                overlay_aug = overlay_aug2

            txt = f"Track {track_id:06d} | Frame {ref_fid:06d} (current + projected extras)"
            cv2.putText(overlay_aug, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
            cv2.putText(overlay_aug, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            out_img_aug = os.path.join(output_dir, f"crack_{track_id:06d}_best_augmented.png")
            cv2.imwrite(out_img_aug, overlay_aug)

        if H > 0 and W > 0:
            M_final = np.maximum(M_current, M_extras_filtered)
            contours, _ = cv2.findContours(M_final, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in contours:
                if cv2.contourArea(cnt) <= 0:
                    continue
                final_polys_coords.append([(int(pt[0][0]), int(pt[0][1])) for pt in cnt])

            final_with_class = []
            for poly in final_polys_coords:
                cls = assign_class_for_polygon(poly)
                if cls == 'unknown':
                    cls = majority_class
                final_with_class.append({'polygon': poly, 'class': cls})

            if img is not None and final_polys_coords and save_debug:
                overlay_final = img.copy()
                final_color = (0, 200, 0)
                for poly in final_polys_coords:
                    pts = np.array(poly, dtype=np.int32)
                    mask = np.zeros(overlay_final.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(mask, [pts], 255)
                    overlay_final[mask > 0] = cv2.addWeighted(
                        overlay_final, 0.6,
                        np.full_like(overlay_final, final_color), 0.4, 0
                    )[mask > 0]
                    cv2.polylines(overlay_final, [pts], isClosed=True, color=final_color,
                                  thickness=max(1, W // 1000 if W > 0 else 2))
                txt_final = f"Track {track_id:06d} | Frame {ref_fid:06d} (final merged)"
                cv2.putText(overlay_final, txt_final, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
                cv2.putText(overlay_final, txt_final, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                out_img_final = os.path.join(output_dir, f"crack_{track_id:06d}_best_final.png")
                cv2.imwrite(out_img_final, overlay_final)

    track_result = {
        'track_id': track_id,
        'best': best,
        'per_frame': per_frame_scores,
        'weights': {
            'area': PHASE6_AREA_WEIGHT,
            'confidence': PHASE6_CONF_WEIGHT,
            'edge': PHASE6_EDGE_WEIGHT
        },
        'edge_tol_frac': PHASE6_EDGE_TOL_FRAC
    }

    if best['frame_id'] is not None:
        track_result['best_augmented'] = {
            'frame_id': best['frame_id'],
            'polygons_current': [p['polygon'] for p in current_polys_list],
            'polygons_projected_extras': extra_polys_coords,
            'polygons_combined': augmented_polys,
            'polygons_current_with_class': current_with_class,
            'polygons_projected_extras_with_class': extras_with_class,
            'polygons_combined_with_class': combined_with_class,
        }

        track_result['best_final'] = {
            'frame_id': best['frame_id'],
            'polygons': final_polys_coords,
            'polygons_with_class': final_with_class
        }

        save_json({'track_id': track_id, 'frame_id': best['frame_id'], 'polygons': track_result['best_final']['polygons']},
                  os.path.join(output_dir, f"crack_{track_id:06d}_best_final.json"))

    save_json(track_result, os.path.join(output_dir, f"crack_{track_id:06d}_best.json"))
    return track_id, track_result


def _score_frame(polygons: List[Dict[str, Any]], image_shape: Tuple[int, int]) -> Dict[str, Any]:
    H, W = image_shape
    if H <= 0 or W <= 0:
        return {'area_norm': 0.0, 'avg_conf': 0.0, 'edge_bonus': 0.0, 'score': 0.0}

    total_area = 0.0
    confidences = []
    near_edge_any = False

    for poly in polygons:
        coords = poly.get('polygon', [])
        if not coords:
            continue
        total_area += _polygon_area(coords)
        conf = float(poly.get('score', 0.0))
        if np.isnan(conf) or np.isinf(conf):
            conf = 0.0
        confidences.append(conf)
        if _near_edge(coords, (H, W), PHASE6_EDGE_TOL_FRAC):
            near_edge_any = True

    frame_area = float(H * W)
    area_norm = _normalize_scores(total_area, frame_area)
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    edge_bonus = 0.0 if near_edge_any else 1.0

    score = (PHASE6_AREA_WEIGHT * area_norm +
             PHASE6_CONF_WEIGHT * avg_conf +
             PHASE6_EDGE_WEIGHT * edge_bonus)

    return {
        'area_norm': area_norm,
        'avg_conf': avg_conf,
        'edge_bonus': edge_bonus,
        'score': score,
        'total_area_px': total_area
    }


def select_best_frames(tracks_dir: str = "tracks_post_merge_2",
                       frames_dir: str = "video_frames",
                       output_dir: str = "phase6_best_frames",
                       num_workers: Optional[int] = None) -> Dict[str, Any]:
    with PhaseResourceTracker("phase6", logger) as tracker:
        os.makedirs(output_dir, exist_ok=True)

        track_dirs = sorted([d for d in os.listdir(tracks_dir) if d.startswith('crack_')])
        results: Dict[int, Dict[str, Any]] = {}
        save_debug = should_save_debug_outputs()

        if track_dirs:
            if num_workers is None:
                cpu_count = os.cpu_count() or 1
                throttled = max(1, cpu_count - 3)
                max_workers = min(len(track_dirs), throttled)
                logger.info(
                    "[Phase6] Using %d workers (cpu_count=%d, throttle=1/3)",
                    max_workers,
                    cpu_count,
                )
            else:
                max_workers = max(1, num_workers)

            if max_workers <= 1:
                for idx, td in enumerate(track_dirs, 1):
                    processed = _process_track_directory(td, tracks_dir, frames_dir, output_dir, save_debug)
                    if processed is None:
                        continue
                    track_id, track_result = processed
                    results[track_id] = track_result
                    if idx % 10 == 0:
                        tracker.record()
            else:
                pending_tracks = {td: td for td in track_dirs}
                fallback_due_to_pool = False

                try:
                    with ProcessPoolExecutor(max_workers=max_workers) as executor:
                        futures = {
                            executor.submit(_process_track_directory, td, tracks_dir, frames_dir, output_dir, save_debug): td
                            for td in track_dirs
                        }
                        for processed_idx, future in enumerate(as_completed(futures), 1):
                            td = futures[future]
                            try:
                                processed = future.result()
                                if processed is None:
                                    pending_tracks.pop(td, None)
                                    continue
                                track_id, track_result = processed
                                results[track_id] = track_result
                                pending_tracks.pop(td, None)
                            except Exception as exc:  # noqa: BLE001
                                logger.error("[Phase6] Worker failed for track %s: %s", td, exc)
                                if isinstance(exc, BrokenProcessPool):
                                    fallback_due_to_pool = True
                                    break
                                pending_tracks.pop(td, None)
                                try:
                                    processed = _process_track_directory(td, tracks_dir, frames_dir, output_dir, save_debug)
                                    if processed:
                                        track_id, track_result = processed
                                        results[track_id] = track_result
                                except Exception as inline_exc:  # noqa: BLE001
                                    logger.error("[Phase6] Inline retry failed for track %s: %s", td, inline_exc)
                            if processed_idx % 10 == 0:
                                tracker.record()
                except BrokenProcessPool as exc:
                    logger.warning("[Phase6] Process pool unusable: %s", exc)
                    fallback_due_to_pool = True

                if fallback_due_to_pool and pending_tracks:
                    logger.warning("[Phase6] Falling back to inline processing for %d tracks", len(pending_tracks))
                    for idx, td in enumerate(list(pending_tracks.keys()), 1):
                        try:
                            processed = _process_track_directory(td, tracks_dir, frames_dir, output_dir, save_debug)
                            if processed:
                                track_id, track_result = processed
                                results[track_id] = track_result
                        except Exception as inline_exc:  # noqa: BLE001
                            logger.error("[Phase6] Inline fallback failed for track %s: %s", td, inline_exc)
                        if idx % 10 == 0:
                            tracker.record()

        summary = {
            'tracks_processed': len(results),
            'output_dir': output_dir,
            'scoring_weights': {
                'area': PHASE6_AREA_WEIGHT,
                'confidence': PHASE6_CONF_WEIGHT,
                'edge': PHASE6_EDGE_WEIGHT
            },
            'edge_tol_frac': PHASE6_EDGE_TOL_FRAC
        }
        save_json(summary, os.path.join(output_dir, 'summary.json'))
        tracker.record()
        return summary
