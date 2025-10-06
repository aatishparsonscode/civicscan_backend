import cv2
import numpy as np
import json
import os
import tkinter as tk
from tkinter import filedialog
import time

class PaperHomographyAnnotator:
    def __init__(self, paper_width_mm=215.9, paper_height_mm=279.4, frame_gap=10):
        self.paper_width_mm = paper_width_mm
        self.paper_height_mm = paper_height_mm
        self.frame_gap = frame_gap
        self.frames = []
        self.annotations = []

    def extract_frames_from_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Cannot open video")

        frames = []
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % self.frame_gap == 0:
                frames.append((idx, frame.copy()))
            idx += 1
        cap.release()
        self.frames = frames
        return frames

    def load_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise RuntimeError("Cannot load image")
        self.frames = [(0, img)]
        return self.frames

    def select_corners(self, frame):
        return self._snap_to_corner_selection(frame)

    def _snap_to_corner_selection(self, frame):
        # Pre-compute global corner detection for snapping
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        global_corners = cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.01, minDistance=10)

        if global_corners is not None:
            global_corners = global_corners.reshape(-1, 2)
        else:
            global_corners = np.empty((0, 2), dtype=np.float32)

        self.selected_corners = []
        self.original_frame = frame.copy()
        self.display_frame = frame.copy()
        self.snap_radius = 30  # in on-screen pixels
        self.mouse_pos_img = None   # mouse in image/original coordinates
        self.mouse_pos_disp = None  # mouse in display/window coordinates
        self.hover_snap_target = None

        # Local hover-driven corner detection state
        local_corners = np.empty((0, 2), dtype=np.float32)
        local_roi_rect = None  # (x0,y0,x1,y1)
        hover_stationary_threshold_s = 0.5
        last_mouse_move_ts = time.time()
        last_local_detect_center = None
        local_roi_size = 160  # side length in image pixels

        def get_active_corners():
            if len(local_corners) > 0:
                return np.vstack([global_corners, local_corners]) if len(global_corners) > 0 else local_corners
            return global_corners

        # Zoom / pan state for this view
        H, W = frame.shape[:2]
        self._view_zoom = 1.0
        self._view_min_zoom = 1.0
        self._view_max_zoom = 10.0
        self._view_origin = np.array([0.0, 0.0], dtype=float)  # top-left (x,y) in image coordinates
        self._view_size_disp = np.array([W, H], dtype=int)      # display size (width,height)

        def _view_size_img():
            # Image-space size corresponding to displayed window at current zoom
            vw = max(1, int(round(self._view_size_disp[0] / self._view_zoom)))
            vh = max(1, int(round(self._view_size_disp[1] / self._view_zoom)))
            return np.array([vw, vh], dtype=int)

        def _clamp_origin():
            vw, vh = _view_size_img()
            max_x = max(0, W - vw)
            max_y = max(0, H - vh)
            self._view_origin[0] = float(np.clip(self._view_origin[0], 0, max_x))
            self._view_origin[1] = float(np.clip(self._view_origin[1], 0, max_y))

        def _to_img_coords(x_disp, y_disp):
            # Map display/window coords to image coords
            x_img = self._view_origin[0] + (x_disp / self._view_zoom)
            y_img = self._view_origin[1] + (y_disp / self._view_zoom)
            return np.array([x_img, y_img], dtype=float)

        def _make_display_from_canvas(canvas_img):
            # Crop ROI from canvas in image coords and resize to display size
            vw, vh = _view_size_img()
            x0 = int(round(self._view_origin[0]))
            y0 = int(round(self._view_origin[1]))
            x0 = max(0, min(x0, W - vw))
            y0 = max(0, min(y0, H - vh))
            roi = canvas_img[y0:y0+vh, x0:x0+vw]
            if roi.shape[0] <= 0 or roi.shape[1] <= 0:
                # Fallback to full image if something odd happened
                roi = canvas_img
            disp = cv2.resize(roi, (self._view_size_disp[0], self._view_size_disp[1]), interpolation=cv2.INTER_LINEAR)
            return disp

        def _zoom_at(pivot_disp_xy, factor):
            # Zoom keeping pivot point stable
            old_zoom = self._view_zoom
            new_zoom = float(np.clip(old_zoom * factor, self._view_min_zoom, self._view_max_zoom))
            if abs(new_zoom - old_zoom) < 1e-6:
                return
            # Compute pivot in image coords under old zoom
            pivot_img = _to_img_coords(pivot_disp_xy[0], pivot_disp_xy[1])
            # New origin so that pivot stays at same display location
            new_origin_x = pivot_img[0] - (pivot_disp_xy[0] / new_zoom)
            new_origin_y = pivot_img[1] - (pivot_disp_xy[1] / new_zoom)
            self._view_zoom = new_zoom
            self._view_origin = np.array([new_origin_x, new_origin_y], dtype=float)
            _clamp_origin()

        # Corner colors and labels
        self.corner_colors = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 128, 0)]  # Magenta, Cyan, Yellow, Orange
        self.corner_labels = ['TL', 'TR', 'BR', 'BL']

        def mouse_callback(event, x, y, _flags, _param):
            nonlocal last_mouse_move_ts
            if event == cv2.EVENT_MOUSEMOVE:
                self.mouse_pos_disp = np.array([x, y])
                self.mouse_pos_img = _to_img_coords(x, y)
                last_mouse_move_ts = time.time()
                # Find potential snap target for hover feedback
                radius_img = self.snap_radius / self._view_zoom
                self.hover_snap_target = self._find_nearest_corner(self.mouse_pos_img, get_active_corners(), radius_img)
                self._redraw_corner_selection()
            elif event == cv2.EVENT_LBUTTONDOWN:
                # First, check UI buttons (display coordinates)
                if hasattr(self, '_ui_measure_btn_rect_disp'):
                    x0, y0, x1, y1 = self._ui_measure_btn_rect_disp
                    if x0 <= x <= x1 and y0 <= y <= y1:
                        if getattr(self, '_ui_measure_enabled', False):
                            try:
                                print("→ Opening measurement mode...")
                                H = self.compute_homography(np.array(self.selected_corners, dtype=np.float32))
                                res = self.measure_distance(self.original_frame, H)
                                # res may be (None, None, None) if user pressed Back button
                                if res is not None and all(v is not None for v in res):
                                    dist, w1, w2 = res
                                    print(f"Measured distance: {dist:.2f} mm between {w1} and {w2}")
                            except RuntimeError as e:
                                print(f"Measurement cancelled: {e}")
                            self._redraw_corner_selection()
                        else:
                            print("⚠️  Select all 4 corners to enable measurement.")
                        return

                if len(self.selected_corners) < 4:
                    # Find nearest corner within snap radius
                    click_point_img = _to_img_coords(x, y)
                    radius_img = self.snap_radius / self._view_zoom
                    snapped_corner = self._find_nearest_corner(click_point_img, get_active_corners(), radius_img)

                    if snapped_corner is not None:
                        self.selected_corners.append(snapped_corner.astype(np.float32))
                        corner_name = self.corner_labels[len(self.selected_corners)-1]
                        print(f"✓ Corner {len(self.selected_corners)} ({corner_name}) snapped to detected corner at {snapped_corner}")
                    else:
                        # No corner found, use click location
                        self.selected_corners.append(click_point_img.astype(np.float32))
                        corner_name = self.corner_labels[len(self.selected_corners)-1]
                        print(f"✓ Corner {len(self.selected_corners)} ({corner_name}) manually placed at ({int(click_point_img[0])}, {int(click_point_img[1])})")

                    # Show progress
                    if len(self.selected_corners) < 4:
                        next_corner = self.corner_labels[len(self.selected_corners)]
                        print(f"   → Next: Select {next_corner} (corner {len(self.selected_corners)+1}/4)")
                    else:
                        print(f"   → All corners selected! Press SPACE to confirm or click MEASURE.")

                    self._redraw_corner_selection()

        def _redraw_corner_selection():
            # Draw overlays in image/original coordinates on a canvas
            canvas = self.original_frame.copy()

            # Draw detected corners as reference (smaller, blue)
            if len(global_corners) > 0:
                for corner in global_corners:
                    cpt = tuple(corner.astype(int))
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._view_zoom))), (255, 100, 100), -1)
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._view_zoom))), (255, 255, 255), 1)

            # Draw locally detected corners and ROI
            if len(local_corners) > 0:
                for corner in local_corners:
                    cpt = tuple(corner.astype(int))
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._view_zoom))), (100, 255, 100), -1)
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._view_zoom))), (255, 255, 255), 1)
            if local_roi_rect is not None:
                x0, y0, x1, y1 = map(int, local_roi_rect)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (100, 255, 100), 1)

            # Draw hover feedback
            if self.mouse_pos_img is not None:
                # Draw crosshairs at mouse position (on canvas)
                mouse_int = tuple(self.mouse_pos_img.astype(int))
                cross = max(1, int(round(10 / self._view_zoom)))
                cv2.line(canvas, (mouse_int[0]-cross, mouse_int[1]), (mouse_int[0]+cross, mouse_int[1]), (200, 200, 200), 1)
                cv2.line(canvas, (mouse_int[0], mouse_int[1]-cross), (mouse_int[0], mouse_int[1]+cross), (200, 200, 200), 1)

                # Show snap radius and target
                if self.hover_snap_target is not None:
                    target_int = tuple(self.hover_snap_target.astype(int))
                    # Draw snap radius circle (scale radius to image-space)
                    rad_img = max(1, int(round(self.snap_radius / self._view_zoom)))
                    cv2.circle(canvas, target_int, rad_img, (0, 255, 255), 1)
                    # Highlight snap target
                    cv2.circle(canvas, target_int, max(1, int(round(8 / self._view_zoom))), (0, 255, 255), 2)
                    cv2.circle(canvas, target_int, max(1, int(round(6 / self._view_zoom))), (255, 255, 255), -1)
                    # Draw line to show snapping
                    cv2.line(canvas, mouse_int, target_int, (0, 255, 255), 1)

                    # Show distance
                    dist = np.linalg.norm(self.mouse_pos_img - self.hover_snap_target)
                    cv2.putText(canvas, f"{dist:.0f}px",
                               (target_int[0]+max(1, int(round(15 / self._view_zoom))), target_int[1]-max(1, int(round(15 / self._view_zoom)))),
                               cv2.FONT_HERSHEY_SIMPLEX, max(0.2, 0.4 / self._view_zoom), (0, 255, 255), 1)
                else:
                    # Show where manual point would be placed
                    cv2.circle(canvas, mouse_int, max(1, int(round(6 / self._view_zoom))), (200, 200, 200), 1)

            # Draw selected corners with distinct colors and labels
            for i, corner in enumerate(self.selected_corners):
                color = self.corner_colors[i]
                corner_int = tuple(corner.astype(int))

                # Draw large, visible point (scale sizes with zoom so screen size stays readable)
                r_outer = max(2, int(round(12 / self._view_zoom)))
                r_mid = max(1, int(round(12 / self._view_zoom)))
                r_inner = max(1, int(round(8 / self._view_zoom)))
                cv2.circle(canvas, corner_int, r_outer, color, -1)
                cv2.circle(canvas, corner_int, r_mid, (255, 255, 255), 2)
                cv2.circle(canvas, corner_int, r_inner, (0, 0, 0), 1)

                # Draw corner label
                label = f"{i+1}:{self.corner_labels[i]}"
                cv2.putText(canvas, label,
                           (corner_int[0]+max(1, int(round(20 / self._view_zoom))), corner_int[1]-max(1, int(round(10 / self._view_zoom)))),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._view_zoom), color, 2)
                cv2.putText(canvas, label,
                           (corner_int[0]+max(1, int(round(20 / self._view_zoom))), corner_int[1]-max(1, int(round(10 / self._view_zoom)))),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._view_zoom), (0, 0, 0), 1)

            # Draw connecting lines between selected points to show paper outline
            if len(self.selected_corners) >= 2:
                for i in range(len(self.selected_corners)):
                    if i < len(self.selected_corners) - 1:
                        pt1 = tuple(self.selected_corners[i].astype(int))
                        pt2 = tuple(self.selected_corners[i+1].astype(int))
                        cv2.line(canvas, pt1, pt2, (0, 255, 0), 2)
                # Close the rectangle if we have 4 points
                if len(self.selected_corners) == 4:
                    pt1 = tuple(self.selected_corners[3].astype(int))
                    pt2 = tuple(self.selected_corners[0].astype(int))
                    cv2.line(canvas, pt1, pt2, (0, 255, 0), 2)

            # Build display frame from canvas with current view/zoom
            self.display_frame = _make_display_from_canvas(canvas)

            # Draw status information on display frame
            status_text = f"Points: {len(self.selected_corners)}/4 | Zoom: {self._view_zoom:.2f}x"
            if len(self.selected_corners) < 4:
                next_corner = self.corner_labels[len(self.selected_corners)]
                status_text += f" | Next: {next_corner}"

            cv2.putText(self.display_frame, status_text, (10, self.display_frame.shape[0] - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(self.display_frame, status_text, (10, self.display_frame.shape[0] - 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Draw help text if enabled
            if self.show_help:
                self._draw_help_text()

            # UI: Measure button (top-right). Enabled only when 4 corners selected
            disp_h, disp_w = self.display_frame.shape[:2]
            btn_w, btn_h = 140, 36
            x1 = disp_w - 10
            x0 = x1 - btn_w
            y0 = 10
            y1 = y0 + btn_h
            self._ui_measure_btn_rect_disp = (x0, y0, x1, y1)
            self._ui_measure_enabled = (len(self.selected_corners) == 4)
            bg_color = (60, 180, 75) if self._ui_measure_enabled else (100, 100, 100)
            cv2.rectangle(self.display_frame, (x0, y0), (x1, y1), bg_color, -1)
            cv2.rectangle(self.display_frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
            label = "MEASURE"
            cv2.putText(self.display_frame, label, (x0 + 14, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(self.display_frame, label, (x0 + 14, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow("Snap to Corner Selection", self.display_frame)

        def _draw_help_text():
            help_lines = [
                "PAPER CORNER SELECTION:",
                "• Move mouse to see snap targets (yellow circles)",
                "• Hover ~0.5s to refine corners near cursor (green dots)",
                "• Click near blue/green dots to snap",
                "• Click anywhere else for manual placement",
                "• Select in order: TL → TR → BR → BL",
                "",
                "CONTROLS:",
                "• Click: Add point (4 total needed)",
                "• U: Undo last point",
                "• R: Reset all points",
                "• +/-: Zoom in/out, 0/1: Reset zoom",
                "• Arrow keys: Pan view",
                "• H: Toggle this help",
                "• SPACE: Confirm selection",
                "• ESC: Cancel"
            ]

            # Draw semi-transparent background for help text
            help_height = len(help_lines) * 22 + 20
            help_width = 400
            overlay = self.display_frame.copy()
            cv2.rectangle(overlay, (5, 5), (help_width, help_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, self.display_frame, 0.3, 0, self.display_frame)

            y_start = 25
            for i, line in enumerate(help_lines):
                y = y_start + i * 22
                if line.startswith("PAPER") or line.startswith("CONTROLS"):
                    # Header text in bright color
                    cv2.putText(self.display_frame, line, (10, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                elif line == "":
                    continue  # Skip empty lines
                else:
                    # Regular help text
                    cv2.putText(self.display_frame, line, (10, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        self._redraw_corner_selection = _redraw_corner_selection
        self._draw_help_text = _draw_help_text

        self.show_help = True
        cv2.namedWindow("Snap to Corner Selection")
        cv2.setMouseCallback("Snap to Corner Selection", mouse_callback)

        # Initial draw
        self._redraw_corner_selection()

        print("\n=== Paper Corner Selection Mode ===")
        print("📍 Visual Guide:")
        print("  • Blue dots: Global detected corners (snap targets)")
        print("  • Green dots: Locally refined corners after hover")
        print("  • Yellow circle: Hover snap preview")
        print("  • Colored points: Selected corners (TL=Magenta, TR=Cyan, BR=Yellow, BL=Orange)")
        print("  • Green lines: Paper outline preview")
        print("\n🎯 Instructions:")
        print("  1. Move mouse to see potential snap targets")
        print("  2. Click near corners to snap, or anywhere for manual placement")
        print("  3. Select 4 corners in order: Top-Left → Top-Right → Bottom-Right → Bottom-Left")
        print("  4. Press SPACE when all 4 corners are selected")
        print("     or click the MEASURE button to switch to measurement mode")
        print("\n⌨️  Controls: +/- Zoom, Arrows Pan, 0 Reset, U Undo, R Reset, H Help, SPACE Confirm, ESC Cancel")

        while True:
            key = cv2.waitKeyEx(1)
            k8 = key & 0xFF

            # Common extended key sets for arrows across platforms
            LEFT_KEYS = {2424832, 65361, 63234}
            RIGHT_KEYS = {2555904, 65363, 63235}
            UP_KEYS = {2490368, 65362, 63232}
            DOWN_KEYS = {2621440, 65364, 63233}

            if k8 == 32:  # SPACE
                if len(self.selected_corners) == 4:
                    print("✅ Confirmed! Paper corners selected successfully.")
                    break
                else:
                    missing = 4 - len(self.selected_corners)
                    next_corner = self.corner_labels[len(self.selected_corners)]
                    print(f"⚠️  Need 4 corners total. Currently have {len(self.selected_corners)}. Next: {next_corner}")
            elif k8 == 27:  # ESC
                print("❌ Corner selection cancelled by user")
                cv2.destroyAllWindows()
                raise RuntimeError("Corner selection cancelled")
            elif k8 in (ord('+'), ord('=')):  # Zoom in
                pivot = self.mouse_pos_disp if self.mouse_pos_disp is not None else np.array([self.display_frame.shape[1] / 2, self.display_frame.shape[0] / 2])
                _zoom_at(pivot, 1.25)
                self._redraw_corner_selection()
            elif k8 in (ord('-'), ord('_')):  # Zoom out (min 1x)
                pivot = self.mouse_pos_disp if self.mouse_pos_disp is not None else np.array([self.display_frame.shape[1] / 2, self.display_frame.shape[0] / 2])
                _zoom_at(pivot, 1.0/1.25)
                self._redraw_corner_selection()
            elif k8 in (ord('0'), ord('1')):  # Reset zoom
                self._view_zoom = 1.0
                self._view_origin = np.array([0.0, 0.0])
                self._redraw_corner_selection()
            elif key in LEFT_KEYS or (k8 == 81):  # LEFT arrow pan
                step = 50.0 / self._view_zoom
                self._view_origin[0] -= step
                _clamp_origin()
                self._redraw_corner_selection()
            elif key in RIGHT_KEYS or (k8 == 83):  # RIGHT arrow pan
                step = 50.0 / self._view_zoom
                self._view_origin[0] += step
                _clamp_origin()
                self._redraw_corner_selection()
            elif key in UP_KEYS or (k8 == 82):  # UP arrow pan
                step = 50.0 / self._view_zoom
                self._view_origin[1] -= step
                _clamp_origin()
                self._redraw_corner_selection()
            elif key in DOWN_KEYS or (k8 == 84):  # DOWN arrow pan
                step = 50.0 / self._view_zoom
                self._view_origin[1] += step
                _clamp_origin()
                self._redraw_corner_selection()
            elif k8 == ord('u') or k8 == ord('U'):  # Undo last point
                if self.selected_corners:
                    removed = self.selected_corners.pop()
                    corner_name = self.corner_labels[len(self.selected_corners)] if len(self.selected_corners) < 4 else "last"
                    print(f"↶ Undid {corner_name} corner: {removed}")
                    if len(self.selected_corners) > 0:
                        next_corner = self.corner_labels[len(self.selected_corners)]
                        print(f"   → Next: Select {next_corner} (corner {len(self.selected_corners)+1}/4)")
                    else:
                        print(f"   → Next: Select TL (corner 1/4)")
                    self._redraw_corner_selection()
                else:
                    print("⚠️  No points to remove")
            elif k8 == ord('r') or k8 == ord('R'):  # Reset all points
                if self.selected_corners:
                    self.selected_corners.clear()
                    print("🔄 All points reset")
                    print(f"   → Next: Select TL (corner 1/4)")
                    self._redraw_corner_selection()
                else:
                    print("⚠️  No points to reset")
            elif k8 == ord('h') or k8 == ord('H'):  # Toggle help
                self.show_help = not self.show_help
                self._redraw_corner_selection()

            # Hover-triggered local corner detection (after stationary hover)
            if self.mouse_pos_img is not None and (time.time() - last_mouse_move_ts) >= hover_stationary_threshold_s:
                if last_local_detect_center is None or np.linalg.norm(self.mouse_pos_img - last_local_detect_center) > (local_roi_size * 0.25):
                    cx, cy = self.mouse_pos_img
                    half = local_roi_size // 2
                    x0 = int(max(0, min(self.original_frame.shape[1] - 1, cx - half)))
                    y0 = int(max(0, min(self.original_frame.shape[0] - 1, cy - half)))
                    x1 = int(min(self.original_frame.shape[1], x0 + local_roi_size))
                    y1 = int(min(self.original_frame.shape[0], y0 + local_roi_size))
                    roi_gray = gray[y0:y1, x0:x1]
                    found = cv2.goodFeaturesToTrack(roi_gray, maxCorners=150, qualityLevel=0.01, minDistance=7)
                    if found is not None:
                        found = found.reshape(-1, 2)
                        found[:, 0] += x0
                        found[:, 1] += y0
                        local_corners = found.astype(np.float32)
                    else:
                        local_corners = np.empty((0, 2), dtype=np.float32)
                    local_roi_rect = (x0, y0, x1, y1)
                    last_local_detect_center = self.mouse_pos_img.copy()
                    # Update snap target against combined corners
                    radius_img = self.snap_radius / self._view_zoom
                    self.hover_snap_target = self._find_nearest_corner(self.mouse_pos_img, get_active_corners(), radius_img)
                    self._redraw_corner_selection()

        cv2.destroyAllWindows()
        if len(self.selected_corners) != 4:
            raise RuntimeError("Need exactly 4 corners")

        return np.array(self.selected_corners, dtype=np.float32)

    def _find_nearest_corner(self, click_point, corners, radius):
        if len(corners) == 0:
            return None

        distances = np.linalg.norm(corners - click_point, axis=1)
        min_idx = np.argmin(distances)

        if distances[min_idx] <= radius:
            return corners[min_idx]
        return None

    def _order_corners(self, pts):
        # Order points: top-left, top-right, bottom-right, bottom-left
        rect = np.zeros((4, 2), dtype=np.float32)

        # Sum and difference to find corners
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)

        rect[0] = pts[np.argmin(s)]      # top-left (smallest sum)
        rect[2] = pts[np.argmax(s)]      # bottom-right (largest sum)
        rect[1] = pts[np.argmin(diff)]   # top-right (smallest diff)
        rect[3] = pts[np.argmax(diff)]   # bottom-left (largest diff)

        return rect

    def _manual_corner_selection(self, frame):
        self.points = []
        self.temp_frame = frame.copy()

        def mouse_callback(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(self.points) < 4:
                    self.points.append([x, y])
                    cv2.circle(self.temp_frame, (x, y), 5, (0, 255, 0), -1)
                    cv2.putText(self.temp_frame, str(len(self.points)), (x+10, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    cv2.imshow("Manual Corner Selection", self.temp_frame)

        cv2.namedWindow("Manual Corner Selection")
        cv2.setMouseCallback("Manual Corner Selection", mouse_callback)
        cv2.imshow("Manual Corner Selection", self.temp_frame)

        print("Click 4 corners of the paper in order: top-left, top-right, bottom-right, bottom-left")
        print("Press SPACE when done, ESC to cancel")

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE
                break
            elif key == 27:  # ESC
                cv2.destroyAllWindows()
                raise RuntimeError("Corner selection cancelled")

        cv2.destroyAllWindows()
        if len(self.points) != 4:
            raise RuntimeError("Need exactly 4 corners")
        return np.array(self.points, dtype=np.float32)

    def compute_homography(self, pixel_pts):
        world_pts = np.array([
            [0, 0],
            [self.paper_width_mm, 0],
            [self.paper_width_mm, self.paper_height_mm],
            [0, self.paper_height_mm]
        ], dtype=np.float32)

        H, _ = cv2.findHomography(pixel_pts, world_pts, method=0)
        return H

    def transform_point(self, pt, H):
        px = np.array([pt[0], pt[1], 1.0])
        wx = H @ px
        wx /= wx[2]
        return [float(wx[0]), float(wx[1])]

    def measure_distance(self, frame, H):
        # Pre-compute global corner detection for snapping
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        global_corners = cv2.goodFeaturesToTrack(gray, maxCorners=200, qualityLevel=0.01, minDistance=10)

        if global_corners is not None:
            global_corners = global_corners.reshape(-1, 2)
        else:
            global_corners = np.empty((0, 2), dtype=np.float32)

        self.measure_points = []
        self.original_measure_frame = frame.copy()
        self.measure_frame = frame.copy()
        self.show_measure_help = True
        self.measure_mouse_pos_img = None
        self.measure_mouse_pos_disp = None
        self.measure_hover_snap_target = None

        # Zoom / pan state for measurement view
        Hh, Ww = frame.shape[:2]
        self._m_view_zoom = 1.0
        self._m_view_min_zoom = 1.0
        self._m_view_max_zoom = 10.0
        self._m_view_origin = np.array([0.0, 0.0], dtype=float)
        self._m_view_size_disp = np.array([Ww, Hh], dtype=int)

        def _m_view_size_img():
            vw = max(1, int(round(self._m_view_size_disp[0] / self._m_view_zoom)))
            vh = max(1, int(round(self._m_view_size_disp[1] / self._m_view_zoom)))
            return np.array([vw, vh], dtype=int)

        def _m_clamp_origin():
            vw, vh = _m_view_size_img()
            max_x = max(0, Ww - vw)
            max_y = max(0, Hh - vh)
            self._m_view_origin[0] = float(np.clip(self._m_view_origin[0], 0, max_x))
            self._m_view_origin[1] = float(np.clip(self._m_view_origin[1], 0, max_y))

        def _m_to_img_coords(x_disp, y_disp):
            x_img = self._m_view_origin[0] + (x_disp / self._m_view_zoom)
            y_img = self._m_view_origin[1] + (y_disp / self._m_view_zoom)
            return np.array([x_img, y_img], dtype=float)

        def _m_make_display_from_canvas(canvas_img):
            vw, vh = _m_view_size_img()
            x0 = int(round(self._m_view_origin[0]))
            y0 = int(round(self._m_view_origin[1]))
            x0 = max(0, min(x0, Ww - vw))
            y0 = max(0, min(y0, Hh - vh))
            roi = canvas_img[y0:y0+vh, x0:x0+vw]
            if roi.shape[0] <= 0 or roi.shape[1] <= 0:
                roi = canvas_img
            disp = cv2.resize(roi, (self._m_view_size_disp[0], self._m_view_size_disp[1]), interpolation=cv2.INTER_LINEAR)
            return disp

        def _m_zoom_at(pivot_disp_xy, factor):
            old_zoom = self._m_view_zoom
            new_zoom = float(np.clip(old_zoom * factor, self._m_view_min_zoom, self._m_view_max_zoom))
            if abs(new_zoom - old_zoom) < 1e-6:
                return
            pivot_img = _m_to_img_coords(pivot_disp_xy[0], pivot_disp_xy[1])
            new_origin_x = pivot_img[0] - (pivot_disp_xy[0] / new_zoom)
            new_origin_y = pivot_img[1] - (pivot_disp_xy[1] / new_zoom)
            self._m_view_zoom = new_zoom
            self._m_view_origin = np.array([new_origin_x, new_origin_y], dtype=float)
            _m_clamp_origin()

        # Local detection state for measurement
        m_local_corners = np.empty((0, 2), dtype=np.float32)
        m_local_roi_rect = None
        m_hover_stationary_threshold_s = 0.5
        m_last_mouse_move_ts = time.time()
        m_last_local_detect_center = None
        m_local_roi_size = 160

        def m_get_active_corners():
            if len(m_local_corners) > 0:
                return np.vstack([global_corners, m_local_corners]) if len(global_corners) > 0 else m_local_corners
            return global_corners

        def measure_callback(event, x, y, _flags, _param):
            nonlocal m_last_mouse_move_ts
            if event == cv2.EVENT_MOUSEMOVE:
                self.measure_mouse_pos_disp = np.array([x, y])
                self.measure_mouse_pos_img = _m_to_img_coords(x, y)
                m_last_mouse_move_ts = time.time()
                # Find potential snap target for hover feedback
                radius_img = self.snap_radius / self._m_view_zoom
                self.measure_hover_snap_target = self._find_nearest_corner(self.measure_mouse_pos_img, m_get_active_corners(), radius_img)
                self._redraw_measurement()
            elif event == cv2.EVENT_LBUTTONDOWN:
                # Check UI back button first (display coordinates)
                if hasattr(self, '_m_ui_back_btn_rect_disp'):
                    bx0, by0, bx1, by1 = self._m_ui_back_btn_rect_disp
                    if bx0 <= x <= bx1 and by0 <= y <= by1:
                        # Signal to exit back to selection without error
                        self._m_back_to_selection = True
                        return

                if len(self.measure_points) < 2:
                    # Find nearest corner within snap radius
                    click_point_img = _m_to_img_coords(x, y)
                    radius_img = self.snap_radius / self._m_view_zoom
                    snapped_point = self._find_nearest_corner(click_point_img, m_get_active_corners(), radius_img)

                    if snapped_point is not None:
                        self.measure_points.append(snapped_point.astype(np.float32))
                        print(f"✓ Point {len(self.measure_points)} snapped to detected corner at {snapped_point}")
                    else:
                        # No corner found, use click location
                        point = click_point_img.astype(np.float32)
                        self.measure_points.append(point)
                        print(f"✓ Point {len(self.measure_points)} manually placed at ({int(point[0])}, {int(point[1])})")

                    # Show progress
                    if len(self.measure_points) < 2:
                        print(f"   → Next: Select point {len(self.measure_points)+1}/2")
                    else:
                        print(f"   → Both points selected! Press SPACE to measure.")

                    self._redraw_measurement()

        def _redraw_measurement():
            # Draw overlays in image/original coordinates on a canvas
            canvas = self.original_measure_frame.copy()

            # Draw detected corners as reference (smaller, blue)
            if len(global_corners) > 0:
                for corner in global_corners:
                    cpt = tuple(corner.astype(int))
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._m_view_zoom))), (255, 100, 100), -1)
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._m_view_zoom))), (255, 255, 255), 1)

            # Draw local ROI corners (green) and ROI rectangle for measurement
            if len(m_local_corners) > 0:
                for corner in m_local_corners:
                    cpt = tuple(corner.astype(int))
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._m_view_zoom))), (100, 255, 100), -1)
                    cv2.circle(canvas, cpt, max(1, int(round(4 / self._m_view_zoom))), (255, 255, 255), 1)
            if m_local_roi_rect is not None:
                x0, y0, x1, y1 = map(int, m_local_roi_rect)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), (100, 255, 100), 1)

            # Draw hover feedback
            if self.measure_mouse_pos_img is not None:
                # Draw crosshairs at mouse position
                mouse_int = tuple(self.measure_mouse_pos_img.astype(int))
                cross = max(1, int(round(10 / self._m_view_zoom)))
                cv2.line(canvas, (mouse_int[0]-cross, mouse_int[1]), (mouse_int[0]+cross, mouse_int[1]), (200, 200, 200), 1)
                cv2.line(canvas, (mouse_int[0], mouse_int[1]-cross), (mouse_int[0], mouse_int[1]+cross), (200, 200, 200), 1)

                # Show snap radius and target
                if self.measure_hover_snap_target is not None:
                    target_int = tuple(self.measure_hover_snap_target.astype(int))
                    # Draw snap radius circle
                    cv2.circle(canvas, target_int, max(1, int(round(self.snap_radius / self._m_view_zoom))), (0, 255, 255), 1)
                    # Highlight snap target
                    cv2.circle(canvas, target_int, max(1, int(round(8 / self._m_view_zoom))), (0, 255, 255), 2)
                    cv2.circle(canvas, target_int, max(1, int(round(6 / self._m_view_zoom))), (255, 255, 255), -1)
                    # Draw line to show snapping
                    cv2.line(canvas, mouse_int, target_int, (0, 255, 255), 1)

                    # Show distance
                    dist = np.linalg.norm(self.measure_mouse_pos_img - self.measure_hover_snap_target)
                    cv2.putText(canvas, f"{dist:.0f}px",
                               (target_int[0]+max(1, int(round(15 / self._m_view_zoom))), target_int[1]-max(1, int(round(15 / self._m_view_zoom)))),
                               cv2.FONT_HERSHEY_SIMPLEX, max(0.2, 0.4 / self._m_view_zoom), (0, 255, 255), 1)
                else:
                    # Show where manual point would be placed
                    cv2.circle(canvas, mouse_int, max(1, int(round(6 / self._m_view_zoom))), (200, 200, 200), 1)

            # Draw measurement points with distinct colors
            point_colors = [(255, 0, 255), (0, 255, 255)]  # Magenta, Cyan
            for i, point in enumerate(self.measure_points):
                color = point_colors[i]
                point_int = tuple(point.astype(int))

                # Draw large, visible point
                cv2.circle(canvas, point_int, max(2, int(round(12 / self._m_view_zoom))), color, -1)
                cv2.circle(canvas, point_int, max(1, int(round(12 / self._m_view_zoom))), (255, 255, 255), 2)
                cv2.circle(canvas, point_int, max(1, int(round(8 / self._m_view_zoom))), (0, 0, 0), 1)

                # Draw point label
                label = f"P{i+1}"
                cv2.putText(canvas, label,
                           (point_int[0]+20, point_int[1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._m_view_zoom), color, 2)
                cv2.putText(canvas, label,
                           (point_int[0]+20, point_int[1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._m_view_zoom), (0, 0, 0), 1)

            # Draw line and real-world distance in mm
            if len(self.measure_points) == 2:
                p0 = self.measure_points[0]
                p1 = self.measure_points[1]
                cv2.line(canvas, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 255, 255), 3)

                # Show distance preview in millimeters using homography
                w0 = self.transform_point(p0, H)
                w1 = self.transform_point(p1, H)
                mm_dist = float(np.hypot(w1[0]-w0[0], w1[1]-w0[1]))
                mid_point = ((p0 + p1) / 2).astype(int)
                label = f"{mm_dist:.1f} mm"
                cv2.putText(canvas, label, tuple(mid_point + [0, -10]),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._m_view_zoom), (0, 255, 255), 2)
                cv2.putText(canvas, label, tuple(mid_point + [0, -10]),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._m_view_zoom), (0, 0, 0), 1)
            elif len(self.measure_points) == 1 and self.measure_mouse_pos_img is not None:
                # Live preview from first point to current mouse (snapped if available)
                p0 = self.measure_points[0]
                p1 = self.measure_hover_snap_target if self.measure_hover_snap_target is not None else self.measure_mouse_pos_img
                cv2.line(canvas, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 200, 200), 2)
                w0 = self.transform_point(p0, H)
                w1 = self.transform_point(p1, H)
                mm_dist = float(np.hypot(w1[0]-w0[0], w1[1]-w0[1]))
                mid_point = ((p0 + p1) / 2).astype(int)
                label = f"{mm_dist:.1f} mm"
                cv2.putText(canvas, label, tuple(mid_point + [0, -10]),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._m_view_zoom), (0, 255, 255), 2)
                cv2.putText(canvas, label, tuple(mid_point + [0, -10]),
                           cv2.FONT_HERSHEY_SIMPLEX, max(0.3, 0.6 / self._m_view_zoom), (0, 0, 0), 1)

            # Draw status information
            status_text = f"Points: {len(self.measure_points)}/2 | Units: mm"
            if len(self.measure_points) < 2:
                status_text += f" | Next: Point {len(self.measure_points)+1}"

            # Build display frame from canvas
            self.measure_frame = _m_make_display_from_canvas(canvas)

            cv2.putText(self.measure_frame, status_text + f" | Zoom: {self._m_view_zoom:.2f}x", (10, self.measure_frame.shape[0] - 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(self.measure_frame, status_text + f" | Zoom: {self._m_view_zoom:.2f}x", (10, self.measure_frame.shape[0] - 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # UI: Back to Selection button (top-left)
            btn_w, btn_h = 170, 36
            x0, y0 = 10, 10
            x1, y1 = x0 + btn_w, y0 + btn_h
            self._m_ui_back_btn_rect_disp = (x0, y0, x1, y1)
            bg = (60, 120, 200)
            cv2.rectangle(self.measure_frame, (x0, y0), (x1, y1), bg, -1)
            cv2.rectangle(self.measure_frame, (x0, y0), (x1, y1), (255, 255, 255), 1)
            label = "BACK TO SELECT"
            cv2.putText(self.measure_frame, label, (x0 + 10, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(self.measure_frame, label, (x0 + 10, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Draw help text if enabled
            if self.show_measure_help:
                self._draw_measure_help()
            cv2.imshow("Select 2 Points to Measure", self.measure_frame)

        def _draw_measure_help():
            help_lines = [
                "DISTANCE MEASUREMENT:",
                "• Move mouse to see snap targets (yellow circles)",
                "• Hover ~0.5s to refine corners near cursor (green dots)",
                "• Click near blue/green dots to snap",
                "• Click anywhere else for manual placement",
                "• Select 2 points to measure distance",
                "",
                "CONTROLS:",
                "• Click: Add point (2 total needed)",
                "• U: Undo last point",
                "• R: Reset all points",
                "• +/-: Zoom in/out, 0/1: Reset zoom",
                "• Arrow keys: Pan view",
                "• H: Toggle this help",
                "• SPACE: Calculate distance (mm)",
                "• ESC: Cancel"
            ]

            # Draw semi-transparent background for help text
            help_height = len(help_lines) * 22 + 20
            help_width = 400
            overlay = self.measure_frame.copy()
            cv2.rectangle(overlay, (5, 5), (help_width, help_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, self.measure_frame, 0.3, 0, self.measure_frame)

            y_start = 25
            for i, line in enumerate(help_lines):
                y = y_start + i * 22
                if line.startswith("DISTANCE") or line.startswith("CONTROLS"):
                    # Header text in bright color
                    cv2.putText(self.measure_frame, line, (10, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                elif line == "":
                    continue  # Skip empty lines
                else:
                    # Regular help text
                    cv2.putText(self.measure_frame, line, (10, y),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        self._redraw_measurement = _redraw_measurement
        self._draw_measure_help = _draw_measure_help

        cv2.namedWindow("Select 2 Points to Measure")
        cv2.setMouseCallback("Select 2 Points to Measure", measure_callback)

        # Initial draw
        self._redraw_measurement()

        print("\n=== Distance Measurement Mode ===")
        print("📍 Visual Guide:")
        print("  • Blue dots: Detected corners (snap targets)")
        print("  • Yellow circle: Hover snap preview")
        print("  • Colored points: Measurement points (P1=Magenta, P2=Cyan)")
        print("  • Yellow line: Distance measurement line")
        print("\n📍 Instructions:")
        print("  1. Move mouse to see potential snap targets")
        print("  2. Click to place first measurement point")
        print("  3. Click to place second measurement point")
        print("  4. Press SPACE to calculate real-world distance (mm)")
        print("\n⌨️  Controls: +/- Zoom, Arrows Pan, 0 Reset, U Undo, R Reset, H Help, SPACE Measure, ESC Cancel")
        print("🖱️  UI: Click 'BACK TO SELECT' button to return to corner selection")

        self._m_back_to_selection = False
        while True:
            key = cv2.waitKeyEx(1)
            k8 = key & 0xFF

            LEFT_KEYS = {2424832, 65361, 63234}
            RIGHT_KEYS = {2555904, 65363, 63235}
            UP_KEYS = {2490368, 65362, 63232}
            DOWN_KEYS = {2621440, 65364, 63233}

            # Mouse back button request
            if getattr(self, '_m_back_to_selection', False):
                break

            if k8 == 32:  # SPACE
                if len(self.measure_points) == 2:
                    print("✅ Confirmed! Calculating distance...")
                    break
                else:
                    needed = 2 - len(self.measure_points)
                    print(f"⚠️  Need 2 points total. Currently have {len(self.measure_points)}. Need {needed} more.")
            elif k8 == 27:  # ESC
                print("❌ Measurement cancelled by user")
                cv2.destroyAllWindows()
                raise RuntimeError("Measurement cancelled")
            elif k8 in (ord('+'), ord('=')):
                pivot = self.measure_mouse_pos_disp if self.measure_mouse_pos_disp is not None else np.array([self.measure_frame.shape[1] / 2, self.measure_frame.shape[0] / 2])
                _m_zoom_at(pivot, 1.25)
                self._redraw_measurement()
            elif k8 in (ord('-'), ord('_')):
                pivot = self.measure_mouse_pos_disp if self.measure_mouse_pos_disp is not None else np.array([self.measure_frame.shape[1] / 2, self.measure_frame.shape[0] / 2])
                _m_zoom_at(pivot, 1.0/1.25)
                self._redraw_measurement()
            elif k8 in (ord('0'), ord('1')):
                self._m_view_zoom = 1.0
                self._m_view_origin = np.array([0.0, 0.0])
                self._redraw_measurement()
            elif key in LEFT_KEYS or (k8 == 81):  # LEFT
                step = 50.0 / self._m_view_zoom
                self._m_view_origin[0] -= step
                _m_clamp_origin()
                self._redraw_measurement()
            elif key in RIGHT_KEYS or (k8 == 83):  # RIGHT
                step = 50.0 / self._m_view_zoom
                self._m_view_origin[0] += step
                _m_clamp_origin()
                self._redraw_measurement()
            elif key in UP_KEYS or (k8 == 82):  # UP
                step = 50.0 / self._m_view_zoom
                self._m_view_origin[1] -= step
                _m_clamp_origin()
                self._redraw_measurement()
            elif key in DOWN_KEYS or (k8 == 84):  # DOWN
                step = 50.0 / self._m_view_zoom
                self._m_view_origin[1] += step
                _m_clamp_origin()
                self._redraw_measurement()
            elif k8 == ord('u') or k8 == ord('U'):  # Undo last point
                if self.measure_points:
                    removed = self.measure_points.pop()
                    print(f"↶ Undid point {len(self.measure_points)+1}: {removed}")
                    if len(self.measure_points) > 0:
                        print(f"   → Next: Select point {len(self.measure_points)+1}/2")
                    else:
                        print(f"   → Next: Select point 1/2")
                    self._redraw_measurement()
                else:
                    print("⚠️  No points to remove")
            elif k8 == ord('r') or k8 == ord('R'):  # Reset all points
                if self.measure_points:
                    self.measure_points.clear()
                    print("🔄 All points reset")
                    print(f"   → Next: Select point 1/2")
                    self._redraw_measurement()
                else:
                    print("⚠️  No points to reset")
            elif k8 == ord('h') or k8 == ord('H'):  # Toggle help
                self.show_measure_help = not self.show_measure_help
                self._redraw_measurement()

            # Hover-triggered local detection for measurement
            if self.measure_mouse_pos_img is not None and (time.time() - m_last_mouse_move_ts) >= m_hover_stationary_threshold_s:
                if m_last_local_detect_center is None or np.linalg.norm(self.measure_mouse_pos_img - m_last_local_detect_center) > (m_local_roi_size * 0.25):
                    cx, cy = self.measure_mouse_pos_img
                    half = m_local_roi_size // 2
                    x0 = int(max(0, min(self.original_measure_frame.shape[1] - 1, cx - half)))
                    y0 = int(max(0, min(self.original_measure_frame.shape[0] - 1, cy - half)))
                    x1 = int(min(self.original_measure_frame.shape[1], x0 + m_local_roi_size))
                    y1 = int(min(self.original_measure_frame.shape[0], y0 + m_local_roi_size))
                    roi_gray = gray[y0:y1, x0:x1]
                    found = cv2.goodFeaturesToTrack(roi_gray, maxCorners=150, qualityLevel=0.01, minDistance=7)
                    if found is not None:
                        found = found.reshape(-1, 2)
                        found[:, 0] += x0
                        found[:, 1] += y0
                        m_local_corners = found.astype(np.float32)
                    else:
                        m_local_corners = np.empty((0, 2), dtype=np.float32)
                    m_local_roi_rect = (x0, y0, x1, y1)
                    m_last_local_detect_center = self.measure_mouse_pos_img.copy()
                    radius_img = self.snap_radius / self._m_view_zoom
                    self.measure_hover_snap_target = self._find_nearest_corner(self.measure_mouse_pos_img, m_get_active_corners(), radius_img)
                    self._redraw_measurement()

        cv2.destroyAllWindows()
        if getattr(self, '_m_back_to_selection', False):
            # Return gracefully with no measurement
            return None, None, None
        if len(self.measure_points) != 2:
            raise RuntimeError("Need exactly 2 points")

        w1 = self.transform_point(self.measure_points[0], H)
        w2 = self.transform_point(self.measure_points[1], H)
        dist = np.hypot(w1[0]-w2[0], w1[1]-w2[1])
        return dist, w1, w2

    def annotate_frame(self, frame_id, frame):
        pixel_corners = self.select_corners(frame)
        H = self.compute_homography(pixel_corners)
        centroid = pixel_corners.mean(axis=0)

        ann = {
            "frame_id": frame_id,
            "pixel_corners": pixel_corners.tolist(),
            "pixel_centroid": centroid.tolist(),
            "real_world_size_mm": [self.paper_width_mm, self.paper_height_mm],
            "homography": H.tolist(),
            "image_size": [int(frame.shape[0]), int(frame.shape[1])]
        }
        self.annotations.append(ann)
        return ann



    def export_json(self, filename="paper_homographies.json"):
        if not self.annotations:
            print("No papers annotated; nothing to export.")
            return

        records = []
        for ann in self.annotations:
            record = {
                "frame_id": int(ann["frame_id"]),
                "image_size": [int(ann["image_size"][0]), int(ann["image_size"][1])],
                "pixel_corners": [[float(x), float(y)] for x, y in ann["pixel_corners"]],
                "pixel_centroid": [float(ann["pixel_centroid"][0]), float(ann["pixel_centroid"][1])],
                "real_world_size_mm": [float(ann["real_world_size_mm"][0]), float(ann["real_world_size_mm"][1])],
                "homography": [[float(v) for v in row] for row in ann["homography"]]
            }
            records.append(record)

        payload = {"papers": records}
        with open(filename, "w") as f:
            json.dump(payload, f, indent=2)

        print(f"Exported {len(records)} papers to {filename}")


def pick_file():
    root = tk.Tk()
    root.withdraw()  # hide the root window
    filetypes = [
        ("Media files", "*.mp4 *.mov *.avi *.jpg *.jpeg *.png"),
        ("All files", "*.*")
    ]
    path = filedialog.askopenfilename(title="Select image or video", filetypes=filetypes)
    root.destroy()
    return path


if __name__ == "__main__":
    annotator = PaperHomographyAnnotator()

    path = pick_file()
    if not path or not os.path.exists(path):
        print("No file selected or file not found")
        exit(1)

    if path.lower().endswith((".png", ".jpg", ".jpeg")):
        frames = annotator.load_image(path)
    else:
        frames = annotator.extract_frames_from_video(path)

    current_frame_idx = 0

    def show_frame_info(idx, total):
        print(f"\n=== Frame {idx + 1} of {total} (Frame ID: {frames[idx][0]}) ===")
        print("Controls:")
        print("  A: Annotate this frame")
        print("  LEFT/RIGHT arrows: Navigate frames")
        print("  Q: Quit")
        print("  Any other key: Skip frame")

    while current_frame_idx < len(frames):
        fid, frame = frames[current_frame_idx]

        # Add frame info overlay
        info_frame = frame.copy()
        frame_text = f"Frame {current_frame_idx + 1}/{len(frames)} (ID: {fid})"
        cv2.putText(info_frame, frame_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(info_frame, frame_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

        help_text = "A:Annotate | <->:Navigate | Q:Quit"
        cv2.putText(info_frame, help_text, (10, info_frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(info_frame, help_text, (10, info_frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("Frame Navigator", info_frame)
        show_frame_info(current_frame_idx, len(frames))

        key = cv2.waitKeyEx(0)
        k8 = key & 0xFF
        cv2.destroyAllWindows()

        # Arrow key sets for robust navigation
        LEFT_KEYS = {2424832, 65361, 63234}
        RIGHT_KEYS = {2555904, 65363, 63235}

        if k8 == ord("a") or k8 == ord("A"):  # annotate this frame
            try:
                ann = annotator.annotate_frame(fid, frame)
                print("Annotated:", ann)
                # optional measurement
                print("Would you like to measure distance? (y/n)")
                cv2.imshow("Measure?", frame)
                measure_key = cv2.waitKeyEx(0)
                mk8 = measure_key & 0xFF
                cv2.destroyAllWindows()
                if mk8 == ord("y") or mk8 == ord("Y"):
                    dist, w1, w2 = annotator.measure_distance(frame, np.array(ann["homography"]))
                    print(f"Measured distance: {dist:.2f} mm between {w1} and {w2}")
            except RuntimeError as e:
                print(f"Annotation cancelled: {e}")
        elif k8 == ord("q") or k8 == ord("Q"):  # quit loop
            break
        elif (key in LEFT_KEYS) or ((k8) == 81):  # LEFT arrow (Linux/Windows and others)
            if current_frame_idx > 0:
                current_frame_idx -= 1
                print("Previous frame")
            else:
                print("Already at first frame")
        elif (key in RIGHT_KEYS) or ((k8) == 83):  # RIGHT arrow
            if current_frame_idx < len(frames) - 1:
                current_frame_idx += 1
                print("Next frame")
            else:
                print("Already at last frame")
        else:  # skip frame
            if current_frame_idx < len(frames) - 1:
                current_frame_idx += 1
            else:
                break

    annotator.export_json()
