from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import io
import zipfile
import pandas as pd
from fastapi import UploadFile, File, Query
from fastapi.responses import JSONResponse
import json

app = FastAPI()

# Load YOLOv8 model once at startup
model = YOLO("YOLOv8_Small_RDD.pt")

import ffmpeg

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def nms_deduplicate_boxes(detections, iou_threshold=0.5):
    """
    detections: list of dicts with 'bbox', 'confidence', 'class'
    """
    if not detections:
        return []

    detections = sorted(detections, key=lambda x: -x['confidence'])
    keep = []

    while detections:
        best = detections.pop(0)
        keep.append(best)
        detections = [
            d for d in detections
            if compute_iou(best['bbox'], d['bbox']) < iou_threshold
        ]

    return keep


def get_video_rotation(video_path):
    try:
        probe = ffmpeg.probe(video_path)
        video_stream = next(
            (stream for stream in probe['streams'] if stream['codec_type'] == 'video'),
            None
        )
        rotation = int(video_stream['tags'].get('rotate', 0))
        print(f"Video rotation: {rotation} degrees")
        return rotation
    except Exception as e:
        print(f"Could not get rotation: {e}")
        return 0


def is_enclosed(inner, outer):
    return (
        inner[0] >= outer[0] and
        inner[1] >= outer[1] and
        inner[2] <= outer[2] and
        inner[3] <= outer[3]
    )

def remove_enclosed_boxes(boxes):
    keep = []
    n = len(boxes)
    for i in range(n):
        enclosed = False
        for j in range(n):
            if i == j:
                continue
            if is_enclosed(boxes[i]['bbox'], boxes[j]['bbox']):
                enclosed = True
                break
        if not enclosed:
            keep.append(boxes[i])
    return keep
  
def intersection_area(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    return interW * interH

def containment_ratio(inner, outer):
    inter = intersection_area(inner, outer)
    area_inner = (inner[2] - inner[0]) * (inner[3] - inner[1])
    if area_inner == 0:
        return 0
    return inter / area_inner

def merge_enclosed_boxes(boxes, containment_threshold=0.8):
    """
    If one box is at least 80% inside another, merge them
    into a new box that bounds both.
    """
    merged = []
    used = [False] * len(boxes)

    for i in range(len(boxes)):
        if used[i]:
            continue

        box_i = boxes[i]['bbox']
        conf_i = boxes[i]['confidence']
        cls_i = boxes[i]['class']

        merged_box = box_i
        merged_conf = conf_i
        merged_cls = cls_i

        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue

            box_j = boxes[j]['bbox']

            # Check containment both ways
            if containment_ratio(box_j, box_i) >= containment_threshold or containment_ratio(box_i, box_j) >= containment_threshold:
                # Merge them into one bigger box
                merged_box = [
                    min(merged_box[0], box_j[0]),
                    min(merged_box[1], box_j[1]),
                    max(merged_box[2], box_j[2]),
                    max(merged_box[3], box_j[3])
                ]
                merged_conf = max(merged_conf, boxes[j]['confidence'])
                merged_cls = boxes[j]['class']  # or use your own strategy
                used[j] = True

        merged.append({
            'bbox': merged_box,
            'confidence': merged_conf,
            'class': merged_cls
        })
        used[i] = True

    return merged


def annotate_boxes_on_pil(pil_image, detections):
    draw = ImageDraw.Draw(pil_image)
    try:
        font = ImageFont.truetype("arial.ttf", size=20)
    except:
        font = ImageFont.load_default()

    for det in detections:
        box = det['bbox']
        conf = det['confidence']
        cls = det['class']

        draw.rectangle(box, outline="red", width=4)
        label = f"Class {cls} ({conf:.2f})"

        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        draw.rectangle(
            [box[0], box[1] - text_height, box[0] + text_width, box[1]],
            fill="red"
        )
        draw.text(
            (box[0], box[1] - text_height),
            label,
            fill="white",
            font=font
        )
    return pil_image


@app.get("/")
def root():
    return {"message": "YOLOv8 inference server is running."}
  
  


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        results = model(image)

        detections = []
        for box in results[0].boxes:
            xyxy = box.xyxy.cpu().numpy().tolist()[0]
            conf = float(box.conf.cpu().numpy())
            cls = int(box.cls.cpu().numpy())
            detections.append({
                "bbox": xyxy,
                "confidence": conf,
                "class": cls
            })

        return JSONResponse(content={"detections": detections})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/annotate/")
async def annotate(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        results = model(image)

        draw = ImageDraw.Draw(image)

        # Optional: load a font
        try:
            font = ImageFont.truetype("arial.ttf", size=20)
        except:
            font = ImageFont.load_default()

        # Draw all detections
        for box in results[0].boxes:
            xyxy = box.xyxy.cpu().numpy().tolist()[0]
            conf = float(box.conf.cpu().numpy())
            cls = int(box.cls.cpu().numpy())

            # Draw rectangle
            draw.rectangle(xyxy, outline="red", width=4)

            # Label text
            label = f"Class {cls} ({conf:.2f})"

            # Get text size with textbbox
            text_bbox = draw.textbbox((0, 0), label, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            # Draw label background
            draw.rectangle(
                [xyxy[0], xyxy[1] - text_height, xyxy[0] + text_width, xyxy[1]],
                fill="red"
            )
            draw.text(
                (xyxy[0], xyxy[1] - text_height),
                label,
                fill="white",
                font=font
            )

        # Save image to bytes
        output_buffer = io.BytesIO()
        image.save(output_buffer, format="JPEG")
        output_buffer.seek(0)

        return StreamingResponse(output_buffer, media_type="image/jpeg")

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/tile_predict/")
async def tile_predict(file: UploadFile = File(...)):
    try:
        # Load the image from upload
        contents = await file.read()
        full_image = Image.open(io.BytesIO(contents)).convert("RGB")
        W, H = full_image.size

        TILE_SIZE = 640

        all_detections = []

        # Loop over grid
        for top in range(0, H, TILE_SIZE):
            for left in range(0, W, TILE_SIZE):
                right = min(left + TILE_SIZE, W)
                bottom = min(top + TILE_SIZE, H)

                tile = full_image.crop((left, top, right, bottom))

                # Run YOLO on this tile
                results = model(tile, verbose=False)

                # Extract detections
                for box in results[0].boxes:
                    xyxy = box.xyxy.cpu().numpy().tolist()[0]
                    conf = float(box.conf.cpu().numpy())
                    cls = int(box.cls.cpu().numpy())

                    # Adjust box to global coordinates
                    global_box = [
                        xyxy[0] + left,
                        xyxy[1] + top,
                        xyxy[2] + left,
                        xyxy[3] + top
                    ]

                    all_detections.append({
                        "bbox": global_box,
                        "confidence": conf,
                        "class": cls
                    })

        return JSONResponse(content={"detections": all_detections})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/predict_tiles_overlap/")
async def predict_tiles_overlap(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        full_image = Image.open(io.BytesIO(contents)).convert("RGB")
        W, H = full_image.size

        TILE_SIZE = 640
        OVERLAP = 128
        STRIDE = TILE_SIZE - OVERLAP

        all_detections = []

        y = 0
        while y < H:
            x = 0
            while x < W:
                # Define tile box
                left = x
                top = y
                right = min(left + TILE_SIZE, W)
                bottom = min(top + TILE_SIZE, H)

                tile = full_image.crop((left, top, right, bottom))

                results = model(tile, verbose=False)

                for box in results[0].boxes:
                    xyxy = box.xyxy.cpu().numpy().tolist()[0]
                    conf = float(box.conf.cpu().numpy())
                    cls = int(box.cls.cpu().numpy())

                    # Adjust to global coordinates
                    global_box = [
                        xyxy[0] + left,
                        xyxy[1] + top,
                        xyxy[2] + left,
                        xyxy[3] + top
                    ]

                    all_detections.append({
                        "bbox": global_box,
                        "confidence": conf,
                        "class": cls
                    })

                x += STRIDE
            y += STRIDE

        return JSONResponse(content={"detections": all_detections})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

@app.post("/annotate_tiles_overlap/")
async def annotate_tiles_overlap(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        full_image = Image.open(io.BytesIO(contents)).convert("RGB")
        W, H = full_image.size

        TILE_SIZE = 640
        OVERLAP = 128
        STRIDE = TILE_SIZE - OVERLAP

        draw = ImageDraw.Draw(full_image)
        try:
            font = ImageFont.truetype("arial.ttf", size=20)
        except:
            font = ImageFont.load_default()

        y = 0
        while y < H:
            x = 0
            while x < W:
                left = x
                top = y
                right = min(left + TILE_SIZE, W)
                bottom = min(top + TILE_SIZE, H)

                tile = full_image.crop((left, top, right, bottom))

                results = model(tile, verbose=False)

                for box in results[0].boxes:
                    xyxy = box.xyxy.cpu().numpy().tolist()[0]
                    conf = float(box.conf.cpu().numpy())
                    cls = int(box.cls.cpu().numpy())

                    # Adjust to global coordinates
                    global_box = [
                        xyxy[0] + left,
                        xyxy[1] + top,
                        xyxy[2] + left,
                        xyxy[3] + top
                    ]

                    # Draw box
                    draw.rectangle(global_box, outline="red", width=4)

                    # Label text
                    label = f"Class {cls} ({conf:.2f})"
                    text_bbox = draw.textbbox((0, 0), label, font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_height = text_bbox[3] - text_bbox[1]

                    # Draw label background
                    draw.rectangle(
                        [global_box[0], global_box[1] - text_height,
                         global_box[0] + text_width, global_box[1]],
                        fill="red"
                    )
                    draw.text(
                        (global_box[0], global_box[1] - text_height),
                        label,
                        fill="white",
                        font=font
                    )

                x += STRIDE
            y += STRIDE

        # Return annotated image
        output_buffer = io.BytesIO()
        full_image.save(output_buffer, format="JPEG")
        output_buffer.seek(0)

        return StreamingResponse(output_buffer, media_type="image/jpeg")

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


def predict_tiles_overlap_pil_image(pil_image, tile_size=640, overlap=128):
    W, H = pil_image.size
    stride = tile_size - overlap

    all_detections = []

    y = 0
    while y < H:
        x = 0
        while x < W:
            left = x
            top = y
            right = min(left + tile_size, W)
            bottom = min(top + tile_size, H)

            tile = pil_image.crop((left, top, right, bottom))
            results = model(tile, verbose=False)

            for box in results[0].boxes:
                xyxy = box.xyxy.cpu().numpy().tolist()[0]
                conf = float(box.conf.cpu().numpy())
                cls = int(box.cls.cpu().numpy())

                global_box = [
                    xyxy[0] + left,
                    xyxy[1] + top,
                    xyxy[2] + left,
                    xyxy[3] + top
                ]

                all_detections.append({
                    "bbox": global_box,
                    "confidence": conf,
                    "class": cls
                })

            x += stride
        y += stride

    # Remove enclosed boxes
    all_detections = merge_enclosed_boxes(all_detections)
    all_detections = nms_deduplicate_boxes(all_detections)

    return all_detections


import cv2
import tempfile
import numpy as np

import cv2
import tempfile
import numpy as np


from fastapi import Query

@app.post("/predict_video_overlap/")
async def predict_video_overlap(
    file: UploadFile = File(..., media_type="video/mp4,video/quicktime"),
    fps: float = Query(1.0, description="Frames per second to sample"),
    rotation_override: int = Query(
    None,
    description="Manually specify rotation (0/90/180/270) if needed. Overrides metadata."
)
):
    try:
        if not (file.filename.lower().endswith('.mp4') or file.filename.lower().endswith('.mov')):
            return JSONResponse(
                content={"error": "Invalid file type. Only .mp4 and .mov supported."},
                status_code=400
            )

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_vid:
            temp_vid.write(await file.read())
            video_path = temp_vid.name

        # ✅ Get rotation metadata
        rotation = get_video_rotation(video_path)
        if rotation_override is not None or True:
            rotation = rotation_override


        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if not cap.isOpened() or video_fps == 0:
            return JSONResponse(
                content={"error": "Unable to read video file or determine FPS."},
                status_code=400
            )

        frame_interval = max(int(video_fps // fps), 1)

        all_results = []
        frame_number = 0
        sampled_frame_number = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if frame_number % frame_interval != 0:
                frame_number += 1
                continue

            # ✅ Apply rotation correction
            if rotation == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rotation == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            if not hasattr(frame, 'shape') or frame.shape[0] == 0 or frame.shape[1] == 0:
                frame_number += 1
                continue

            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
            except Exception as e:
                print(f"Skipping frame {frame_number}: {e}")
                frame_number += 1
                continue

            detections = predict_tiles_overlap_pil_image(pil_image, tile_size=640, overlap=128)
            detections = merge_enclosed_boxes(detections)
            detections = nms_deduplicate_boxes(detections)
            timestamp_sec = frame_number / video_fps

            all_results.append({
                "frame": sampled_frame_number,
                "video_frame": frame_number,
                "timestamp": timestamp_sec,
                "detections": detections
            })

            frame_number += 1
            sampled_frame_number += 1

        cap.release()

        return JSONResponse(content={"results": all_results})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


import re

@app.post("/annotate_video_overlap/")
async def annotate_video_overlap(
    file: UploadFile = File(..., media_type="video/mp4,video/quicktime"),
    fps: float = Query(1.0, description="Frames per second to sample"),
    rotation_override: int = Query(
        None,
        description="Manually specify rotation (0/90/180/270) if needed. Overrides metadata. 90 for vertical, 0 for horizontal"
    ),
    starting_timestamp: float = Query(
        None,
        description="Optional starting timestamp in milliseconds to align frame times"
    )
):
    try:
        if not (file.filename.lower().endswith('.mp4') or file.filename.lower().endswith('.mov')):
            return JSONResponse(
                content={"error": "Invalid file type. Only .mp4 and .mov supported."},
                status_code=400
            )

        # ✅ Try to extract starting timestamp from filename if not provided
        extracted_timestamp = None
        if starting_timestamp is None:
            match = re.search(r"video-(\d+)", file.filename)
            if match:
                extracted_timestamp = float(match.group(1))
                print(f"Extracted starting timestamp from filename: {extracted_timestamp}")

        # ✅ Decide final starting timestamp
        final_starting_timestamp = starting_timestamp if starting_timestamp is not None else extracted_timestamp
        if final_starting_timestamp is not None:
            print(f"Using starting timestamp: {final_starting_timestamp}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_vid:
            temp_vid.write(await file.read())
            video_path = temp_vid.name

        # Rotation detection
        rotation = get_video_rotation(video_path)
        if rotation_override is not None:
            rotation = rotation_override

        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)

        if not cap.isOpened() or video_fps == 0:
            return JSONResponse(
                content={"error": "Unable to read video file or determine FPS."},
                status_code=400
            )

        frame_interval = max(int(video_fps // fps), 1)

        metadata = []

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zip_file:

            frame_number = 0
            sampled_frame_number = 0

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if frame_number % frame_interval != 0:
                    frame_number += 1
                    continue

                # ✅ Apply rotation correction
                if rotation == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif rotation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif rotation == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

                if not hasattr(frame, 'shape') or frame.shape[0] == 0 or frame.shape[1] == 0:
                    frame_number += 1
                    continue

                try:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                except Exception as e:
                    print(f"Skipping frame {frame_number}: {e}")
                    frame_number += 1
                    continue

                # ✅ Run detection
                detections = predict_tiles_overlap_pil_image(pil_image, tile_size=640, overlap=128)
                annotated_pil = annotate_boxes_on_pil(pil_image, detections)

                # ✅ Save annotated image to zip
                img_bytes = io.BytesIO()
                annotated_pil.save(img_bytes, format="JPEG")
                img_bytes.seek(0)
                zip_file.writestr(f"frame_{sampled_frame_number:04d}.jpg", img_bytes.read())

                # ✅ Compute timestamp in seconds
                timestamp_sec = frame_number / video_fps

                # ✅ Compute real timestamp if starting timestamp available
                real_timestamp_ms = None
                if final_starting_timestamp is not None:
                    real_timestamp_ms = final_starting_timestamp + timestamp_sec * 1000

                # ✅ Add to metadata
                metadata_entry = {
                    "frame": sampled_frame_number,
                    "video_frame": frame_number,
                    "timestamp": timestamp_sec,
                    "detections": detections
                }
                if real_timestamp_ms is not None:
                    metadata_entry["real_timestamp"] = real_timestamp_ms

                metadata.append(metadata_entry)

                frame_number += 1
                sampled_frame_number += 1

            cap.release()

            # ✅ Write metadata.json into zip
            metadata_json_bytes = io.BytesIO()
            metadata_json_bytes.write(json.dumps(metadata, indent=2).encode('utf-8'))
            metadata_json_bytes.seek(0)
            zip_file.writestr("metadata.json", metadata_json_bytes.read())

        zip_buffer.seek(0)
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=annotated_frames_with_metadata.zip"}
        )

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


@app.post("/detect_accel_jumps/")
async def detect_accel_jumps(
    file: UploadFile = File(...),
    threshold: float = Query(3.0, description="Number of std deviations to flag as jump")
):
    try:
        # 1️⃣ Read CSV into pandas DataFrame
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        required_cols = ['timestamp', 'x', 'y', 'z']
        if not all(col in df.columns for col in required_cols):
            return JSONResponse(
                content={"error": "CSV must have columns: timestamp, x, y, z"},
                status_code=400
            )
        
        # 2️⃣ Compute 2D magnitude
        df['magnitude_xy'] = (df['x']**2 + df['y']**2)**0.5

        # 3️⃣ Compute mean and std for x, y, magnitude
        x_mean, x_std = df['x'].mean(), df['x'].std()
        y_mean, y_std = df['y'].mean(), df['y'].std()
        mag_mean, mag_std = df['magnitude_xy'].mean(), df['magnitude_xy'].std()
        
        # 4️⃣ Flag outliers for x, y, and magnitude
        x_outlier = abs(df['x'] - x_mean) > threshold * x_std
        y_outlier = abs(df['y'] - y_mean) > threshold * y_std
        mag_outlier = abs(df['magnitude_xy'] - mag_mean) > threshold * mag_std
        combined_outlier = x_outlier | y_outlier | mag_outlier
        
        # 5️⃣ Filter rows
        outliers_df = df.loc[combined_outlier, ['timestamp', 'x', 'y', 'magnitude_xy']]
        
        # 6️⃣ Convert to JSON-friendly format
        results = outliers_df.to_dict(orient='records')
        
        return JSONResponse(content={"results": results})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)



@app.post("/get_time_weighted_coordinates/")
async def get_time_weighted_coordinates(
    file: UploadFile = File(...),
    timestamps: str = Query(..., description="Comma-separated list of target timestamps in ms"),
    window_ms: float = Query(1000.0, description="Search window in milliseconds (+/- this value)")
):
    try:
        # 1️⃣ Parse target timestamps
        target_timestamps = [float(ts.strip()) for ts in timestamps.split(",") if ts.strip()]
        if not target_timestamps:
            return JSONResponse(
                content={"error": "At least one target timestamp must be provided."},
                status_code=400
            )

        # 2️⃣ Read uploaded CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))

        required_cols = ['timestamp', 'latitude', 'longitude', 'altitude', 'accuracy']
        if not all(col in df.columns for col in required_cols):
            return JSONResponse(
                content={"error": f"CSV must have columns: {', '.join(required_cols)}"},
                status_code=400
            )

        # 3️⃣ Prepare results
        results = []

        for target in target_timestamps:
            # Filter within ±window_ms
            window_matches = df[abs(df['timestamp'] - target) <= window_ms].copy()

            if window_matches.empty:
                continue

            # Compute time difference
            window_matches['time_diff'] = abs(window_matches['timestamp'] - target)

            # Compute weight: closer timestamps get higher weight
            window_matches['weight'] = 1.0 / (1.0 + window_matches['time_diff'])

            total_weight = window_matches['weight'].sum()

            # Weighted averages
            weighted_lat = (window_matches['latitude'] * window_matches['weight']).sum() / total_weight
            weighted_lon = (window_matches['longitude'] * window_matches['weight']).sum() / total_weight
            weighted_alt = (window_matches['altitude'] * window_matches['weight']).sum() / total_weight

            results.append({
                "target_timestamp": target,
                "matched_count": int(len(window_matches)),
                "latitude": weighted_lat,
                "longitude": weighted_lon,
                "altitude": weighted_alt
            })

        return JSONResponse(content={"results": results})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)


from fastapi.responses import StreamingResponse
import zipfile

@app.post("/process_survey_with_images/")
async def process_survey_with_images(
    video: UploadFile = File(...),
    accel_csv: UploadFile = File(...),
    gps_csv: UploadFile = File(...),
    fps: float = Query(1.0, description="Frames per second to sample"),
    accel_threshold: float = Query(3.0, description="Std-dev threshold for accel jumps"),
    window_ms: float = Query(1000.0, description="Window for GPS matching in ms")
):
    try:
        import tempfile
        import cv2
        import pandas as pd
        import numpy as np
        from PIL import Image
        import io
        import re
        import json

        print("🚀 Starting /process_survey_with_images/ endpoint")

        ####### ✅ Validate video type
        print(f"📥 Received video file: {video.filename}")
        if not (video.filename.lower().endswith('.mp4') or video.filename.lower().endswith('.mov')):
          print("❌ Invalid video type")
          return JSONResponse(
              content={"error": "Invalid video file type. Only .mp4 and .mov supported."},
              status_code=400
          )

        ####### 1️⃣ Save uploaded files
        print("💾 Saving uploaded files to temp...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_vid:
            tmp_vid.write(await video.read())
            video_path = tmp_vid.name
        print(f"✅ Video saved at {video_path}")

        accel_contents = await accel_csv.read()
        gps_contents = await gps_csv.read()

        accel_df = pd.read_csv(io.StringIO(accel_contents.decode('utf-8')))
        gps_df = pd.read_csv(io.StringIO(gps_contents.decode('utf-8')))
        print(f"✅ Loaded accel CSV with {len(accel_df)} rows")
        print(f"✅ Loaded GPS CSV with {len(gps_df)} rows")

        ####### 2️⃣ Helper: GPS-matching
        def get_time_weighted_coordinates_df(gps_df, target_timestamps, window_ms):
            results = []
            for target in target_timestamps:
                matches = gps_df[abs(gps_df['timestamp'] - target) <= window_ms].copy()
                if matches.empty:
                    continue
                matches['time_diff'] = abs(matches['timestamp'] - target)
                matches['weight'] = 1.0 / (1.0 + matches['time_diff'])
                total_weight = matches['weight'].sum()
                weighted_lat = (matches['latitude'] * matches['weight']).sum() / total_weight
                weighted_lon = (matches['longitude'] * matches['weight']).sum() / total_weight
                weighted_alt = (matches['altitude'] * matches['weight']).sum() / total_weight
                results.append({
                    "target_timestamp": target,
                    "latitude": weighted_lat,
                    "longitude": weighted_lon,
                    "altitude": weighted_alt
                })
            return pd.DataFrame(results)

        ####### 3️⃣ Roughness detection
        print("⚙️ Running roughness detection...")
        accel_df['magnitude_xy'] = (accel_df['x']**2 + accel_df['y']**2)**0.5
        x_mean, x_std = accel_df['x'].mean(), accel_df['x'].std()
        y_mean, y_std = accel_df['y'].mean(), accel_df['y'].std()
        mag_mean, mag_std = accel_df['magnitude_xy'].mean(), accel_df['magnitude_xy'].std()

        x_outlier = abs(accel_df['x'] - x_mean) > accel_threshold * x_std
        y_outlier = abs(accel_df['y'] - y_mean) > accel_threshold * y_std
        mag_outlier = abs(accel_df['magnitude_xy'] - mag_mean) > accel_threshold * mag_std
        combined_outlier = x_outlier | y_outlier | mag_outlier

        roughness_df = accel_df.loc[combined_outlier, ['timestamp', 'x', 'y', 'magnitude_xy']].copy()
        roughness_timestamps = roughness_df['timestamp'].tolist()
        print(f"✅ Found {len(roughness_timestamps)} roughness events")

        ####### 4️⃣ Video detection loop
        print("⚙️ Starting video frame processing...")
        rotation = get_video_rotation(video_path)
        print(f"📐 Video rotation correction: {rotation} degrees")
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or video_fps == 0:
            print("❌ Unable to open video or detect FPS")
            return JSONResponse(content={"error": "Unable to read video file or determine FPS."}, status_code=400)

        frame_interval = max(int(video_fps // fps), 1)
        print(f"🎞️ Sampling 1 frame every {frame_interval} frames (target {fps} fps)")

        frame_number = 0
        sampled_frame_number = 0
        detections_metadata = []
        detection_timestamps = []

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zip_file:

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if frame_number % frame_interval != 0:
                    frame_number += 1
                    continue

                if rotation == 90:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                elif rotation == 180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                elif rotation == 270:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

                if frame.shape[0] == 0 or frame.shape[1] == 0:
                    frame_number += 1
                    continue

                try:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                except:
                    frame_number += 1
                    continue

                detections = predict_tiles_overlap_pil_image(pil_image, tile_size=640, overlap=128)
                detections = merge_enclosed_boxes(detections)
                detections = nms_deduplicate_boxes(detections)
                print(f"🖼️ Processed frame {sampled_frame_number}, detections: {len(detections)}")

                timestamp_sec = frame_number / video_fps
                real_timestamp = None
                match = re.search(r"video-(\d+)", video.filename)
                if match:
                    extracted = float(match.group(1))
                    real_timestamp = extracted + timestamp_sec * 1000

                if real_timestamp is not None:
                    detection_timestamps.append(real_timestamp)

                annotated_pil = annotate_boxes_on_pil(pil_image.copy(), detections)
                img_bytes = io.BytesIO()
                annotated_pil.save(img_bytes, format="JPEG")
                img_bytes.seek(0)
                zip_file.writestr(f"frame_{sampled_frame_number:04d}.jpg", img_bytes.read())

                detections_metadata.append({
                    "frame": sampled_frame_number,
                    "video_frame": frame_number,
                    "timestamp": timestamp_sec,
                    "real_timestamp": real_timestamp,
                    "detections": detections
                })

                frame_number += 1
                sampled_frame_number += 1

            cap.release()
            print(f"✅ Finished video processing, {sampled_frame_number} frames processed.")

            ####### 5️⃣ GPS matching
            print("🗺️ Matching detections to GPS...")
            detection_coords = get_time_weighted_coordinates_df(gps_df, detection_timestamps, window_ms)
            roughness_coords = get_time_weighted_coordinates_df(gps_df, roughness_timestamps, window_ms)

            ####### 6️⃣ Merge GPS into detections
            det_coord_lookup = detection_coords.set_index('target_timestamp').to_dict(orient='index')
            detections_list = []
            for entry in detections_metadata:
                rt = entry.get("real_timestamp")
                lat = lon = alt = None
                if rt in det_coord_lookup:
                    lat = det_coord_lookup[rt]['latitude']
                    lon = det_coord_lookup[rt]['longitude']
                    alt = det_coord_lookup[rt]['altitude']
                for det in entry['detections']:
                    detections_list.append({
                        "frame": entry["frame"],
                        "timestamp": entry["timestamp"],
                        "real_timestamp": rt,
                        "class": det["class"],
                        "confidence": det["confidence"],
                        "bbox": det["bbox"],
                        "latitude": lat,
                        "longitude": lon
                    })

            ####### 7️⃣ Merge GPS into roughness
            rough_coord_lookup = roughness_coords.set_index('target_timestamp').to_dict(orient='index')
            roughness_list = []
            for _, row in roughness_df.iterrows():
                ts = row['timestamp']
                lat = lon = alt = None
                if ts in rough_coord_lookup:
                    lat = rough_coord_lookup[ts]['latitude']
                    lon = rough_coord_lookup[ts]['longitude']
                    alt = rough_coord_lookup[ts]['altitude']
                roughness_list.append({
                    "timestamp": ts,
                    "x": row['x'],
                    "y": row['y'],
                    "magnitude_xy": row['magnitude_xy'],
                    "latitude": lat,
                    "longitude": lon
                })

            ####### 8️⃣ Add metadata.json to the *same* zip
            print("📦 Writing metadata.json into zip...")
            metadata = {
                "detections": detections_list,
                "roughness": roughness_list
            }
            metadata_bytes = io.BytesIO()
            metadata_bytes.write(json.dumps(metadata, indent=2).encode('utf-8'))
            metadata_bytes.seek(0)
            zip_file.writestr("metadata.json", metadata_bytes.read())

        ####### 9️⃣ Return the zip
        print("✅ Zip file ready to return!")
        zip_buffer.seek(0)
        return StreamingResponse(
            zip_buffer,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=survey_result.zip"}
        )

    except Exception as e:
        print(f"❌ Exception: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)
