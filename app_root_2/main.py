from __future__ import annotations

import asyncio
import functools
import logging
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

APP_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = APP_ROOT / "output_frames"
TILE_SIZE = 1024
TOP_MATCHES_PER_TILE = 100
RATIO_TEST_THRESHOLD = 0.95
FLANN_INDEX_KDTREE = 1
FLANN_TREES = 5
FLANN_CHECKS = 256
FLOW_WIN_SIZE = 61
FLOW_MAX_LEVEL = 4
FLOW_TERM_CRITERIA = (
    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
    50,
    0.03,
)
FLOW_MAX_DELTA = 32.0

app = FastAPI(title="SIFT Video Tracker")

logger = logging.getLogger("sift_tracker")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


@dataclass
class MatchVisualization:
    from_frame: int
    to_frame: int
    match_count: int
    image_path: Path | None

    def as_dict(self) -> Dict[str, str | int | None]:
        """Return a JSON-serialisable payload."""
        return {
            "from_frame": self.from_frame,
            "to_frame": self.to_frame,
            "match_count": self.match_count,
            "image_path": str(self.image_path.relative_to(APP_ROOT)) if self.image_path else None,
        }


def _ensure_output_run_dir() -> Path:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _filter_matches_by_tile(matches: Iterable[cv2.DMatch], keypoints: List[cv2.KeyPoint]) -> List[cv2.DMatch]:
    """Keep top responses per 1024x1024 tile to emphasise strongest gradients."""
    buckets: Dict[Tuple[int, int], List[Tuple[cv2.DMatch, float]]] = {}

    for match in matches:
        kp = keypoints[match.queryIdx]
        tile_x = int(kp.pt[0] // TILE_SIZE)
        tile_y = int(kp.pt[1] // TILE_SIZE)
        buckets.setdefault((tile_x, tile_y), []).append((match, kp.response))

    filtered: List[cv2.DMatch] = []
    for bucket in buckets.values():
        bucket.sort(key=lambda pair: pair[1], reverse=True)
        filtered.extend([item[0] for item in bucket[:TOP_MATCHES_PER_TILE]])

    return filtered


def _collect_candidate_matches(
    matcher: cv2.FlannBasedMatcher,
    prev_descriptors: np.ndarray | None,
    curr_descriptors: np.ndarray | None,
) -> List[cv2.DMatch]:
    if prev_descriptors is None or curr_descriptors is None:
        return []

    if prev_descriptors.dtype != np.float32:
        prev_descriptors = prev_descriptors.astype(np.float32)
    if curr_descriptors.dtype != np.float32:
        curr_descriptors = curr_descriptors.astype(np.float32)

    matches_knn = matcher.knnMatch(prev_descriptors, curr_descriptors, k=2)
    good_matches: List[cv2.DMatch] = []
    for pair in matches_knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < RATIO_TEST_THRESHOLD * n.distance:
            good_matches.append(m)
    return good_matches


def _validate_matches_with_optical_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_keypoints: List[cv2.KeyPoint],
    curr_keypoints: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
) -> List[cv2.DMatch]:
    if not matches:
        return []

    prev_pts = np.float32([prev_keypoints[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    flow_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=(FLOW_WIN_SIZE, FLOW_WIN_SIZE),
        maxLevel=FLOW_MAX_LEVEL,
        criteria=FLOW_TERM_CRITERIA,
    )

    validated: List[cv2.DMatch] = []
    for idx, match in enumerate(matches):
        if status[idx][0] != 1:
            continue
        tracked_point = flow_pts[idx][0]
        descriptor_point = np.array(curr_keypoints[match.trainIdx].pt, dtype=np.float32)
        if np.linalg.norm(tracked_point - descriptor_point) <= FLOW_MAX_DELTA:
            validated.append(match)

    return validated


def _draw_pair_visualisation(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    prev_keypoints: List[cv2.KeyPoint],
    curr_keypoints: List[cv2.KeyPoint],
    matches: List[cv2.DMatch],
) -> np.ndarray:
    """Create a side-by-side frame showing the tracked keypoints."""
    if not matches:
        return cv2.hconcat([prev_frame, curr_frame])

    visual = cv2.drawMatches(
        prev_frame,
        prev_keypoints,
        curr_frame,
        curr_keypoints,
        matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return visual


def _process_video_file(
    video_path: Path,
    *,
    max_frames: int | None = None,
) -> Tuple[Path, List[MatchVisualization]]:
    logger.info(
        "Starting processing for %s (max_frames=%s)",
        video_path,
        max_frames if max_frames is not None else "all",
    )
    run_dir = _ensure_output_run_dir()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open uploaded video.")

    sift = cv2.SIFT_create()
    matcher = cv2.FlannBasedMatcher(
        dict(algorithm=FLANN_INDEX_KDTREE, trees=FLANN_TREES),
        dict(checks=FLANN_CHECKS),
    )

    prev_frame: np.ndarray | None = None
    prev_keypoints: List[cv2.KeyPoint] = []
    prev_descriptors: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    frame_index = 0
    visualisations: List[MatchVisualization] = []

    while True:
        success, frame = cap.read()
        if not success:
            break

        if max_frames is not None and frame_index >= max_frames:
            break

        if frame is None:
            frame_index += 1
            continue

        frame_color = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = sift.detectAndCompute(gray, None)

        has_prev = (
            prev_frame is not None
            and prev_descriptors is not None
            and descriptors is not None
            and len(prev_keypoints) > 0
            and len(keypoints) > 0
            and prev_gray is not None
        )

        if has_prev:
            candidate_matches = _collect_candidate_matches(
                matcher,
                prev_descriptors,
                descriptors,
            )
            flow_validated_matches = _validate_matches_with_optical_flow(
                prev_gray,
                gray,
                prev_keypoints,
                keypoints,
                candidate_matches,
            )
            limited_matches = _filter_matches_by_tile(flow_validated_matches, prev_keypoints)

            logger.debug(
                "Frame %d->%d: candidates=%d flow_valid=%d limited=%d",
                frame_index - 1,
                frame_index,
                len(candidate_matches),
                len(flow_validated_matches),
                len(limited_matches),
            )

            if limited_matches:
                visual_image = _draw_pair_visualisation(
                    prev_frame,
                    frame_color,
                    prev_keypoints,
                    keypoints,
                    limited_matches,
                )
                image_name = f"pair_{frame_index - 1:04d}_{frame_index:04d}.png"
                output_path = run_dir / image_name
                cv2.imwrite(str(output_path), visual_image)
                visualisations.append(
                    MatchVisualization(
                        from_frame=frame_index - 1,
                        to_frame=frame_index,
                        match_count=len(limited_matches),
                        image_path=output_path,
                    )
                )
            else:
                visualisations.append(
                    MatchVisualization(
                        from_frame=frame_index - 1,
                        to_frame=frame_index,
                        match_count=0,
                        image_path=None,
                    )
                )

        prev_frame = frame_color
        prev_keypoints = keypoints
        prev_descriptors = descriptors
        prev_gray = gray
        frame_index += 1

    cap.release()

    if frame_index < 2:
        raise ValueError("Video must contain at least two frames.")

    logger.info(
        "Finished processing %s: frames=%d visuals=%d output=%s",
        video_path,
        frame_index,
        len(visualisations),
        run_dir,
    )
    return run_dir, visualisations


async def _save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "uploaded").suffix or ".mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = Path(tmp.name)
        logger.debug("Saving upload to temporary path %s", temp_path)
        while True:
            chunk = await upload.read(1 << 20)
            if not chunk:
                break
            tmp.write(chunk)

    await upload.close()
    return temp_path


@app.post("/process-video")
async def process_video(
    file: UploadFile = File(...),
    testing: bool = False,
) -> Dict[str, object]:
    if file.content_type and not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a video.")

    logger.info(
        "Received processing request: filename=%s testing=%s",
        file.filename,
        testing,
    )

    temp_path = await _save_upload_to_temp(file)

    try:
        loop = asyncio.get_running_loop()
        process_fn = functools.partial(
            _process_video_file,
            temp_path,
            max_frames=20 if testing else None,
        )
        run_dir, visuals = await loop.run_in_executor(None, process_fn)
        logger.info(
            "Completed request: filename=%s testing=%s visuals=%d",
            file.filename,
            testing,
            len(visuals),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive catch
        raise HTTPException(status_code=500, detail="Failed to process video.") from exc
    finally:
        temp_path.unlink(missing_ok=True)

    response_payload = {
        "run_directory": str(run_dir.relative_to(APP_ROOT)),
        "pairs": [visual.as_dict() for visual in visuals],
        "testing": testing,
    }
    return response_payload


@app.get("/health")
def healthcheck() -> Dict[str, str]:
    return {"status": "ok"}
