# worker/worker.py
from pathlib import Path
from datetime import datetime
import time
import cv2
import numpy as np

from ultralytics import YOLO

from api.utils import storage
from api.models.job import JobStatus
from api import state

from worker.decode import decode_video
from worker.encode import encode_video
from worker.audio import extract_audio, mux_audio


_YOLO_MODEL = None


def get_yolo(weights_path: str) -> YOLO:
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        _YOLO_MODEL = YOLO(weights_path)
    return _YOLO_MODEL


def detect_text_boxes_yolo(frame_bgr: np.ndarray, model: YOLO, conf: float = 0.25):
    results = model.predict(frame_bgr, conf=conf, verbose=False)
    if not results:
        return []

    r = results[0]
    if r.boxes is None or r.boxes.xyxy is None:
        return []

    xyxy = r.boxes.xyxy.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes.cls is not None else None

    # Filter to text class if the model provides a text-like class name
    keep_all = True
    text_class_ids = set()
    try:
        names = r.names
        if isinstance(names, dict):
            for k, v in names.items():
                if isinstance(v, str) and ("text" in v.lower() or "word" in v.lower() or "subtitle" in v.lower()):
                    text_class_ids.add(int(k))
            if len(text_class_ids) > 0 and cls is not None:
                keep_all = False
    except Exception:
        pass

    boxes = []
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        if not keep_all and cls is not None and int(cls[i]) not in text_class_ids:
            continue
        boxes.append((int(x1), int(y1), int(x2), int(y2)))

    return boxes


def boxes_to_mask(frame_bgr: np.ndarray, boxes):
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for (x1, y1, x2, y2) in boxes:
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=1)
    return mask


def overlay_mask(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.75) -> np.ndarray:
    overlay = frame_bgr.copy()
    overlay[mask > 0] = (0, 0, 255)  # red
    return cv2.addWeighted(overlay, alpha, frame_bgr, 1 - alpha, 0)


def process_job(job_id: str):
    job = state.JOBS.get(job_id)
    if not job:
        print(f"[worker] Job {job_id} not found")
        return

    try:
        job.status = JobStatus.processing
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job

        input_path = Path(job.input_path)
        output_path = storage.get_output_path(job_id)

        frames, fps, size = decode_video(input_path)

        job.started_at = datetime.utcnow()
        job.frames_total = len(frames)
        job.frames_done = 0
        job.eta_seconds = None
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job

        # Change this to your Roboflow-trained YOLO11s weights later:
        # YOLO_WEIGHTS = "models/yolo11s-text.pt"
        YOLO_WEIGHTS = "models/yolov8-text.pt"
        YOLO_CONF = 0.25

        STEP = 5
        SCALE = 0.75
        ALPHA = 0.75

        model = get_yolo(YOLO_WEIGHTS)

        t0 = time.time()
        total = len(frames)

        last_mask = None
        new_frames = []

        for i, f_bgr in enumerate(frames):
            if (i % STEP == 0) or (last_mask is None):
                small = cv2.resize(f_bgr, (0, 0), fx=SCALE, fy=SCALE)
                boxes = detect_text_boxes_yolo(small, model, conf=YOLO_CONF)

                # scale boxes back up
                boxes = [
                    (int(x1 / SCALE), int(y1 / SCALE), int(x2 / SCALE), int(y2 / SCALE))
                    for (x1, y1, x2, y2) in boxes
                ]

                last_mask = boxes_to_mask(f_bgr, boxes)

                if i % (STEP * 10) == 0:
                    print(f"[worker] frame {i}: boxes={len(boxes)} mask_pixels={(last_mask > 0).sum()}")

            vis = overlay_mask(f_bgr, last_mask, alpha=ALPHA) if last_mask is not None else f_bgr
            new_frames.append(vis)

            done = i + 1
            elapsed = time.time() - t0
            speed = done / elapsed if elapsed > 0 else 0.0
            remaining = total - done
            eta = (remaining / speed) if speed > 0 else None

            job.frames_done = done
            job.eta_seconds = eta
            job.updated_at = datetime.utcnow()
            state.JOBS[job_id] = job

        # IMPORTANT: after loop
        frames = new_frames

        temp_video = output_path.parent / f"{output_path.stem}.noaudio.mp4"
        encode_video(frames, fps, size, temp_video)

        temp_audio = output_path.parent / f"{output_path.stem}.aac"
        has_audio = extract_audio(input_path, temp_audio)

        if has_audio:
            mux_audio(temp_video, temp_audio, output_path)
        else:
            temp_video.replace(output_path)

        if temp_video.exists():
            temp_video.unlink()
        if temp_audio.exists():
            temp_audio.unlink()

        job.status = JobStatus.ready
        job.output_path = str(output_path)
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job

        print(f"[worker] Job {job_id} completed")

    except Exception as e:
        job.status = JobStatus.failed
        job.error_message = str(e)
        job.updated_at = datetime.utcnow()
        state.JOBS[job_id] = job
        print(f"[worker] Job {job_id} failed: {e}")
