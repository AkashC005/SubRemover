# worker/decode.py
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

def extract_sampled_frames(
    path: Path,
    sample_fps: float = 2.0,
) -> Tuple[List[Tuple[int, float, np.ndarray]], float, Tuple[int, int]]:
    """
    Step 0: Sample frames for Roboflow.
    Returns:
      - samples: list of (frame_index, timestamp_seconds, frame_bgr)
      - fps: original video FPS
      - size: (width, height)
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


    step = max(1, int(round(fps / sample_fps)))

    out: List[Tuple[int, float, np.ndarray]] = []
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if idx % step == 0:
                t = idx / fps
                out.append((idx, t, frame))

            idx += 1
    finally:
        cap.release()

    if not out:
        raise RuntimeError(f"No sampled frames extracted from: {path}")

    return out, fps, (width, height)


def decode_video(path: Path) -> Tuple[List[np.ndarray], float, Tuple[int, int]]:
    """
    Read a video file and return:
      - frames: list of HxWxC uint8 arrays (BGR)
      - fps: frames per second (float)
      - size: (width, height)
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: List[np.ndarray] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)  

    cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from: {path}")

    return frames, fps, (width, height)
