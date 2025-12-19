# worker/decode.py
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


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
