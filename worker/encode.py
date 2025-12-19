# worker/encode.py
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np


def encode_video(
    frames: List[np.ndarray],
    fps: float,
    size: Tuple[int, int],
    output_path: Path,
) -> None:
    """
    Write a list of frames (BGR uint8) to a video file.
    For now, we ignore audio (video-only).
    """
    width, height = size

    # fourcc: choose mp4v for .mp4 output
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for: {output_path}")

    for frame in frames:
        # ensure frame size matches
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)

    writer.release()
