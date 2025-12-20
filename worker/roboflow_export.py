# worker/roboflow_export.py
from pathlib import Path
from typing import List, Tuple
import json
import cv2
import numpy as np

def export_frames_for_roboflow(
    samples: List[Tuple[int, float, np.ndarray]],
    out_dir: Path,
    jpeg_quality: int = 95,
) -> Path:
    """
    Writes:
      out_dir/frames/frame_000123.jpg
      out_dir/frames/frames_index.json

    Returns path to frames_index.json
    """
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    index = []
    for frame_idx, t, frame_bgr in samples:
        fname = f"frame_{frame_idx:06d}.jpg"
        fpath = frames_dir / fname

        # Save image to disk
        cv2.imwrite(
            str(fpath),
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        )

        # Save mapping entry: image -> timestamp
        index.append({
            "frame_index": int(frame_idx),
            "t": float(t),
            "filename": fname
        })

    # Write the JSON index
    index_path = frames_dir / "frames_index.json"
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index_path
