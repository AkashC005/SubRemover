# worker/text_detect_yolo.py
from typing import List, Tuple, Optional
import numpy as np
from ultralytics import YOLO

Box = Tuple[int, int, int, int]  # (x1,y1,x2,y2)

_model: Optional[YOLO] = None

def _get_model(weights_path: str) -> YOLO:
    global _model
    if _model is None:
        _model = YOLO(weights_path)
    return _model

def detect_text_boxes_yolo(frame_bgr: np.ndarray, weights_path: str, conf: float = 0.25) -> List[Box]:
    model = _get_model(weights_path)

    # ultralytics accepts numpy images; BGR vs RGB usually not critical for YOLO,
    # but if your weights were trained on RGB you can convert later if needed.
    results = model.predict(frame_bgr, conf=conf, verbose=False)

    boxes: List[Box] = []
    if not results:
        return boxes

    r = results[0]
    if r.boxes is None:
        return boxes

    xyxy = r.boxes.xyxy.cpu().numpy()
    for x1, y1, x2, y2 in xyxy:
        boxes.append((int(x1), int(y1), int(x2), int(y2)))

    return boxes
