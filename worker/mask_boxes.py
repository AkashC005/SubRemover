# worker/mask_boxes.py
from typing import List, Tuple
import numpy as np
import cv2

Box = Tuple[int, int, int, int]

def boxes_to_mask(frame_bgr: np.ndarray, boxes: List[Box]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for (x1, y1, x2, y2) in boxes:
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

    # a little dilation helps cover subtitle edges
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    return mask
