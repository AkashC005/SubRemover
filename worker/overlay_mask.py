# worker/overlay_mask.py
import numpy as np
import cv2


def overlay_mask(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    Draw translucent red overlay where mask > 0.
    """
    overlay = frame_bgr.copy()
    overlay[mask > 0] = (0, 0, 255)  # red in BGR
    return cv2.addWeighted(overlay, alpha, frame_bgr, 1 - alpha, 0)
