"""
Eye segmentation and normalization module.

Provides preprocessing steps to normalize an input segmented eye image.
"""

import cv2
import numpy as np


def normalize_eye_crop(eye: np.ndarray) -> np.ndarray:
    """
    Preprocessing step to normalize an input segmented Eye.

    Creates a square image by padding the eye image with black borders
    to make width and height equal.

    Args:
        eye: Input eye image (BGR or grayscale)

    Returns:
        Normalized eye image as a square with padding
    """
    h, w = eye.shape[:2]
    side = max(w, h)

    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left

    # Pad with black borders
    padded = cv2.copyMakeBorder(eye, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(0, 0, 0))

    return padded