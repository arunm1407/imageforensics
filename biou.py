"""
BIoU (Boundary Intersection over Union) computation module.

Computes the Bounding Box Intersection over Union metric between a detected
circular mask and the ground truth eye contour landmarks.
"""

import cv2
import numpy as np
from typing import Optional
from ellipse_fitter import CustomEllipseFitter


def compute_biou(mask: np.ndarray, contour: np.ndarray) -> float:
    """
    Computes the Boundary IoU metric between a detected circular mask
    and the ground truth eye contour landmarks.

    Args:
        mask: The binary image mask representing the detected pupil region
        contour: A vector of points defining the ground truth contour

    Returns:
        The BIoU score (0.0 to 1.0)
    """
    if len(contour) < 5:
        return 0.0

    # Try custom ellipse fitting first
    try:
        fitter = CustomEllipseFitter()
        ellipse_params = fitter.fit(contour)

        if ellipse_params is None:
            print("Warning: Custom ellipse fit failed, using OpenCV fallback")
            raise ValueError("Custom fit failed")

        center, axes, angle = ellipse_params

        # Validate ellipse parameters
        if axes[0] <= 0.0 or axes[1] <= 0.0:
            print("Warning: Custom ellipse fit produced invalid geometry (non-positive axes).")
            if np.isnan(axes[0]) or np.isnan(axes[1]):
                print("Severe Warning: Ellipse axes are NaN (numerical error).")
            raise ValueError("Invalid ellipse geometry")

        # Create ellipse mask
        ellipse_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.ellipse(ellipse_mask,
                   (int(center[0]), int(center[1])),
                   (int(axes[0]/2), int(axes[1]/2)),
                   angle, 0, 360, 255, -1, cv2.LINE_AA)

    except Exception as e:
        # Fallback to OpenCV's fitEllipse if custom fitting fails
        try:
            ellipse_box = cv2.fitEllipse(contour)
            center, axes, angle = ellipse_box

            if axes[0] <= 0.0 or axes[1] <= 0.0:
                print("Warning: OpenCV ellipse fit produced invalid geometry (non-positive axes).")
                if np.isnan(axes[0]) or np.isnan(axes[1]):
                    print("Severe Warning: Ellipse axes are NaN (numerical error).")
                return 0.0

            # Create ellipse mask
            ellipse_mask = np.zeros(mask.shape, dtype=np.uint8)
            cv2.ellipse(ellipse_mask, ellipse_box, 255, -1, cv2.LINE_AA)

        except Exception as e2:
            print(f"Both custom and OpenCV ellipse fitting failed: {e2}")
            return 0.0

    # Compute intersection and union
    intersection = cv2.bitwise_and(mask, ellipse_mask)
    union = cv2.bitwise_or(mask, ellipse_mask)

    I = np.count_nonzero(intersection)
    U = np.count_nonzero(union)

    return (I / U) if U > 0.0 else 0.0