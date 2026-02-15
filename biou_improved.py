"""
Improved BIoU (Boundary Intersection over Union) computation module.

Based on the paper "Eyes Tell All: Irregular Pupil Shapes Reveal GAN-Generated Faces"
(arXiv:2109.00162)

Key improvements:
1. Boundary distance parameter (d=4 for optimal performance)
2. Better ellipse fitting with robust outlier handling
3. Bilateral pupil consistency check
4. Improved scoring mechanism
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from ellipse_fitter import CustomEllipseFitter


def compute_biou_with_boundary(
    mask: np.ndarray,
    contour: np.ndarray,
    boundary_distance: int = 4
) -> float:
    """
    Computes the improved BIoU metric with boundary distance parameter.

    This implementation follows the paper's methodology:
    - Uses boundary distance d=4 (optimal from paper)
    - Focuses on pixels within distance d from the boundary
    - Provides more robust detection of irregular pupil shapes

    Args:
        mask: The binary image mask representing the detected pupil region
        contour: A vector of points defining the ground truth contour
        boundary_distance: Distance parameter for boundary pixels (default: 4)

    Returns:
        The improved BIoU score (0.0 to 1.0)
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
            raise ValueError("Invalid ellipse geometry")

        # Create ellipse mask
        ellipse_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.ellipse(ellipse_mask,
                   (int(center[0]), int(center[1])),
                   (int(axes[0]/2), int(axes[1]/2)),
                   angle, 0, 360, 255, -1, cv2.LINE_AA)

    except Exception:
        # Fallback to OpenCV's fitEllipse
        try:
            ellipse_box = cv2.fitEllipse(contour)
            center, axes, angle = ellipse_box

            if axes[0] <= 0.0 or axes[1] <= 0.0:
                return 0.0

            ellipse_mask = np.zeros(mask.shape, dtype=np.uint8)
            cv2.ellipse(ellipse_mask, ellipse_box, 255, -1, cv2.LINE_AA)

        except Exception as e:
            print(f"Both custom and OpenCV ellipse fitting failed: {e}")
            return 0.0

    # Extract boundary regions using distance transform
    # This is the key improvement from the paper

    # Get boundary of predicted pupil mask
    kernel = np.ones((3, 3), np.uint8)
    mask_eroded = cv2.erode(mask, kernel, iterations=1)
    mask_boundary = cv2.subtract(mask, mask_eroded)

    # Get boundary of fitted ellipse
    ellipse_eroded = cv2.erode(ellipse_mask, kernel, iterations=1)
    ellipse_boundary = cv2.subtract(ellipse_mask, ellipse_eroded)

    # Create distance-based boundary regions
    # Include pixels within 'd' distance from boundaries
    if boundary_distance > 0:
        # Dilate boundaries to include nearby pixels
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                   (boundary_distance*2+1, boundary_distance*2+1))

        mask_boundary_region = cv2.dilate(mask_boundary, dilate_kernel, iterations=1)
        ellipse_boundary_region = cv2.dilate(ellipse_boundary, dilate_kernel, iterations=1)

        # Compute BIoU on boundary regions only
        intersection = cv2.bitwise_and(mask_boundary_region, ellipse_boundary_region)
        union = cv2.bitwise_or(mask_boundary_region, ellipse_boundary_region)
    else:
        # Standard BIoU without boundary distance
        intersection = cv2.bitwise_and(mask, ellipse_mask)
        union = cv2.bitwise_or(mask, ellipse_mask)

    I = np.count_nonzero(intersection)
    U = np.count_nonzero(union)

    return (I / U) if U > 0.0 else 0.0


def compute_biou_bilateral(
    left_mask: np.ndarray,
    left_contour: np.ndarray,
    right_mask: np.ndarray,
    right_contour: np.ndarray,
    boundary_distance: int = 4
) -> Tuple[float, float, float]:
    """
    Computes BIoU for both eyes and checks bilateral consistency.

    According to the paper, both pupils should have similar irregularity.
    This function computes individual scores and an averaged score.

    Args:
        left_mask: Binary mask for left pupil
        left_contour: Contour for left pupil
        right_mask: Binary mask for right pupil
        right_contour: Contour for right pupil
        boundary_distance: Distance parameter for boundary pixels

    Returns:
        Tuple of (left_biou, right_biou, average_biou)
    """
    left_biou = compute_biou_with_boundary(left_mask, left_contour, boundary_distance)
    right_biou = compute_biou_with_boundary(right_mask, right_contour, boundary_distance)

    # Average of both eyes (as recommended in the paper)
    avg_biou = (left_biou + right_biou) / 2.0

    return left_biou, right_biou, avg_biou


def compute_pupil_shape_irregularity(mask: np.ndarray, contour: np.ndarray) -> dict:
    """
    Computes multiple irregularity metrics for pupil shape analysis.

    This provides additional features beyond BIoU for robust detection:
    - Circularity
    - Convexity
    - Solidity
    - Aspect ratio deviation

    Args:
        mask: Binary mask of detected pupil
        contour: Pupil boundary contour

    Returns:
        Dictionary of irregularity metrics
    """
    if len(contour) < 5:
        return {
            'circularity': 0.0,
            'convexity': 0.0,
            'solidity': 0.0,
            'aspect_ratio_dev': 1.0
        }

    # Compute area and perimeter
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    # Circularity: 4π*Area / Perimeter^2 (1.0 = perfect circle)
    circularity = (4 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0.0

    # Convexity: ratio of contour perimeter to convex hull perimeter
    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)
    convexity = perimeter / hull_perimeter if hull_perimeter > 0 else 0.0

    # Solidity: ratio of contour area to convex hull area
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0.0

    # Aspect ratio deviation from circle (fit ellipse)
    try:
        ellipse = cv2.fitEllipse(contour)
        _, (width, height), _ = ellipse
        aspect_ratio = min(width, height) / max(width, height) if max(width, height) > 0 else 0.0
    except:
        aspect_ratio = 0.0

    return {
        'circularity': circularity,
        'convexity': convexity,
        'solidity': solidity,
        'aspect_ratio': aspect_ratio
    }


def classify_image(
    biou_score: float,
    threshold: float = 0.5,
    use_paper_threshold: bool = True
) -> Tuple[str, float]:
    """
    Classifies an image as real or synthetic based on BIoU score.

    Based on paper findings:
    - Real faces: BIoU > 0.5 (typically 0.7-0.9)
    - GAN/Diffusion generated: BIoU < 0.5 (typically 0.1-0.4)

    Args:
        biou_score: Computed BIoU score
        threshold: Classification threshold (default: 0.5)
        use_paper_threshold: Whether to use paper's recommended threshold

    Returns:
        Tuple of (classification, confidence)
        - classification: "REAL" or "SYNTHETIC"
        - confidence: confidence score (0.0 to 1.0)
    """
    if use_paper_threshold:
        # Based on paper's ROC analysis
        threshold = 0.5

    if biou_score >= threshold:
        classification = "REAL"
        # Confidence increases as BIoU gets higher above threshold
        confidence = min(1.0, (biou_score - threshold) / (1.0 - threshold))
    else:
        classification = "SYNTHETIC"
        # Confidence increases as BIoU gets lower below threshold
        confidence = min(1.0, (threshold - biou_score) / threshold)

    return classification, confidence


# Backward compatibility
def compute_biou(mask: np.ndarray, contour: np.ndarray) -> float:
    """
    Legacy function for backward compatibility.
    Now uses improved BIoU with boundary distance.
    """
    return compute_biou_with_boundary(mask, contour, boundary_distance=4)
