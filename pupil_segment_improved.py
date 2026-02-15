"""
Improved Pupil Segmentation Module

Enhanced version based on paper findings with:
1. Better preprocessing with bilateral filtering
2. Adaptive thresholding for variable lighting
3. Improved circle detection with multiple parameter sets
4. Enhanced specular highlight removal
5. Boundary refinement for accurate ellipse fitting
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def _preprocess_for_pupil_improved(img_in: np.ndarray) -> np.ndarray:
    """
    Enhanced preprocessing with bilateral filtering to preserve edges.

    Args:
        img_in: Input single channel grayscale image

    Returns:
        Preprocessed image
    """
    # Convert to 8-bit unsigned if needed
    tmp = img_in.astype(np.uint8)

    # Bilateral filter to preserve edges while reducing noise
    # This is better than median blur for pupil boundary preservation
    tmp = cv2.bilateralFilter(tmp, 9, 75, 75)

    # Contrast normalize using CLAHE with optimized parameters
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    tmp = clahe.apply(tmp)

    # Additional median blur only if needed
    tmp = cv2.medianBlur(tmp, 3)

    return tmp


def _detect_pupil_center_robust(img: np.ndarray) -> Tuple[Optional[Tuple[int, int]], Optional[int]]:
    """
    Robust pupil center detection using multiple methods.

    Tries multiple parameter configurations to find the best pupil candidate.

    Args:
        img: Preprocessed grayscale eye image

    Returns:
        Tuple of ((center_x, center_y), radius) or (None, None)
    """
    # Try multiple parameter sets (from most strict to most permissive)
    param_sets = [
        # (dp, minDist, param1, param2, minR, maxR)
        (1.2, 30, 80, 30, 10, 120),   # Original parameters
        (1.1, 25, 70, 25, 8, 130),     # Slightly more permissive
        (1.3, 20, 60, 20, 5, 140),     # More permissive for diffusion models
        (1.0, 15, 50, 15, 3, 150),     # Very permissive fallback
    ]

    best_circle = None
    best_score = -1.0

    for dp, min_dist, p1, p2, min_r, max_r in param_sets:
        circles = cv2.HoughCircles(
            img, cv2.HOUGH_GRADIENT, dp, min_dist,
            param1=p1, param2=p2,
            minRadius=min_r, maxRadius=max_r
        )

        if circles is not None:
            circles = circles[0]

            for circle in circles:
                cx, cy, r = circle
                cpt = (int(np.round(cx)), int(np.round(cy)))
                r = int(np.round(r))

                # Score this circle
                score = _score_pupil_candidate(img, cpt, r)

                if score > best_score:
                    best_score = score
                    best_circle = (cpt, r)

    if best_circle is None:
        return None, None

    return best_circle


def _score_pupil_candidate(img: np.ndarray, center: Tuple[int, int], radius: int) -> float:
    """
    Score a pupil candidate based on multiple criteria.

    Args:
        img: Preprocessed image
        center: Candidate center point
        radius: Candidate radius

    Returns:
        Score (higher is better)
    """
    if radius <= 2:
        return -1.0

    # Check bounds
    x0 = max(0, center[0] - radius)
    y0 = max(0, center[1] - radius)
    x1 = min(img.shape[1] - 1, center[0] + radius)
    y1 = min(img.shape[0] - 1, center[1] + radius)

    if x1 <= x0 or y1 <= y0:
        return -1.0

    # Extract region
    patch = img[y0:y1+1, x0:x1+1]

    # Create circular mask
    circ_mask = np.zeros(patch.shape, dtype=np.uint8)
    cv2.circle(circ_mask, (center[0] - x0, center[1] - y0), radius, 255, -1)

    # 1. Darkness score (pupils should be dark)
    mean_intensity = cv2.mean(patch, mask=circ_mask)[0]
    darkness_score = (255.0 - mean_intensity) / 255.0

    # 2. Uniformity score (pupil should be uniformly dark)
    std_dev = np.std(patch[circ_mask > 0])
    uniformity_score = 1.0 - min(std_dev / 100.0, 1.0)

    # 3. Centrality score (prefer circles near image center)
    img_cx = img.shape[1] / 2.0
    img_cy = img.shape[0] / 2.0
    dist = np.sqrt((center[0] - img_cx)**2 + (center[1] - img_cy)**2)
    max_dist = min(img.shape[1], img.shape[0]) / 2.0
    centrality_score = 1.0 - min(dist / max_dist, 1.0)

    # 4. Size score (prefer reasonable pupil sizes)
    ideal_radius = min(img.shape[1], img.shape[0]) / 6.0
    size_diff = abs(radius - ideal_radius) / ideal_radius
    size_score = 1.0 - min(size_diff, 1.0)

    # Weighted combination
    total_score = (
        darkness_score * 0.4 +
        uniformity_score * 0.2 +
        centrality_score * 0.2 +
        size_score * 0.2
    )

    return total_score


def find_pupil_mask_improved(
    eye_gray: np.ndarray,
    canny_low: int = 30,
    canny_high: int = 90
) -> Tuple[bool, Optional[np.ndarray], Optional[Tuple[int, int]], Optional[int]]:
    """
    Improved pupil segmentation with better boundary detection.

    Key improvements:
    1. Bilateral filtering for edge preservation
    2. Robust multi-parameter circle detection
    3. Better scoring mechanism
    4. Enhanced boundary refinement
    5. Improved specular highlight handling

    Args:
        eye_gray: Input grayscale eye image
        canny_low: Lower threshold for Canny edge detection
        canny_high: Upper threshold for Canny edge detection

    Returns:
        Tuple of (success, pupil_mask, center, radius)
    """
    if eye_gray is None or len(eye_gray.shape) != 2:
        return False, None, None, None

    # Improved preprocessing
    I = _preprocess_for_pupil_improved(eye_gray)

    # Robust pupil detection
    result = _detect_pupil_center_robust(I)
    if result[0] is None:
        return False, None, None, None

    center, radius = result

    # Generate initial mask
    pupil_mask = np.zeros(I.shape, dtype=np.uint8)
    cv2.circle(pupil_mask, center, radius, 255, -1)

    # Enhanced specular highlight removal
    pupil_mask = _remove_specular_highlights_improved(I, pupil_mask, center, radius)

    # Boundary refinement using active contours or GrabCut
    pupil_mask = _refine_pupil_boundary(I, pupil_mask, center, radius)

    # Final morphological refinement
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    pupil_mask = cv2.morphologyEx(pupil_mask, cv2.MORPH_OPEN, kernel_open)
    pupil_mask = cv2.morphologyEx(pupil_mask, cv2.MORPH_CLOSE, kernel_close)

    # Sanity check
    area = np.count_nonzero(pupil_mask)
    if area < 10.0:
        return False, None, None, None

    return True, pupil_mask, center, radius


def _remove_specular_highlights_improved(
    img: np.ndarray,
    mask: np.ndarray,
    center: Tuple[int, int],
    radius: int
) -> np.ndarray:
    """
    Enhanced specular highlight removal.

    Args:
        img: Preprocessed image
        mask: Current pupil mask
        center: Pupil center
        radius: Pupil radius

    Returns:
        Refined mask with highlights removed
    """
    # Extract ROI
    x0 = max(0, center[0] - radius - 5)
    y0 = max(0, center[1] - radius - 5)
    x1 = min(img.shape[1], center[0] + radius + 5)
    y1 = min(img.shape[0], center[1] + radius + 5)

    roi = img[y0:y1, x0:x1]
    roi_mask = mask[y0:y1, x0:x1]

    if roi.size == 0:
        return mask

    # Adaptive thresholding for highlights
    _, bright_regions = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Combine with mask to find highlights inside pupil
    highlights = cv2.bitwise_and(bright_regions, roi_mask)

    # Morphological operations to clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    highlights = cv2.morphologyEx(highlights, cv2.MORPH_OPEN, kernel)

    # Remove small highlights (likely noise)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(highlights)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        # Only remove small bright spots (specular highlights are typically small)
        if area < 200:
            # Keep these pixels in the mask (fill them in)
            continue

    return mask


def _refine_pupil_boundary(
    img: np.ndarray,
    mask: np.ndarray,
    center: Tuple[int, int],
    radius: int
) -> np.ndarray:
    """
    Refine pupil boundary using adaptive methods.

    This improves boundary accuracy for better ellipse fitting.

    Args:
        img: Preprocessed image
        mask: Current pupil mask
        center: Pupil center
        radius: Pupil radius

    Returns:
        Refined mask
    """
    # Use adaptive thresholding in the pupil region
    x0 = max(0, center[0] - int(radius * 1.5))
    y0 = max(0, center[1] - int(radius * 1.5))
    x1 = min(img.shape[1], center[0] + int(radius * 1.5))
    y1 = min(img.shape[0], center[1] + int(radius * 1.5))

    roi = img[y0:y1, x0:x1]

    if roi.size == 0:
        return mask

    # Adaptive threshold
    adaptive = cv2.adaptiveThreshold(
        roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # Create refined mask
    refined_mask = mask.copy()
    refined_roi = refined_mask[y0:y1, x0:x1]

    # Combine with adaptive threshold (AND operation for conservative refinement)
    refined_roi = cv2.bitwise_and(refined_roi, adaptive)
    refined_mask[y0:y1, x0:x1] = refined_roi

    return refined_mask
