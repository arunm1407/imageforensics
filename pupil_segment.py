"""
Pupil segmentation module using Circular Accumulator Hough Transform (CAHT).

The core function performs contrast adaptive hough transform to segment
the pupil mask from the eye segment, with the pupil being the darkest
region in the eye.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


def _preprocess_for_pupil(img_in: np.ndarray) -> np.ndarray:
    """
    Normalize and denoise image similar to CAHT pre-step.

    Args:
        img_in: Input single channel grayscale image

    Returns:
        Preprocessed image
    """
    # Convert to 8-bit unsigned if needed
    tmp = img_in.astype(np.uint8)

    # Contrast normalize using CLAHE (helps with uneven lighting)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    tmp = clahe.apply(tmp)

    # Median blur to reduce small specular highlights
    tmp = cv2.medianBlur(tmp, 5)

    return tmp


def find_pupil_mask(
    eye_gray: np.ndarray,
    canny_low: int = 30,
    canny_high: int = 90,
    hough_min_r: int = 10,
    hough_max_r: int = 120,
    dp: float = 1.2,
    min_dist: int = 30,
    hough_param1: int = 80,
    hough_param2: int = 30
) -> Tuple[bool, Optional[np.ndarray], Optional[Tuple[int, int]], Optional[int]]:
    """
    The core function that performs contrast adaptive hough transform
    to segment the pupil mask from the eye segment.

    Args:
        eye_gray: The input grayscale image patch containing the isolated eye region
        canny_low: Lower threshold for Canny edge detection
        canny_high: Upper threshold for Canny edge detection
        hough_min_r: Minimum radius to search for in Hough transform
        hough_max_r: Maximum radius to search for in Hough transform
        dp: Inverse ratio of accumulator resolution to image resolution
        min_dist: Minimum distance required between centers of detected circles
        hough_param1: First method-specific parameter for HoughCircles
        hough_param2: Second method-specific parameter for HoughCircles

    Returns:
        Tuple of (success, pupil_mask, center, radius)
        - success: Boolean indicating if pupil was found
        - pupil_mask: Binary mask of detected pupil (or None)
        - center: Tuple (x, y) of pupil center (or None)
        - radius: Radius of pupil (or None)
    """
    if eye_gray is None or len(eye_gray.shape) != 2:
        return False, None, None, None

    # Preprocess
    I = _preprocess_for_pupil(eye_gray)

    # 1) Generate edge map
    edges = cv2.Canny(I, canny_low, canny_high, apertureSize=3)

    # 2) Morphological cleanups (remove thin streaks similar to remove_streaks)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)

    # 3) Hough circle to propose pupil candidates
    circles = cv2.HoughCircles(
        I, cv2.HOUGH_GRADIENT, dp, min_dist,
        param1=hough_param1, param2=hough_param2,
        minRadius=hough_min_r, maxRadius=hough_max_r
    )

    if circles is None:
        # Fallback: try more permissive parameters
        circles = cv2.HoughCircles(
            I, cv2.HOUGH_GRADIENT, 1.0, min_dist // 2,
            param1=hough_param1 // 2, param2=hough_param2 // 2,
            minRadius=hough_min_r // 2, maxRadius=hough_max_r * 2
        )

    if circles is None:
        return False, None, None, None

    circles = circles[0]  # Extract circles from the outer array

    # 4) Choose best candidate: prefer darker region + strong edge coverage
    best_score = -1.0
    best_circle = None

    for circle in circles:
        cx, cy, r = circle
        cpt = (int(np.round(cx)), int(np.round(cy)))
        r = int(np.round(r))

        # Ignore invalid circles
        if r <= 2:
            continue

        # Compute mean intensity inside circle (pupil should be dark)
        x0 = max(0, cpt[0] - r)
        y0 = max(0, cpt[1] - r)
        x1 = min(I.shape[1] - 1, cpt[0] + r)
        y1 = min(I.shape[0] - 1, cpt[1] + r)

        if x1 <= x0 or y1 <= y0:
            continue

        patch = I[y0:y1+1, x0:x1+1]

        # Create circular mask
        circ_mask = np.zeros(patch.shape, dtype=np.uint8)
        cv2.circle(circ_mask, (cpt[0] - x0, cpt[1] - y0), r, 255, -1)

        mean_inside = cv2.mean(patch, mask=circ_mask)[0]

        # Edge coverage: how many edge pixels around circle circumference
        N = max(20, r)
        edge_count = 0

        for k in range(N):
            angle = 2.0 * np.pi * k / N
            sx = int(np.round(cpt[0] + r * np.cos(angle)))
            sy = int(np.round(cpt[1] + r * np.sin(angle)))

            if 0 <= sx < edges.shape[1] and 0 <= sy < edges.shape[0]:
                if edges[sy, sx] > 0:
                    edge_count += 1

        edge_coverage = edge_count / N

        # Score: darker inside + more edge coverage preferred
        score = (255.0 - mean_inside) * 0.6 + edge_coverage * 255.0 * 0.4

        # Penalize circles outside central image area
        cx_img = I.shape[1] / 2.0
        cy_img = I.shape[0] / 2.0
        dist = np.sqrt((cpt[0] - cx_img)**2 + (cpt[1] - cy_img)**2)
        dist_penalty = max(0.0, dist - min(I.shape[1], I.shape[0]) / 4.0)
        score -= dist_penalty * 0.05

        if score > best_score:
            best_score = score
            best_circle = (cpt, r)

    if best_score < 0 or best_circle is None:
        return False, None, None, None

    center, radius = best_circle

    # 5) Produce mask (filled circle)
    pupil_mask = np.zeros(I.shape, dtype=np.uint8)
    cv2.circle(pupil_mask, center, radius, 255, -1)

    # Specular highlight removal
    x0 = max(0, center[0] - radius)
    y0 = max(0, center[1] - radius)
    w = min(radius * 2 + 1, I.shape[1] - x0)
    h = min(radius * 2 + 1, I.shape[0] - y0)

    if w > 0 and h > 0:
        local = I[y0:y0+h, x0:x0+w]

        # Mask of the pupil region inside ROI
        local_pupil_mask = np.zeros(local.shape, dtype=np.uint8)
        cv2.circle(local_pupil_mask, (radius, radius), radius, 255, -1)

        # Extract pixel values inside the pupil
        pupil_vals = cv2.bitwise_and(local, local, mask=local_pupil_mask)

        # Threshold to find bright pixels (specular highlights)
        _, thresh = cv2.threshold(pupil_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Highlights are pixels > threshold + margin
        highlights = ((local > (thresh + 10)) & (local_pupil_mask > 0)).astype(np.uint8) * 255

        # Morphological operations to clean noise
        highlights = cv2.morphologyEx(highlights, cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        # Connected component analysis
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(highlights)

        for i in range(1, num_labels):  # Skip label 0 (background)
            area = stats[i, cv2.CC_STAT_AREA]
            left = stats[i, cv2.CC_STAT_LEFT]
            top = stats[i, cv2.CC_STAT_TOP]
            width = stats[i, cv2.CC_STAT_WIDTH]
            height = stats[i, cv2.CC_STAT_HEIGHT]

            # Heuristic: specular highlights are small
            if area < 300:
                # Remove highlight - restore region in pupil mask
                for yy in range(top, top + height):
                    for xx in range(left, left + width):
                        if yy < labels.shape[0] and xx < labels.shape[1]:
                            if labels[yy, xx] == i:
                                pupil_mask[y0 + yy, x0 + xx] = 255

    # Additional Otsu-based specular removal
    roi_x = max(0, center[0] - radius)
    roi_y = max(0, center[1] - radius)
    roi_w = min(radius * 2 + 1, I.shape[1] - roi_x)
    roi_h = min(radius * 2 + 1, I.shape[0] - roi_y)

    if roi_w > 10 and roi_h > 10:
        local = I[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
        local_mask = np.zeros(local.shape, dtype=np.uint8)
        cv2.circle(local_mask, (local.shape[1]//2, local.shape[0]//2), radius, 255, -1)

        local_vals = cv2.bitwise_and(local, local, mask=local_mask)

        # Otsu inside pupil region
        t, _ = cv2.threshold(local_vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Remove bright spots inside pupil
        for y in range(local.shape[0]):
            for x in range(local.shape[1]):
                if local_mask[y, x] > 0 and local[y, x] > t + 10:
                    # Erase small region
                    cv2.circle(pupil_mask, (roi_x + x, roi_y + y), 2, 0, -1)

    # Final morphological clean
    pupil_mask = cv2.morphologyEx(pupil_mask, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    pupil_mask = cv2.morphologyEx(pupil_mask, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Sanity check: ensure mask area is reasonable
    area = np.count_nonzero(pupil_mask)
    if area < 10.0:
        return False, None, None, None

    return True, pupil_mask, center, radius