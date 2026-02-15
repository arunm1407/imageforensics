"""
Face segmentation module for extracting eye regions using dlib.

Uses dlib library to detect faces and extract the left and right eyes
which are further sent down for pupil extraction.
"""

import cv2
import numpy as np
import dlib
from typing import Tuple, Optional, List


def _expand_eye_box(shape, idx: List[int], w: int, h: int) -> Tuple[int, int, int, int]:
    """
    Expand the eye bounding box with padding.

    This function adds a few pixels while segmenting a bit more than the original
    returned through dlib because when the eyelids are narrow or almost closed the
    further operations down the pipeline will throw an error because of lack of pixels to work with.

    Args:
        shape: dlib facial landmark detection result
        idx: List of landmark indices corresponding to the eye points
        w: Image width
        h: Image height

    Returns:
        Tuple of (x1, y1, x2, y2) coordinates for the expanded eye box
    """
    minx = shape.part(idx[0]).x
    maxx = minx
    miny = shape.part(idx[0]).y
    maxy = miny

    for i in idx:
        minx = min(minx, shape.part(i).x)
        maxx = max(maxx, shape.part(i).x)
        miny = min(miny, shape.part(i).y)
        maxy = max(maxy, shape.part(i).y)

    # Add margin
    margin = 30
    minx -= margin
    miny -= margin
    maxx += margin
    maxy += margin

    width = maxx - minx
    height = maxy - miny
    side = max(width, height)

    cx = (minx + maxx) // 2
    cy = (miny + maxy) // 2

    half = side // 2
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w - 1, cx + half)
    y2 = min(h - 1, cy + half)

    return x1, y1, x2, y2


def extract_eyes_from_face(
    image_path: str
) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray],
           Optional[List[Tuple[int, int]]], Optional[List[Tuple[int, int]]]]:
    """
    Extracts the left and right eye regions from a detected face image.

    Uses dlib library to extract the left and right eyes which are further
    sent down for pupil extraction. This function performs facial landmark detection,
    identifies the eye landmarks, and then crops the image patches corresponding to the eyes.

    Args:
        image_path: Path to the input image file containing a face

    Returns:
        Tuple of (success, left_eye, right_eye, left_landmarks, right_landmarks)
        - success: Boolean indicating if eyes were successfully extracted
        - left_eye: Extracted left eye image (or None)
        - right_eye: Extracted right eye image (or None)
        - left_landmarks: List of landmark points for left eye (or None)
        - right_landmarks: List of landmark points for right eye (or None)
    """
    try:
        # Load image using dlib
        img = dlib.load_rgb_image(image_path)
    except Exception as e:
        print(f"Image loading failed: {e}")
        return False, None, None, None, None

    # Initialize face detector and shape predictor
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

    # Detect faces
    dets = detector(img, 1)

    if len(dets) == 0:
        return False, None, None, None, None

    # Get landmarks for first detected face
    shape = predictor(img, dets[0])

    # Eye landmark indices (dlib 68-point model)
    left_idx = [36, 37, 38, 39, 40, 41]
    right_idx = [42, 43, 44, 45, 46, 47]

    H, W = img.shape[:2]

    # Get expanded bounding boxes for eyes
    Lx1, Ly1, Lx2, Ly2 = _expand_eye_box(shape, left_idx, W, H)
    Rx1, Ry1, Rx2, Ry2 = _expand_eye_box(shape, right_idx, W, H)

    # Extract eye regions
    left_eye = img[Ly1:Ly2+1, Lx1:Lx2+1].copy()
    right_eye = img[Ry1:Ry2+1, Rx1:Rx2+1].copy()

    # Convert from RGB to BGR (OpenCV format)
    left_eye = cv2.cvtColor(left_eye, cv2.COLOR_RGB2BGR)
    right_eye = cv2.cvtColor(right_eye, cv2.COLOR_RGB2BGR)

    # Extract landmarks relative to cropped eye regions
    left_landmarks = []
    for idx in left_idx:
        pt = shape.part(idx)
        x = pt.x - Lx1
        y = pt.y - Ly1

        if 0 <= x < left_eye.shape[1] and 0 <= y < left_eye.shape[0]:
            left_landmarks.append((x, y))

    right_landmarks = []
    for idx in right_idx:
        pt = shape.part(idx)
        x = pt.x - Rx1
        y = pt.y - Ry1

        if 0 <= x < right_eye.shape[1] and 0 <= y < right_eye.shape[0]:
            right_landmarks.append((x, y))

    return True, left_eye, right_eye, left_landmarks, right_landmarks