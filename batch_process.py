#!/usr/bin/env python3
"""
batchProcess - Batch classification tool for image forensics.

Allows you to check the BIoU score for all files in bulk by giving
the folder path of the dataset.

Dataset structure should be:
/root
    ├── real
    │   ├── face
    │   └── video
    └── synthetic
        ├── face
        ├── video
        └── eye

Usage:
    python batch_process.py <imageDataset_file_path>

Output:
    - Results are stored in a 'results' directory with visual output
    - Scores are written to 'biou_results.csv'
    - Accuracy is printed to terminal
"""

import sys
import os
import csv
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

from face_segmentation import extract_eyes_from_face
from eye_segmentation import normalize_eye_crop
from pupil_segment import find_pupil_mask
from biou import compute_biou


def is_image_file(path: str) -> bool:
    """
    Checks if the input file is a valid image file of known types.

    Args:
        path: String of the file path

    Returns:
        True if image file, False otherwise
    """
    lower = path.lower()
    return any(ext in lower for ext in ['.jpg', '.png', '.jpeg'])


def is_video_file(path: str) -> bool:
    """
    Checks if the input file is a valid video file of known types.

    Args:
        path: String of the file path

    Returns:
        True if video file, False otherwise
    """
    lower = path.lower()
    return any(ext in lower for ext in ['.mp4', '.avi', '.mov'])


def save_result_image(eye: np.ndarray, mask: np.ndarray,
                     out_path: str, biou: float) -> None:
    """
    Saves a composite image of the eye and the detected pupil mask.

    Args:
        eye: The input image patch containing the isolated eye region
        mask: The binary image mask representing the detected pupil region
        out_path: Full file path where the result should be saved
        biou: The BIoU score to be included as text annotation
    """
    # Resize mask if needed
    if mask.shape != eye.shape[:2]:
        mask_r = cv2.resize(mask, (eye.shape[1], eye.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    else:
        mask_r = mask.copy()

    # Convert to color
    mask_color = cv2.cvtColor(mask_r, cv2.COLOR_GRAY2BGR)

    # Add label
    label = f"BIoU = {biou:.4f}"
    cv2.putText(mask_color, label, (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Combine
    combined = np.hstack([eye, mask_color])
    cv2.imwrite(out_path, combined)


def save_eye_and_mask_separately(eye: np.ndarray, mask: np.ndarray,
                                 out_dir: str, base_name: str) -> None:
    """
    Saves the eye image and mask as separate files.

    Args:
        eye: The input image patch containing the isolated eye region
        mask: The binary image mask representing the detected pupil region
        out_dir: Directory path where files should be stored
        base_name: Base filename for both files
    """
    eye_path = os.path.join(out_dir, f"{base_name}_eye.jpg")
    mask_path = os.path.join(out_dir, f"{base_name}_mask.jpg")

    cv2.imwrite(eye_path, eye)
    cv2.imwrite(mask_path, mask)


def save_face_annotated_result(eye: np.ndarray, mask: np.ndarray,
                               landmarks: list, out_path: str, biou: float) -> None:
    """
    Saves an annotated image with landmarks and BIoU score.

    Args:
        eye: The input image patch containing the isolated eye region
        mask: The binary image mask representing the detected pupil region
        landmarks: List of landmark point coordinates
        out_path: Full file path where the result should be saved
        biou: The BIoU score to be included as text annotation
    """
    annotated = eye.copy()

    # Draw landmarks
    for pt in landmarks:
        cv2.circle(annotated, pt, 2, (0, 255, 0), -1)

    # Add label
    label = f"BIoU = {biou:.4f}"
    cv2.putText(annotated, label, (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Resize mask if needed
    if mask.shape != annotated.shape[:2]:
        mask_resized = cv2.resize(mask, (annotated.shape[1], annotated.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
    else:
        mask_resized = mask.copy()

    mask_color = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)

    # Combine
    combined = np.hstack([annotated, mask_color])
    cv2.imwrite(out_path, combined)


def process_eye_image(path: str, out_dir: str) -> Tuple[bool, float]:
    """
    Process a single eye image file.

    Args:
        path: File path to the input eye image
        out_dir: Directory path where results will be saved

    Returns:
        Tuple of (success, biou_score)
    """
    eye = cv2.imread(path)
    if eye is None:
        return False, -1.0

    norm = normalize_eye_crop(eye)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)

    success, mask, center, radius = find_pupil_mask(gray)
    if not success:
        return False, -1.0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return False, -1.0

    biou = compute_biou(mask, contours[0])

    base = Path(path).stem
    save_eye_and_mask_separately(norm, mask, out_dir, base)

    return True, biou


def process_face_image(path: str, out_path: str) -> Tuple[bool, float]:
    """
    Process a single face image file.

    Args:
        path: File path to the input face image
        out_path: Directory path where results will be saved

    Returns:
        Tuple of (success, biou_score)
    """
    success, left, right, left_pts, right_pts = extract_eyes_from_face(path)
    if not success:
        return False, -1.0

    L = -1.0
    R = -1.0
    mask_l = None
    mask_r = None

    # Process LEFT eye
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    success_l, mask_l, center_l, radius_l = find_pupil_mask(gray_l)

    if success_l:
        contours, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            L = compute_biou(mask_l, contours[0])

    # Process RIGHT eye
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    success_r, mask_r, center_r, radius_r = find_pupil_mask(gray_r)

    if success_r:
        contours, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            R = compute_biou(mask_r, contours[0])

    if L < 0 and R < 0:
        return False, -1.0

    # Choose better eye
    if L >= R:
        biou = L
        chosen_eye = left
        chosen_mask = mask_l
        chosen_landmarks = left_pts
    else:
        biou = R
        chosen_eye = right
        chosen_mask = mask_r
        chosen_landmarks = right_pts

    save_face_annotated_result(chosen_eye, chosen_mask, chosen_landmarks, out_path, biou)

    return True, biou


def process_video(path: str, out_path: str) -> Tuple[bool, float]:
    """
    Process a video file.

    Args:
        path: File path to the input video
        out_path: Directory path where results will be saved

    Returns:
        Tuple of (success, average_biou_score)
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return False, -1.0

    last_eye = None
    last_mask = None
    total = 0.0
    valid = 0

    for i in range(5):  # Process first 5 frames
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imwrite("__tmp.jpg", frame)

        success, left, right, left_pts, right_pts = extract_eyes_from_face("__tmp.jpg")
        if not success:
            continue

        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        success_mask, mask, center, radius = find_pupil_mask(gray)

        if success_mask:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 0:
                v = compute_biou(mask, contours[0])
                total += v
                valid += 1

                last_eye = left.copy()
                last_mask = mask.copy()

    cap.release()

    if valid == 0:
        return False, -1.0

    biou = total / valid
    if last_eye is not None and last_mask is not None:
        save_result_image(last_eye, last_mask, out_path, biou)

    return True, biou


def main():
    """
    Main function for batch processing.

    Prints:
    1. Total ACCURACY
    2. Individual validation success or failure of classification
    3. Individual BIoU scores for the images
    """
    if len(sys.argv) < 2:
        print("Usage: python batch_process.py <imageDataset_file_path>")
        sys.exit(1)

    root = sys.argv[1]
    out_root = "results"

    # Create CSV file
    csv_file = open("biou_results.csv", 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["Filename", "Type", "BIoU"])

    total = 0
    correct = 0

    # Print header
    print(f"{'Filename':<40}{'Type':<12}{'BIoU':<10}{'Correct':<12}")
    print("-" * 64)

    for img_type in ["real", "synthetic"]:
        for mode in ["eye", "face", "video"]:
            in_dir = os.path.join(root, img_type, mode)
            out_dir = os.path.join(out_root, img_type, mode)

            # Create output directory
            os.makedirs(out_dir, exist_ok=True)

            if not os.path.exists(in_dir):
                continue

            # Process all files in directory
            for entry in os.listdir(in_dir):
                path = os.path.join(in_dir, entry)

                if not os.path.isfile(path):
                    continue

                name = Path(path).stem
                out_path = os.path.join(out_dir, f"{name}_result.jpg")

                biou = -1.0
                ok = False

                if mode == "eye" and is_image_file(path):
                    ok, biou = process_eye_image(path, out_dir)
                elif mode == "face" and is_image_file(path):
                    ok, biou = process_face_image(path, out_path)
                elif mode == "video" and is_video_file(path):
                    ok, biou = process_video(path, out_path)

                if not ok:
                    continue

                # Determine if classification is correct
                is_correct = (
                    (img_type == "real" and biou > 0.5) or
                    (img_type == "synthetic" and biou < 0.5)
                )

                total += 1
                if is_correct:
                    correct += 1

                # Write to CSV
                csv_writer.writerow([entry, img_type, f"{biou:.6f}"])

                # Print result
                print(f"{entry:<30}{img_type+'|'+mode:<17}{biou:<10.3f}{'YES' if is_correct else 'NO':<12}")

    csv_file.close()

    # Print summary
    accuracy = (correct / total) if total > 0 else 0

    print("\n" + "=" * 40)
    print(f"TOTAL FILES  : {total}")
    print(f"CORRECT      : {correct}")
    print(f"FINAL ACCURACY = {accuracy:.6f}")
    print("=" * 40)


if __name__ == "__main__":
    main()
