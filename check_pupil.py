#!/usr/bin/env python3
"""
checkPupil - Individual image/video classification tool.

Allows you to individually classify any given image/video for
pupil-based generated image classification.

Usage:
    python check_pupil.py --eye=input_eye.jpg
    python check_pupil.py --face=input_face.jpg
    python check_pupil.py --video=input.mp4 [--frames 30] [--display on/off]
"""

import sys
import argparse
import cv2
import numpy as np
from typing import Tuple

from face_segmentation import extract_eyes_from_face
from eye_segmentation import normalize_eye_crop
from pupil_segment import find_pupil_mask
from biou import compute_biou


def is_video(path: str) -> bool:
    """
    Checks if the provided string path represents a video file.

    Args:
        path: The input string of the file path

    Returns:
        True if video file, False otherwise
    """
    lower = path.lower()
    return lower.endswith(('.mp4', '.avi', '.mov'))


def show_eye_and_mask(eye: np.ndarray, mask_gray: np.ndarray, biou: float) -> None:
    """
    Displays the detected eye region, superimposes the pupil mask,
    and prints the BIoU score for visual verification.

    Args:
        eye: The input image patch containing the isolated eye region
        mask_gray: The grayscale image mask representing the detected pupil
        biou: The BIoU score calculated for the detected pupil
    """
    # Resize mask if needed
    if mask_gray.shape != eye.shape[:2]:
        mask_resized = cv2.resize(mask_gray, (eye.shape[1], eye.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
    else:
        mask_resized = mask_gray.copy()

    # Convert mask to color
    mask_color = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)

    # Add BIoU label
    label = f"BIoU = {biou:.4f}"
    cv2.putText(mask_color, label, (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Combine eye and mask side by side
    combined = np.hstack([eye, mask_color])

    cv2.imshow("Eye + Mask", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_eye_mode(input_path: str, display: bool) -> None:
    """
    Process an eye image.

    Args:
        input_path: Path to the eye image
        display: Whether to display results
    """
    eye = cv2.imread(input_path)
    if eye is None:
        print("Could not read input image.")
        return

    norm = normalize_eye_crop(eye)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)

    success, mask, center, radius = find_pupil_mask(gray)
    if not success:
        print("Pupil not found.")
        return

    # Find contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        print("No contour found.")
        return

    biou = compute_biou(mask, contours[0])
    print(f"BIoU = {biou}")

    if display:
        show_eye_and_mask(norm, mask, biou)


def run_face_mode(input_path: str, display: bool) -> None:
    """
    Process a face image and extract both eyes.

    Args:
        input_path: Path to the face image
        display: Whether to display results
    """
    success, left, right, left_pts, right_pts = extract_eyes_from_face(input_path)
    if not success:
        print("Face/eye extraction failed.")
        return

    # Process LEFT EYE
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    success_l, mask_l, center_l, radius_l = find_pupil_mask(gray_l)

    if not success_l:
        print("Left pupil not found.")
        return

    contours_l, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_l) == 0:
        print("No contour for left eye.")
        return

    biou_l = compute_biou(mask_l, contours_l[0])
    print(f"Left Eye BIoU = {biou_l}")

    # Process RIGHT EYE
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    success_r, mask_r, center_r, radius_r = find_pupil_mask(gray_r)

    if not success_r:
        print("Right pupil not found.")
        return

    contours_r, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours_r) == 0:
        print("No contour for right eye.")
        return

    biou_r = compute_biou(mask_r, contours_r[0])
    print(f"Right Eye BIoU = {biou_r}")

    if display:
        show_eye_and_mask(left, mask_l, biou_l)
        show_eye_and_mask(right, mask_r, biou_r)


def run_video_mode(input_path: str, max_frames: int, display: bool) -> None:
    """
    Process a video file frame by frame.

    Args:
        input_path: Path to the video file
        max_frames: Maximum number of frames to process
        display: Whether to display results
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("Cannot open video.")
        return

    print(f"Processing first {max_frames} frames")

    for i in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # Save temporary frame
        temp_name = "__temp_frame.jpg"
        cv2.imwrite(temp_name, frame)

        # Extract eyes
        success, left, right, left_pts, right_pts = extract_eyes_from_face(temp_name)
        if not success:
            print(f"Frame {i}: No face detected")
            continue

        # Process LEFT EYE
        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        success_l, mask_l, center_l, radius_l = find_pupil_mask(gray_l)

        if success_l:
            contours, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 0:
                biou_l = compute_biou(mask_l, contours[0])
                print(f"Frame {i} - Left Eye BIoU = {biou_l}")

                if display:
                    show_eye_and_mask(left, mask_l, biou_l)

        # Process RIGHT EYE
        gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        success_r, mask_r, center_r, radius_r = find_pupil_mask(gray_r)

        if success_r:
            contours, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) > 0:
                biou_r = compute_biou(mask_r, contours[0])
                print(f"Frame {i} - Right Eye BIoU = {biou_r}")

                if display:
                    show_eye_and_mask(right, mask_r, biou_r)

    cap.release()
    cv2.destroyAllWindows()


def main():
    """
    The core function that runs the command line tool checkPupil which can
    take one file at a time and process pupil based generated image classification.
    """
    parser = argparse.ArgumentParser(
        description='checkPupil - Individual image/video classification tool'
    )

    parser.add_argument('--eye', type=str, help='Path to eye image')
    parser.add_argument('--face', type=str, help='Path to face image')
    parser.add_argument('--video', type=str, help='Path to video file')
    parser.add_argument('--display', type=str, default='on',
                       choices=['on', 'off'],
                       help='Display results (default: on)')
    parser.add_argument('--frames', type=int, default=30,
                       help='Number of frames to process for video (default: 30)')

    args = parser.parse_args()

    # Determine mode
    input_path = None
    mode = None

    if args.eye:
        mode = 'eye'
        input_path = args.eye
    elif args.face:
        mode = 'face'
        input_path = args.face
    elif args.video:
        mode = 'video'
        input_path = args.video

    if not mode or not input_path:
        parser.print_help()
        sys.exit(1)

    display = (args.display == 'on')

    if mode == 'eye':
        run_eye_mode(input_path, display)
    elif mode == 'face':
        run_face_mode(input_path, display)
    elif mode == 'video':
        run_video_mode(input_path, args.frames, display)
    else:
        print("Invalid mode.")
        sys.exit(1)


if __name__ == "__main__":
    main()
