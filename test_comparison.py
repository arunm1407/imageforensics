#!/usr/bin/env python3
"""
Comparison test script: Original vs Improved detection
"""

import sys
import os
from pathlib import Path

from face_segmentation import extract_eyes_from_face
from eye_segmentation import normalize_eye_crop
from pupil_segment import find_pupil_mask as find_pupil_original
from pupil_segment_improved import find_pupil_mask_improved
from biou import compute_biou as compute_biou_original
from biou_improved import compute_biou_with_boundary, classify_image
import cv2

def test_image(image_path, expected_label):
    """Test an image with both original and improved methods."""

    print(f"\n{'='*70}")
    print(f"Testing: {Path(image_path).name}")
    print(f"Expected: {expected_label}")
    print(f"{'='*70}")

    # Extract eyes
    success, left, right, left_pts, right_pts = extract_eyes_from_face(image_path)
    if not success:
        print("❌ Face extraction failed")
        return None

    results = {
        'image': image_path,
        'expected': expected_label,
        'original': {},
        'improved': {}
    }

    # ORIGINAL METHOD
    print("\n--- ORIGINAL METHOD ---")
    try:
        # Left eye
        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        success_l, mask_l, center_l, radius_l = find_pupil_original(gray_l)

        if success_l:
            contours_l, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours_l) > 0:
                biou_l_orig = compute_biou_original(mask_l, contours_l[0])

                # Right eye
                gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
                success_r, mask_r, center_r, radius_r = find_pupil_original(gray_r)

                if success_r:
                    contours_r, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if len(contours_r) > 0:
                        biou_r_orig = compute_biou_original(mask_r, contours_r[0])

                        avg_biou_orig = (biou_l_orig + biou_r_orig) / 2.0
                        pred_orig = "REAL" if avg_biou_orig > 0.5 else "SYNTHETIC"
                        correct_orig = (pred_orig == expected_label)

                        results['original'] = {
                            'left_biou': biou_l_orig,
                            'right_biou': biou_r_orig,
                            'avg_biou': avg_biou_orig,
                            'prediction': pred_orig,
                            'correct': correct_orig
                        }

                        print(f"Left BIoU:  {biou_l_orig:.4f}")
                        print(f"Right BIoU: {biou_r_orig:.4f}")
                        print(f"Avg BIoU:   {avg_biou_orig:.4f}")
                        print(f"Prediction: {pred_orig} {'✅' if correct_orig else '❌'}")
    except Exception as e:
        print(f"Original method failed: {e}")

    # IMPROVED METHOD
    print("\n--- IMPROVED METHOD ---")
    try:
        # Left eye
        gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        success_l, mask_l, center_l, radius_l = find_pupil_mask_improved(gray_l)

        if success_l:
            contours_l, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours_l) > 0:
                biou_l_imp = compute_biou_with_boundary(mask_l, contours_l[0], boundary_distance=4)

                # Right eye
                gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
                success_r, mask_r, center_r, radius_r = find_pupil_mask_improved(gray_r)

                if success_r:
                    contours_r, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if len(contours_r) > 0:
                        biou_r_imp = compute_biou_with_boundary(mask_r, contours_r[0], boundary_distance=4)

                        avg_biou_imp = (biou_l_imp + biou_r_imp) / 2.0
                        pred_imp, confidence = classify_image(avg_biou_imp)
                        correct_imp = (pred_imp == expected_label)

                        results['improved'] = {
                            'left_biou': biou_l_imp,
                            'right_biou': biou_r_imp,
                            'avg_biou': avg_biou_imp,
                            'prediction': pred_imp,
                            'confidence': confidence,
                            'correct': correct_imp
                        }

                        print(f"Left BIoU:  {biou_l_imp:.4f}")
                        print(f"Right BIoU: {biou_r_imp:.4f}")
                        print(f"Avg BIoU:   {avg_biou_imp:.4f}")
                        print(f"Prediction: {pred_imp} (Confidence: {confidence*100:.1f}%) {'✅' if correct_imp else '❌'}")
    except Exception as e:
        print(f"Improved method failed: {e}")

    return results


def main():
    """Run comparison tests."""

    print("\n" + "="*70)
    print("COMPARISON TEST: Original vs Improved Detection")
    print("="*70)

    # Test images
    test_cases = [
        # Synthetic images
        ("./imageDataset/synthetic/face/man_1186.jpg", "SYNTHETIC"),
        ("./imageDataset/synthetic/face/man_0298.jpg", "SYNTHETIC"),
        ("./imageDataset/synthetic/face/man_1192.jpg", "SYNTHETIC"),
        ("./imageDataset/synthetic/face/man_0267.jpg", "SYNTHETIC"),
        ("./imageDataset/synthetic/face/man_1179.jpg", "SYNTHETIC"),

        # Real images
        ("./imageDataset/real/face/rface11.jpeg", "REAL"),
        ("./imageDataset/real/face/rface13.jpeg", "REAL"),
    ]

    all_results = []

    for img_path, expected in test_cases:
        if os.path.exists(img_path):
            result = test_image(img_path, expected)
            if result:
                all_results.append(result)
        else:
            print(f"⚠️  Image not found: {img_path}")

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)

    orig_correct = sum(1 for r in all_results if r.get('original', {}).get('correct', False))
    imp_correct = sum(1 for r in all_results if r.get('improved', {}).get('correct', False))
    total = len(all_results)

    print(f"\nTotal images tested: {total}")
    print(f"\nOriginal method accuracy:  {orig_correct}/{total} ({orig_correct/total*100:.1f}%)")
    print(f"Improved method accuracy:  {imp_correct}/{total} ({imp_correct/total*100:.1f}%)")

    # Detailed comparison
    print("\n" + "="*70)
    print("DETAILED COMPARISON")
    print("="*70)

    print(f"\n{'Image':<30} {'Expected':<10} {'Original':<15} {'Improved':<15} {'Winner':<10}")
    print("-"*80)

    for r in all_results:
        img_name = Path(r['image']).name[:28]
        expected = r['expected']

        orig_pred = r.get('original', {}).get('prediction', 'N/A')
        orig_correct = '✅' if r.get('original', {}).get('correct', False) else '❌'

        imp_pred = r.get('improved', {}).get('prediction', 'N/A')
        imp_conf = r.get('improved', {}).get('confidence', 0)
        imp_correct = '✅' if r.get('improved', {}).get('correct', False) else '❌'

        # Determine winner
        if r.get('original', {}).get('correct', False) and not r.get('improved', {}).get('correct', False):
            winner = "Original"
        elif r.get('improved', {}).get('correct', False) and not r.get('original', {}).get('correct', False):
            winner = "Improved"
        elif r.get('original', {}).get('correct', False) and r.get('improved', {}).get('correct', False):
            winner = "Both ✅"
        else:
            winner = "Neither"

        print(f"{img_name:<30} {expected:<10} {orig_pred} {orig_correct:<10} {imp_pred} {imp_correct:<10} {winner:<10}")

    print("\n" + "="*70)


if __name__ == "__main__":
    main()
