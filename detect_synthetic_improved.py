#!/usr/bin/env python3
"""
Improved Synthetic Image Detector

Based on "Eyes Tell All: Irregular Pupil Shapes Reveal GAN-Generated Faces"
(arXiv:2109.00162)

Key improvements for diffusion model detection:
1. Bilateral pupil analysis (both eyes)
2. Boundary-based BIoU scoring (d=4)
3. Multiple irregularity metrics
4. Robust classification with confidence scores
5. Enhanced visualization

Usage:
    python detect_synthetic_improved.py --face=image.jpg
    python detect_synthetic_improved.py --face=image.jpg --detailed
"""

import sys
import argparse
import cv2
import numpy as np
from typing import Tuple, Dict, Optional

from face_segmentation import extract_eyes_from_face
from eye_segmentation import normalize_eye_crop
from pupil_segment_improved import find_pupil_mask_improved
from biou_improved import (
    compute_biou_with_boundary,
    compute_biou_bilateral,
    compute_pupil_shape_irregularity,
    classify_image
)


def analyze_face_comprehensive(
    image_path: str,
    boundary_distance: int = 4,
    show_visualization: bool = True
) -> Optional[Dict]:
    """
    Comprehensive analysis of a face image for synthetic detection.

    Args:
        image_path: Path to face image
        boundary_distance: Boundary distance parameter (default: 4 from paper)
        show_visualization: Whether to display visualization

    Returns:
        Dictionary containing analysis results or None if failed
    """
    # Extract eyes
    success, left, right, left_pts, right_pts = extract_eyes_from_face(image_path)
    if not success:
        print("❌ Face/eye extraction failed.")
        return None

    results = {
        'image_path': image_path,
        'left_eye': {},
        'right_eye': {},
        'bilateral': {},
        'classification': {},
        'confidence': 0.0
    }

    # Process LEFT EYE
    gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    success_l, mask_l, center_l, radius_l = find_pupil_mask_improved(gray_l)

    if success_l:
        contours_l, _ = cv2.findContours(mask_l, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours_l) > 0:
            biou_l = compute_biou_with_boundary(mask_l, contours_l[0], boundary_distance)
            irregularity_l = compute_pupil_shape_irregularity(mask_l, contours_l[0])

            results['left_eye'] = {
                'biou': biou_l,
                'center': center_l,
                'radius': radius_l,
                'irregularity': irregularity_l,
                'mask': mask_l,
                'image': left
            }
    else:
        print("⚠️  Left pupil detection failed")
        return None

    # Process RIGHT EYE
    gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    success_r, mask_r, center_r, radius_r = find_pupil_mask_improved(gray_r)

    if success_r:
        contours_r, _ = cv2.findContours(mask_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours_r) > 0:
            biou_r = compute_biou_with_boundary(mask_r, contours_r[0], boundary_distance)
            irregularity_r = compute_pupil_shape_irregularity(mask_r, contours_r[0])

            results['right_eye'] = {
                'biou': biou_r,
                'center': center_r,
                'radius': radius_r,
                'irregularity': irregularity_r,
                'mask': mask_r,
                'image': right
            }
    else:
        print("⚠️  Right pupil detection failed")
        return None

    # Bilateral analysis (as recommended in paper)
    left_biou, right_biou, avg_biou = compute_biou_bilateral(
        mask_l, contours_l[0],
        mask_r, contours_r[0],
        boundary_distance
    )

    results['bilateral'] = {
        'left_biou': left_biou,
        'right_biou': right_biou,
        'average_biou': avg_biou,
        'bilateral_difference': abs(left_biou - right_biou)
    }

    # Classification
    classification, confidence = classify_image(avg_biou, threshold=0.5, use_paper_threshold=True)

    results['classification'] = {
        'label': classification,
        'confidence': confidence,
        'average_biou': avg_biou
    }

    # Visualization
    if show_visualization:
        visualize_results(results)

    return results


def visualize_results(results: Dict) -> None:
    """
    Create comprehensive visualization of detection results.

    Args:
        results: Analysis results dictionary
    """
    # Create visualization
    left_eye = results['left_eye']['image']
    right_eye = results['right_eye']['image']
    mask_l = results['left_eye']['mask']
    mask_r = results['right_eye']['mask']

    # Resize masks
    mask_l_color = cv2.cvtColor(cv2.resize(mask_l, (left_eye.shape[1], left_eye.shape[0])),
                                cv2.COLOR_GRAY2BGR)
    mask_r_color = cv2.cvtColor(cv2.resize(mask_r, (right_eye.shape[1], right_eye.shape[0])),
                                cv2.COLOR_GRAY2BGR)

    # Add BIoU scores
    left_biou = results['bilateral']['left_biou']
    right_biou = results['bilateral']['right_biou']
    avg_biou = results['bilateral']['average_biou']

    cv2.putText(mask_l_color, f"BIoU={left_biou:.3f}", (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(mask_r_color, f"BIoU={right_biou:.3f}", (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Combine visualizations
    left_combined = np.hstack([left_eye, mask_l_color])
    right_combined = np.hstack([right_eye, mask_r_color])
    full_viz = np.vstack([left_combined, right_combined])

    # Add classification info
    classification = results['classification']['label']
    confidence = results['classification']['confidence']

    color = (0, 255, 0) if classification == "REAL" else (0, 0, 255)
    label_text = f"{classification} (Confidence: {confidence:.2f}, Avg BIoU: {avg_biou:.3f})"

    cv2.putText(full_viz, label_text, (10, full_viz.shape[0] - 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Improved Detection Results", full_viz)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def print_detailed_report(results: Dict) -> None:
    """
    Print detailed analysis report.

    Args:
        results: Analysis results dictionary
    """
    print("\n" + "="*70)
    print("IMPROVED SYNTHETIC IMAGE DETECTION REPORT")
    print("Based on arXiv:2109.00162")
    print("="*70)

    # Classification
    classification = results['classification']['label']
    confidence = results['classification']['confidence']
    avg_biou = results['bilateral']['average_biou']

    print(f"\n🔍 CLASSIFICATION: {classification}")
    print(f"   Confidence: {confidence*100:.1f}%")
    print(f"   Average BIoU: {avg_biou:.4f}")

    # Bilateral analysis
    print(f"\n👁️  BILATERAL ANALYSIS:")
    print(f"   Left Eye BIoU:  {results['bilateral']['left_biou']:.4f}")
    print(f"   Right Eye BIoU: {results['bilateral']['right_biou']:.4f}")
    print(f"   Average BIoU:   {results['bilateral']['average_biou']:.4f}")
    print(f"   Difference:     {results['bilateral']['bilateral_difference']:.4f}")

    # Left eye details
    if 'irregularity' in results['left_eye']:
        print(f"\n👁️  LEFT EYE METRICS:")
        irreg = results['left_eye']['irregularity']
        print(f"   Circularity:    {irreg['circularity']:.4f} (1.0 = perfect circle)")
        print(f"   Convexity:      {irreg['convexity']:.4f}")
        print(f"   Solidity:       {irreg['solidity']:.4f}")
        print(f"   Aspect Ratio:   {irreg['aspect_ratio']:.4f}")

    # Right eye details
    if 'irregularity' in results['right_eye']:
        print(f"\n👁️  RIGHT EYE METRICS:")
        irreg = results['right_eye']['irregularity']
        print(f"   Circularity:    {irreg['circularity']:.4f} (1.0 = perfect circle)")
        print(f"   Convexity:      {irreg['convexity']:.4f}")
        print(f"   Solidity:       {irreg['solidity']:.4f}")
        print(f"   Aspect Ratio:   {irreg['aspect_ratio']:.4f}")

    # Interpretation
    print(f"\n📊 INTERPRETATION:")
    if classification == "SYNTHETIC":
        print(f"   ⚠️  This image shows signs of being AI-generated (diffusion/GAN)")
        print(f"   Reason: Irregular pupil shapes (BIoU < 0.5)")
        print(f"   Real human pupils should be nearly circular/elliptical")
    else:
        print(f"   ✅ This image appears to be a real photograph")
        print(f"   Reason: Regular pupil shapes (BIoU > 0.5)")

    print("\n" + "="*70 + "\n")


def main():
    """Main function for improved synthetic detection."""
    parser = argparse.ArgumentParser(
        description='Improved Synthetic Image Detector (Optimized for Diffusion Models)'
    )

    parser.add_argument('--face', type=str, required=True, help='Path to face image')
    parser.add_argument('--detailed', action='store_true',
                       help='Show detailed analysis report')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable visualization display')
    parser.add_argument('--boundary-distance', type=int, default=4,
                       help='Boundary distance parameter (default: 4 from paper)')

    args = parser.parse_args()

    # Analyze
    results = analyze_face_comprehensive(
        args.face,
        boundary_distance=args.boundary_distance,
        show_visualization=not args.no_display
    )

    if results is None:
        print("❌ Analysis failed")
        sys.exit(1)

    # Print results
    if args.detailed:
        print_detailed_report(results)
    else:
        classification = results['classification']['label']
        confidence = results['classification']['confidence']
        avg_biou = results['bilateral']['average_biou']

        print(f"\nResult: {classification}")
        print(f"Confidence: {confidence*100:.1f}%")
        print(f"Average BIoU: {avg_biou:.4f}")


if __name__ == "__main__":
    main()
