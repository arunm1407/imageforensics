# Quick Start: Improved Diffusion Model Detection

## TL;DR

Test a single diffusion-generated image:
```bash
python detect_synthetic_improved.py --face=your_image.jpg --detailed
```

## What This Does

Based on the research paper **arXiv:2109.00162**, this tool detects AI-generated images by analyzing **pupil shape irregularities**.

- **Real pupils**: Nearly circular/elliptical (BIoU > 0.5)
- **AI-generated pupils**: Irregular shapes (BIoU < 0.5)

## Quick Examples

### 1. Basic Detection
```bash
python detect_synthetic_improved.py --face=./imageDataset/synthetic/face/man_1186.jpg
```

**Output:**
```
Result: SYNTHETIC
Confidence: 66.0%
Average BIoU: 0.1702
```

### 2. Detailed Analysis
```bash
python detect_synthetic_improved.py --face=./imageDataset/synthetic/face/man_1186.jpg --detailed
```

**Output:**
```
======================================================================
IMPROVED SYNTHETIC IMAGE DETECTION REPORT
Based on arXiv:2109.00162
======================================================================

🔍 CLASSIFICATION: SYNTHETIC
   Confidence: 66.0%
   Average BIoU: 0.1702

👁️  BILATERAL ANALYSIS:
   Left Eye BIoU:  0.1349
   Right Eye BIoU: 0.2056
   Average BIoU:   0.1702
   Difference:     0.0708

👁️  LEFT EYE METRICS:
   Circularity:    0.5086 (1.0 = perfect circle)
   Convexity:      1.0341
   Solidity:       0.8148
   Aspect Ratio:   0.3488

👁️  RIGHT EYE METRICS:
   Circularity:    0.7689 (1.0 = perfect circle)
   Convexity:      1.0164
   Solidity:       0.9375
   Aspect Ratio:   0.6461

📊 INTERPRETATION:
   ⚠️  This image shows signs of being AI-generated (diffusion/GAN)
   Reason: Irregular pupil shapes (BIoU < 0.5)
   Real human pupils should be nearly circular/elliptical

======================================================================
```

### 3. Headless Mode (No Display)
```bash
python detect_synthetic_improved.py --face=image.jpg --no-display
```

### 4. Custom Parameters
```bash
# Adjust boundary distance (default: 4 from paper)
python detect_synthetic_improved.py --face=image.jpg --boundary-distance 6
```

## Understanding the Output

### BIoU Score
- **0.7 - 1.0**: Very likely REAL (high confidence)
- **0.5 - 0.7**: Likely REAL (medium confidence)
- **0.3 - 0.5**: Likely SYNTHETIC (medium confidence)
- **0.0 - 0.3**: Very likely SYNTHETIC (high confidence)

### Confidence Score
- **80-100%**: Very confident in classification
- **60-80%**: Confident
- **40-60%**: Moderate confidence
- **0-40%**: Low confidence (edge case)

### Additional Metrics

**Circularity** (1.0 = perfect circle)
- Real pupils: Usually 0.8-1.0
- AI-generated: Often 0.3-0.7

**Convexity** (smooth boundary)
- Real pupils: Close to 1.0
- AI-generated: Often > 1.0 (irregular)

**Solidity** (filled area)
- Real pupils: Usually > 0.9
- AI-generated: More variable

**Aspect Ratio** (roundness)
- Real pupils: 0.7-1.0 (circular to slightly elliptical)
- AI-generated: More extreme values

## Comparison with Original

### Original Version
```bash
python check_pupil.py --face=image.jpg --display off
```

**Output:**
```
Left Eye BIoU = 0.017429193899782137
Right Eye BIoU = 0.03682393555811277
```

### Improved Version
```bash
python detect_synthetic_improved.py --face=image.jpg --no-display
```

**Output:**
```
Result: SYNTHETIC
Confidence: 66.0%
Average BIoU: 0.1702
```

**Key Differences:**
- ✅ Clearer classification (REAL vs SYNTHETIC)
- ✅ Confidence score (0-100%)
- ✅ Averaged bilateral score (both eyes)
- ✅ Additional irregularity metrics
- ✅ Interpretable results

## Testing Your Diffusion Images

### Stable Diffusion Generated
```bash
python detect_synthetic_improved.py --face=stable_diffusion_portrait.jpg --detailed
```

### DALL-E Generated
```bash
python detect_synthetic_improved.py --face=dalle_portrait.jpg --detailed
```

### Midjourney Generated
```bash
python detect_synthetic_improved.py --face=midjourney_portrait.jpg --detailed
```

## Common Issues

### "Face/eye extraction failed"
**Problem:** No face detected or pupils not visible

**Solutions:**
- Ensure face is clearly visible
- Check that both eyes are open and visible
- Try higher resolution image
- Remove glasses/sunglasses if present

### Low Confidence Scores
**Problem:** Classification has <50% confidence

**Causes:**
- Edge case (BIoU near 0.5 threshold)
- Poor image quality
- Unusual lighting
- Partial occlusion

**Solutions:**
- Try higher resolution image
- Manually inspect pupil shapes
- Use additional detection methods

### Misclassification of Real Images
**Problem:** Real images classified as SYNTHETIC

**Common Causes:**
- Squinted/small pupils
- Heavy image compression
- Watermarks over eyes
- Extreme lighting conditions
- Heavy makeup/contact lenses

## Performance Tips

### For Best Results:
1. ✅ Use high-resolution images (>512px)
2. ✅ Clear, front-facing faces
3. ✅ Both eyes visible and open
4. ✅ Good lighting on face
5. ✅ Minimal compression artifacts

### Avoid:
1. ❌ Low resolution (<256px)
2. ❌ Side profiles or extreme angles
3. ❌ Sunglasses or closed eyes
4. ❌ Heavy watermarks over eyes
5. ❌ Very compressed JPEGs

## Batch Processing

For multiple images, use the original batch processor:
```bash
python batch_process.py ./your_dataset
```

Then analyze individual interesting cases with the improved detector:
```bash
python detect_synthetic_improved.py --face=interesting_image.jpg --detailed
```

## Scientific Background

This implementation is based on:

**"Eyes Tell All: Irregular Pupil Shapes Reveal GAN-Generated Faces"**
Guo et al., IEEE ICASSP 2021
arXiv:2109.00162

Key findings:
- GAN/Diffusion models often generate irregular pupil shapes
- Boundary-based IoU scoring (d=4) achieves AUC=0.91
- Real pupils should be nearly circular (physiological constraint)
- Bilateral analysis (both eyes) improves robustness

## Next Steps

After running the improved detector, you can:

1. **Visualize Results**
   - Check the displayed visualization
   - Look at pupil masks and boundaries

2. **Interpret Metrics**
   - Compare BIoU scores between eyes
   - Check irregularity metrics
   - Understand confidence levels

3. **Refine Analysis**
   - Try different boundary distances
   - Compare with original detector
   - Manual visual inspection

4. **Batch Analysis**
   - Use batch_process.py for datasets
   - Identify patterns in your diffusion images
   - Compute accuracy statistics

## Help & Support

- **Documentation**: See README_IMPROVED.md
- **Improvements**: See IMPROVEMENTS_SUMMARY.md
- **Original**: See README_PYTHON.md
- **Paper**: https://arxiv.org/abs/2109.00162

## Example Workflow

```bash
# 1. Test a synthetic image
python detect_synthetic_improved.py \
    --face=./imageDataset/synthetic/face/man_1186.jpg \
    --detailed

# 2. Test a real image
python detect_synthetic_improved.py \
    --face=./imageDataset/real/face/rface11.jpeg \
    --detailed

# 3. Compare results
# Look at BIoU scores, confidence levels, and metrics

# 4. Test your own diffusion images
python detect_synthetic_improved.py \
    --face=my_stable_diffusion_image.jpg \
    --detailed
```

## That's It!

You're ready to detect diffusion-generated images using state-of-the-art pupil shape analysis. 🎉
