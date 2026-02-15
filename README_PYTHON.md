# Image Forensics - Python Implementation

This is a Python conversion of the original C++ image forensics tool. The logic is **exactly the same** as the C++ version.

## Purpose

This project provides tools to detect AI-generated/synthetic images by analyzing pupil characteristics using:
- Pupil segmentation using Circular/Axial Hough Transform (CAHT)
- Boundary IoU (BIoU) computation
- Custom ellipse fitting with Direct Least Squares method

## Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/chandramathi/imageforensics.git
cd imageforensics
```

### Step 2: Install Python dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installing `dlib` can be tricky. You may need to install CMake first:

#### On macOS:
```bash
brew install cmake
pip install dlib
```

#### On Ubuntu/Debian:
```bash
sudo apt-get install cmake
pip install dlib
```

#### On Windows:
Follow the dlib installation guide: https://learnopencv.com/install-dlib-on-windows/

### Step 3: Download the facial landmark predictor

Download the file from:
```
https://drive.google.com/file/d/1bTncJBz7xaIIRg2VO590DAufrzhy4wxv/view?usp=drive_link
```

Place `shape_predictor_68_face_landmarks.dat` in the project root directory.

## Usage

### Tool 1: check_pupil.py - Individual image/video classification

Process a single eye image:
```bash
python check_pupil.py --eye=./imageDataset/synthetic/face/fface1.jpg
```

Process a face image:
```bash
python check_pupil.py --face=./imageDataset/real/face/rface1.jpg
```

Process a video (default 30 frames):
```bash
python check_pupil.py --video=./imageDataset/synthetic/video/video1.mp4
```

Process a video with custom frame count:
```bash
python check_pupil.py --video=./imageDataset/synthetic/video/video1.mp4 --frames 50
```

Disable display:
```bash
python check_pupil.py --face=./imageDataset/real/face/rface1.jpg --display off
```

### Tool 2: batch_process.py - Batch processing

Process an entire dataset:
```bash
python batch_process.py ./imageDataset
```

**Dataset structure:**
```
/root
    ├── real
    │   ├── face
    │   └── video
    └── synthetic
        ├── face
        ├── video
        └── eye
```

### Output

- Results are stored in a `results/` directory with visual output showing:
  - Original eye image
  - Pupil mask
  - BIoU score overlay

- Scores are written to `biou_results.csv` in the current directory

- Accuracy metrics are printed to the terminal

## Algorithm Overview

### Pupil Segmentation Pipeline

**Preprocess | Localization | CAHT Center Detection | Post-Processing**

1. **Preprocess**: Grayscale conversion, intensity normalization (CLAHE), median blur filtering
2. **Pupil Localization**: Extract eye regions from face using dlib's 68-point facial landmarks
3. **CAHT-Based Center Identification**:
   - Canny edge detection
   - Hough Circle Transform to detect pupil candidates
   - Score circles based on:
     - Darkness (pupils are dark)
     - Edge coverage (strong circular boundary)
     - Distance from image center
4. **Post-Processing**:
   - Specular highlight removal
   - Morphological refinement
   - Ellipse fitting using Direct Least Squares
   - BIoU (Boundary IoU) computation

### BIoU Score Interpretation

- **BIoU > 0.5**: Likely **real/authentic** image
- **BIoU < 0.5**: Likely **synthetic/AI-generated** image

## Key Differences from C++ Version

1. **Language**: Python instead of C++
2. **Dependencies**: Uses `opencv-python`, `numpy`, and `dlib` Python packages
3. **Syntax**: Pythonic code style with type hints
4. **Same Logic**: All algorithms, parameters, and thresholds are **identical** to the C++ version

## Module Structure

```
ellipse_fitter.py      - Custom ellipse fitting using Direct Least Squares
biou.py                - Boundary IoU computation
eye_segmentation.py    - Eye normalization and preprocessing
pupil_segment.py       - CAHT-based pupil detection
face_segmentation.py   - Face detection and eye extraction using dlib
check_pupil.py         - Single file processing tool
batch_process.py       - Batch processing tool
```

## Testing with Diffusion-Generated Images

To test with diffusion-generated images (e.g., from Stable Diffusion, DALL-E, Midjourney):

1. Organize images into the dataset structure
2. Run batch processing:
   ```bash
   python batch_process.py ./your_dataset
   ```
3. Check the BIoU scores and accuracy

Expected behavior:
- Real images should have BIoU > 0.5
- Synthetic/AI-generated images should have BIoU < 0.5

## Troubleshooting

**Issue**: `dlib` installation fails
- **Solution**: Install CMake first, then retry

**Issue**: `shape_predictor_68_face_landmarks.dat` not found
- **Solution**: Download the file from the Google Drive link above and place it in the project root

**Issue**: Face detection fails
- **Solution**: Ensure the image contains a clearly visible face with both eyes

**Issue**: Low accuracy on custom dataset
- **Solution**: The algorithm works best on high-resolution images with clear pupil visibility

## References

- Original C++ implementation: https://github.com/chandramathi/imageforensics
- Video Demo: https://drive.google.com/file/d/1njDRtyG3fm9Un3lxuU6lclEvXTJCw6ma/view?usp=drive_link
- Report: https://drive.google.com/file/d/1y-APfPtpcWAFhMi_RC04lmAXGRjPK_i-/view?usp=drive_link
- dlib: https://github.com/davisking/dlib

## License

Same as the original C++ project.
