# Lane Detection with FPS Analysis

A simple yet effective lane detection system using **classical computer vision** techniques (no deep learning). This project demonstrates how to build a real-time lane detection pipeline, measure performance across different resolutions, and optimize for edge devices.

## Project Overview

This project implements a lane detection pipeline that processes video frames to identify road lanes using traditional OpenCV techniques. The goal is to demonstrate:

- Classic computer vision techniques for lane detection
- Performance measurement at different resolutions
- Optimization strategies for edge devices
- Real-world FPS (Frames Per Second) analysis

**Key Features:**
- ✅ No deep learning - uses classical CV only
- ✅ Real-time FPS measurement
- ✅ Dual-resolution testing (640×360 and 1280×720)
- ✅ ROI optimization for edge devices
- ✅ Synthetic video generation for testing
- ✅ Detailed performance analysis

---

## Computer Vision Pipeline Explanation

The lane detection pipeline consists of 7 sequential steps:

### 1. **Frame Resizing**
   - Dynamically resize input frames to target resolution
   - Enables testing at different performance levels
   - Trade-off: Lower resolution = higher FPS but less detail

### 2. **Grayscale Conversion**
   - Convert BGR (color) image to grayscale
   - Reduces data dimensionality (3 channels → 1 channel)
   - Lanes typically have high intensity contrast in grayscale

### 3. **Gaussian Blur**
   - Apply Gaussian blur with kernel size 5×5
   - **Purpose:** Reduce noise and smooth image
   - Prevents edge detection from picking up noise artifacts
   - **Kernel size:** Larger kernels = more smoothing but less detail

### 4. **Canny Edge Detection**
   - Detect edges in the image using Canny algorithm
   - **Low threshold:** 50 pixels
   - **High threshold:** 150 pixels
   - Identifies lane boundaries (white lane markings on dark road)
   - Output: Binary image with edges = 255, non-edges = 0

### 5. **Region of Interest (ROI) Mask** ⚡ **OPTIMIZATION**
   - Apply polygon mask to process only bottom **half** of frame
   - **Why:** Lanes are only visible in lower portion of image
   - Reduces computation by ~50%
   - Critical optimization for edge device performance
   - Vertices: `[0, H/2] → [0, H] → [W, H] → [W, H/2]`

### 6. **Hough Line Transform**
   - Detect straight lines in the edge image
   - **Parameters:**
     - `rho = 2`: Distance resolution (pixels)
     - `theta = π/180`: Angle resolution (1 degree)
     - `threshold = 50`: Minimum votes to detect a line
     - `min_line_length = 50`: Minimum line segment length
     - `max_line_gap = 10`: Maximum gap between segments
   - Returns array of lines: `[x1, y1, x2, y2]`

### 7. **Visualization**
   - Draw detected lines on original frame (green color)
   - Overlay FPS counter for real-time feedback
   - Display or save output video

---

## FPS vs Accuracy Trade-off Discussion

### Performance Results

| Resolution  | FPS  | Processing Time | Frame Time | Pixels    |
|-------------|------|-----------------|------------|-----------|
| 640×360     | 113.06 | 2.65s         | 8.84 ms   | 230,400   |
| 1280×720    | 74.20  | 4.04s         | 13.48 ms  | 921,600   |
| **Ratio**   | **0.66x** |            |            | **4x increase** |

### Key Insights

**1. FPS Degradation is Expected**
- Processing 1280×720 (921.6k pixels) vs 640×360 (230.4k pixels)
- **Pixel ratio:** 4x more pixels in 1280×720
- **FPS ratio:** 0.66x (only 66% of 640×360 FPS)
- **Efficiency:** 0.66 / 4 = 16.5% efficiency (computation scales super-linearly)

**2. Why Higher Resolution Reduces FPS More Than Proportionally**
- Gaussian blur, Canny, Hough: all O(n) where n = number of pixels
- Memory bandwidth limitations become apparent
- Cache misses increase with image size
- Non-linear computational overhead in algorithms

**3. Practical Trade-offs**

| Use Case | Best Resolution | Rationale |
|----------|-----------------|-----------|
| **Edge devices** (Raspberry Pi, IoT) | 320×180 | Prioritize real-time (>30 FPS) |
| **Mobile phones** | 640×360 | Balance speed and accuracy |
| **Desktop/Server** | 1280×720 or higher | Prioritize accuracy |
| **Autonomous vehicles** | 1920×1080+ | High accuracy, parallel processing |

**4. Achieving Target FPS**

For real-time applications (30 FPS requirement):
- **640×360:** ✅ Easy (113 FPS > 30 FPS)
- **1280×720:** ✅ Achievable (74 FPS > 30 FPS)
- **1920×1080:** ❓ May require optimization or parallel processing

---

## Edge Device Constraints

### What are Edge Devices?

Edge devices = devices that process data locally without cloud connectivity
- Embedded systems (Raspberry Pi, Jetson Nano)
- Mobile phones
- In-vehicle systems
- IoT devices

### Constraints on Edge Devices

| Constraint | Impact | Solution |
|-----------|--------|----------|
| **Limited Memory (512MB - 2GB)** | Cannot process high-res frames | Reduce resolution; stream processing |
| **Slow CPU** | Low FPS on complex models | Use classical CV instead of DL |
| **No GPU** | Neural networks run slowly | Use hand-crafted features |
| **Battery-powered** | Energy efficiency critical | Minimize computation, reduce resolution |
| **Thermal limits** | CPU throttles when hot | Optimize code, reduce workload |

### Optimization Strategies for Edge Devices

#### 1. **ROI Cropping (Implemented in this project)** ⚡
```
Instead of processing entire frame:
[Full frame: 1280×720]
        ↓
[ROI mask: process only bottom 1280×360]
        ↓
Reduces computation by ~50%
```

#### 2. **Resolution Reduction**
```
640×360 instead of 1920×1080 = 16x fewer pixels = 16x faster
```

#### 3. **Frame Skipping**
```
Process every 3rd frame instead of every frame:
Input: 30 FPS → Processing: 10 FPS but faster per-frame
```

#### 4. **Algorithm Simplification**
```
Use Hough Lines (fast) instead of neural networks (slow)
Trade-off: Lower accuracy but real-time performance
```

#### 5. **Quantization & Compression**
```
Use int8 instead of float32: 4x smaller memory footprint
```

---

## Optimization Applied

### ROI Cropping Implementation

**Location:** `src/utils.py` → `apply_roi_mask()` function

**How it works:**
```python
# Original frame dimensions: height × width
# Create polygon mask for bottom half only
vertices = np.array([
    [0, height // 2],           # Top-left
    [0, height],                 # Bottom-left  (full height)
    [width, height],             # Bottom-right
    [width, height // 2]         # Top-right
])

# Apply mask using bitwise AND
masked_frame = cv2.bitwise_and(edge_image, mask)
```

**Impact:**
- Reduces edge pixels to process by ~50%
- Lanes are in lower portion of frame (near horizon is not relevant)
- Improves FPS without sacrificing accuracy
- Particularly effective for dashboard camera views

**Why this works:**
- Lanes are always in the lower half of dashboard camera
- Sky/trees above horizon don't contain lane information
- Eliminates noise from irrelevant regions

---

## Project Structure

```
cv-lane-detection-fps/
│
├── data/
│   └── driving.mp4              # Input video (auto-generated if missing)
│
├── src/
│   ├── lane_detection.py         # Main pipeline with FPS measurement
│   └── utils.py                  # Helper functions for image processing
│
├── results/
│   └── fps_results.txt           # Performance results (auto-generated)
│
├── venv/                         # Virtual environment (ignored by git)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── .gitignore                    # Git ignore patterns

```

---

## How to Run the Project

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### 1. Clone or Download the Repository
```bash
git clone https://github.com/yourusername/cv-lane-detection-fps.git
cd cv-lane-detection-fps
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline
```bash
python src/lane_detection.py
```

**Output:**
- Console: Real-time FPS measurements for both resolutions
- File: Results saved to `results/fps_results.txt`
- Video: Synthetic test video generated at `data/driving.mp4` (if missing)

### 5. Using Your Own Video
Replace `data/driving.mp4` with your own video file. The pipeline automatically:
- Detects file existence
- Handles missing files gracefully
- Creates synthetic video for testing

---

## Example Output

```
============================================================
Lane Detection Pipeline - FPS Measurement
============================================================

Processing video at 640x360
ROI Optimization: Enabled

SD (640x360) Results:
  FPS: 113.06
  Total Frames: 300
  Total Time: 2.65s
  ROI Optimization: Yes

Processing video at 1280x720
ROI Optimization: Enabled

HD (1280x720) Results:
  FPS: 74.20
  Total Frames: 300
  Total Time: 4.04s
  ROI Optimization: Yes

Results saved to: results/fps_results.txt
```

---

## Technical Details

### Dependencies
- **opencv-python**: Image processing and video I/O
- **numpy**: Numerical computations and array operations
- **matplotlib**: Optional data visualization

### Computational Complexity
- **Time Complexity:** O(n) where n = number of pixels
- **Space Complexity:** O(n) for image storage and masks
- **Bottleneck:** Hough Line Transform (voting accumulator)

### Parameters Tuning

**For different lighting conditions:**
```python
# Darker scenes: Increase thresholds
apply_canny_edge_detection(frame, low_threshold=30, high_threshold=100)

# Brighter scenes: Decrease thresholds
apply_canny_edge_detection(frame, low_threshold=70, high_threshold=200)
```

**For different road types:**
```python
# Highways (longer lines):
detect_lanes_hough(frame, min_line_length=100, max_line_gap=20)

# City roads (shorter segments):
detect_lanes_hough(frame, min_line_length=30, max_line_gap=5)
```

---

## Limitations & Future Improvements

### Current Limitations
1. ❌ No lane tracking across frames (processes frames independently)
2. ❌ Struggles with shadows, rain, or poor lighting
3. ❌ Cannot detect curved lanes accurately (only straight lines)
4. ❌ No handling of lane occlusions (vehicles)
5. ❌ Single color space (grayscale only)

### Future Improvements
1. ✅ Add Kalman filtering for temporal smoothness
2. ✅ Implement color-space processing (HSV, LAB) for robustness
3. ✅ Add polynomial fitting for curved lanes
4. ✅ Implement lane tracking state machine
5. ✅ Add multi-resolution processing (image pyramids)
6. ✅ GPU acceleration with CUDA

---

## License

MIT License - Free to use for academic and commercial projects.

## Author

Built as a Computer Vision demonstration project showcasing classical image processing techniques.

---

## Questions?

For issues, suggestions, or questions:
1. Check the code comments in `src/lane_detection.py` and `src/utils.py`
2. Review the FPS results in `results/fps_results.txt`
3. Experiment with parameters in the pipeline functions

**Happy Lane Detecting! 🛣️**
