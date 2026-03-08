# RealSense Box Edge Detection Workspace

This workspace demonstrates how to use an Intel RealSense depth camera to detect the edges of a box, and extract the real-world X, Y, Z coordinates (in meters) of its corners and center.

## Setup

1. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Plug in your Intel RealSense camera.

## Usage

### Main Detection Script

Run the main script to start live detection and 3D coordinate extraction:

```bash
python main.py
```

Optional arguments:
- `--width`: Set camera width (default 640)
- `--height`: Set camera height (default 480)
- `--fps`: Set camera framerate (default 30)
- `--min-area`: Minimum contour area for box detection (default 5000)

### Calibration Tool

If the box is colored and you want to use HSV color thresholding instead of Canny edges, you can run the calibration script:

```bash
python calibrate.py
```

## Structure
- `realsense_utils.py`: Utilities for interacting with the RealSense camera pipeline and intrinsics.
- `box_detector.py`: OpenCV logic for finding the box in the RGB image.
- `xyz_extractor.py`: Functions mapping 2D pixel coordinates to 3D spatial coordinates using the depth frame.
- `main.py`: The entry point bringing everything together in a live loop.
- `calibrate.py`: A helper script for tuning color detection ranges.
