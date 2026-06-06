# Pedestrian Detection

Python scripts generated from `Copy of Tutorial 4_ Object Detection using Pre-trained Models.ipynb - Colab.pdf` for pedestrian detection and related sensor-fusion demonstrations.

## Scripts

- `scripts/01_yolov4_pedestrian_detection.py` - YOLOv4 pedestrian detection on an image.
- `scripts/02_yolo_radar_dbscan_detection.py` - YOLO object detection with simulated radar points and DBSCAN clustering.
- `scripts/03_sensor_fusion_comparison.py` - simple sensor fusion compared with EKF-based tracking.
- `scripts/04_sensor_fusion_validation.py` - validation pipeline for the pedestrian sensor-fusion system.

The raw PDF code extraction is kept in `docs/extracted_code_blocks_from_pdf.txt`.

## Open Source Used

- Python
- OpenCV / `opencv-python`
- NumPy
- Requests
- Matplotlib
- scikit-learn, including DBSCAN
- SciPy, including `linear_sum_assignment`
- YOLOv4 configuration and pretrained weights from the AlexeyAB Darknet project
- COCO object class labels used by YOLOv4

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

Run the main pedestrian detector:

```powershell
python scripts\01_yolov4_pedestrian_detection.py
```

Run the other tutorial scripts:

```powershell
python scripts\02_yolo_radar_dbscan_detection.py
python scripts\03_sensor_fusion_comparison.py
python scripts\04_sensor_fusion_validation.py
```

The scripts create `weights/`, `data/`, and `out/` folders as needed. The YOLOv4 weights are large and download on first run.

## Note

The source PDF export clipped a few long lines at the page edge. Those clipped line endings were restored so the generated Python scripts pass syntax checking while preserving the tutorial code structure.
