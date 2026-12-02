# WeldEye — AI Weld Defect Detection

Theme #16: Weld Defects from Images | SPbPU Winter University 2026

## Quick Start

```bash
# 1. Install dependencies
pip install ultralytics opencv-python streamlit roboflow

# 2. Download dataset (get free API key at app.roboflow.com)
cd weldeye
python scripts/download_dataset.py --api-key YOUR_ROBOFLOW_KEY

# 3. Train model
python scripts/train.py --epochs 50 --model yolov8n.pt

# 4. Run web app
streamlit run app/app.py
```

## Project Structure

```
weldeye/
├── app/
│   └── app.py              # Streamlit web interface
├── scripts/
│   ├── download_dataset.py  # Roboflow dataset downloader
│   ├── preprocess.py        # OpenCV image preprocessing
│   ├── detect.py            # Detection + severity mapping
│   └── train.py             # YOLOv8 training script
├── data/                    # Datasets (gitignored)
├── models/                  # Saved models
└── runs/                    # Training runs & results
```

## Pipeline

Camera/Photo → Preprocessing (OpenCV) → YOLOv8 Detection → Web Dashboard + Report

## Tech Stack

- **YOLOv8** (Ultralytics) — object detection
- **OpenCV** — image preprocessing (CLAHE, denoising, sharpening)
- **Streamlit** — web interface
- **Roboflow** — labeled dataset (1964 images)

## Defect Classes

| Class | Severity | ISO 5817 |
|-------|----------|----------|
| Crack | Critical | Reject |
| Lack of fusion | Critical | Reject |
| Porosity | Major | Repair |
| Undercut | Moderate | Measure |
| Spatter | Minor | Clean |
| Good weld | Pass | — |

## Team

SPbPU Winter University 2026 — Turing Track, 6-person team
