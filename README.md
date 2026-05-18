# Coin Detection, Classification, and Counting

**Image Processing and Computer Vision - Assignment Module #1**  
University of Bologna

## Overview

Classical computer vision pipeline (no ML/DL) that:
1. Detects Euro coins in photographs using Circular Hough Transform
2. Classifies each coin denomination (1¢ – 2€) via SIFT feature matching with HSV color + radius fallback
3. Outputs per-image coin counts, partial amounts, and total monetary value

Notebooks:
- `assignment_module_one.ipynb` — final submission notebook with step-by-step markdown explanations
- `coin_pipeline.ipynb` — development/debug version

## Setup

This project requires the `coin_dataset.zip` file, which is **not included in the repository** (excluded via `.gitignore`).

### On Google Colab

1. Upload `coin_dataset.zip` to your Google Drive under `MyDrive/AssignmentsIPCV/`
2. Run the setup cell at the top of the notebook to mount Drive and extract the dataset:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   !cp -r /content/drive/MyDrive/AssignmentsIPCV/coin_dataset.zip ./
   !unzip -o coin_dataset.zip
   ```

### Locally (VS Code / Jupyter)

Place `coin_dataset.zip` in the project root and extract it:
```bash
unzip -o coin_dataset.zip -x "__MACOSX/*" "*.DS_Store"
```

Then open `assignment_module_one.ipynb` and run all cells (the notebook auto-detects the dataset path).

## Dataset structure

```
coin_dataset/
├── reference_set/   # 8 images, one per denomination (filename = value, e.g. 1euro.jpg)
└── target_set/      # 142 images with one or more coins, no labels
```

## Pipeline summary

| Step | Technique | Notes |
|------|-----------|-------|
| Pre-processing | Gaussian blur 9×9 σ=2.0 | Suppresses engraved coin texture |
| Detection | `cv2.HoughCircles` | Justified over blob detectors — coins have known circular shape |
| Classification A | SIFT + BFMatcher (Lowe ratio 0.75) | Primary method |
| Classification B | Mean HSV color distance | Fallback when SIFT confidence is low |
| Classification C | Scaled radius tiebreak | Last resort when B is tied |

## Output format

```
image_85.jpg - 5 coin(s) found:
  Coin 1 {value: 1.000}
  Coin 2 {value: 0.200}
  ...
  Partial Amount {value: 3.350}
...
Total Amount: 88.610 €
```

Results are also saved to `results.txt`.

## Requirements

```
opencv-python
numpy
matplotlib
```

No PyTorch, scikit-learn, or any ML library — classical CV only.
