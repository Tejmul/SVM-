# SVM Floor Segmentation

Pixel-level **floor vs non-floor** classification using a Support Vector Machine (SVM). The model uses RGB color and normalized image coordinates as features and is trained on COCO-format segmentation annotations.

## Overview

- **Task:** Binary segmentation — classify each pixel as floor or non-floor.
- **Features per pixel:** `[R, G, B, x_norm, y_norm]` (5-D).
- **Model:** scikit-learn `SVC` with linear kernel.
- **Data:** COCO segmentation JSON + images (e.g. from [Roboflow](https://roboflow.com) “Floor Segmentation” datasets).

## Requirements

- Python 3
- **Libraries:** `opencv-python`, `numpy`, `matplotlib`, `scikit-learn`, `pycocotools`

The notebook is set up for **Google Colab** (with `google-colab` for Drive mount). For local runs, remove or replace the `drive.mount` cell and set paths to your data.

## Data Setup

1. **COCO annotations:** A single JSON file (e.g. `_annotations.coco.json`) with segmentations.
2. **Images:** Directory of images referenced by `file_name` in the COCO JSON.

In the notebook, set:

```python
IMAGE_DIR = "/path/to/your/train/images"
COCO_JSON = "/path/to/your/train/_annotations.coco.json"
```

Adjust **`FLOOR_CAT_IDS`** to match the category IDs used for “floor” in your COCO file (default: `[0, 1]`).

## Usage

1. Open `svm_floor.ipynb` in Jupyter or Colab.
2. Install dependencies if needed (`pip install opencv-python numpy matplotlib scikit-learn pycocotools`).
3. Set `IMAGE_DIR`, `COCO_JSON`, and optionally `FLOOR_CAT_IDS`.
4. Run all cells in order:
   - Mount Drive (Colab) or skip if running locally.
   - Load COCO and list image IDs.
   - Sample pixels (RGB + normalized x, y) and build floor masks from annotations.
   - Scale features, split train/test, fit the SVM, then evaluate (classification report, confusion matrix).
   - Run inference with `predict_floor_pixelwise_xy(img_path, svm, scaler)` and visualize the predicted mask.

## Parameters

| Parameter           | Default | Description                                      |
|--------------------|--------|--------------------------------------------------|
| `PIXELS_PER_IMAGE` | 300    | Random pixels sampled per image for training     |
| `FLOOR_CAT_IDS`    | `[0,1]`| COCO category IDs considered as “floor”         |
| `test_size`        | 0.2    | Fraction of data used for testing               |

## Output

- **Training:** Train/test sizes, `classification_report`, and `confusion_matrix` for the binary classifier.
- **Inference:** `predict_floor_pixelwise_xy()` returns the image and a binary mask (1 = floor, 0 = non-floor); the notebook plots the mask for a given test image.

## File

- **`svm_floor.ipynb`** — End-to-end pipeline: data loading, feature extraction, SVM training, evaluation, and pixel-wise prediction.
# SVM
# SVM-
