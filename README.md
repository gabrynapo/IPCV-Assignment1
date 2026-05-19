# Coin Detection, Classification, and Counting

**Image Processing and Computer Vision — Assignment Module #1**
University of Bologna — Prof. Giuseppe Lisanti

Classical computer vision pipeline (no ML/DL) that:
1. Detects Euro coins in photographs using Circular Hough Transform
2. Classifies each coin denomination (1¢ – 2€) via a 3-stage cascade (SIFT → HSV color → scaled radius)
3. Outputs per-image coin counts, partial amounts, and total monetary value

## Project files

- `coin_pipeline.py` — canonical script. Run the full pipeline or the per-image debug visualizer.
- `coin_pipeline.ipynb` — development / debug notebook (same logic as the script).
- `coin_dataset/` — dataset folder (not in git, see Setup below).

## Setup

The dataset `coin_dataset.zip` is **not committed** (excluded via `.gitignore`).

### Locally (VS Code / Jupyter)

Place `coin_dataset.zip` in the project root and extract it:
```bash
unzip -o coin_dataset.zip -x "__MACOSX/*" "*.DS_Store"
```

Expected structure:
```
coin_dataset/coin_dataset/
├── reference_set/   # 8 images, one per denomination (filename = value, e.g. 1euro.jpg)
└── target_set/      # ~140 images with one or more coins, no labels
```

### On Google Colab

1. Upload `coin_dataset.zip` to Google Drive under `MyDrive/AssignmentsIPCV/`
2. Mount Drive and extract:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !cp /content/drive/MyDrive/AssignmentsIPCV/coin_dataset.zip ./
   !unzip -o coin_dataset.zip
   ```

## Usage

```powershell
# full pipeline -> results.txt
python coin_pipeline.py

# custom dataset path
python coin_pipeline.py --dataset path/to/coin_dataset/coin_dataset

# debug visualizer: 4 PNG saved in ./debug_output/, Explorer opens automatically
python coin_pipeline.py --debug image_11.jpg

# headless debug (only saves PNG, no Explorer)
python coin_pipeline.py --debug image_11.jpg --no-show
```

The debug command produces four PNGs:
- `<stem>_0_preprocessing.png` — original grayscale vs GaussianBlur + CLAHE (Hough input)
- `<stem>_1_circles.png` — detected circles overlaid on the source image
- `<stem>_2_patches.png` — each cropped patch with SIFT scores and chosen method
- `<stem>_3_denoise.png` — patch grayscale raw vs NLM denoised (SIFT/HSV input)

---

## Pipeline architecture

The pipeline has two phases:

**Offline (once)** — build the reference database from the 8 images in `reference_set/` (one coin per image, neutral background).

**Online (per target)** — for each image in `target_set/`, detect all coins and classify each one against the references.

### Stage 1 — Preprocessing (pre-Hough)

Function `to_gray_blurred`:

```
BGR → grayscale → GaussianBlur(7×7, σ=1.5) → CLAHE(clip=2.0, tile=8×8)
```

- **Grayscale** because Hough operates on intensity; color is unused here.
- **GaussianBlur** removes high-frequency noise: engraved details (numbers, stars) generate short edges that would fragment the circular vote in Hough's accumulator.
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) normalizes contrast **locally** (8×8 tiles). It handles reflections and shadows without the global over-stretching of `equalizeHist`.

### Stage 2 — Detection with Circular Hough Transform

Functions `detect_single_coin` (reference) and `detect_coins` (target).

**Why Hough Circles and not a generic blob detector?** Coins have a known analytical shape (circle). Hough exploits the geometry (3 parameters: cx, cy, r) and votes in an accumulator → robust to partial occlusion, robust to noise.

**Reference vs target differences:**
- Reference: `minDist=1000` (huge) → only the single strongest response survives (we know there's exactly one coin).
- Target: `minRadius`/`maxRadius` derived from reference radii ± `HOUGH_RADIUS_MARGIN=0.40` (±40%) to handle varying camera-to-coin distance.

### Stage 3 — Patch extraction

Function `extract_patch`:

1. Crop bounding box `[cy-r:cy+r, cx-r:cx+r]` with boundary clamping.
2. Circular mask **eroded by 5px** (`MASK_EROSION`) — Hough's radius typically lands on the dark metallic rim; erosion pushes the mask boundary inward so HSV mean and SIFT keypoints aren't contaminated by rim pixels.
3. Resize to 256×256 with `INTER_AREA` (optimal for downscaling).

### Stage 4 — Build references (offline)

`build_references` iterates over `reference_set/*.jpg`:
1. Parse value from filename (`1cent.jpg` → 0.01, …)
2. Detect with Hough
3. Extract patch
4. **Patch grayscale → `denoise_gray` (NLM, h=10)** → SIFT `detectAndCompute`
5. Compute masked mean HSV

Result: 8 dicts containing `{value, name, radius, patch, kp, des, hsv}`.

### Stage 5 — Classification cascade

Function `classify_coin`, with the gating logic in `_color_radius_classify`.

#### A. SIFT matching *(only if `USE_SIFT=True`)*

- `BFMatcher(NORM_L2)` + kNN (k=2) + **Lowe ratio test 0.75** → counts "good matches"
- **Two confidence gates:**
  - `best_score ≥ SIFT_MIN_MATCHES=5` (absolute: at least 5 good matches)
  - `best_score ≥ 1.50 × second_score` (relative: winner beats runner-up by ≥50%)
- If both pass → `method='sift'`. Otherwise fall through to B+C.

#### B. Color shortlist with dominance gate

- Mean HSV of the masked patch (eroded mask)
- `_color_distance` = weighted L2: H and S full weight, V × 0.3 (V varies with illumination)
- Sort the 8 references by distance, keep top 3
- **Dominance gate**: if `d2 ≥ COLOR_MARGIN_RATIO=1.30 × d1` (runner-up is at least 30% farther than winner) → `method='color'`, accept directly
- Otherwise the shortlist is ambiguous → proceed to C

#### C. Radius tiebreak

Among the 3 candidates from B:
- Compute `scene_scale = scene_median_radius / ref_median_radius` (ratio between median radius in this target and median radius in the references) → normalizes for camera distance
- Pick the candidate whose `radius_ref × scene_scale` is closest to the detected radius
- → `method='radius'`

### Stage 6 — Orchestration

`process_image`: load → detect → classify each coin → return `[(value, info), …]`.

`main`: iterates target images with natural sort (`image_2.jpg < image_10.jpg`), writes `results.txt`:

```
image_X.jpg - N coin(s) found:
  Coin 1 {value: 0.500}
  Coin 2 {value: 1.000}
  Partial Amount {value: 1.500}
...
Total Amount: XX.XXX EUR
```

### Parallel preprocessing flows

| Stage      | Pre-Hough            | Pre-SIFT / HSV     |
|------------|----------------------|--------------------|
| Operations | Gray + Gaussian + CLAHE | Gray + **NLM denoise** |
| Applied to | full image           | cropped patch      |
| Function   | `to_gray_blurred`    | `denoise_gray`     |

NLM is **not** applied to the full image (slow, and Gaussian is enough for Hough). It runs only on the small patch where SIFT needs maximum cleanliness.

---

## Parameter tuning guide

All parameters live at the top of `coin_pipeline.py`. Run `python coin_pipeline.py --debug <image>` to inspect each stage visually.

### A. Detection issues (Hough)

#### A1 — Too many circles (false positives)
- **Raise `TGT_HOUGH_PARAM2`** (32 → 40-50): accumulator threshold; higher = needs a stronger vote
- **Raise `GAUSSIAN_SIGMA`** (1.5 → 2.5) or enlarge kernel (7×7 → 9×9): more smoothing = fewer spurious edges
- **Lower `CLAHE_CLIP_LIMIT`** (2.0 → 1.0-1.5): aggressive CLAHE can amplify background texture

#### A2 — Missing coins (false negatives)
- **Lower `TGT_HOUGH_PARAM2`** (32 → 20-25): accept weaker votes
- **Lower `GAUSSIAN_SIGMA`** (1.5 → 1.0): excessive blur wiped out the contour
- **Widen `HOUGH_RADIUS_MARGIN`** (0.40 → 0.60): very close/far camera produced out-of-range radii

#### A3 — Wrong-size circles
- **Narrow `HOUGH_RADIUS_MARGIN`** (0.40 → 0.25): tighter radius range

#### A4 — Touching coins merged into one circle
- The default `min_dist = 1.5 × min_r` usually works. If not, lower the multiplier directly in `detect_coins`.

### B. Preprocessing issues

Check `image_X_0_preprocessing.png`:

#### B1 — CLAHE amplifies shadows excessively
Symptom: dark blobs near coins in the processed view.
- **Lower `CLAHE_CLIP_LIMIT`** (2.0 → 1.0)
- **Raise `CLAHE_TILE_SIZE`** ((8,8) → (16,16)): larger tiles = softer normalization

#### B2 — Coin contours dissolve into the background
- **Reduce kernel** ((7,7) → (5,5)) or **lower `GAUSSIAN_SIGMA`** (1.5 → 1.0)
- **Raise `CLAHE_CLIP_LIMIT`** (2.0 → 3.0): more local contrast

### C. Patch quality

Check `image_X_2_patches.png`:

#### C1 — Dark rim visible in the patch
- **Raise `MASK_EROSION`** (5 → 8-10): erode the mask more

#### C2 — Patch too small, details unreadable
- **Raise `PATCH_SIZE`** (256 → 384 or 512): more detail for SIFT, but slower

#### C3 — Patch still too noisy for SIFT
Check `image_X_3_denoise.png`:
- Denoised version looks plasticky/smeared → **lower `DENOISE_H`** (10 → 5-7)
- Raw version is grainy → **raise `DENOISE_H`** (10 → 15)

### D. Classification issues

The title of each patch in `image_X_2_patches.png` shows `→ X.XXX€ [method]`. The `method` tells you which stage decided.

#### D1 — `color` chooses wrong (e.g., 50¢ classified as 20¢)
Symptom: color gate fires confidently but picks the wrong denomination within the same color family.
- **Raise `COLOR_MARGIN_RATIO`** (1.30 → 1.50-1.80): stricter gate → more decisions pass through to the radius tiebreak (which disambiguates well within a color family)
- Typical case: 10/20/50¢ are all gold → color alone isn't enough, radius is needed.

#### D2 — `radius` chooses across color families
Symptom: a silver 1€ classified as a gold 50¢.
- **Shrink the shortlist** in `_color_radius_classify`: change `candidates = by_color[:3]` → `[:2]`. This stops the radius tiebreak from seeing wrong-color candidates.
- **Tune `_color_distance` weights**: currently V × 0.3, try V × 0.1 if illumination varies a lot.

#### D3 — `sift` chooses wrong (with `USE_SIFT=True`)
- **Raise `SIFT_MIN_MATCHES`** (5 → 8-10): require more evidence
- **Raise `SIFT_MARGIN_RATIO`** (1.50 → 2.00): winner must beat runner-up by more

#### D4 — SIFT never fires
- **Lower `SIFT_MIN_MATCHES`** (5 → 3)
- **Raise `SIFT_RATIO_THRESHOLD`** (0.75 → 0.80): more permissive Lowe ratio

### Quick lookup table

| Symptom                          | Parameter                              | Direction |
|----------------------------------|----------------------------------------|-----------|
| Hough false positives            | `TGT_HOUGH_PARAM2`                     | ↑         |
| Missing coins                    | `TGT_HOUGH_PARAM2`                     | ↓         |
| Out-of-scale radius              | `HOUGH_RADIUS_MARGIN`                  | ↓         |
| CLAHE too aggressive             | `CLAHE_CLIP_LIMIT`                     | ↓         |
| Dark rim in patch                | `MASK_EROSION`                         | ↑         |
| Patch over-smoothed              | `DENOISE_H`                            | ↓         |
| Color gate decides too eagerly   | `COLOR_MARGIN_RATIO`                   | ↑         |
| SIFT too permissive              | `SIFT_MIN_MATCHES`, `SIFT_MARGIN_RATIO`| ↑         |

### Tuning strategy

1. **Fix detection first** on 3-4 representative images. Without correct detection everything else is noise.
2. **Then inspect patches** (rim, size). Dirty patches corrupt color and SIFT.
3. **Last, tune classification.** Identify which `method` decides in the wrong cases and act on that branch.
4. **Don't touch 10 parameters at once.** Change one, rerun on a sample, evaluate.

Keep `--debug` open on a hard image while tuning to see the effect immediately.

---

## Output

```
image_85.jpg - 5 coin(s) found:
  Coin 1 {value: 1.000}
  Coin 2 {value: 0.200}
  ...
  Partial Amount {value: 3.350}
...
Total Amount: 88.610 EUR
```

Written to `results.txt` (UTF-8).

## Requirements

```
opencv-python
numpy
matplotlib
```

No PyTorch, scikit-learn, or any ML library — classical CV only.
