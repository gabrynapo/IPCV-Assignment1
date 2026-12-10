"""Build the self-contained assignment notebook from validated sources."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip().splitlines(True)}


# Copy the measured implementation into the notebook, removing dependencies
# on the old Python modules so the resulting notebook is autonomous.
detector = (ROOT / "improved_detection.py").read_text(encoding="utf-8")
detector = detector[detector.index("def _edge_strength"):]
classifier = (ROOT / "multicue_classifier.py").read_text(encoding="utf-8")
# The module is divided by "# --- cell: <name> ---" markers: one notebook cell each.
# Its header (imports, FILENAME_TO_VALUE, detect_single_coin) is not copied,
# because the notebook defines those in sections 1 and 2.
parts = re.split(r"^# --- cell: (\w+) ---\n", classifier, flags=re.M)
sections = dict(zip(parts[1::2], parts[2::2]))

# The assignment brief, copied verbatim from track_assignment_module_one.ipynb.
# The template's Colab/PyTorch cells are left out: they are not part of the
# brief and this solution uses traditional computer vision only.
brief = [
    markdown(r'''
# **Coin Detection, Classification, and Counting**

## Image Processing and Computer Vision - Assignment Module \#1


Contacts:

- Prof. Giuseppe Lisanti -> giuseppe.lisanti@unibo.it
- Prof. Samuele Salti -> samuele.salti@unibo.it
- Alex Costanzino -> alex.costanzino@unibo.it
- Francesco Ballerini -> francesco.ballerini4@unibo.it
'''),
    markdown(r'''
## Task
You are given a dataset of photographs containing coins.

Your goal is to build a pipeline that, given an image, detects all coins present, identifies their denomination, and computes the total monetary value shown in the image.

<font color="red"><b>Each step of this assignment must be solved using traditional computer vision techniques.</b></font>

### Example of expected output
```
.
.
.
image_85.jpg - 5 coin(s) found:
  Coin 1 {value: 1.000}
  Coin 2 {value: 0.200}
  Coin 3 {value: 0.100}
  Coin 4 {value: 2.000}
  Coin 5 {value: 0.005}
  Partial Amount {value: 3.350}
image_86.jpg – 3 coin(s) found:
.
.
.

```
<figure>
<a href="https://ibb.co/hxFwbjqg"><img src="https://i.ibb.co/CpKDgZrw/image-85-example.png" alt="image-85-example" border="0"></a>
</figure>

Furthermore, you should provide also the final total amount over all images:
```
.
.
.
Total Amount: TBD €
```
'''),
    markdown(r'''
## Data
Two folders of images are provided:
* `reference_set`: eight images, one per coin denomination, each containing a single coin. These images come with a label (their file name is their denomination value) and serve as your reference data. Use them to build and calibrate your classifier;
* `target_set`: a collection of images each containing one or more coins, with no labels. Your pipeline must process each image and output the total monetary value of the coins present.
'''),
    markdown(r'''
## Evaluation criteria
1. **Clarity and conciseness**. Present your work in a readable way: format your code and **comment every important step**;

2. **Procedural correctness**. There are several ways to solve the assignment. Design your own sound approach **and justify every decision you make**;

3. **Results correctness**. Both instance-level and total monetary value will be evaluated. Note that a thoroughly justified and sound procedure with a lower number of solved instances will be valued **more** than a poorly designed and justified approach that solves more or all instances.

<font color="red"><b>Once again, each step of this assignment must be solved using traditional computer vision techniques.</b></font>
'''),
]

cells = brief + [
    markdown('''
# Solution: euro coin detection and classification

**Student:** _Name Surname_ — **Student ID:** _0000000_

**Traditional computer vision only**

The pipeline detects the coins with Hough transforms and colour segmentation, then classifies each coin with three cues: its colour (copper, gold or bimetallic), its diameter relative to the other coins of the photo, and its engraving, compared with the reference coins by shape-based matching. The numerical thresholds of the classifier are calibrated on the eight references and 32 synthetic perturbations of them. The design choices, instead, were selected during development by comparing alternatives on the annotated target set (see section 7).

The dataset must have this structure:

```text
coin_dataset/
├── reference_set/   # 8 images, one per denomination
└── target_set/      # images with one or more coins
counts.json          # optional: manual annotations, read only by the evaluation
```

Sections 2–4 build and calibrate the pipeline, section 5 prints the output required by the assignment, section 6 shows intermediate results, and section 7 evaluates the results against `counts.json` and analyses the errors (skipped when the file is missing).
'''),
    markdown('''
## 1. Imports and configuration

The denominations are taken from the file names of the eight reference images. `counts.json` is not read until section 7, after all predictions are complete. The plot colours are fixed per entity (copper, gold, bimetallic, detector stage) so that each one keeps its colour across all figures.
'''),
    code('''
from collections import Counter
from pathlib import Path
import json
import hashlib
import re

import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np

DATASET_DIR = Path("coin_dataset")
REFERENCE_DIR = DATASET_DIR / "reference_set"
TARGET_DIR = DATASET_DIR / "target_set"
COUNTS_PATH = Path("counts.json")
OUTPUT_PATH = Path("results_improved.txt")
CACHE_DIR = Path(".cache/coin_nlm")
SWAP_TARGET_RB = True  # Defect of this dataset; False for photos with correct channels.

FILENAME_TO_VALUE = {
    "1cent": 0.01, "2cent": 0.02, "5cent": 0.05,
    "10cent": 0.10, "20cent": 0.20, "50cent": 0.50,
    "1euro": 1.00, "2euro": 2.00,
}

# Plot style: recessive axes and grid, fixed colour per entity.
GOLD_COLOUR, COPPER_COLOUR, BIMETAL_COLOUR, EXTRA_COLOUR = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlecolor": INK, "axes.titlesize": 11, "grid.color": GRID, "legend.frameon": False,
})
'''),
    markdown('''
## 2. Shared helpers and the reference set

Each reference contains a single coin. A standard Hough transform measures its centre and radius: `minDist=1000` is larger than the image, so only the strongest circle survives. `extract_patch` isolates the circle and normalises every coin to the same size. The references have the same resolution as the target photos (960×720), so their radii (58–98 px) also bound the coin radii in the targets.
'''),
    code('''
def numeric_image_key(filename):
    """Sort image_2.jpg before image_10.jpg."""
    match = re.search(r"(\\d+)", filename)
    return int(match.group(1)) if match else 0


def extract_patch(image, cx, cy, radius, patch_size=256):
    """Crop a coin, black out the background and resize the patch."""
    height, width = image.shape[:2]
    x0, x1 = max(0, cx - radius), min(width, cx + radius)
    y0, y1 = max(0, cy - radius), min(height, cy + radius)
    crop = image[y0:y1, x0:x1].copy()
    if crop.size == 0:
        return np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
    crop_height, crop_width = crop.shape[:2]
    mask = np.zeros((crop_height, crop_width), dtype=np.uint8)
    cv2.circle(mask, (crop_width // 2, crop_height // 2),
               min(crop_height, crop_width) // 2, 255, -1)
    crop[mask == 0] = 0
    return cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_AREA)


def detect_single_coin(image):
    """Detect the single coin of a reference image.

    The 7x7 Gaussian blur removes the engraving details that would fragment
    the outline; param1=100 is the Canny high threshold and param2=30 the
    accumulator votes required; the radius range 50-450 px is deliberately
    wide because the radius is measured here, not assumed.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 1.5)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1, minDist=1000,
        param1=100, param2=30, minRadius=50, maxRadius=450,
    )
    if circles is None:
        return None
    x, y, radius = circles[0][0]
    return tuple(int(round(value)) for value in (x, y, radius))


def target_rgb(image):
    """A target photo in RGB for display: on disk its red and blue are swapped."""
    return image.copy() if SWAP_TARGET_RB else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
'''),
    code('''
reference_paths = sorted(REFERENCE_DIR.glob("*.jpg"), key=lambda path: FILENAME_TO_VALUE[path.stem])
figure, axes = plt.subplots(2, 4, figsize=(14, 8))
for axis, path in zip(axes.flat, reference_paths):
    image = cv2.imread(str(path))
    x, y, radius = detect_single_coin(image)
    axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axis.add_patch(plt.Circle((x, y), radius, fill=False, color=GOLD_COLOUR, linewidth=2))
    axis.set_title(f"{path.stem}: radius {radius} px")
    axis.axis("off")
figure.suptitle("Reference set with the circle found by the Hough transform", color=INK)
plt.tight_layout()
plt.show()
'''),
    markdown('''
## 3. Coin detection

The detector merges several sources of candidate circles, from the most selective to the most permissive. Every parameter is justified in a comment next to it.

1. **Hough Gradient ALT** on the Gaussian-smoothed image. It keeps only nearly complete circles (`param2=0.85`), so textured backgrounds give few false circles.
2. **Lab segmentation** against the background colour, estimated on the image border. It recovers coins with a weak or dark outline, which give few Hough votes. Components are kept only if their size and fill ratio are those of a coin.
3. **Hough on a median-filtered image**, which preserves some dark rims that the Gaussian blur erases.
4. **Rim check** (`_edge_strength`): the colour just inside and just outside the circle must differ along at least 75% of the outline. This removes circles found on texture or shadows.
5. **Recovery Hough**: a permissive Hough that adds faint coins missed above, accepted only if they pass the same rim check.

A candidate whose centre is close to an accepted circle is a duplicate and is discarded (`_is_new`).

The radius limits are derived from the references. The other detector parameters were set during development by looking at the target photos and at the counting results. The comments give the measurements that support each value (background variation, edge contrast of kept and rejected circles), not an independent derivation.
'''),
    code(detector),
    markdown('''
The next figure shows, on one target photo, which source found each circle and the Lab foreground mask of step 2. In this photo the Hough ALT finds seven coins and the recovery Hough adds the eighth (top right). The segmentation proposes a blob of textured background at the bottom, which the rim check removes. The mask also shows why segmentation alone is not enough: touching coins merge into one component, which fails the fill test, while the Hough transform still separates them.
'''),
    code('''
reference_radii = [{"radius": detect_single_coin(cv2.imread(str(path)))[2]} for path in reference_paths]
DETECTION_EXAMPLE = "image_118.jpg"
example = cv2.imread(str(TARGET_DIR / DETECTION_EXAMPLE))
stages = {}
detect_coins(example, reference_radii, stages)

stage_styles = [  # (stage key, label, colour, line style)
    ("hough", "1. Hough ALT", GOLD_COLOUR, "-"),
    ("segmentation", "2. Lab segmentation", COPPER_COLOUR, "-"),
    ("median", "3. Median-filter Hough", BIMETAL_COLOUR, "-"),
    ("recovery", "5. Recovery Hough", EXTRA_COLOUR, "-"),
    ("rejected", "Removed by the rim check", MUTED, "--"),
]
rejected = {tuple(circle) for circle in stages["rejected"]}
figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7.5))
left.imshow(target_rgb(example))
handles = []
for key, label, colour, style in stage_styles:
    for x, y, radius in stages[key]:
        # A rejected candidate is drawn once, dashed, not also in its source colour.
        if key != "rejected" and tuple(int(round(v)) for v in (x, y, radius)) in rejected:
            continue
        left.add_patch(plt.Circle((x, y), radius, fill=False, color=colour,
                                  linewidth=2, linestyle=style))
    handles.append(Line2D([], [], color=colour, linestyle=style, linewidth=2,
                          label=f"{label}: {len(stages[key])}"))
left.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2)
left.set_title(f"{DETECTION_EXAMPLE}: candidate circles by detector stage")
left.axis("off")
right.imshow(stages["mask"], cmap="gray")
right.set_title("Lab foreground mask after opening and closing")
right.axis("off")
plt.tight_layout()
plt.show()
'''),
    markdown('''
## 4. Denomination classification

Each detected coin goes through the following steps. Each one is a separate cell below, and each parameter is justified in a comment next to it.

| Step | What it does | Cue |
|---|---|---|
| 4.2 Preprocessing | R/B channel correction, noise-adaptive Non-Local Means | – |
| 4.3 Circle measurement | Sub-pixel centre and radius of the coin outline | diameter |
| 4.4 Colour features | Bimetallic test and copper/gold hue | colour |
| 4.5 Shape matching | Compares the engraving with the eight reference templates | engraving |
| 4.6 Scene scale | Chooses the denomination within the family from the diameters of all coins | diameter + engraving |
| 4.7 Classifier | Calibration on the references and the per-image decision | all |

The decision has two stages. First the **family**: bimetallic (1 € or 2 €), copper (1, 2, 5 cent) or gold (10, 20, 50 cent). Then the **denomination within the family**, where colour no longer helps and the diameter is the main cue.

### 4.1 Constants
Coin diameters, the units in which errors are measured, and the geometry of the normalised crops.
'''),
    code(sections["constants"]),
    markdown('''
### 4.2 Preprocessing

The target photos store red and blue swapped with respect to the references, whose colours are correct, so the targets are swapped back before any colour measurement. They also carry strong Gaussian-like noise: the noise estimate (Immerkær's method) gives σ ≈ 17 on every target photo and σ ≈ 0.5 on the references. The colour branch is therefore denoised with Non-Local Means, with a strength equal to the measured noise. The engraving branch works on the undenoised image, where NLM would blur the fine strokes, and relies on the smoothing of the gradient computation instead.
'''),
    code(sections["preprocessing"]),
    markdown('''
### 4.3 Circle measurement

The detector's circles are only approximate (integer pixels, radius error up to ~15%). The diameter is the main cue within a family, and neighbouring denominations differ by only 9–15% in diameter, so the circle is measured again:

- the centre comes from a robust least-squares fit to the strongest edge found on 180 radial rays, interpolated to sub-pixel precision;
- the radius is the median, over the rays, of the **outermost** strong edge. Euro coins have a raised rim whose inner edge is often stronger than the true outline, and taking the strongest edge would underestimate the radius.
'''),
    code(sections["circle"]),
    markdown('''
### 4.4 Colour features

Colour is measured relative to the background of the same photo (von Kries white balance on the free background), so a warm or cold light does not move the hue of the coins. Three features are measured for every coin:

- **step**: warmth of the core minus warmth of the outer ring. It is large only for the bimetallic coins, and its sign separates 2 € (gold-coloured core) from 1 € (silver-coloured core). The ring radii come from the measured core/ring boundary of the bimetallic references (~0.70 r for 1 €, ~0.73 r for 2 €);
- **hue**: the hue angle in the Lab (a, b) plane, redder for copper and yellower for Nordic gold;
- **surface**: the colour distance from the background, used to reject crops that are background rather than a coin.

`separation_threshold` puts each threshold in the middle of the widest gap that best separates the classes on the reference variants.
'''),
    code(sections["colour"]),
    markdown('''
### 4.5 Engraving: shape-based matching

Each reference coin becomes a template made of up to 256 control points on its engraving edges, each with its gradient direction, pre-rotated every 3°. A target crop is compared with a template by the mean |cos| of the angle between the template direction and the image gradient at the control points, maximised over rotations and small shifts. The absolute value makes the score invariant to the polarity of the engraving, which can appear dark or bright depending on the light. The score depends only on gradient directions, so it is also invariant to brightness and contrast.

1, 2 and 5 cent share the same reverse side, and so do 10, 20 and 50 cent. The engraving therefore identifies the **family** reliably when the reverse is visible, but separates denominations within a family only through the obverse and the numerals.
'''),
    code(sections["shape"]),
    markdown('''
### 4.6 Scene scale: denomination within the family

All coins of a photo are at the same distance from the camera, so one pixel-per-millimetre scale must explain all their diameters. A single coin's diameter alone would require knowing the camera distance. For each candidate scale, every coin takes the cheapest denomination of its family, where the cost is the squared diameter error plus the engraving deficit, both in calibrated units, and the scale with the lowest total cost wins.

This matters because some sets of coins are ambiguous by size alone. Three copper coins of diameters 16.25, 18.75 and 21.25 mm (1, 2, 5 cent) have almost the same ratios as a different assignment at another scale. The engraving of every coin then votes against the wrong scale. With a single coin, every scale explains its diameter and the engraving decides.
'''),
    code(sections["scale"]),
    markdown('''
### 4.7 The classifier: calibration and decision

**Calibration** uses only the eight references. Each reference gives the original plus four synthetic variants that imitate the target photos: per-channel gains (different white balance), Gaussian noise with σ = 17 (the noise measured on the targets), rotations off the 3° search grid, small shifts and contrast changes. From these 40 samples the classifier derives:

| Quantity | How it is derived | Used for |
|---|---|---|
| bimetal threshold | best separation of 1 €/2 € from the others on \\|step\\| | bimetallic test |
| gold hue threshold | best separation of copper from gold on hue | family |
| hue half-gap | half the distance between the two family hue means | unit of colour evidence |
| shape margin | 95th percentile of the score gap between the two *wrong* templates of a family | unit of engraving evidence |
| surface threshold | 1/4 of the 5th percentile of the reference contrast with the background | coin/non-coin check |

**Decision** for each coin: if |step| exceeds the bimetal threshold, the coin is 1 € or 2 €. Otherwise the copper/gold family is decided by summing two independent pieces of evidence, the hue (in hue half-gaps) and the difference between the best gold and the best copper template (in shape margins). Measuring both in calibrated units makes them comparable without fitting a weight between them. The denomination within the family comes from the scene scale of 4.6.
'''),
    code(sections["classifier"]),
    markdown('''
### 4.8 Calibration on the references

The next cell builds the classifier and prints the calibrated values. The plots show the reference variants on the two colour features, with the calibrated thresholds. On the clean references the classes are well separated; section 7 shows how the target photos differ.
'''),
    code('''
classifier = CoinClassifier(REFERENCE_DIR, cache_dir=CACHE_DIR, swap_rb=SWAP_TARGET_RB)
for key, value in classifier.calibration.items():
    if key != "reference_sha256":
        print(f"{key:<28} {value}")
print("(The design accuracy on the reference variants is NOT the performance on the target set.)")

families = [("Copper (1, 2, 5 cent)", COPPER, COPPER_COLOUR),
            ("Gold (10, 20, 50 cent)", GOLD, GOLD_COLOUR),
            ("Bimetallic (1, 2 euro)", ("1euro", "2euro"), BIMETAL_COLOUR)]
jitter = np.random.default_rng(0)
figure, (left, right) = plt.subplots(1, 2, figsize=(14, 3.6))
for axis, key, threshold, shown, title in [
        (left, "step", classifier.bimetal_threshold, families,
         "Core/ring warmth difference |step| of the reference variants"),
        (right, "hue", classifier.gold_threshold, families[:2],
         "Lab hue of the single-alloy reference variants")]:
    for row, (label, members, colour) in enumerate(shown):
        values = [abs(f[key]) if key == "step" else f[key]
                  for name, f in classifier.calibration_samples if name in members]
        axis.scatter(values, row + jitter.uniform(-0.15, 0.15, len(values)),
                     s=36, color=colour, edgecolor="white", linewidth=1)
    axis.axvline(threshold, color=INK, linestyle="--", linewidth=1)
    axis.text(threshold, len(shown) - 0.45, f" threshold {threshold:.3f}", color=INK, fontsize=9)
    axis.set_yticks(range(len(shown)), [label for label, _, _ in shown])
    axis.set_ylim(-0.6, len(shown) - 0.3)
    axis.set_xlabel("|step|" if key == "step" else "hue angle (rad)")
    axis.grid(axis="x")
    axis.set_title(title)
plt.tight_layout()
plt.show()
'''),
    markdown('''
## 5. Running the pipeline

This cell processes the target set once, stores circles and denominations in `all_results`, prints the report required by the assignment and also saves it to `results_improved.txt`.
'''),
    code('''
target_paths = sorted(TARGET_DIR.glob("*.jpg"),
                      key=lambda path: (numeric_image_key(path.name), path.name))
if not target_paths:
    raise FileNotFoundError(f"No JPG images found in {TARGET_DIR}")

all_results = {}
all_diagnostics = {}
report_blocks = []
grand_total = 0.0
for path in target_paths:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    detections = classifier.process_image(image)
    all_results[path.name] = detections
    all_diagnostics[path.name] = classifier.last_diagnostics
    # Per-image block in the format required by the assignment.
    lines = [f"{path.name} - {len(detections)} coin(s) found:"]
    partial = 0.0
    for index, (_, denomination) in enumerate(detections, start=1):
        value = FILENAME_TO_VALUE[denomination]
        partial += value
        lines.append(f"  Coin {index} {{value: {value:.3f}}}")
    lines.append(f"  Partial Amount {{value: {partial:.3f}}}")
    block = "\\n".join(lines)
    print(block, flush=True)
    report_blocks.append(block)
    grand_total += partial

# Final total over all images, as required by the assignment.
total_line = f"Total Amount: {grand_total:.3f} €"
print(total_line)
report_blocks.append(total_line)
OUTPUT_PATH.write_text("\\n".join(report_blocks) + "\\n", encoding="utf-8")
'''),
    markdown('''
## 6. Intermediate results

### 6.1 Detections and labels
Circles and predicted denominations on a few photos. Edit `IMAGES_TO_SHOW` to inspect other cases. The examples deliberately include errors analysed in section 7. image_1 is correct (1, 2 and 5 cent). In image_55 both overlapping coins are found, the hidden one only by the recovery Hough, but the 1 € coin fails the bimetallic test and is labelled 1 cent. In image_57 the 2 € coin at the bottom fails the bimetallic test and is labelled 5 cent, the 50 cent coin is also labelled 5 cent, and the small circle at the top is a mark on the wood, not a coin. image_79 is one of the hardest photos: on the teal background every coin gets a wrong denomination, and the circle at the bottom right is on the background.
'''),
    code('''
IMAGES_TO_SHOW = ["image_1.jpg", "image_55.jpg", "image_57.jpg", "image_79.jpg"]
figure, axes = plt.subplots(1, len(IMAGES_TO_SHOW), figsize=(18, 6))
for axis, image_name in zip(axes, IMAGES_TO_SHOW):
    axis.imshow(target_rgb(cv2.imread(str(TARGET_DIR / image_name))))
    for (x, y, radius), denomination in all_results[image_name]:
        axis.add_patch(plt.Circle((x, y), radius, fill=False, color=EXTRA_COLOUR, linewidth=2))
        axis.text(x - radius, y - radius - 8, denomination, color="white", fontsize=10,
                  bbox={"facecolor": INK, "edgecolor": "none", "pad": 1.5})
    axis.set_title(image_name)
    axis.axis("off")
plt.tight_layout()
plt.show()
'''),
    markdown('''
### 6.2 Shape matching on one coin
The normalised crop of a target coin and, on top of it, the control points of the two best templates of its family at their best rotation and shift. The points of the right template fall on the engraving edges. The score difference between the two templates is the engraving evidence used in 4.6.
'''),
    code('''
SHAPE_EXAMPLE = "image_1.jpg"
record = next(row for row in all_diagnostics[SHAPE_EXAMPLE] if row["accepted"])
photo = correct_channels(cv2.imread(str(TARGET_DIR / SHAPE_EXAMPLE)), SWAP_TARGET_RB)
crop = cv2.cvtColor(normalised_crop(photo, record["circle"]), cv2.COLOR_BGR2GRAY)
ranked = sorted(record["pool"], key=record["shape_scores"].get, reverse=True)[:2]

figure, axes = plt.subplots(1, 1 + len(ranked), figsize=(5 * (1 + len(ranked)), 5))
axes[0].imshow(crop, cmap="gray")
axes[0].set_title(f"{SHAPE_EXAMPLE}, coin labelled {record['label']}")
for axis, name in zip(axes[1:], ranked):
    points, directions = classifier.models[name]
    scores = match_scores(crop, points, directions)
    shift_index, angle_index = np.unravel_index(scores.argmax(), scores.shape)
    dx, dy = _SHIFTS[shift_index]
    axis.imshow(crop, cmap="gray")
    axis.scatter(points[angle_index, :, 0] + 96 + dx, points[angle_index, :, 1] + 96 + dy,
                 s=12, color=EXTRA_COLOUR)
    axis.set_title(f"{name} template: score {scores.max():.3f}, "
                   f"rotation {np.degrees(_ANGLES[angle_index]):.0f}°")
for axis in axes:
    axis.axis("off")
plt.tight_layout()
plt.show()
'''),
    markdown('''
### 6.3 Copper or gold: the two cues on the target coins
Every single-alloy target coin is placed by its colour evidence (x) and its engraving evidence (y), both in calibrated units. Coins to the right of the dashed line x + y = 0 are assigned to the gold family. Where the two cues agree, the decision is the same as with colour alone. Where they disagree, the stronger cue wins, and the cell below counts how often the engraving overturns the colour.
'''),
    code('''
points_by_family = {"copper": ([], []), "gold": ([], [])}
overturned = 0
for rows in all_diagnostics.values():
    for row in rows:
        if row["accepted"] and len(row["pool"]) == 3:
            colour = (row["hue"] - classifier.gold_threshold) / classifier.hue_half_gap
            family = "gold" if row["pool"][0] in GOLD else "copper"
            overturned += (colour >= 0) != (family == "gold")
            points_by_family[family][0].append(colour)
            points_by_family[family][1].append(row["family_evidence"] - colour)

# A few nearly grey coins have an unstable hue angle far from the threshold;
# they are drawn at the border so that the main clusters stay readable.
LIMIT = 8
figure, axis = plt.subplots(figsize=(7, 6))
for family, colour in (("copper", COPPER_COLOUR), ("gold", GOLD_COLOUR)):
    x, y = (np.clip(values, -LIMIT, LIMIT) for values in points_by_family[family])
    axis.scatter(x, y, s=36, color=colour, edgecolor="white", linewidth=1,
                 label=f"assigned to {family}: {len(x)}")
axis.plot([-LIMIT, LIMIT], [LIMIT, -LIMIT], color=INK, linestyle="--", linewidth=1)
axis.axhline(0, color=GRID, linewidth=1)
axis.axvline(0, color=GRID, linewidth=1)
axis.set_xlim(-LIMIT - 0.5, LIMIT + 0.5)
axis.set_ylim(-LIMIT - 0.5, LIMIT + 0.5)
axis.set_xlabel(f"colour evidence: hue vs threshold (hue half-gaps, clipped at ±{LIMIT})")
axis.set_ylabel("engraving evidence: gold vs copper template (shape margins)")
axis.set_title("Copper/gold evidence of the single-alloy target coins")
axis.legend(loc="upper left")
plt.tight_layout()
plt.show()
total = sum(len(x) for x, _ in points_by_family.values())
print(f"The engraving overturns the colour decision for {overturned} of {total} coins.")
'''),
    markdown('''
## 7. Evaluation and error analysis

`counts.json` contains manual annotations of the target set. The pipeline does not read it when it runs, and this section is skipped when the file is missing.

**How the design was developed.** The numerical thresholds of the classifier are computed from the references only. The design choices, instead, were selected during development by comparing alternatives on the annotated target set: the detector parameters, the outer-edge radius, the scene scale, the use of the engraving for the copper/gold decision, and the radius range of the recovery Hough. Some alternatives were discarded because they lowered the results. The metrics below therefore describe the dataset the method was developed on. They are optimistic and are not an independent test.

The annotations give, for each photo, The annotations give, for each photo, the number of coins of each denomination (`null` means zero) and the number of `unknown` coins that could not be identified by eye.

- `count_accuracy`: fraction of photos where the number of detected coins is exactly right.
- `denomination_accuracy`: fraction of photos without unknown coins whose whole denomination profile is correct.
- micro F1: `2 × matched / (predicted + actual)` over the coins of those photos, where `matched` counts the coins whose denomination is present in both profiles.
'''),
    code('''
def load_ground_truth(path, target_paths):
    """Load, normalise and validate the manual annotations."""
    labels = json.loads(path.read_text(encoding="utf-8"))
    image_names = {path.name for path in target_paths}
    if set(labels) != image_names:
        raise ValueError("The names in counts.json do not match the target set")
    usable, inconsistent = [], []
    for image_path in target_paths:
        label = labels[image_path.name]
        counts = label["by_denomination"]
        if set(counts) != set(FILENAME_TO_VALUE):
            raise ValueError(f"Missing or extra denominations in {image_path.name}")
        # Project convention: null has the same meaning as 0.
        for denomination in FILENAME_TO_VALUE:
            counts[denomination] = 0 if counts[denomination] is None else counts[denomination]
        label["unknown"] = 0 if label["unknown"] is None else label["unknown"]
        label["total"] = 0 if label["total"] is None else label["total"]
        values = [label["total"], label["unknown"], *counts.values()]
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError(f"Invalid count in {image_path.name}")
        if label["total"] != sum(counts.values()) + label["unknown"]:
            inconsistent.append(image_path.name)
        else:
            usable.append(image_path.name)
    return labels, usable, inconsistent


def compute_metrics(names, labels, predictions):
    """Compute count accuracy, profile accuracy and micro F1."""
    count_errors = [abs(len(predictions[name]) - labels[name]["total"]) for name in names]
    exact = sum(error == 0 for error in count_errors)
    typed_names = [name for name in names if labels[name]["unknown"] == 0]
    matched = actual_total = predicted_total = exact_profiles = 0
    for name in typed_names:
        predicted_counts = Counter(predictions[name])
        actual_counts = labels[name]["by_denomination"]
        exact_profiles += all(predicted_counts[d] == actual_counts[d]
                              for d in FILENAME_TO_VALUE)
        matched += sum(min(predicted_counts[d], actual_counts[d])
                       for d in FILENAME_TO_VALUE)
        actual_total += labels[name]["total"]
        predicted_total += len(predictions[name])
    f1 = 2 * matched / (actual_total + predicted_total) if actual_total + predicted_total else 0
    return {
        "count_exact": exact, "count_images": len(names),
        "count_accuracy": exact / len(names) if names else 0,
        "count_mae": sum(count_errors) / len(names) if names else 0,
        "exact_profiles": exact_profiles, "typed_images": len(typed_names),
        "denomination_accuracy": exact_profiles / len(typed_names) if typed_names else 0,
        "denomination_f1": f1, "matched_denominations": matched,
        "actual_coins": actual_total, "predicted_coins": predicted_total,
    }


def approximate_confusions(actual_counts, predicted_labels):
    """Pair the missing and the extra denominations of one photo.

    The annotations give counts per photo, not a label per coin, so a coin-level
    confusion is not observable. Within one photo, the denominations predicted
    in excess and those missing are paired in order of diameter (smallest with
    smallest); leftovers are missed coins or spurious detections. With one error
    per photo the pairing is exact; with several it is an approximation.
    """
    predicted = Counter(predicted_labels)
    by_size = lambda d: DIAMETERS_MM[d]
    missing = sorted([d for d in FILENAME_TO_VALUE
                      for _ in range(max(0, actual_counts[d] - predicted[d]))], key=by_size)
    extra = sorted([d for d in FILENAME_TO_VALUE
                    for _ in range(max(0, predicted[d] - actual_counts[d]))], key=by_size)
    pairs = list(zip(missing, extra))
    pairs += [(d, "missed") for d in missing[len(extra):]]
    pairs += [("spurious", d) for d in extra[len(missing):]]
    matched = [(d, d) for d in FILENAME_TO_VALUE
               for _ in range(min(actual_counts[d], predicted[d]))]
    return matched + pairs
'''),
    code('''
labels = None
if not COUNTS_PATH.exists():
    print(f"{COUNTS_PATH} not found: evaluation skipped (the pipeline does not need it).")
else:
    labels, usable_names, inconsistent = load_ground_truth(COUNTS_PATH, target_paths)
    if inconsistent:
        print("Annotations excluded as inconsistent:", inconsistent)
    predicted_labels = {
        image_name: [denomination for _, denomination in detections]
        for image_name, detections in all_results.items()
    }
    metrics = compute_metrics(usable_names, labels, predicted_labels)

    # Ablations: the same detections labelled with a subset of the cues,
    # to show what each cue contributes. During development they also guided
    # which cues to keep; they do not change any calibrated threshold.
    ablation_names = {
        "design_only": "Engraving only",
        "colour_design": "Colour + engraving",
        "colour_size": "Colour + diameter",
        "label": "Full pipeline",
    }
    ablations = {}
    for mode in ablation_names:
        predictions = {name: [row[mode] for row in rows if row["accepted"]]
                       for name, rows in all_diagnostics.items()}
        ablations[mode] = compute_metrics(usable_names, labels, predictions)

    print(f"{'Cues':<20}{'Exact count':>16}{'Exact profile':>18}{'Micro F1':>10}")
    for mode, name in ablation_names.items():
        m = ablations[mode]
        print(f"{name:<20}"
              f"{m['count_exact']:>7}/{m['count_images']:<3} ({m['count_accuracy']:4.0%})"
              f"{m['exact_profiles']:>9}/{m['typed_images']:<3} ({m['denomination_accuracy']:4.0%})"
              f"{m['denomination_f1']:>9.1%}")

    # Monetary value: predicted against annotated, on the photos with no unknown coins.
    typed = [name for name in usable_names if labels[name]["unknown"] == 0]
    actual_value = sum(FILENAME_TO_VALUE[d] * labels[name]["by_denomination"][d]
                       for name in typed for d in FILENAME_TO_VALUE)
    predicted_value = sum(FILENAME_TO_VALUE[d] for name in typed for d in predicted_labels[name])
    print(f"\\nValue on {len(typed)} fully annotated photos: "
          f"predicted {predicted_value:.2f} €, annotated {actual_value:.2f} €")

    Path("multicue_evaluation.json").write_text(json.dumps({
        "calibration": classifier.calibration, "opencv_version": cv2.__version__,
        "metrics": metrics, "ablations": ablations,
        "predictions": predicted_labels, "images": all_diagnostics,
    }, indent=2) + "\\n", encoding="utf-8")
'''),
    markdown('''
### 7.1 Which denominations are confused

The annotations give counts per photo, so the confusion matrix is reconstructed by pairing, within each photo, the denominations predicted in excess with those missing, in order of diameter (see `approximate_confusions`). With a single error in a photo the pairing is exact; with several errors it is an approximation. The table below the matrix compares, for each denomination, the annotated and predicted counts and the resulting difference in value.
'''),
    code('''
if labels is None:
    print("counts.json not found: error analysis skipped.")
else:
    rows_names = list(FILENAME_TO_VALUE) + ["spurious"]
    column_names = list(FILENAME_TO_VALUE) + ["missed"]
    matrix = np.zeros((len(rows_names), len(column_names)), dtype=int)
    for name in typed:
        for actual, predicted in approximate_confusions(labels[name]["by_denomination"],
                                                        predicted_labels[name]):
            matrix[rows_names.index(actual), column_names.index(predicted)] += 1

    # Sequential single-hue scale (light to dark blue); zero cells stay white.
    ramp = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    colour_map = ListedColormap(ramp)
    norm = BoundaryNorm([0, 1, 2, 4, 8, 16, 32, 64, 1000], colour_map.N)
    figure, axis = plt.subplots(figsize=(9, 7.5))
    axis.imshow(matrix, cmap=colour_map, norm=norm)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if matrix[i, j]:
                axis.text(j, i, matrix[i, j], ha="center", va="center", fontsize=9,
                          color="white" if matrix[i, j] >= 16 else INK)
    axis.set_xticks(range(len(column_names)), column_names, rotation=45, ha="right")
    axis.set_yticks(range(len(rows_names)), rows_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("annotated")
    axis.spines[:].set_visible(False)
    axis.set_title(f"Approximate coin-level confusions on {len(typed)} fully annotated photos")
    plt.tight_layout()
    plt.show()

    errors = sorted(((matrix[i, j], rows_names[i], column_names[j])
                     for i in range(matrix.shape[0]) for j in range(matrix.shape[1])
                     if rows_names[i] != column_names[j] and matrix[i, j]), reverse=True)
    print("Most frequent confusions:", ", ".join(f"{a} -> {p} ({n})" for n, a, p in errors[:6]))

    annotated_counts = Counter({d: sum(labels[name]["by_denomination"][d] for name in typed)
                                for d in FILENAME_TO_VALUE})
    predicted_counts = Counter(d for name in typed for d in predicted_labels[name])
    print(f"\\n{'Denomination':<14}{'Annotated':>10}{'Predicted':>10}{'Value diff':>12}")
    for d in FILENAME_TO_VALUE:
        difference = FILENAME_TO_VALUE[d] * (predicted_counts[d] - annotated_counts[d])
        print(f"{d:<14}{annotated_counts[d]:>10}{predicted_counts[d]:>10}{difference:>+11.2f} €")
'''),
    markdown('''
### 7.2 Why the bimetallic coins are missed

A coin can be labelled 1 € or 2 € only if its core/ring warmth difference |step| exceeds the threshold calibrated on the references. The histogram shows |step| for every accepted target coin. On the references the bimetallic coins lie far above the threshold (section 4.8), but on the target photos the values form a continuum with no clear gap around it.
'''),
    code('''
steps = [abs(row["step"]) for rows in all_diagnostics.values() for row in rows if row["accepted"]]
threshold = classifier.bimetal_threshold
below = sum(0.5 * threshold <= value < threshold for value in steps)
figure, axis = plt.subplots(figsize=(9, 3.6))
axis.hist(steps, bins=np.arange(0, max(steps) + 0.02, 0.01), color=BIMETAL_COLOUR,
          edgecolor="white", linewidth=1)
axis.axvline(threshold, color=INK, linestyle="--", linewidth=1)
axis.text(threshold, axis.get_ylim()[1] * 0.9, f" bimetal threshold {threshold:.3f}",
          color=INK, fontsize=9)
axis.set_xlabel("|step|: core warmth minus ring warmth")
axis.set_ylabel("target coins")
axis.grid(axis="y")
axis.set_title("Core/ring warmth difference of the accepted target coins")
plt.tight_layout()
plt.show()
print(f"{sum(value >= threshold for value in steps)} of {len(steps)} coins are above the threshold; "
      f"{below} lie between half the threshold and the threshold.")
'''),
    markdown('''
### 7.3 Discussion

The numbers below refer to the run above, on the 136 photos without unknown coins.

- **Counting is reliable.** The number of coins is exact in 139 of 142 photos. Of the three errors, two are circles found on a textured background that pass the rim check (image_57, image_79). In the third, a real coin is rejected by the coin/non-coin check because its colour is too close to the background (image_43).
- **The bimetallic test is the largest source of error in value.** The pipeline predicts 35 coins of 1 € against 48 annotated, and 21 of 2 € against 28. The missing ones are mostly labelled as cent coins (1 € → 2 cent, 1 € → 10 cent, 2 € → 5 cent, …), because their measured |step| falls below the threshold. On the reference variants the bimetallic coins lie far above the threshold, even with the target-like noise added (section 4.8). On the target photos, instead, the values form a continuum with no gap to place a threshold in. The synthetic perturbations therefore do not reproduce what lowers the core/ring contrast in the real photos. Coloured backgrounds and worn coins are plausible causes, but this has not been established. These 20 coins account for almost all of the difference between the predicted value (106.33 €) and the annotated value (133.60 €): −13 € for 1 € and −14 € for 2 €. All the confusions among cent coins together move the total by less than 1 €.
- **Within a family, the most frequent errors are between neighbouring sizes:** 5 → 2 cent, 1 → 2 cent, 20 → 10 cent. These coins share the same reverse, so the engraving cannot separate them when the reverse is visible, and the decision rests on the diameter. Neighbouring diameters differ by only 9–15%, so a small error in the measured radius, a tilted camera, or a photo with few coins (where the scene scale is poorly constrained) is enough to move a coin to the neighbouring size. Several reference-only corrections of the engraving scores were tried and did not improve the results, so they were discarded.
- **What the ablations show.** Colour alone with the engraving (no diameter) gets only 41% of the profiles right, while the diameter raises this to 50%, and combining diameter and engraving in the scene scale gives 52%. Each cue helps, and the diameter is the most important within a family.

The most promising improvement would be a bimetallic test that does not rely on colour contrast: the boundary between core and ring is also a circular **edge** at ~0.70–0.73 r, which a radial gradient profile could detect independently of the lighting.
'''),
    markdown('''
## Final remarks

The classifier thresholds are calibrated on the eight references and their synthetic variants. At run time `counts.json` is used only to compute accuracy and F1 after inference, but during development it guided the design choices (section 7), so the reported metrics are optimistic. The manifest saved in `multicue_evaluation.json` records the reference hashes, the thresholds and the per-crop decisions.

### Link to the course slides

| Step | Source (PDF page, not the footer number) |
|---|---|
| Gaussian and median filtering | `IPCV_P1L2_spatialfiltering.pdf`, pp. 20–21 and 25 |
| Sobel, gradients, Canny | `IPCV_P1L3_edgedet.pdf`, Sobel p. 12 |
| ZNCC / template matching | `IPCV_P1L5_InstDet.pdf`, pp. 4–8 |
| Shape-based matching, directions at control points | `IPCV_P1L5_InstDet.pdf`, pp. 9–10 |
| Hough and search over rotated poses | `IPCV_P1L5_InstDet.pdf`, p. 12 and p. 21 |

Non-Local Means, colour normalisation, Lab, morphology, sub-pixel fitting and diameter constraints are additional classical techniques. They are not presented as methods explicitly covered in the P1 PDFs.

One reference per class does not cover every face of a coin: each euro coin has a national obverse, and the references show only one. Colour can be affected by non-neutral backgrounds; the relative diameter can be ambiguous with few coins or with perspective. The coin/non-coin check is still heuristic: it compares core/ring with the background, but it has not been validated on an independent set of negatives. A weak engraving match alone is not a reason for rejection.
'''),
]

for index, cell in enumerate(cells):
    cell['id'] = f'coin-cell-{index:02d}'

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
(ROOT / "coin_assignment_final.ipynb").write_text(
    json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
)
print("Created coin_assignment_final.ipynb")
