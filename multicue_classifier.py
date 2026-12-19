"""Classical alloy/diameter/engraving fusion, calibrated on references only.

The module is split into sections marked ``# --- cell: <name> ---``; the
notebook builder turns each section into its own notebook cell.
"""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from improved_detection import detect_coins

# The notebook defines these two in its own earlier cells.
FILENAME_TO_VALUE = {
    "1cent": 0.01, "2cent": 0.02, "5cent": 0.05,
    "10cent": 0.10, "20cent": 0.20, "50cent": 0.50,
    "1euro": 1.00, "2euro": 2.00,
}


def detect_single_coin(image):
    """Detect the single coin of a reference image (same code as the notebook)."""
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


# --- cell: constants ---
DENOMINATIONS = tuple(FILENAME_TO_VALUE)
# Official diameters of the euro coins, in millimetres.
DIAMETERS_MM = dict(zip(DENOMINATIONS, (16.25, 18.75, 21.25, 19.75,
                                       22.25, 24.25, 23.25, 25.75)))
COPPER = DENOMINATIONS[:3]   # 1, 2, 5 cent: copper-plated steel, shared reverse
GOLD = DENOMINATIONS[3:6]    # 10, 20, 50 cent: Nordic gold, shared reverse
# Unit of the size error: half the mean log-gap between neighbouring diameters
# of one family. An error of 1 unit puts a coin halfway to the next size.
_SIZE_UNIT = float(np.mean([np.log(DIAMETERS_MM[b] / DIAMETERS_MM[a]) / 2
                            for family in (COPPER, GOLD)
                            for a, b in zip(family, family[1:])]))
# Every coin is resampled to a 192x192 crop with radius 80 px: the median coin
# radius in the target photos is ~82 px, so typical coins keep their detail,
# and the 16 px margin keeps the shifted control points inside the crop.
_PATCH_SIZE, _COIN_RADIUS = 192, 80.0
_PY, _PX = np.mgrid[:_PATCH_SIZE, :_PATCH_SIZE].astype(np.float32)
# Engraving control points are taken inside 85% of the radius: the outline and
# the raised rim are the same on every coin and carry no class information.
_INNER = (_PX - 96) ** 2 + (_PY - 96) ** 2 < (0.85 * _COIN_RADIUS) ** 2
# Coins lie at any rotation. A 3 degree step leaves at most 1.5 degrees of
# misalignment, i.e. < 2 px at the outermost control points (68 px from the
# centre), about the width of the smoothed gradients.
_ANGLES = np.deg2rad(np.arange(0, 360, 3, dtype=np.float32))
# +-3 px translations absorb the residual centre error after refinement.
_SHIFTS = [(x, y) for y in (-3, 0, 3) for x in (-3, 0, 3)]
_PREPROCESS_VERSION = 'multicue-nlm-v1'


# --- cell: preprocessing ---
def correct_channels(image, swap_rb=True):
    """Swap red and blue in the target photos.

    The target JPGs of this dataset store red and blue swapped with respect to
    the references, whose colours are correct (a copper reference has R > B).
    """
    return np.ascontiguousarray(image[:, :, ::-1]) if swap_rb else image.copy()


def noise_sigma(image):
    """Immerkaer's fast estimate of the Gaussian noise standard deviation.

    The 3x3 mask is the difference of two Laplacians: it cancels image
    structure up to second order, so its mean absolute response measures noise.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    kernel = np.outer([1., -2., 1.], [1., -2., 1.]).astype(np.float32)
    response = cv2.filter2D(gray, -1, kernel)[1:-1, 1:-1]
    return float(np.abs(response).mean() * np.sqrt(np.pi / 2) / 6)


def smooth_colour(image):
    """Non-Local Means denoising with a strength equal to the measured noise.

    The target photos carry strong noise (sigma ~17), which biases the mean
    colour of small coins. The strength follows the measured sigma, clipped
    to [3, 25] so that clean images are still lightly smoothed and very noisy
    ones do not lose the coin outline. 7x7 patches and a 21x21 search window
    are the values recommended by OpenCV.
    """
    strength = float(np.clip(noise_sigma(image), 3, 25))
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def gradients(gray, sigma=1.2):
    """Sobel gradients after a Gaussian blur.

    sigma=1.2 removes pixel noise but keeps the engraving strokes, which are
    2-3 px wide in the crops.
    """
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    return gx, gy, magnitude


# --- cell: circle ---
def _radial_profile(gx, gy, x, y, radius):
    """Radial gradient on 180 rays, sampled every 0.25 px within +-15% of the radius.

    180 rays (one every 2 degrees) give enough edge points for a robust fit;
    +-15% covers the radius error of the Hough detector; the 0.25 px step
    allows sub-pixel peak localisation.
    """
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False).astype(np.float32)
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    samples = np.arange(.85 * radius, 1.15 * radius + .25, .25, dtype=np.float32)
    xx = x + direction[:, 0, None] * samples
    yy = y + direction[:, 1, None] * samples
    dx = cv2.remap(gx, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    dy = cv2.remap(gy, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    radial = dx * direction[:, 0, None] + dy * direction[:, 1, None]
    return direction, samples, np.abs(radial)


def outer_radius(gx, gy, circle):
    """Median over rays of the outermost edge stronger than half the ray maximum.

    Euro coins have a raised rim: its inner edge often gives the strongest
    gradient, while the coin/background boundary is the outermost strong edge.
    Half the maximum separates real edges from texture; the median resists
    notches, shadows and touching coins on a few rays. With fewer than 30
    usable rays the measurement is unreliable and the input radius is kept.
    """
    x, y, radius = map(float, circle)
    _, samples, profile = _radial_profile(gx, gy, x, y, radius)
    peak = profile.max(axis=1, keepdims=True)
    rays = peak[:, 0] > 0
    if rays.sum() < 30:
        return radius
    above = profile[rays] >= .5 * peak[rays]
    outermost = len(samples) - 1 - np.argmax(above[:, ::-1], axis=1)
    return float(np.median(samples[outermost]))


def refine_circle(gx, gy, circle):
    """Sub-pixel circle fit: radial peaks, parabolic interpolation, trimmed least squares.

    On each ray the strongest edge is located to a fraction of a sample by a
    parabola through the peak and its two neighbours. A circle is fitted to
    these points three times, each time keeping the 80% with the smallest
    residuals, so that notches and touching coins do not bias the fit. If the
    fit moves the radius by more than 15% or the centre by more than 10% of
    the radius, it has latched onto another structure and the Hough circle is
    kept instead.
    """
    x, y, radius = map(float, circle)
    direction, samples, profile = _radial_profile(gx, gy, x, y, radius)
    maxima = profile.argmax(axis=1)
    valid = (maxima > 0) & (maxima < len(samples) - 1)
    row = np.flatnonzero(valid)
    if len(row) < 30:
        return x, y, radius
    k = maxima[valid]
    left, peak, right = profile[row, k - 1], profile[row, k], profile[row, k + 1]
    curvature = left - 2 * peak + right
    shift = np.divide(.5 * (left - right), curvature,
                      out=np.zeros_like(peak), where=np.abs(curvature) > 1e-6)
    edge_radius = samples[k] + .25 * np.clip(shift, -.5, .5)
    points = np.array([x, y]) + direction[valid] * edge_radius[:, None]
    selected = np.ones(len(points), dtype=bool)
    fitted = (x, y, radius)
    for _ in range(3):
        p = points[selected]
        # Centre the coordinates before least squares for numerical stability.
        origin = p.mean(axis=0)
        q = p - origin
        # Algebraic circle fit: x^2 + y^2 = 2ax + 2by + c.
        a, b, c = np.linalg.lstsq(np.column_stack((2 * q, np.ones(len(q)))),
                                  (q * q).sum(axis=1), rcond=None)[0]
        new_radius = float(np.sqrt(max(c + a * a + b * b, 0)))
        centre = origin + [a, b]
        if (not .85 * radius <= new_radius <= 1.15 * radius or
                np.linalg.norm(centre - [x, y]) > .1 * radius):
            return x, y, radius
        fitted = (float(centre[0]), float(centre[1]), new_radius)
        residual = np.abs(np.linalg.norm(points - centre, axis=1) - new_radius)
        selected = residual <= np.quantile(residual, .8)
    return fitted


def measure_circle(gx, gy, circle):
    """Sub-pixel centre from the trimmed fit, radius from the outer boundary."""
    x, y, radius = refine_circle(gx, gy, circle)
    return x, y, outer_radius(gx, gy, (x, y, radius))


def normalised_crop(image, circle):
    """Resample a coin to the standard 192x192 crop with radius 80 px."""
    x, y, radius = circle
    xx = x + (_PX - 96) * (radius / _COIN_RADIUS)
    yy = y + (_PY - 96) * (radius / _COIN_RADIUS)
    return cv2.remap(image, xx.astype(np.float32), yy.astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


# --- cell: colour ---
def colour_measurements(image, circles):
    """Core/ring Lab chroma jump, unclipped warmth step and Lab hue.

    The background is the median colour of the pixels farther than 1.2 r from
    every coin; it is used as the neutral reference to white-balance the image.
    If fewer than 500 such pixels remain, a 10 px image border is used instead,
    so that the coin-filled centre is never taken as the illuminant.

    The ring radii come from the bimetallic references: their core/ring
    boundary lies at ~0.70 r (1 euro) and ~0.73 r (2 euro). The core (< 0.45 r)
    is safely inside it, the ring (0.72-0.90 r) outside it, and 0.90 r
    excludes the raised rim and the blurred outline.
    """
    if not circles:
        return []
    yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
    free = np.ones(image.shape[:2], dtype=bool)
    for x, y, r in circles:
        free &= (xx - x) ** 2 + (yy - y) ** 2 > (1.2 * r) ** 2
    if free.sum() < 500:
        free[:] = False
        free[:10] = free[-10:] = True
        free[:, :10] = free[:, -10:] = True
    background = np.maximum(np.median(image[free], axis=0), 1.)
    # Von Kries white balance: scale each channel so the background is grey.
    balanced_float = image.astype(np.float32) * (background.mean() / background)
    balanced = np.clip(balanced_float, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Unbalanced Lab for the bimetallic seam check: core and ring share the same
    # illuminant, so comparing them locally avoids distortion from coloured backgrounds.
    raw_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False).astype(np.float32)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    seam_inner = np.array([.45, .52, .58, .63], dtype=np.float32)
    seam_outer = np.array([.76, .80, .84, .88], dtype=np.float32)

    def warmth(bgr):
        """(R - B) / (R + B): positive for yellow/red metal, ~0 for grey."""
        return float((bgr[2] - bgr[0]) / max(bgr[2] + bgr[0], 1e-6))

    out = []
    for x, y, r in circles:
        distance = (xx - x) ** 2 + (yy - y) ** 2
        core = distance < (.45 * r) ** 2
        rim = (distance > (.72 * r) ** 2) & (distance < (.90 * r) ** 2)
        disk = distance < (.90 * r) ** 2
        if not core.any() or not rim.any():
            out.append({'seam_chroma': 0., 'step': 0., 'hue': 0.})
            continue
        # Sector-wise Lab (a, b) chroma jump across the 0.70-0.73 r core/ring
        # boundary: median over 72 angles resists directional glare and shadows.
        r_in, r_out = seam_inner * r, seam_outer * r
        inner_lab = cv2.remap(raw_lab, x + np.outer(r_in, cos_a), y + np.outer(r_in, sin_a),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        outer_lab = cv2.remap(raw_lab, x + np.outer(r_out, cos_a), y + np.outer(r_out, sin_a),
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        seam_chroma = float(np.median(np.linalg.norm(
            np.median(inner_lab, axis=0)[:, 1:] - np.median(outer_lab, axis=0)[:, 1:], axis=1)))
        a, b = np.mean(lab[disk], axis=0)[1:] - 128
        out.append({
            # Bimetallic coins: sector-wise Lab chroma jump across the seam, plus
            # unclipped core-minus-ring warmth whose sign separates 2 euro from 1 euro.
            'seam_chroma': seam_chroma,
            'step': warmth(balanced_float[core].mean(axis=0)) - warmth(balanced_float[rim].mean(axis=0)),
            # Hue angle in the (a, b) plane: copper is redder, Nordic gold yellower.
            'hue': float(np.arctan2(b, a)),
        })
    return out


def separation_threshold(values, positive):
    """Threshold maximising balanced accuracy on the reference variants.

    Candidates are midpoints between consecutive values; among equally good
    candidates the median is taken, i.e. the middle of the widest safe gap.
    """
    values, positive = np.asarray(values), np.asarray(positive, dtype=bool)
    unique = np.unique(values)
    candidates = (unique[:-1] + unique[1:]) / 2
    if not len(candidates):
        return float(unique[0])
    scores = [np.mean(values[positive] >= t) + np.mean(values[~positive] < t)
              for t in candidates]
    winners = candidates[np.isclose(scores, max(scores))]
    return float(np.median(winners))


# --- cell: shape ---
def shape_model(gray):
    """Shape-based template: control points and gradient directions, at every rotation.

    Control points are Canny edges inside the inner disk. The Canny thresholds
    are proportional to the median intensity of the coin (0.45x and 1.1x, at
    least 5 and 15), so they adapt to dark and bright coins. If fewer than 32
    edges are found, the strongest quarter of the gradients is used instead.
    The 256 strongest points are kept: enough to describe the design, and a
    bounded cost for the 120 rotations x 9 shifts searched at match time.
    """
    gx, gy, magnitude = gradients(gray)
    median = float(np.median(gray[_INNER]))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.2),
                      max(5, .45 * median), max(15, 1.1 * median)).astype(bool) & _INNER
    if edges.sum() < 32:
        edges = (magnitude > np.percentile(magnitude[_INNER], 75)) & _INNER
    y, x = np.nonzero(edges)
    strongest = np.argsort(magnitude[y, x])[-256:]
    x, y = x[strongest], y[strongest]
    offsets = np.column_stack((x - 96., y - 96.)).astype(np.float32)
    directions = (np.column_stack((gx[y, x], gy[y, x]))
                  / np.maximum(magnitude[y, x, None], 1e-6))
    # Pre-rotate offsets and directions for every angle of the search.
    cos, sin = np.cos(_ANGLES), np.sin(_ANGLES)
    rotations = np.stack((cos, -sin, sin, cos), axis=-1).reshape(-1, 2, 2)
    return (np.einsum('aij,pj->api', rotations, offsets),
            np.einsum('aij,pj->api', rotations, directions))


def match_scores(gray, points, directions):
    """Shape score of one template for every shift and rotation: shape (9, 120).

    The score is the mean |cos| between the template direction and the image
    gradient at each control point. The absolute value makes the match
    invariant to polarity: an engraving appears dark or bright depending on
    the light. Points that land on weak gradients (below the 65th percentile
    of the crop) count as 0, so flat regions cannot produce a match.
    """
    gx, gy, magnitude = gradients(gray)
    norm = np.maximum(magnitude, 1e-6)
    gx, gy = gx / norm, gy / norm
    support = magnitude >= np.percentile(magnitude[_INNER], 65)
    scores = []
    for dx, dy in _SHIFTS:
        xx = np.rint(points[:, :, 0] + 96 + dx).astype(int)
        yy = np.rint(points[:, :, 1] + 96 + dy).astype(int)
        # Control points live inside the inner disk, so indices are in bounds.
        dot = np.abs(gx[yy, xx] * directions[:, :, 0] + gy[yy, xx] * directions[:, :, 1])
        scores.append((dot * support[yy, xx]).mean(axis=1))
    return np.array(scores)


def shape_similarity(gray, models):
    """Best score of every template over all shifts and rotations."""
    return {name: float(match_scores(gray, points, directions).max())
            for name, (points, directions) in models.items()}


# --- cell: scale ---
def scene_size_assignment(radii, pools, shape_scores, design_unit=np.inf):
    """Fit one px/mm scale to all coins, scoring each coin by size and design.

    Every coin of a photo is at the same distance from the camera, so a single
    px/mm scale must explain all diameters. Each candidate scale is the one
    that makes some coin exactly some denomination. For a scale, every coin
    takes the denomination of its pool with the lowest cost:
      size error^2 (in _SIZE_UNIT) + design deficit from the pool's best
      template (in design_unit).
    The scale with the lowest total cost wins. A shared scale makes the design
    evidence of every coin count against a wrong scale. With the default
    infinite unit, design only breaks ties (the "colour + diameter" ablation).
    """
    trials = sorted({2 * r / DIAMETERS_MM[d] for r, pool in zip(radii, pools) for d in pool})
    best = None
    for scale in trials:
        labels, cost = [], 0.
        for radius, pool, scores in zip(radii, pools, shape_scores):
            top = max(scores[d] for d in pool)
            costs = {d: (np.log(2 * radius / (scale * DIAMETERS_MM[d])) / _SIZE_UNIT) ** 2
                        + (top - scores[d]) / design_unit for d in pool}
            label = min(pool, key=lambda d: (costs[d], -scores[d]))
            labels.append(label)
            cost += costs[label]
        tie = -sum(scores[d] for scores, d in zip(shape_scores, labels))
        key = (round(cost, 12), tie)
        if best is None or key < best[0]:
            best = (key, labels, scale)
    return (best[1], float(best[2])) if best else ([], None)


# --- cell: classifier ---
class CoinClassifier:
    """Reference-only calibration plus the per-image classification pipeline."""

    def __init__(self, reference_dir, *, swap_rb=True, cache_dir=None):
        self.swap_rb = swap_rb
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.references, self.models, self.last_diagnostics = [], {}, []
        # (denomination, colour features, engraving crop) of every reference variant.
        samples = []
        rng = np.random.default_rng(20261016)  # fixed seed: reproducible calibration
        hashes = {}
        for path in sorted(Path(reference_dir).glob('*.jpg')):
            if path.stem not in DENOMINATIONS:
                raise ValueError(f'Unexpected reference: {path.name}')
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot read {path}')
            circle = detect_single_coin(image)
            if circle is None:
                raise ValueError(f'No reference coin: {path}')
            gx, gy, _ = gradients(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            refined = measure_circle(gx, gy, circle)
            self.references.append({'name': path.stem, 'radius': circle[2]})
            hashes[path.name] = hashlib.sha256(image.tobytes()).hexdigest()
            patch = normalised_crop(image, refined)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            self.models[path.stem] = shape_model(gray)
            # Wider crop (coin radius 55 px in 192 px) that includes clean
            # reference background, needed to estimate the illuminant.
            view = cv2.remap(image,
                (refined[0] + (_PX - 96) * refined[2] / 55).astype(np.float32),
                (refined[1] + (_PY - 96) * refined[2] / 55).astype(np.float32),
                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            # The original plus four synthetic variants that mimic the targets:
            # per-channel gains 0.8-1.2 (white balance), Gaussian noise with
            # sigma 17 (the noise measured in the target photos, ~17, while the
            # references are almost clean, ~0.5), rotations off the 3 degree
            # search grid, +-2 px shifts and contrast 0.7-1.2.
            for variant in range(5):
                if variant == 0:
                    colour_view, design = view, gray
                else:
                    gains = rng.uniform(.8, 1.2, 3)
                    noisy = view.astype(np.float32) * gains + rng.normal(0, 17, view.shape)
                    colour_view = smooth_colour(np.clip(noisy, 0, 255).astype(np.uint8))
                    transform = cv2.getRotationMatrix2D((96, 96), 13.5 + variant * 71, 1.)
                    transform[:, 2] += rng.uniform(-2, 2, 2)
                    design = cv2.warpAffine(gray, transform, (192, 192))
                    design = np.clip(design.astype(np.float32) * rng.uniform(.7, 1.2)
                                     + rng.normal(0, 17, gray.shape), 0, 255).astype(np.uint8)
                feature = colour_measurements(colour_view, [(96., 96., 55.)])[0]
                samples.append((path.stem, feature, design))
        if sorted(ref['name'] for ref in self.references) != sorted(DENOMINATIONS):
            raise ValueError('Exactly eight named reference images are required')
        # Kept for plotting the calibration distributions.
        self.calibration_samples = [(name, feature) for name, feature, _ in samples]

        # Bimetallic vs single-alloy coins: sector-wise Lab chroma jump across the seam.
        self.bimetal_threshold = separation_threshold(
            [feature['seam_chroma'] for _, feature, _ in samples],
            [name in DENOMINATIONS[6:] for name, _, _ in samples])
        # Copper vs gold: Lab hue angle of the single-alloy variants.
        mono = [(name, feature) for name, feature, _ in samples if name in COPPER + GOLD]
        self.gold_threshold = separation_threshold([feature['hue'] for _, feature in mono],
                                                   [name in GOLD for name, _ in mono])
        # Half distance between the family hue means: the unit of colour evidence.
        self.hue_half_gap = float(np.mean([f['hue'] for name, f in mono if name in GOLD]) -
                                  np.mean([f['hue'] for name, f in mono if name in COPPER])) / 2

        # Shape margin: how much the two WRONG templates of a family differ on
        # a reference variant. A design difference smaller than this is what
        # two impostors already show, so it is not evidence. The 95th
        # percentile makes the unit conservative.
        margins, correct = [], 0
        for name, feature, design in samples:
            scores = shape_similarity(design, self.models)
            pool = COPPER if name in COPPER else GOLD if name in GOLD else (name,)
            wrong = [scores[d] for d in pool if d != name]
            if len(wrong) == 2:
                margins.append(abs(wrong[0] - wrong[1]))
            correct += max(scores, key=scores.get) == name
        self.shape_margin = float(np.quantile(margins, .95))

        self.calibration = {
            'source': '8 references and 32 synthetic variants; no target labels',
            'reference_sha256': hashes,
            'bimetal_threshold': self.bimetal_threshold,
            'gold_hue_threshold_rad': self.gold_threshold,
            'hue_half_gap_rad': self.hue_half_gap,
            'shape_margin': self.shape_margin,
            'reference_design_accuracy': correct / len(samples),
            'calibration_samples': len(samples),
            'swap_target_rb': bool(swap_rb),
        }

    def colour_evidence(self, hue):
        """Signed copper(-)/gold(+) colour evidence in calibrated hue half-gaps.

        Uses sin(delta) * max(0, cos(delta)) / (sin(gap) * cos(gap)) where
        delta = hue - gold_threshold. This avoids the +-pi wrap-around of
        arctan2, equals +-1 at the two reference family means, and smoothly
        vanishes in the cool opposite half-plane (cos(delta) <= 0) so
        desaturated or cast-shifted coins defer to the engraving cue.
        """
        delta = hue - self.gold_threshold
        unit = float(np.sin(self.hue_half_gap) * np.cos(self.hue_half_gap))
        return float(np.sin(delta) * max(0.0, np.cos(delta)) / max(unit, 1e-6))

    def family_evidence(self, feature, scores):
        """Signed copper(-)/gold(+) evidence from colour and the shared family reverse.

        1/2/5 cent and 10/20/50 cent share their reverse designs, so the best
        template of each family measures the alloy family independently of
        colour. Each cue is expressed in units calibrated on the references:
        half the gap between the family hue means, and the shape margin.
        """
        colour = self.colour_evidence(feature['hue'])
        design = (max(scores[d] for d in GOLD) - max(scores[d] for d in COPPER)) / self.shape_margin
        return float(colour + design)

    def _pool(self, feature, scores):
        """Candidate denominations: a bimetallic coin, or a copper/gold family."""
        if feature.get('seam_chroma', abs(feature['step'])) >= self.bimetal_threshold:
            # 2 euro has a gold-coloured core and a silver ring (core warmer,
            # step > 0); 1 euro is the opposite.
            return ('2euro',) if feature['step'] > 0 else ('1euro',)
        return GOLD if self.family_evidence(feature, scores) >= 0 else COPPER

    def _denoised(self, corrected):
        """NLM-denoised image, cached on disk by content (NLM is the slowest step)."""
        if self.cache_dir is None:
            return smooth_colour(corrected)
        signature = f'{_PREPROCESS_VERSION}:{cv2.__version__}:{corrected.shape}'
        digest = hashlib.sha256(signature.encode() + corrected.tobytes()).hexdigest()
        path = self.cache_dir / (digest + '.png')
        cached = cv2.imread(str(path)) if path.exists() else None
        if cached is not None and cached.shape == corrected.shape:
            return cached
        result = smooth_colour(corrected)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), result):
            raise OSError(f'Cannot write preprocessing cache: {path}')
        return result

    def process_image(self, image):
        """Detect, measure and classify every coin of one target photo."""
        circles = detect_coins(image, self.references)
        self.last_diagnostics = []
        if not circles:
            return []
        # Colour branch on the denoised image; engraving branch on the
        # channel-corrected original, which keeps the fine detail.
        corrected = correct_channels(image, self.swap_rb)
        denoised = self._denoised(corrected)
        gx, gy, _ = gradients(cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY))
        refined = [measure_circle(gx, gy, circle) for circle in circles]
        colours = colour_measurements(denoised, refined)
        features = []
        for circle, colour in zip(refined, colours):
            # All candidates returned by detect_coins have already passed the
            # _edge_strength rim check; no secondary surface filter is applied.
            record = {'circle': list(circle), **colour}
            self.last_diagnostics.append(record)
            gray = cv2.cvtColor(normalised_crop(corrected, circle), cv2.COLOR_BGR2GRAY)
            scores = shape_similarity(gray, self.models)
            pool = self._pool(colour, scores)
            ordered = sorted(pool, key=lambda name: scores[name], reverse=True)
            # design_only / colour_design are ablations kept for the evaluation.
            record.update(pool=list(pool), shape_scores=scores,
                          family_evidence=self.family_evidence(colour, scores),
                          design_only=max(scores, key=scores.get), colour_design=ordered[0])
            features.append(record)
        scene = ([f['circle'][2] for f in features], [f['pool'] for f in features],
                 [f['shape_scores'] for f in features])
        # Ablation: diameter only, design as tie-breaker.
        size_labels, _ = scene_size_assignment(*scene)
        # Final decision: design deficits in the same shape-margin unit used
        # for the family decision.
        labels, scale = scene_size_assignment(*scene, design_unit=self.shape_margin)
        detections = []
        for feature, size_label, label in zip(features, size_labels, labels):
            feature.update(colour_size=size_label, label=label, scene_scale=scale)
            circle = tuple(int(round(v)) for v in feature['circle'])
            detections.append((circle, label))
        return detections
