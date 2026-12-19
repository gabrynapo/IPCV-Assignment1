"""Classical coin detection: circular Hough plus colour-based foreground regions."""

import cv2
import numpy as np


def _edge_strength(lab, circle):
    """Lower-quartile Lab contrast across 72 sectors of the candidate rim.

    For each of 72 directions, the median colour on four radii just inside the
    circle (0.80-0.95 r) is compared with the median on four radii just outside
    (1.05-1.20 r). A real coin shows a colour step along most of its outline,
    so the 25th percentile over the sectors must be high; a circle hallucinated
    on texture or on a shadow has a step on a few sectors only.
    """
    x, y, radius = circle
    angles = np.arange(72, dtype=np.float32) * np.float32(2 * np.pi / 72)
    radii = np.array([.80, .85, .90, .95, 1.05, 1.10, 1.15, 1.20],
                     dtype=np.float32) * radius
    xx = x + np.outer(radii, np.cos(angles))
    yy = y + np.outer(radii, np.sin(angles))
    values = cv2.remap(lab, xx, yy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    inside = np.median(values[:4], axis=0)
    outside = np.median(values[4:], axis=0)
    return float(np.percentile(np.linalg.norm(inside - outside, axis=1), 25))


def _is_new(x, y, radius, circles):
    """True when no accepted circle has its centre close to (x, y).

    Two centres closer than 1.2 times the smaller radius cannot belong to two
    separate coins (touching coins are at least r1 + r2 apart), so the later
    candidate is a duplicate of an earlier one.
    """
    return not any(np.hypot(x - cx, y - cy) < 1.2 * min(radius, r)
                   for cx, cy, r in circles)


def detect_coins(bgr, references, stages=None):
    """Return (x, y, radius) circles without using any ground-truth counts.

    Hough Gradient ALT rejects much of the textured background. Foreground
    components recover coins whose dark or washed-out rim weakens Hough votes.
    The candidate sets are merged by centre proximity. When ``stages`` is a
    dict, the intermediate candidates and the foreground mask are stored in it
    for visual inspection; the result does not depend on it.
    """
    # References and targets share the same resolution (720x960, H=960 W=720), so the
    # reference radii (58-98 px) bound the coin radii in the targets. The
    # margins (0.6x, 1.4x) absorb a different camera distance.
    radii = [ref['radius'] for ref in references]
    if not radii:
        raise ValueError('At least one reference radius is required')
    min_radius = max(10, int(min(radii) * 0.60))
    max_radius = int(max(radii) * 1.40)

    # 1) Hough Gradient ALT on the Gaussian-smoothed image. The 7x7 blur
    # removes the engraving details that would fragment the outline.
    # param1=300 is the Canny high threshold recommended for ALT (it uses
    # Scharr gradients, which are larger than Sobel ones); param2=0.85 is the
    # required circle "perfectness" in [0, 1]: only nearly complete outlines
    # pass, so textured backgrounds produce few false circles. Coins missed
    # here are recovered by the more sensitive steps below. minDist=60 px is
    # below the smallest coin diameter (~116 px), so touching coins survive.
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 1.5)
    found = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=60,
        param1=300, param2=0.85,
        minRadius=min_radius, maxRadius=max_radius,
    )
    circles = []
    if found is not None:
        for x, y, radius in found[0]:
            if _is_new(x, y, radius, circles):
                circles.append((float(x), float(y), float(radius)))
    if stages is not None:
        stages['hough'] = list(circles)

    # 2) Foreground segmentation in Lab against the background colour,
    # estimated as the median of an image border free of coins in most
    # photos. Chroma (a, b) is down-weighted to 0.7 because shadows and
    # reflections change the background chroma less than its lightness.
    smooth = cv2.GaussianBlur(bgr, (0, 0), 5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    border_width = max(10, min(100, min(bgr.shape[:2]) // 8))
    border = np.concatenate((
        lab[:border_width].reshape(-1, 3),
        lab[-border_width:].reshape(-1, 3),
        lab[:, :border_width].reshape(-1, 3),
        lab[:, -border_width:].reshape(-1, 3),
    ))

    background = np.median(border, axis=0)
    distance = np.linalg.norm((lab - background) * (1.0, 0.7, 0.7), axis=2)
    # A distance of 30 is just above the 95th percentile of the border's own
    # variation in a typical target photo (median over the images: 27), so a
    # plain background stays out of the mask. On textured backgrounds the mask
    # also catches background blobs; the shape tests below and the rim check
    # in step 4 remove them.
    mask = (distance > 30).astype(np.uint8) * 255
    # Opening (7x7) removes isolated specks; closing (11x11) fills the dark
    # engraving lines inside a coin so that it becomes one solid component.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if stages is not None:
        stages['mask'] = mask
        stages['segmentation'] = []

    # The component radius must lie in the coin range (with a wider upper
    # margin, since the mask can include the coin's shadow). The area bounds
    # 1500-80000 px^2 match discs of radius ~22-160 px, a quick pre-filter.
    # A fill ratio above 0.40 of the enclosing circle rejects elongated or
    # ring-shaped blobs while keeping coins partly merged with their shadow.
    segment_min_radius = max(28, int(min(radii) * 0.78))
    segment_max_radius = int(max(radii) * 1.65)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 1500 < area < 80000:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        fill = area / (np.pi * radius * radius) if radius else 0
        if not (segment_min_radius < radius < segment_max_radius and fill > 0.40):
            continue
        if not _is_new(x, y, radius, circles):
            continue
        circles.append((x, y, radius))
        if stages is not None:
            stages['segmentation'].append((x, y, radius))

    # 3) A median filter preserves some dark rims that Gaussian smoothing
    # erases. Its Hough uses a lower perfectness (0.70) because it only adds
    # centres that are absent above.
    median_gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 7)
    median_found = cv2.HoughCircles(
        median_gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=60,
        param1=300, param2=0.70,
        minRadius=min_radius, maxRadius=max_radius,
    )
    if stages is not None:
        stages['median'] = []
    if median_found is not None:
        for x, y, radius in median_found[0]:
            if _is_new(x, y, radius, circles):
                circles.append((float(x), float(y), float(radius)))
                if stages is not None:
                    stages['median'].append((float(x), float(y), float(radius)))

    # 4) Rim check: keep a candidate only if at least 75% of its outline shows
    # a colour step of 5 or more (OpenCV 8-bit Lab units). The value sits in
    # the gap observed on the target photos: the circles that are kept score
    # above 5 (min ~5.1, median ~50), while the few rejected candidates score
    # below 5 (max ~4.7).
    circles = [tuple(int(round(value)) for value in circle) for circle in circles]
    edge_lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 1.5),
                           cv2.COLOR_BGR2LAB).astype(np.float32)
    if stages is not None:
        stages['rejected'] = [c for c in circles if _edge_strength(edge_lab, c) < 5]
    circles = [circle for circle in circles if _edge_strength(edge_lab, circle) >= 5]

    # 5) Recovery: a permissive Hough (low Canny threshold 60, perfectness
    # 0.5) on a stronger blur finds faint coins that all the steps above
    # missed. It is safe only because every new circle must pass the same rim
    # check. Its radius range is the widest one used above, derived from the
    # references: from the Hough minimum (0.6x the smallest reference radius)
    # to the segmentation maximum (1.65x the largest).
    recovery_image = cv2.GaussianBlur(bgr, (0, 0), 3)
    recovery_lab = cv2.cvtColor(recovery_image, cv2.COLOR_BGR2LAB).astype(np.float32)
    recovery_gray = cv2.cvtColor(recovery_image, cv2.COLOR_BGR2GRAY)
    recovery = cv2.HoughCircles(
        recovery_gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=60,
        param1=60, param2=0.5, minRadius=min_radius, maxRadius=segment_max_radius,
    )
    if stages is not None:
        stages['recovery'] = []
    if recovery is not None:
        for x, y, radius in recovery[0]:
            if (_edge_strength(recovery_lab, (x, y, radius)) >= 5 and
                    _is_new(x, y, radius, circles)):
                circles.append((float(x), float(y), float(radius)))
                if stages is not None:
                    stages['recovery'].append((float(x), float(y), float(radius)))
    return [tuple(int(round(value)) for value in circle) for circle in circles]
