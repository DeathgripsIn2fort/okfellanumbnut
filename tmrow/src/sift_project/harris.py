"""Harris corners and a translation-only patch SSD matcher."""

from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import maximum_filter


def harris_corners(
    image: np.ndarray,
    kappa: float = 0.06,
    threshold: float = 0.01,
    window_size: int = 5,
    nms_size: int = 7,
    max_points: int = 800,
) -> Tuple[np.ndarray, np.ndarray]:
    if not 0.04 <= kappa <= 0.15:
        raise ValueError("kappa should be between 0.04 and 0.15")
    gray = _gray(image)
    ix = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    iy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    size = max(1, int(window_size))
    a = cv2.boxFilter(ix * ix, -1, (size, size), normalize=False)
    b = cv2.boxFilter(ix * iy, -1, (size, size), normalize=False)
    c = cv2.boxFilter(iy * iy, -1, (size, size), normalize=False)
    response = a * c - b * b - kappa * (a + c) ** 2
    positive = response[response > 0]
    if not positive.size:
        return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.float32)
    cutoff = float(threshold) * float(positive.max()) if threshold <= 1 else float(threshold)
    local_max = maximum_filter(response, size=max(3, int(nms_size)), mode="constant")
    ys, xs = np.nonzero((response >= cutoff) & (response == local_max))
    scores = response[ys, xs]
    order = np.argsort(scores)[::-1][:max_points]
    points = np.column_stack((xs[order], ys[order])).astype(np.float32)
    return points, scores[order].astype(np.float32)


def harris_match(
    image1: np.ndarray,
    image2: np.ndarray,
    points1: Optional[np.ndarray] = None,
    points2: Optional[np.ndarray] = None,
    patch_radius: int = 5,
    search_radius: int = 15,
    max_points: int = 500,
) -> List[Tuple[int, int]]:
    """Match Harris patches near the same image coordinates (translation model)."""
    gray1, gray2 = _gray(image1), _gray(image2)
    if points1 is None:
        points1, _ = harris_corners(gray1, max_points=max_points)
    if points2 is None:
        points2, _ = harris_corners(gray2, max_points=max_points)
    points1, points2 = points1[:max_points], points2[:max_points]
    radius = int(patch_radius)
    height1, width1 = gray1.shape
    height2, width2 = gray2.shape
    matches = []
    for i, (x, y) in enumerate(points1):
        x1, y1 = int(round(x)), int(round(y))
        if x1 - radius < 0 or y1 - radius < 0 or x1 + radius >= width1 or y1 + radius >= height1:
            continue
        patch = gray1[y1 - radius:y1 + radius + 1, x1 - radius:x1 + radius + 1]
        best, best_error = -1, np.inf
        for j, (u, v) in enumerate(points2):
            x2, y2 = int(round(u)), int(round(v))
            if abs(x2 - x1) > search_radius or abs(y2 - y1) > search_radius:
                continue
            if x2 - radius < 0 or y2 - radius < 0 or x2 + radius >= width2 or y2 + radius >= height2:
                continue
            candidate = gray2[y2 - radius:y2 + radius + 1, x2 - radius:x2 + radius + 1]
            error = float(np.sum((patch - candidate) ** 2))
            if error < best_error:
                best, best_error = j, error
        if best >= 0:
            matches.append((i, best))
    return matches


def _gray(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = image.astype(np.float32)
    if gray.max(initial=0) > 1:
        gray /= 255.0
    return gray

