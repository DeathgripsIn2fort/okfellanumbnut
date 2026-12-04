"""128-D SIFT-style orientation histograms with trilinear interpolation."""

from typing import Sequence

import numpy as np

from .config import SIFTConfig
from .keypoints import Keypoint
from .pyramid import ScaleSpace


def sift_descriptor(
    pyramid: ScaleSpace, keypoints: Sequence[Keypoint], config: SIFTConfig = SIFTConfig()
) -> np.ndarray:
    descriptors = []
    for keypoint in keypoints:
        if keypoint.orientation is None:
            raise ValueError("Keypoints must have assigned orientations")
        image = pyramid.gaussian[keypoint.octave][min(keypoint.layer + 1,
                                                       len(pyramid.gaussian[keypoint.octave]) - 1)]
        descriptor = _describe_one(image, keypoint, config)
        descriptors.append(descriptor)
    if not descriptors:
        return np.empty((0, config.descriptor_size ** 2 * config.descriptor_bins),
                        dtype=np.float32)
    return np.asarray(descriptors, dtype=np.float32)


def _describe_one(image, keypoint, config):
    cells = config.descriptor_size
    bins = config.descriptor_bins
    hist_width = config.descriptor_scale * keypoint.sigma
    window_width = cells * hist_width
    gaussian_sigma = window_width * 0.5
    radius = int(np.ceil(window_width * np.sqrt(2.0) * 0.5))
    cosine, sine = np.cos(keypoint.orientation), np.sin(keypoint.orientation)
    cx, cy = int(round(keypoint.x)), int(round(keypoint.y))
    height, width = image.shape
    histogram = np.zeros((cells, cells, bins), dtype=np.float64)

    for py in range(max(1, cy - radius), min(height - 1, cy + radius + 1)):
        for px in range(max(1, cx - radius), min(width - 1, cx + radius + 1)):
            dx, dy = px - keypoint.x, py - keypoint.y
            rotated_x = (cosine * dx + sine * dy) / hist_width
            rotated_y = (-sine * dx + cosine * dy) / hist_width
            row_bin = rotated_y + cells / 2.0 - 0.5
            col_bin = rotated_x + cells / 2.0 - 0.5
            if row_bin <= -1 or row_bin >= cells or col_bin <= -1 or col_bin >= cells:
                continue

            gx = (image[py, px + 1] - image[py, px - 1]) * 0.5
            gy = (image[py + 1, px] - image[py - 1, px]) * 0.5
            magnitude = np.hypot(gx, gy) * np.exp(
                -(dx * dx + dy * dy) / (2.0 * gaussian_sigma * gaussian_sigma)
            )
            angle = (np.arctan2(gy, gx) - keypoint.orientation) % (2.0 * np.pi)
            orientation_bin = angle * bins / (2.0 * np.pi)
            _accumulate_trilinear(histogram, row_bin, col_bin, orientation_bin, magnitude)

    vector = histogram.ravel()
    norm = np.linalg.norm(vector)
    if norm > 1e-12:
        vector = np.minimum(vector / norm, config.descriptor_clamp)
        norm = np.linalg.norm(vector)
        if norm > 1e-12:
            vector /= norm
    return vector.astype(np.float32)


def _accumulate_trilinear(histogram, row, col, orientation, magnitude):
    rows, cols, bins = histogram.shape
    row0, col0, bin0 = int(np.floor(row)), int(np.floor(col)), int(np.floor(orientation))
    for r in (row0, row0 + 1):
        if r < 0 or r >= rows:
            continue
        row_weight = 1.0 - abs(row - r)
        for c in (col0, col0 + 1):
            if c < 0 or c >= cols:
                continue
            col_weight = 1.0 - abs(col - c)
            for b in (bin0, bin0 + 1):
                bin_weight = 1.0 - abs(orientation - b)
                histogram[r, c, b % bins] += magnitude * row_weight * col_weight * bin_weight

