"""Dominant orientation assignment for localized DoG keypoints."""

from dataclasses import replace
from typing import List, Sequence

import numpy as np

from .config import SIFTConfig
from .keypoints import Keypoint
from .pyramid import ScaleSpace


def sift_orientation(
    pyramid: ScaleSpace, keypoints: Sequence[Keypoint], config: SIFTConfig = SIFTConfig()
) -> List[Keypoint]:
    oriented: List[Keypoint] = []
    for keypoint in keypoints:
        image = pyramid.gaussian[keypoint.octave][min(keypoint.layer + 1,
                                                       len(pyramid.gaussian[keypoint.octave]) - 1)]
        histogram = _orientation_histogram(image, keypoint.x, keypoint.y, keypoint.sigma,
                                           config.orientation_bins)
        if not np.any(histogram):
            continue
        for angle in _orientation_peaks(histogram, config.orientation_peak_ratio):
            oriented.append(replace(keypoint, orientation=angle))
    return oriented


def _orientation_histogram(image, x, y, sigma, bins):
    histogram = np.zeros(bins, dtype=np.float64)
    radius = int(round(3.0 * 1.5 * sigma))
    cx, cy = int(round(x)), int(round(y))
    height, width = image.shape
    for py in range(max(1, cy - radius), min(height - 1, cy + radius + 1)):
        for px in range(max(1, cx - radius), min(width - 1, cx + radius + 1)):
            dx = (image[py, px + 1] - image[py, px - 1]) * 0.5
            dy = (image[py + 1, px] - image[py - 1, px]) * 0.5
            magnitude = np.hypot(dx, dy)
            weight = np.exp(-((px - x) ** 2 + (py - y) ** 2) / (2.0 * (1.5 * sigma) ** 2))
            position = (np.arctan2(dy, dx) % (2.0 * np.pi)) * bins / (2.0 * np.pi)
            lower = int(np.floor(position)) % bins
            fraction = position - np.floor(position)
            histogram[lower] += magnitude * weight * (1.0 - fraction)
            histogram[(lower + 1) % bins] += magnitude * weight * fraction
    for _ in range(6):
        histogram = (np.roll(histogram, 1) + histogram + np.roll(histogram, -1)) / 3.0
    return histogram


def _orientation_peaks(histogram, peak_ratio):
    peak = float(histogram.max())
    if peak <= 0:
        return []
    angles = []
    bins = len(histogram)
    for index in range(bins):
        left, center, right = histogram[(index - 1) % bins], histogram[index], histogram[(index + 1) % bins]
        if center < peak * peak_ratio or center <= left or center <= right:
            continue
        denominator = left - 2.0 * center + right
        shift = 0.5 * (left - right) / denominator if abs(denominator) > 1e-12 else 0.0
        bin_position = (index + shift) % bins
        angles.append(float((2.0 * np.pi * bin_position / bins) % (2.0 * np.pi)))
    return angles

