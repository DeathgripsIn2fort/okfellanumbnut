"""Gaussian and Difference-of-Gaussian scale-space construction."""

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import SIFTConfig
from .utils import to_gray_float


@dataclass
class ScaleSpace:
    gaussian: List[List[np.ndarray]]
    dog: List[List[np.ndarray]]
    sigmas: List[List[float]]
    octave_scales: List[float]
    doubled: bool


def sift_pyramid(img: np.ndarray, config: SIFTConfig = SIFTConfig()) -> ScaleSpace:
    """Build 5 Gaussian and 4 DoG levels per octave for the default s=2."""
    base = to_gray_float(img)
    if config.double_image:
        base = gaussian_filter(base, config.preblur_sigma)
        base = cv2.resize(base, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LINEAR)
        input_sigma = 2.0 * config.preblur_sigma
    else:
        input_sigma = 0.5
    initial_increment = np.sqrt(max(config.sigma ** 2 - input_sigma ** 2, 0.0))
    if initial_increment > 0:
        base = gaussian_filter(base, initial_increment)

    k = 2.0 ** (1.0 / config.intervals)
    gaussian: List[List[np.ndarray]] = []
    dog: List[List[np.ndarray]] = []
    sigmas: List[List[float]] = []
    octave_scales: List[float] = []
    current = base

    for octave in range(config.octaves):
        octave_scales.append(0.5 * (2 ** octave) if config.double_image else float(2 ** octave))
        levels = [current]
        level_sigmas = [config.sigma]
        previous_sigma = input_sigma
        for level in range(1, config.intervals + 3):
            target_sigma = config.sigma * (k ** level)
            incremental_sigma = np.sqrt(max(target_sigma ** 2 - previous_sigma ** 2, 0.0))
            levels.append(gaussian_filter(levels[-1], incremental_sigma))
            level_sigmas.append(target_sigma)
            previous_sigma = target_sigma
        octave_dogs = [levels[index + 1] - levels[index] for index in range(len(levels) - 1)]
        gaussian.append(levels)
        dog.append(octave_dogs)
        sigmas.append(level_sigmas)
        if octave + 1 < config.octaves:
            current = levels[config.intervals][::2, ::2].copy()
            input_sigma = config.sigma

    return ScaleSpace(gaussian, dog, sigmas, octave_scales, config.double_image)

