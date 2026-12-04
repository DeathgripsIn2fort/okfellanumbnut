"""DoG extrema detection, subpixel localization, and rejection tests."""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from .config import SIFTConfig
from .pyramid import ScaleSpace


@dataclass
class Keypoint:
    x: float
    y: float
    octave: int
    layer: int
    sigma: float
    scale: float
    response: float
    image_scale: float = 1.0
    orientation: Optional[float] = None

    @property
    def image_x(self) -> float:
        return self.x / self.image_scale

    @property
    def image_y(self) -> float:
        return self.y / self.image_scale


@dataclass
class KeypointStages:
    raw_extrema: int
    after_contrast: int
    after_edge: int


def sift_keypoints(
    pyramid: ScaleSpace, config: SIFTConfig = SIFTConfig()
) -> Tuple[List[Keypoint], KeypointStages]:
    candidates: List[Tuple[int, int, int, int]] = []
    for octave, octave_dogs in enumerate(pyramid.dog):
        stack = np.stack(octave_dogs, axis=0)
        maxes = maximum_filter(stack, size=(3, 3, 3), mode="constant", cval=-np.inf)
        mins = minimum_filter(stack, size=(3, 3, 3), mode="constant", cval=np.inf)
        for layer in range(1, len(octave_dogs) - 1):
            center = stack[layer]
            mask = (((center == maxes[layer]) & (center > mins[layer]))
                    | ((center == mins[layer]) & (center < maxes[layer])))
            mask[[0, -1], :] = False
            mask[:, [0, -1]] = False
            ys, xs = np.nonzero(mask)
            candidates.extend((octave, layer, int(y), int(x)) for y, x in zip(ys, xs))

    after_contrast = 0
    after_edge = 0
    keypoints: List[Keypoint] = []
    edge_limit = ((config.edge_ratio + 1.0) ** 2) / config.edge_ratio
    for octave, layer, y, x in candidates:
        offset, value, refined, layer, y, x = _refine_extremum(
            pyramid.dog[octave], layer, y, x
        )
        if not refined:
            continue
        if abs(value) < config.contrast_threshold:
            continue
        after_contrast += 1
        if not edge_response_passes(pyramid.dog[octave][layer], y, x, edge_limit):
            continue
        after_edge += 1
        local_scale = pyramid.sigmas[octave][min(layer, len(pyramid.sigmas[octave]) - 1)]
        octave_scale = pyramid.octave_scales[octave]
        keypoints.append(Keypoint(
            x=float(x + offset[0]), y=float(y + offset[1]), octave=octave,
            layer=layer, sigma=float(local_scale), scale=float(local_scale * octave_scale),
            response=float(value), image_scale=float(octave_scale),
        ))

    return keypoints, KeypointStages(len(candidates), after_contrast, after_edge)


def _refine_extremum(dogs: Sequence[np.ndarray], layer: int, y: int, x: int):
    height, width = dogs[0].shape
    offset = np.zeros(3, dtype=np.float64)
    for _ in range(5):
        if layer < 1 or layer >= len(dogs) - 1 or x < 1 or x >= width - 1 or y < 1 or y >= height - 1:
            return offset, 0.0, False, layer, y, x
        center = dogs[layer][y, x]
        dx = (dogs[layer][y, x + 1] - dogs[layer][y, x - 1]) * 0.5
        dy = (dogs[layer][y + 1, x] - dogs[layer][y - 1, x]) * 0.5
        ds = (dogs[layer + 1][y, x] - dogs[layer - 1][y, x]) * 0.5
        dxx = dogs[layer][y, x + 1] + dogs[layer][y, x - 1] - 2 * center
        dyy = dogs[layer][y + 1, x] + dogs[layer][y - 1, x] - 2 * center
        dss = dogs[layer + 1][y, x] + dogs[layer - 1][y, x] - 2 * center
        dxy = (dogs[layer][y + 1, x + 1] - dogs[layer][y + 1, x - 1]
               - dogs[layer][y - 1, x + 1] + dogs[layer][y - 1, x - 1]) * 0.25
        dxs = (dogs[layer + 1][y, x + 1] - dogs[layer + 1][y, x - 1]
               - dogs[layer - 1][y, x + 1] + dogs[layer - 1][y, x - 1]) * 0.25
        dys = (dogs[layer + 1][y + 1, x] - dogs[layer + 1][y - 1, x]
               - dogs[layer - 1][y + 1, x] + dogs[layer - 1][y - 1, x]) * 0.25
        gradient = np.array([dx, dy, ds])
        hessian = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
        try:
            offset = -np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return offset, 0.0, False, layer, y, x
        if np.max(np.abs(offset)) < 0.5:
            return offset, float(center + 0.5 * gradient.dot(offset)), True, layer, y, x
        x += int(np.sign(offset[0])) if abs(offset[0]) >= 0.5 else 0
        y += int(np.sign(offset[1])) if abs(offset[1]) >= 0.5 else 0
        layer += int(np.sign(offset[2])) if abs(offset[2]) >= 0.5 else 0
    return offset, 0.0, False, layer, y, x


def edge_response_passes(dog: np.ndarray, y: int, x: int, edge_limit: float) -> bool:
    dxx = dog[y, x + 1] + dog[y, x - 1] - 2.0 * dog[y, x]
    dyy = dog[y + 1, x] + dog[y - 1, x] - 2.0 * dog[y, x]
    dxy = (dog[y + 1, x + 1] - dog[y + 1, x - 1]
           - dog[y - 1, x + 1] + dog[y - 1, x - 1]) * 0.25
    determinant = dxx * dyy - dxy * dxy
    if determinant <= 0:
        return False
    trace = dxx + dyy
    return (trace * trace / determinant) < edge_limit

