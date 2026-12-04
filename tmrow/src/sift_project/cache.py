"""Safe NumPy-based cache for keypoints and their descriptors."""

from typing import Sequence, Tuple

import numpy as np

from .keypoints import Keypoint


def save_sift_cache(path: str, keypoints: Sequence[Keypoint], descriptors: np.ndarray) -> None:
    values = np.asarray([
        [kp.x, kp.y, kp.octave, kp.layer, kp.sigma, kp.scale, kp.response,
         kp.image_scale, np.nan if kp.orientation is None else kp.orientation]
        for kp in keypoints
    ], dtype=np.float64).reshape((-1, 9))
    np.savez_compressed(path, keypoints=values, descriptors=np.asarray(descriptors, dtype=np.float32))


def load_sift_cache(path: str) -> Tuple[list, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        values = cache["keypoints"]
        descriptors = cache["descriptors"].astype(np.float32)
    keypoints = [
        Keypoint(
            x=float(row[0]), y=float(row[1]), octave=int(row[2]), layer=int(row[3]),
            sigma=float(row[4]), scale=float(row[5]), response=float(row[6]),
            image_scale=float(row[7]),
            orientation=None if np.isnan(row[8]) else float(row[8]),
        )
        for row in values
    ]
    return keypoints, descriptors

