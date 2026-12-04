"""Descriptor matching by Euclidean nearest-neighbor distance."""

from typing import List, Tuple

import numpy as np
from scipy.spatial.distance import cdist

from .config import SIFTConfig


def sift_match(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_test: bool = False,
    ratio_threshold: float = SIFTConfig().ratio_threshold,
) -> List[Tuple[int, int]]:
    if desc1.ndim != 2 or desc2.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional arrays")
    if desc1.shape[1] != desc2.shape[1]:
        raise ValueError("Descriptor dimensions do not match")
    if len(desc1) == 0 or len(desc2) == 0:
        return []
    distances = cdist(desc1.astype(np.float32), desc2.astype(np.float32), metric="euclidean")
    order = np.argsort(distances, axis=1)
    matches = []
    for index, neighbors in enumerate(order):
        best = int(neighbors[0])
        if ratio_test:
            if len(neighbors) < 2:
                continue
            second = int(neighbors[1])
            if distances[index, best] >= ratio_threshold * distances[index, second]:
                continue
        matches.append((index, best))
    return matches

