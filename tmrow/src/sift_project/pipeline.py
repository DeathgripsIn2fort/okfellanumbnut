"""Convenience entry point joining the separate SIFT stages."""

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import SIFTConfig
from .descriptor import sift_descriptor
from .keypoints import Keypoint, KeypointStages, sift_keypoints
from .orientation import sift_orientation
from .pyramid import ScaleSpace, sift_pyramid


@dataclass
class SIFTResult:
    pyramid: ScaleSpace
    keypoints: List[Keypoint]
    descriptors: np.ndarray
    stages: KeypointStages


def sift(image: np.ndarray, config: SIFTConfig = SIFTConfig()) -> SIFTResult:
    pyramid = sift_pyramid(image, config)
    localized, stages = sift_keypoints(pyramid, config)
    oriented = sift_orientation(pyramid, localized, config)
    descriptors = sift_descriptor(pyramid, oriented, config)
    return SIFTResult(pyramid, oriented, descriptors, stages)
