"""SIFT feature matching, RANSAC homography estimation, and panorama blending."""

from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .config import SIFTConfig
from .matching import sift_match
from .pipeline import sift
from .utils import to_gray_float


def stitch_pair(
    image1: np.ndarray,
    image2: np.ndarray,
    config: SIFTConfig = SIFTConfig(),
    ratio_test: bool = True,
    ransac_threshold: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    first, second = sift(to_gray_float(image1), config), sift(to_gray_float(image2), config)
    matches = sift_match(first.descriptors, second.descriptors, ratio_test, config.ratio_threshold)
    if len(matches) < 4:
        raise ValueError("At least four SIFT matches are required for a homography")
    points1 = np.asarray([[first.keypoints[i].image_x, first.keypoints[i].image_y]
                          for i, _ in matches], dtype=np.float32)
    points2 = np.asarray([[second.keypoints[j].image_x, second.keypoints[j].image_y]
                          for _, j in matches], dtype=np.float32)
    homography, inliers = cv2.findHomography(points2, points1, cv2.RANSAC, ransac_threshold)
    if homography is None:
        raise ValueError("RANSAC could not estimate a homography from the SIFT matches")

    height1, width1 = image1.shape[:2]
    height2, width2 = image2.shape[:2]
    corners1 = np.float32([[0, 0], [width1 - 1, 0], [width1 - 1, height1 - 1],
                           [0, height1 - 1]])
    corners2 = cv2.perspectiveTransform(
        np.float32([[[0, 0], [width2 - 1, 0], [width2 - 1, height2 - 1],
                     [0, height2 - 1]]]), homography
    )[0]
    all_corners = np.vstack((corners1, corners2))
    nearest_integers = np.rint(all_corners)
    all_corners = np.where(np.abs(all_corners - nearest_integers) < 1e-3,
                           nearest_integers, all_corners)
    minimum = np.floor(all_corners.min(axis=0)).astype(int)
    maximum = np.ceil(all_corners.max(axis=0)).astype(int)
    translation = np.array([[1, 0, -minimum[0]], [0, 1, -minimum[1]], [0, 0, 1]], dtype=np.float64)
    size = (int(maximum[0] - minimum[0] + 1), int(maximum[1] - minimum[1] + 1))
    warped2 = cv2.warpPerspective(image2, translation @ homography, size)
    canvas = np.zeros((size[1], size[0], 3), dtype=np.float32)
    mask = np.zeros((size[1], size[0]), dtype=np.float32)
    x, y = -minimum[0], -minimum[1]
    canvas[y:y + height1, x:x + width1] = _rgb_float(image1)
    mask[y:y + height1, x:x + width1] = 1.0
    warped_float = _rgb_float(warped2)
    source_mask = np.ones((height2, width2), dtype=np.uint8)
    warped_mask = cv2.warpPerspective(source_mask, translation @ homography, size).astype(np.float32)
    denominator = mask + warped_mask
    panorama = (canvas * mask[:, :, None] + warped_float * warped_mask[:, :, None]) / np.maximum(
        denominator[:, :, None], 1.0
    )
    panorama = np.clip(panorama, 0, 255).astype(np.uint8)
    return panorama, inliers.reshape(-1).astype(bool), matches


def stitch_sequence(images: Sequence[np.ndarray], config: SIFTConfig = SIFTConfig()) -> np.ndarray:
    if len(images) < 2:
        raise ValueError("At least two images are required")
    panorama = images[0]
    for image in images[1:]:
        panorama, _, _ = stitch_pair(panorama, image, config)
    return panorama


def _rgb_float(image):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.dtype == np.uint8:
        return image.astype(np.float32)
    return np.clip(image.astype(np.float32) * (255.0 if image.max() <= 1.0 else 1.0), 0, 255)

