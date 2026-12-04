"""Pyramidal Lucas-Kanade point tracking with quality and outlier filters."""

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from .utils import to_gray_float


@dataclass
class TrackResult:
    points: np.ndarray
    surviving_tracks: int
    starts: np.ndarray

    @property
    def U(self) -> np.ndarray:
        return self.points[:, :, 0]

    @property
    def V(self) -> np.ndarray:
        return self.points[:, :, 1]


def klt_track(
    frames: Sequence[np.ndarray],
    max_corners: int = 500,
    quality_level: float = 0.01,
    min_eigenvalue: float = 1e-4,
    window_size: int = 21,
    max_level: int = 3,
    zscore_threshold: float = 3.25,
    affine_residual_threshold: Optional[float] = None,
) -> TrackResult:
    if len(frames) < 2:
        raise ValueError("At least two frames are required")
    gray = [_gray8(frame) for frame in frames]
    corners = cv2.goodFeaturesToTrack(
        gray[0], maxCorners=max_corners, qualityLevel=quality_level,
        minDistance=7, blockSize=7, useHarrisDetector=False,
    )
    starts = np.empty((0, 2), dtype=np.float32) if corners is None else corners.reshape(-1, 2)
    starts = _filter_min_eigenvalue(gray[0], starts, min_eigenvalue)
    n_points = len(starts)
    tracks = np.full((n_points, len(frames), 2), np.nan, dtype=np.float32)
    if n_points == 0:
        return TrackResult(tracks, 0, starts)
    tracks[:, 0] = starts
    active_ids = np.arange(n_points)
    previous = starts.reshape(-1, 1, 2).astype(np.float32)
    lk_params = dict(
        winSize=(int(window_size), int(window_size)), maxLevel=int(max_level),
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        minEigThreshold=float(min_eigenvalue),
    )

    for frame_index in range(1, len(frames)):
        current, status, _ = cv2.calcOpticalFlowPyrLK(
            gray[frame_index - 1], gray[frame_index], previous, None, **lk_params
        )
        if current is None or status is None:
            break
        current = current.reshape(-1, 2)
        valid = status.reshape(-1).astype(bool)
        displacement = np.linalg.norm(current - previous.reshape(-1, 2), axis=1)
        valid &= np.isfinite(displacement)
        if zscore_threshold > 0 and np.any(valid):
            values = displacement[valid]
            standard_deviation = float(values.std())
            if standard_deviation > 1e-8:
                zscore = np.abs((displacement - values.mean()) / standard_deviation)
                valid &= zscore <= zscore_threshold
        previous_points = previous.reshape(-1, 2)
        if affine_residual_threshold is not None and np.count_nonzero(valid) >= 3:
            affine, inliers = cv2.estimateAffinePartial2D(
                previous_points[valid], current[valid], method=cv2.RANSAC,
                ransacReprojThreshold=float(affine_residual_threshold),
            )
            if affine is not None:
                predicted = cv2.transform(previous_points.reshape(-1, 1, 2), affine).reshape(-1, 2)
                valid &= np.linalg.norm(current - predicted, axis=1) <= affine_residual_threshold
        ids = active_ids[valid]
        tracks[ids, frame_index] = current[valid]
        active_ids = ids
        previous = current[valid].reshape(-1, 1, 2)
        if not len(active_ids):
            break

    surviving = int(np.count_nonzero(np.isfinite(tracks[:, -1, 0])))
    return TrackResult(tracks, surviving, starts)


def _filter_min_eigenvalue(gray, points, threshold):
    if not len(points):
        return points
    scale = 1.0 / 255.0
    image = gray.astype(np.float32) * scale
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    xx = cv2.boxFilter(dx * dx, -1, (7, 7), normalize=True)
    yy = cv2.boxFilter(dy * dy, -1, (7, 7), normalize=True)
    xy = cv2.boxFilter(dx * dy, -1, (7, 7), normalize=True)
    keep = []
    for x, y in points:
        xi, yi = int(round(x)), int(round(y))
        trace = xx[yi, xi] + yy[yi, xi]
        determinant = xx[yi, xi] * yy[yi, xi] - xy[yi, xi] ** 2
        minimum = 0.5 * (trace - np.sqrt(max(trace * trace - 4.0 * determinant, 0.0)))
        keep.append(minimum > threshold)
    return points[np.asarray(keep, dtype=bool)]


def _gray8(image):
    gray = to_gray_float(image)
    return np.round(gray * 255).astype(np.uint8)

