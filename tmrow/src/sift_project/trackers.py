"""Feature-based SIFT tracking across an image sequence."""

from typing import Sequence

import numpy as np

from .config import SIFTConfig
from .matching import sift_match
from .pipeline import sift
from .utils import to_gray_float
from .klt import TrackResult


def sift_track(
    frames: Sequence[np.ndarray],
    config: SIFTConfig = SIFTConfig(),
    ratio_test: bool = True,
) -> TrackResult:
    if len(frames) < 2:
        raise ValueError("At least two frames are required")
    features = [sift(to_gray_float(frame), config) for frame in frames]
    starts = np.asarray([[kp.image_x, kp.image_y] for kp in features[0].keypoints], dtype=np.float32)
    tracks = np.full((len(starts), len(frames), 2), np.nan, dtype=np.float32)
    if len(starts) == 0:
        return TrackResult(tracks, 0, starts)
    tracks[:, 0] = starts
    active_ids = np.arange(len(starts))
    active_indices = np.arange(len(starts))

    for frame_index in range(1, len(frames)):
        previous_result, current_result = features[frame_index - 1], features[frame_index]
        matches = sift_match(previous_result.descriptors, current_result.descriptors,
                             ratio_test=ratio_test, ratio_threshold=config.ratio_threshold)
        # Enforce one-to-one assignments before carrying identities forward.
        unique = {}
        for previous_index, current_index in matches:
            if current_index not in unique:
                unique[current_index] = previous_index
        current_to_previous = {previous: current for current, previous in unique.items()}
        next_ids, next_indices = [], []
        for previous_index, track_id in zip(active_indices, active_ids):
            current_index = current_to_previous.get(int(previous_index))
            if current_index is None:
                continue
            kp = current_result.keypoints[current_index]
            tracks[track_id, frame_index] = (kp.image_x, kp.image_y)
            next_ids.append(track_id)
            next_indices.append(current_index)
        active_ids = np.asarray(next_ids, dtype=int)
        active_indices = np.asarray(next_indices, dtype=int)
        if not len(active_ids):
            break

    surviving = int(np.count_nonzero(np.isfinite(tracks[:, -1, 0])))
    return TrackResult(tracks, surviving, starts)

