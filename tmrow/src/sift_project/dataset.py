"""Persistent local dataset for captured images and video frames."""

import json
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from .matching import sift_match
from .pipeline import sift
from .config import SIFTConfig


DATASET_SIFT = SIFTConfig(octaves=2, intervals=2, double_image=False)


@dataclass
class DatasetMatch:
    name: str
    source_type: str
    frame_count: int
    ratio_matches: int
    geometric_inliers: int
    accepted: bool
    sample_image: np.ndarray
    query_points: np.ndarray
    sample_points: np.ndarray
    matches: List[Tuple[int, int]]


class VisualDataset:
    def __init__(self, root: str):
        self.root = Path(root)
        self.images = self.root / "images"
        self.videos = self.root / "videos"
        self.features = self.root / "features"
        self.metadata = self.root / "metadata.json"
        self._lock = threading.Lock()
        self.images.mkdir(parents=True, exist_ok=True)
        self.videos.mkdir(parents=True, exist_ok=True)
        self.features.mkdir(parents=True, exist_ok=True)

    def _entries(self) -> List[dict]:
        if not self.metadata.exists():
            return []
        try:
            value = json.loads(self.metadata.read_text(encoding="utf-8"))
            return value if isinstance(value, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _save_entries(self, entries: Iterable[dict]) -> None:
        self.metadata.write_text(
            json.dumps(list(entries), indent=2),
            encoding="utf-8",
        )

    def capture_image(self, name: str, image: np.ndarray) -> dict:
        sample_id = uuid.uuid4().hex
        safe_name = Path(name).name or "image.jpg"
        source = self.images / "{}_{}".format(sample_id, safe_name)
        image = _fit_image(image)
        if not cv2.imwrite(str(source), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Could not save the image to the dataset.")
        result = sift(image, DATASET_SIFT)
        feature_path = self.features / "{}.npz".format(sample_id)
        _save_features(feature_path, result)
        entry = {
            "id": sample_id,
            "name": safe_name,
            "source_type": "image",
            "source": str(source),
            "feature_file": str(feature_path),
            "sample_images": [str(source)],
            "sample_features": [str(feature_path)],
            "frame_count": 1,
        }
        with self._lock:
            entries = self._entries()
            entries.append(entry)
            self._save_entries(entries)
        return entry

    def capture_video(self, name: str, video_bytes: bytes, extension: str) -> dict:
        sample_id = uuid.uuid4().hex
        safe_name = Path(name).name or "video{}".format(extension)
        source = self.videos / "{}_{}".format(sample_id, safe_name)
        source.write_bytes(video_bytes)

        temp_capture = cv2.VideoCapture(str(source))
        if not temp_capture.isOpened():
            temp_capture.release()
            raise ValueError("The uploaded video could not be opened.")
        count = int(temp_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count > 0:
            indexes = np.linspace(0, max(0, count - 1), num=min(8, count), dtype=int)
        else:
            indexes = list(range(8))

        descriptor_sets = []
        sample_images = []
        sample_features = []
        frame_count = 0
        selected = set(int(value) for value in indexes)
        index = 0
        while True:
            ok, frame = temp_capture.read()
            if not ok:
                break
            if index not in selected:
                index += 1
                continue
            rgb = _fit_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_number = frame_count
            image_path = self.images / "{}_frame_{}.jpg".format(sample_id, frame_number)
            if not cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                temp_capture.release()
                raise RuntimeError("Could not save a sampled video frame to the dataset.")
            result = sift(rgb, DATASET_SIFT)
            frame_feature_path = self.features / "{}_frame_{}.npz".format(sample_id, frame_number)
            _save_features(frame_feature_path, result)
            sample_images.append(str(image_path))
            sample_features.append(str(frame_feature_path))
            if len(result.descriptors):
                descriptor_sets.append(result.descriptors)
            frame_count += 1
            index += 1
        temp_capture.release()
        if frame_count == 0:
            raise ValueError("The uploaded video contains no readable frames.")

        feature_path = self.features / "{}.npz".format(sample_id)
        np.savez_compressed(
            feature_path,
            descriptors=np.concatenate(descriptor_sets, axis=0) if descriptor_sets else np.empty((0, 128)),
        )
        entry = {
            "id": sample_id,
            "name": safe_name,
            "source_type": "video",
            "source": str(source),
            "feature_file": str(feature_path),
            "sample_images": sample_images,
            "sample_features": sample_features,
            "frame_count": frame_count,
        }
        with self._lock:
            entries = self._entries()
            entries.append(entry)
            self._save_entries(entries)
        return entry

    def count(self) -> int:
        return len(self._entries())

    def find_matches(self, image: np.ndarray, min_matches: int = 12) -> Optional[DatasetMatch]:
        image = _fit_image(image)
        query = sift(image, DATASET_SIFT)
        query_points = _result_points(query)
        best: Optional[DatasetMatch] = None
        for entry in self._entries():
            for sample_image, stored_descriptors, stored_points in self._load_samples(entry):
                ratio_matches = _mutual_ratio_matches(query.descriptors, stored_descriptors)
                matches = _geometric_inliers(
                    ratio_matches, query_points, stored_points, image.shape
                )
                candidate = DatasetMatch(
                    name=entry["name"],
                    source_type=entry["source_type"],
                    frame_count=int(entry["frame_count"]),
                    ratio_matches=len(ratio_matches),
                    geometric_inliers=len(matches),
                    accepted=len(matches) > min_matches,
                    sample_image=sample_image,
                    query_points=query_points,
                    sample_points=stored_points,
                    matches=matches,
                )
                if best is None or (
                    candidate.geometric_inliers, candidate.ratio_matches
                ) > (best.geometric_inliers, best.ratio_matches):
                    best = candidate
        return best

    def _load_samples(self, entry: dict):
        image_paths = entry.get("sample_images")
        feature_paths = entry.get("sample_features")
        if image_paths and feature_paths:
            for image_path, feature_path in zip(image_paths, feature_paths):
                rgb = _read_rgb(image_path)
                if rgb is None or not Path(feature_path).is_file():
                    continue
                with np.load(feature_path, allow_pickle=False) as features:
                    descriptors = features["descriptors"].astype(np.float32)
                    points = features["points"].astype(np.float32)
                yield rgb, descriptors, points
            return

        if entry["source_type"] == "image":
            rgb = _read_rgb(entry["source"])
            samples = [] if rgb is None else [rgb]
        else:
            samples = self._read_video_samples(entry["source"])
        if not samples:
            return

        image_paths = []
        feature_paths = []
        for index, rgb in enumerate(samples):
            feature_path = self.features / "{}_legacy_{}.npz".format(entry["id"], index)
            result = sift(rgb, DATASET_SIFT)
            _save_features(feature_path, result)
            image_path = entry["source"] if entry["source_type"] == "image" else None
            if image_path is None:
                image_path = self.images / "{}_legacy_{}.jpg".format(entry["id"], index)
                if not cv2.imwrite(str(image_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError("Could not cache a stored dataset frame.")
            image_paths.append(str(image_path))
            feature_paths.append(str(feature_path))

        entry["sample_images"] = image_paths
        entry["sample_features"] = feature_paths
        with self._lock:
            entries = self._entries()
            for stored_entry in entries:
                if stored_entry["id"] == entry["id"]:
                    stored_entry.update(entry)
                    break
            self._save_entries(entries)
        for rgb, feature_path in zip(samples, feature_paths):
            with np.load(feature_path, allow_pickle=False) as features:
                yield (
                    rgb,
                    features["descriptors"].astype(np.float32),
                    features["points"].astype(np.float32),
                )

    def _read_video_samples(self, source: str) -> List[np.ndarray]:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            capture.release()
            return []
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        indexes = (
            np.linspace(0, max(0, count - 1), num=min(8, count), dtype=int)
            if count > 0 else range(8)
        )
        selected = set(int(value) for value in indexes)
        samples = []
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index in selected:
                samples.append(_fit_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            index += 1
        capture.release()
        return samples


def _result_points(result) -> np.ndarray:
    return np.asarray(
        [[point.image_x, point.image_y] for point in result.keypoints],
        dtype=np.float32,
    ).reshape((-1, 2))


def _save_features(path: Path, result) -> None:
    np.savez_compressed(
        path,
        descriptors=np.asarray(result.descriptors, dtype=np.float32),
        points=_result_points(result),
    )


def _read_rgb(path: str) -> Optional[np.ndarray]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _mutual_ratio_matches(
    query_descriptors: np.ndarray, sample_descriptors: np.ndarray
) -> List[Tuple[int, int]]:
    forward = sift_match(query_descriptors, sample_descriptors, ratio_test=True)
    reverse = sift_match(sample_descriptors, query_descriptors, ratio_test=True)
    reverse_pairs = {(query_index, sample_index) for sample_index, query_index in reverse}
    return [
        (query_index, sample_index)
        for query_index, sample_index in forward
        if (query_index, sample_index) in reverse_pairs
    ]


def _geometric_inliers(
    matches: List[Tuple[int, int]],
    query_points: np.ndarray,
    sample_points: np.ndarray,
    image_shape: Tuple[int, ...],
) -> List[Tuple[int, int]]:
    if len(matches) < 4:
        return []
    query_coordinates = np.asarray(
        [query_points[query_index] for query_index, _ in matches], dtype=np.float32
    )
    sample_coordinates = np.asarray(
        [sample_points[sample_index] for _, sample_index in matches], dtype=np.float32
    )
    reprojection_threshold = max(3.0, 0.005 * max(image_shape[:2]))
    _, inlier_mask = cv2.findHomography(
        query_coordinates,
        sample_coordinates,
        cv2.RANSAC,
        reprojection_threshold,
        maxIters=2000,
        confidence=0.995,
    )
    if inlier_mask is None:
        return []
    return [match for match, is_inlier in zip(matches, inlier_mask.ravel()) if is_inlier]


def _fit_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(
        1.0,
        1200 / float(max(height, width)),
        (1_200_000 / float(height * width)) ** 0.5,
    )
    if scale >= 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
