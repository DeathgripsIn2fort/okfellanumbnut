"""Offline visual localization against GPS-tagged reference images.

The estimate is the GPS tag of the best-matching reference image. It is a
visual place-recognition result, not a pose estimate or flight-control output.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .config import SIFTConfig
from .matching import sift_match
from .pipeline import sift
from .utils import to_gray_float


IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
GPS_INFO_TAG = 34853


@dataclass(frozen=True)
class ReferenceImage:
    name: str
    image: np.ndarray
    latitude: float
    longitude: float


@dataclass(frozen=True)
class LocationEstimate:
    reference_name: str
    latitude: float
    longitude: float
    matches: int
    geometric_inliers: int
    accepted: bool
    processing_seconds: float


def gps_coordinates_from_bytes(data: bytes) -> Optional[Tuple[float, float]]:
    """Read latitude/longitude from standard EXIF GPSInfo tags."""
    try:
        with Image.open(BytesIO(data)) as image:
            exif = image.getexif()
            gps = exif.get_ifd(GPS_INFO_TAG)
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None
    if not gps:
        return None
    try:
        latitude = _dms_to_decimal(gps[2], gps[1])
        longitude = _dms_to_decimal(gps[4], gps[3])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return latitude, longitude


def load_reference_directory(directory: str) -> List[ReferenceImage]:
    """Load readable, geotagged image files from a directory (non-recursively)."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError("Reference image directory does not exist: {}".format(directory))
    references = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        data = path.read_bytes()
        coordinates = gps_coordinates_from_bytes(data)
        if coordinates is None:
            continue
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        references.append(ReferenceImage(path.name, image, *coordinates))
    if not references:
        raise ValueError(
            "No readable EXIF-GPS-tagged reference images found in {}.".format(directory)
        )
    return references


def localize_against_references(
    query_image: np.ndarray,
    references: Iterable[ReferenceImage],
    config: SIFTConfig = SIFTConfig(),
    min_matches: int = 15,
    ratio_threshold: Optional[float] = None,
    map_scale: float = 1.0,
    query_scale: float = 1.0,
) -> Optional[LocationEstimate]:
    """Return the highest-match reference location and whether it meets threshold."""
    if min_matches < 1:
        raise ValueError("min_matches must be positive")
    threshold = config.ratio_threshold if ratio_threshold is None else ratio_threshold
    if not 0 < threshold < 1:
        raise ValueError("ratio_threshold must be between zero and one")
    if not 0 < map_scale <= 1 or not 0 < query_scale <= 1:
        raise ValueError("map_scale and query_scale must be in (0, 1]")
    started = perf_counter()
    query_features = sift(_resize_for_scale(query_image, query_scale), config)
    best: Optional[LocationEstimate] = None
    for reference in references:
        reference_features = sift(_resize_for_scale(reference.image, map_scale), config)
        matches = sift_match(
            query_features.descriptors,
            reference_features.descriptors,
            ratio_test=True,
            ratio_threshold=threshold,
        )
        inliers = _geometric_inliers(query_features, reference_features, matches)
        estimate = LocationEstimate(
            reference_name=reference.name,
            latitude=float(reference.latitude),
            longitude=float(reference.longitude),
            matches=len(matches),
            geometric_inliers=inliers,
            accepted=len(matches) > min_matches,
            processing_seconds=0.0,
        )
        if best is None or estimate.matches > best.matches:
            best = estimate
    if best is not None:
        best = LocationEstimate(
            reference_name=best.reference_name,
            latitude=best.latitude,
            longitude=best.longitude,
            matches=best.matches,
            geometric_inliers=best.geometric_inliers,
            accepted=best.accepted,
            processing_seconds=perf_counter() - started,
        )
    return best


def _geometric_inliers(first, second, matches):
    if len(matches) < 4:
        return 0
    points1 = np.asarray([[first.keypoints[i].image_x, first.keypoints[i].image_y]
                          for i, _ in matches], dtype=np.float32)
    points2 = np.asarray([[second.keypoints[j].image_x, second.keypoints[j].image_y]
                          for _, j in matches], dtype=np.float32)
    _, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 4.0)
    return int(mask.sum()) if mask is not None else 0


def _dms_to_decimal(dms, reference):
    degrees, minutes, seconds = (float(value) for value in dms)
    result = degrees + minutes / 60.0 + seconds / 3600.0
    reference = reference.decode("ascii") if isinstance(reference, bytes) else str(reference)
    if reference.upper() in ("S", "W"):
        result = -result
    elif reference.upper() not in ("N", "E"):
        raise ValueError("Invalid EXIF GPS direction")
    return result


def _resize_for_scale(image, scale):
    if scale == 1.0:
        return to_gray_float(image)
    height, width = image.shape[:2]
    resized = cv2.resize(
        image, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return to_gray_float(resized)
