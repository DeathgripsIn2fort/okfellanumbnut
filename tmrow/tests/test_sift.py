import cv2
import numpy as np
from io import BytesIO
from PIL import Image

from sift_project.config import SIFTConfig
from sift_project.cache import load_sift_cache, save_sift_cache
from sift_project.descriptor import sift_descriptor
from sift_project.geolocation import (
    LocationEstimate,
    ReferenceImage,
    gps_coordinates_from_bytes,
    localize_against_references,
)
from sift_project.keypoints import Keypoint, sift_keypoints
from sift_project.matching import sift_match
from sift_project.pipeline import sift
from sift_project.pyramid import ScaleSpace, sift_pyramid
from sift_project.stitching import stitch_pair
from sift_project.web import app as web_app
from sift_project.dataset import (
    VisualDataset,
    _geometric_inliers,
    _mutual_ratio_matches,
)


def test_pyramid_has_expected_levels():
    image = np.zeros((96, 96), dtype=np.float32)
    pyramid = sift_pyramid(image, SIFTConfig(octaves=2))
    assert [len(levels) for levels in pyramid.gaussian] == [5, 5]
    assert [len(levels) for levels in pyramid.dog] == [4, 4]
    assert pyramid.gaussian[1][0].shape[0] == pyramid.gaussian[0][0].shape[0] // 2


def test_extrema_detector_finds_synthetic_scale_space_blob():
    yy, xx = np.mgrid[:33, :33]
    blob = np.exp(-((xx - 16) ** 2 + (yy - 16) ** 2) / 18.0).astype(np.float32)
    dog = [np.zeros_like(blob), blob, np.zeros_like(blob)]
    gaussian = [blob] * 4
    pyramid = ScaleSpace([gaussian], [dog], [[1.6] * 4], [1.0], False)
    keypoints, stages = sift_keypoints(
        pyramid, SIFTConfig(octaves=1, intervals=1, double_image=False,
                            contrast_threshold=0.03)
    )
    assert stages.raw_extrema >= 1
    assert stages.after_contrast >= 1
    assert stages.after_edge >= 1
    assert any(np.hypot(point.x - 16, point.y - 16) < 0.5 for point in keypoints)


def _descriptor(image, angle):
    pyramid = ScaleSpace([[image] * 5], [[]], [[1.6] * 5], [1.0], False)
    point = Keypoint(50.0, 50.0, 0, 1, 2.0, 2.0, 1.0, 1.0, angle)
    config = SIFTConfig(octaves=1, double_image=False)
    return sift_descriptor(pyramid, [point], config)[0]


def test_descriptor_is_invariant_to_ninety_degree_rotation():
    rng = np.random.default_rng(42)
    image = cv2.GaussianBlur(rng.random((101, 101)).astype(np.float32), (0, 0), 1.2)
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    first = _descriptor(image, 0.0)
    second = _descriptor(rotated, np.pi / 2.0)
    assert np.dot(first, second) > 0.85


def test_descriptor_is_robust_to_brightness_and_contrast_change():
    rng = np.random.default_rng(7)
    image = cv2.GaussianBlur(rng.random((101, 101)).astype(np.float32), (0, 0), 1.0)
    changed = np.clip(image * 1.4 + 0.15, 0, 1)
    first = _descriptor(image, 0.0)
    second = _descriptor(changed, 0.0)
    assert np.dot(first, second) > 0.9


def test_ratio_matcher_filters_ambiguous_neighbors():
    desc1 = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    desc2 = np.asarray([[0.0, 0.0], [0.01, 0.0], [1.0, 1.0]], dtype=np.float32)
    assert len(sift_match(desc1, desc2, ratio_test=False)) == 2
    assert (1, 2) in sift_match(desc1, desc2, ratio_test=True, ratio_threshold=0.8)


def test_dataset_matching_requires_reciprocal_ratio_matches():
    query = np.asarray([[0.0, 0.0], [0.1, 0.0]], dtype=np.float32)
    sample = np.asarray([[0.09, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert _mutual_ratio_matches(query, sample) == [(1, 0)]


def test_dataset_matching_keeps_geometric_inliers_and_rejects_random_pairs():
    rng = np.random.default_rng(23)
    query_points = rng.uniform(0, 400, size=(30, 2)).astype(np.float32)
    sample_points = query_points * np.asarray([1.1, 0.9], dtype=np.float32) + [8, 4]
    sample_points[20:] = rng.uniform(0, 400, size=(10, 2))
    matches = [(index, index) for index in range(len(query_points))]

    inliers = _geometric_inliers(matches, query_points, sample_points, (400, 400, 3))
    assert len(inliers) >= 19

    unrelated_points = rng.uniform(0, 400, size=(30, 2)).astype(np.float32)
    random_inliers = _geometric_inliers(
        matches, query_points, unrelated_points, (400, 400, 3)
    )
    assert len(random_inliers) < 13


def test_full_pipeline_returns_128_dimensional_descriptors():
    yy, xx = np.mgrid[:128, :128]
    image = (0.5 + 0.25 * np.sin(xx * 0.19) * np.cos(yy * 0.15)).astype(np.float32)
    result = sift(image, SIFTConfig(octaves=2))
    assert result.descriptors.shape == (len(result.keypoints), 128)
    assert np.isfinite(result.descriptors).all()


def test_cache_round_trip_preserves_keypoints_and_descriptors(tmp_path):
    image = np.zeros((48, 48), dtype=np.float32)
    result = sift(image, SIFTConfig(octaves=1))
    path = tmp_path / "features.npz"
    save_sift_cache(str(path), result.keypoints, result.descriptors)
    keypoints, descriptors = load_sift_cache(str(path))
    assert len(keypoints) == len(result.keypoints)
    assert np.array_equal(descriptors, result.descriptors)


def test_stitching_identical_images_preserves_canvas_size():
    rng = np.random.default_rng(12)
    image = cv2.GaussianBlur(rng.random((160, 200, 3)).astype(np.float32), (0, 0), 0.8)
    image = np.clip(image * 255, 0, 255).astype(np.uint8)
    panorama, inliers, matches = stitch_pair(image, image, SIFTConfig(octaves=2))
    assert panorama.shape[:2] == image.shape[:2]
    assert len(inliers) == len(matches)
    assert inliers.sum() >= 4


def test_upload_page_accepts_an_image_and_returns_detection_result():
    yy, xx = np.mgrid[:96, :96]
    image = np.uint8(127 + 100 * np.sin(xx * 0.21) * np.cos(yy * 0.17))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    web_app.config.update(TESTING=True)
    response = web_app.test_client().post(
        "/",
        data={
            "operation": "detect",
            "image1": (BytesIO(encoded.tobytes()), "test.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"SIFT detection complete" in response.data
    assert b"data:image/png;base64" in response.data


def test_upload_page_accepts_a_live_camera_frame():
    yy, xx = np.mgrid[:64, :64]
    image = np.uint8(127 + 100 * np.sin(xx * 0.23) * np.cos(yy * 0.19))
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    web_app.config.update(TESTING=True)
    response = web_app.test_client().post(
        "/",
        data={
            "operation": "camera",
            "image1": (BytesIO(encoded.tobytes()), "live-camera-frame.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"SIFT detection complete" in response.data
    assert b"data:image/png;base64" in response.data


def test_persistent_dataset_captures_and_matches_identical_image(tmp_path):
    yy, xx = np.mgrid[:128, :128]
    image = np.uint8(
        127 + 80 * np.sin(xx * 0.19) * np.cos(yy * 0.16)
    )
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    dataset = VisualDataset(str(tmp_path / "dataset"))
    entry = dataset.capture_image("sample.png", rgb)
    best = dataset.find_matches(rgb, min_matches=12)
    assert entry["source_type"] == "image"
    assert dataset.count() == 1
    assert best is not None
    assert best.name == "sample.png"
    assert best.ratio_matches > 12
    assert best.geometric_inliers > 12
    assert best.accepted
    assert best.sample_image.shape == rgb.shape
    assert best.query_points.shape[1] == 2
    assert best.sample_points.shape[1] == 2
    assert best.matches


def test_video_dataset_keeps_a_matchable_reference_frame(tmp_path):
    yy, xx = np.mgrid[:128, :128]
    gray = np.uint8(127 + 80 * np.sin(xx * 0.19) * np.cos(yy * 0.16))
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    video_path = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (128, 128)
    )
    assert writer.isOpened()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for _ in range(3):
        writer.write(bgr)
    writer.release()

    dataset = VisualDataset(str(tmp_path / "dataset"))
    entry = dataset.capture_video("sample.avi", video_path.read_bytes(), ".avi")
    best = dataset.find_matches(rgb)
    assert entry["source_type"] == "video"
    assert len(entry["sample_images"]) == 3
    assert best is not None
    assert best.name == "sample.avi"
    assert best.sample_image.shape[:2] == (128, 128)
    assert best.matches


def test_upload_page_lists_dataset_add_operation():
    web_app.config.update(TESTING=True)
    response = web_app.test_client().get("/")
    assert response.status_code == 200
    assert b"Add an image or video to the dataset" in response.data
    assert b"Check a new image against the dataset" in response.data
    assert b"Check a live camera frame against the dataset" in response.data
    assert b"Save a live camera frame to the dataset" in response.data
    assert b"camera-matches-image" in response.data


def test_upload_page_saves_live_camera_frame_to_dataset(tmp_path, monkeypatch):
    yy, xx = np.mgrid[:96, :96]
    image = np.uint8(127 + 90 * np.sin(xx * 0.21) * np.cos(yy * 0.18))
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    dataset = VisualDataset(str(tmp_path / "dataset"))
    monkeypatch.setattr("sift_project.web.VISUAL_DATASET", dataset)
    web_app.config.update(TESTING=True)
    response = web_app.test_client().post(
        "/",
        data={
            "operation": "camera-add",
            "image1": (BytesIO(encoded.tobytes()), "live-camera-frame.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"Live camera frame added to the dataset." in response.data
    assert dataset.count() == 1


def test_live_camera_match_endpoint_returns_best_dataset_sample(monkeypatch):
    yy, xx = np.mgrid[:64, :64]
    image = np.uint8(127 + 80 * np.sin(xx * 0.21) * np.cos(yy * 0.18))
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok

    class DatasetStub:
        def find_matches(self, frame, min_matches):
            assert frame.shape[:2] == (64, 64)
            assert min_matches == 12
            return type("Match", (), {
                "name": "stored.png",
                "ratio_matches": 18,
                "geometric_inliers": 15,
                "accepted": True,
                "sample_image": np.repeat(image[:, :, None], 3, axis=2),
                "query_points": np.asarray([[10.0, 10.0]], dtype=np.float32),
                "sample_points": np.asarray([[12.0, 12.0]], dtype=np.float32),
                "matches": [(0, 0)],
            })()

    monkeypatch.setattr("sift_project.web.VISUAL_DATASET", DatasetStub())
    web_app.config.update(TESTING=True)
    response = web_app.test_client().post(
        "/dataset/match-frame",
        data={"frame": (BytesIO(encoded.tobytes()), "camera.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    result = response.get_json()
    assert result["sample"] == "stored.png"
    assert result["matches"] == 18
    assert result["inliers"] == 15
    assert result["accepted"] is True
    assert result["sample_image"]
    assert result["matches_image"]


def test_dataset_image_matching_renders_sift_match_visualization(tmp_path, monkeypatch):
    yy, xx = np.mgrid[:96, :96]
    image = np.uint8(127 + 90 * np.sin(xx * 0.21) * np.cos(yy * 0.18))
    rgb = np.repeat(image[:, :, None], 3, axis=2)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    dataset = VisualDataset(str(tmp_path / "dataset"))
    dataset.capture_image("sample.png", rgb)
    monkeypatch.setattr("sift_project.web.VISUAL_DATASET", dataset)
    web_app.config.update(TESTING=True)
    response = web_app.test_client().post(
        "/",
        data={
            "operation": "dataset-match",
            "image1": (BytesIO(encoded.tobytes()), "query.png"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"data:image/png;base64" in response.data
    assert b"Best dataset sample: sample.png" in response.data


def test_gps_exif_parser_converts_southern_and_western_directions():
    image = Image.new("RGB", (16, 16), "white")
    exif = Image.Exif()
    exif[34853] = {
        1: "S",
        2: (1.0, 30.0, 0.0),
        3: "W",
        4: (120.0, 15.0, 0.0),
    }
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    coordinates = gps_coordinates_from_bytes(buffer.getvalue())
    assert coordinates == (-1.5, -120.25)


def test_upload_page_runs_geotagged_reference_localization(monkeypatch):
    rng = np.random.default_rng(42)
    gray = cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 0.8)
    image = np.repeat((gray * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    ok, query_bytes = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    reference = Image.fromarray(image)
    exif = Image.Exif()
    exif[34853] = {
        1: "N",
        2: (21.0, 0.0, 0.0),
        3: "E",
        4: (105.0, 0.0, 0.0),
    }
    reference_bytes = BytesIO()
    reference.save(reference_bytes, format="JPEG", quality=96, exif=exif)
    monkeypatch.setattr(
        "sift_project.web.localize_against_references",
        lambda *args, **kwargs: LocationEstimate(
            "reference.jpg", 21.0, 105.0, 20, 18, True, 0.1
        ),
    )
    web_app.config.update(TESTING=True)
    response = web_app.test_client().post(
        "/",
        data={
            "operation": "localize",
            "map_scale": "1.0",
            "query_scale": "1.0",
            "image1": (BytesIO(query_bytes.tobytes()), "query.png"),
            "references": (BytesIO(reference_bytes.getvalue()), "reference.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert b"Location candidate accepted" in response.data
    assert b"21.0000000, 105.0000000" in response.data


def test_visual_localizer_matches_reference_above_configured_threshold():
    rng = np.random.default_rng(42)
    gray = cv2.GaussianBlur(rng.random((96, 96)).astype(np.float32), (0, 0), 0.8)
    image = np.repeat((gray * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    estimate = localize_against_references(
        image, [ReferenceImage("same.jpg", image, 21.0, 105.0)],
        SIFTConfig(octaves=1), min_matches=15,
    )
    assert estimate is not None
    assert estimate.accepted
    assert estimate.matches > 15
    assert estimate.geometric_inliers >= 4
    assert estimate.processing_seconds >= 0

