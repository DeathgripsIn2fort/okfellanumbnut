"""Local browser interface for uploading images and video sequences."""

import argparse
import base64
import tempfile
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from scipy.spatial.distance import cdist
from werkzeug.utils import secure_filename

from . import SIFTConfig, sift
from .geolocation import ReferenceImage, gps_coordinates_from_bytes, localize_against_references
from .harris import harris_corners
from .klt import klt_track
from .matching import sift_match
from .stitching import stitch_pair
from .trackers import sift_track
from .utils import draw_keypoints, draw_matches, to_gray_float
from .dataset import VisualDataset


MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_PROCESSING_PIXELS = 1_200_000
MAX_PROCESSING_DIMENSION = 1200
MAX_VIDEO_FRAMES = 60
MAX_TRACKING_FRAMES = 30
MAX_VIDEO_FRAME_PIXELS = 2_000_000
MAX_REFERENCES = 20
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DATASET_ROOT = Path(__file__).resolve().parents[2] / "data" / "dataset"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
INTERACTIVE_SIFT = SIFTConfig(octaves=2, intervals=2, double_image=False)
VISUAL_DATASET = VisualDataset(str(DATASET_ROOT))

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SIFT Image Lab</title>
  <style>
    body { font: 16px system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #202b3c; }
    h1 { margin-bottom: .25rem; } .hint { color: #526174; margin-top: 0; }
    form, .result { border: 1px solid #d5deea; border-radius: 12px; padding: 1.25rem; margin: 1rem 0; }
    label { display: block; font-weight: 650; margin: 1rem 0 .35rem; }
    input, select, button { font: inherit; } input[type=file], select { display: block; width: 100%; padding: .6rem; border: 1px solid #9eacbd; border-radius: 6px; }
    button { margin-top: 1.25rem; padding: .7rem 1.2rem; background: #1769aa; color: white; border: 0; border-radius: 6px; cursor: pointer; }
    button:disabled { background: #7f91a5; cursor: wait; }
    #busy { display: none; position: fixed; inset: 0; z-index: 10; background: rgba(245,248,252,.92); align-items: center; justify-content: center; text-align: center; }
    #busy strong { display: block; font-size: 1.25rem; margin-bottom: .5rem; }
    .spinner { width: 42px; height: 42px; margin: 0 auto 1rem; border: 5px solid #ccd6e2; border-top-color: #1769aa; border-radius: 50%; animation: spin .8s linear infinite; }
    @keyframes spin { to { transform: rotate(360deg); } }
    img { display: block; max-width: 100%; height: auto; margin: 1rem auto; }
    #camera-preview { width: 100%; max-height: 420px; object-fit: contain; background: #101820; border-radius: 8px; transform: scaleX(-1); }
    .camera-actions { display: flex; gap: .75rem; align-items: center; }
    .camera-actions button { margin-top: 1rem; }
    #camera-status { color: #526174; }
    #camera-canvas { display: none; }
    #camera-result figure { margin: 1rem 0; }
    #camera-result figcaption { font-weight: 650; margin-bottom: .35rem; }
    #camera-result img { margin: 0; }
    .error { color: #a4262c; font-weight: 650; } .metrics { white-space: pre-wrap; background: #f3f6fa; padding: .8rem; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <h1>SIFT Image Lab</h1>
  <p class="hint">Upload your own image(s) or a short video. Processing runs locally in this workspace.</p>
  <div id="busy" role="status" aria-live="polite">
    <div><div class="spinner"></div><strong id="busy-title">Running experiment...</strong><span id="busy-detail">Large images and videos may take a moment.</span></div>
  </div>
  <form id="experiment-form" method="post" enctype="multipart/form-data">
    <label for="operation">Experiment</label>
    <select name="operation" id="operation">
      <option value="detect">Detect SIFT keypoints (one image)</option>
      <option value="scale">Scale invariance: Harris vs SIFT (one image)</option>
      <option value="match">Match two images with SIFT</option>
      <option value="panorama">Stitch two overlapping photos</option>
      <option value="localize">Locate query image in geotagged references</option>
      <option value="track">Track points through a video</option>
      <option value="camera">Live camera: capture and detect SIFT keypoints</option>
      <option value="dataset-add">Add an image or video to the dataset</option>
      <option value="dataset-match">Check a new image against the dataset</option>
      <option value="camera-match">Check a live camera frame against the dataset</option>
      <option value="camera-add">Save a live camera frame to the dataset</option>
    </select>
    <div id="dataset-row" class="hidden">
      <label for="dataset-source">Image or video dataset sample</label>
      <input type="file" id="dataset-source" name="dataset_source" accept="image/*,video/*,.mkv">
      <p class="hint">Images are saved with extracted features. Videos are sampled into up to eight frames and every sampled frame is indexed.</p>
    </div>
    <div id="camera-row" class="hidden">
      <label for="camera-preview">Camera preview</label>
      <video id="camera-preview" autoplay playsinline muted></video>
      <canvas id="camera-canvas"></canvas>
      <div class="camera-actions">
        <button type="button" id="start-camera">Start camera</button>
        <button type="button" id="stop-camera" disabled>Stop camera</button>
        <span id="camera-status" aria-live="polite">Camera is stopped.</span>
      </div>
      <div id="camera-result" class="hidden" aria-live="polite">
        <p id="camera-result-text" class="metrics"></p>
        <figure id="camera-sample-figure" class="hidden">
          <figcaption>Closest image from the dataset</figcaption>
          <img id="camera-sample-image" alt="Closest matching image stored in the dataset">
        </figure>
        <figure id="camera-matches-figure" class="hidden">
          <figcaption>SIFT keypoint matches (live frame | dataset image)</figcaption>
          <img id="camera-matches-image" alt="SIFT keypoint correspondences between the live frame and dataset image">
        </figure>
      </div>
      <p class="hint">Live matching runs while the camera is on. Frames are compared locally and are not saved to the dataset.</p>
    </div>
    <div id="image1-row">
      <label id="image1-label" for="image1">Image</label>
      <input type="file" id="image1" name="image1" accept="image/*">
    </div>
    <div id="image2-row">
      <label id="image2-label" for="image2">Second image</label>
      <input type="file" id="image2" name="image2" accept="image/*">
    </div>
    <div id="references-row" class="hidden">
      <label for="references">Geotagged reference images (select multiple)</label>
      <input type="file" id="references" name="references" accept="image/*" multiple>
      <p class="hint">Reference photos must contain EXIF GPS latitude/longitude tags.</p>
      <label for="map-scale">Reference/map scale (0.01–1.00)</label>
      <input type="number" id="map-scale" name="map_scale" min="0.01" max="1" step="0.01" value="0.10">
      <label for="query-scale">Query/video-frame scale (0.01–1.00)</label>
      <input type="number" id="query-scale" name="query_scale" min="0.01" max="1" step="0.01" value="0.25">
    </div>
    <div id="video-row" class="hidden">
      <label for="video">Video sequence (first {{ max_frames }} decoded frames; tracking uses first 30)</label>
      <input type="file" id="video" name="video" accept="video/*,.mkv">
      <label for="tracker">Tracker</label>
      <select id="tracker" name="tracker">
        <option value="klt">KLT</option>
        <option value="sift">SIFT descriptor matching</option>
      </select>
    </div>
    <button type="submit">Run experiment</button>
  </form>
  {% if message %}
    <section class="result">
      <h2>Result</h2>
      <p class="{{ 'error' if error else '' }}">{{ message }}</p>
      {% if metrics %}<div class="metrics">{{ metrics }}</div>{% endif %}
      {% if result_image %}<img alt="Experiment result visualization" src="data:image/png;base64,{{ result_image }}">{% endif %}
    </section>
  {% endif %}
  <script>
    const operation = document.getElementById('operation');
    const form = document.getElementById('experiment-form');
    const first = document.getElementById('image1-row');
    const second = document.getElementById('image2-row');
    const references = document.getElementById('references-row');
    const video = document.getElementById('video-row');
    const camera = document.getElementById('camera-row');
    const dataset = document.getElementById('dataset-row');
    const cameraPreview = document.getElementById('camera-preview');
    const cameraCanvas = document.getElementById('camera-canvas');
    const startCamera = document.getElementById('start-camera');
    const stopCamera = document.getElementById('stop-camera');
    const cameraStatus = document.getElementById('camera-status');
    const cameraResult = document.getElementById('camera-result');
    const cameraResultText = document.getElementById('camera-result-text');
    const cameraSampleFigure = document.getElementById('camera-sample-figure');
    const cameraSampleImage = document.getElementById('camera-sample-image');
    const cameraMatchesFigure = document.getElementById('camera-matches-figure');
    const cameraMatchesImage = document.getElementById('camera-matches-image');
    const runButton = form.querySelector('button[type=submit]');
    let cameraStream = null;
    let cameraCapturePending = false;
    let liveMatching = false;
    const firstInput = document.getElementById('image1');
    const secondInput = document.getElementById('image2');
    const videoInput = document.getElementById('video');
    const referencesInput = document.getElementById('references');
    const datasetInput = document.getElementById('dataset-source');
    const busy = document.getElementById('busy');
    form.addEventListener('submit', (event) => {
      if (['camera', 'camera-match', 'camera-add'].includes(operation.value) && !cameraCapturePending) {
        return;
      }
      if (!form.checkValidity()) return;
      busy.style.display = 'flex';
      busy.querySelector('#busy-title').textContent =
        operation.value === 'track' ? 'Tracking video...' :
        operation.value === 'localize' ? 'Matching geotagged references...' :
        operation.value === 'camera' ? 'Detecting from live camera frame...' :
        operation.value === 'camera-match' ? 'Checking live frame against the dataset...' :
        operation.value === 'camera-add' ? 'Saving live camera frame to the dataset...' :
        'Running SIFT experiment...';
      busy.querySelector('#busy-detail').textContent =
        'Uploads are downscaled for local interactive processing. Please keep this tab open.';
      form.querySelector('button[type=submit]').disabled = true;
    });
    function updateFields() {
      const mode = operation.value;
      const isVideo = mode === 'track';
      const isCamera = mode === 'camera' || mode === 'camera-match' || mode === 'camera-add';
      const isDatasetAdd = mode === 'dataset-add';
      const isDatasetMatch = mode === 'dataset-match';
      const needsSecond = mode === 'match' || mode === 'panorama';
      const needsReferences = mode === 'localize';
      first.classList.toggle('hidden', isVideo || isCamera || isDatasetAdd);
      camera.classList.toggle('hidden', !isCamera);
      dataset.classList.toggle('hidden', !isDatasetAdd);
      second.classList.toggle('hidden', !needsSecond);
      references.classList.toggle('hidden', !needsReferences);
      video.classList.toggle('hidden', !isVideo);
      firstInput.required = !isVideo && !isCamera && !isDatasetAdd;
      secondInput.required = needsSecond;
      referencesInput.required = needsReferences;
      videoInput.required = isVideo;
      datasetInput.required = isDatasetAdd;
      runButton.classList.toggle('hidden', mode === 'camera-match');
      document.getElementById('image1-label').textContent =
        mode === 'localize' ? 'Current/query image' :
        mode === 'match' ? 'First image' : mode === 'panorama' ? 'First overlapping photo' : 'Image';
      document.getElementById('image2-label').textContent =
        mode === 'panorama' ? 'Second overlapping photo' : 'Second image';
    }
    operation.addEventListener('change', updateFields);
    startCamera.addEventListener('click', async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        cameraStatus.textContent = 'Live camera is not supported by this browser.';
        return;
      }
      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false
        });
        cameraPreview.srcObject = cameraStream;
        await cameraPreview.play();
        startCamera.disabled = true;
        stopCamera.disabled = false;
        cameraStatus.textContent = operation.value === 'camera-match'
          ? 'Camera live. Comparing frames with the dataset...'
          : 'Camera live. Capture a frame to run SIFT.';
        if (operation.value === 'camera-match') {
          liveMatching = true;
          compareLiveFrame();
        }
      } catch (error) {
        cameraStatus.textContent = 'Could not start camera: ' + error.message;
      }
    });
    stopCamera.addEventListener('click', () => {
      liveMatching = false;
      if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
      }
      cameraPreview.srcObject = null;
      startCamera.disabled = false;
      stopCamera.disabled = true;
      cameraStatus.textContent = 'Camera is stopped.';
    });
    operation.addEventListener('change', () => {
      if (!['camera', 'camera-match', 'camera-add'].includes(operation.value) && cameraStream) {
        stopCamera.click();
      }
    });
    form.addEventListener('submit', (event) => {
      if (!['camera', 'camera-match', 'camera-add'].includes(operation.value) || cameraCapturePending) return;
      event.preventDefault();
      if (!cameraStream || cameraPreview.readyState < 2) {
        cameraStatus.textContent = 'Start the camera and wait for its preview before capture.';
        return;
      }
      const width = cameraPreview.videoWidth;
      const height = cameraPreview.videoHeight;
      if (!width || !height) {
        cameraStatus.textContent = 'The camera frame is not ready yet.';
        return;
      }
      cameraCanvas.width = width;
      cameraCanvas.height = height;
      cameraCanvas.getContext('2d').drawImage(cameraPreview, 0, 0, width, height);
      cameraCanvas.toBlob((blob) => {
        if (!blob) {
          cameraStatus.textContent = 'Could not capture a camera frame.';
          return;
        }
        const file = new File([blob], 'live-camera-frame.jpg', { type: 'image/jpeg' });
        const transfer = new DataTransfer();
        transfer.items.add(file);
        firstInput.files = transfer.files;
        cameraCapturePending = true;
        busy.style.display = 'flex';
        busy.querySelector('#busy-title').textContent =
          operation.value === 'camera-match'
            ? 'Checking live frame against the dataset...'
            : operation.value === 'camera-add'
              ? 'Saving live camera frame to the dataset...'
            : 'Detecting from live camera frame...';
        busy.querySelector('#busy-detail').textContent = 'Processing the captured frame locally.';
        form.querySelector('button[type=submit]').disabled = true;
        if (operation.value === 'camera-add') {
          form.querySelector('button[type=submit]').disabled = false;
          const formData = new FormData(form);
          formData.set('image1', file, file.name);
          fetch('/', { method: 'POST', body: formData })
            .then(response => response.text())
            .then(html => { document.open(); document.write(html); document.close(); })
            .catch(error => {
              cameraCapturePending = false;
              busy.style.display = 'none';
              cameraStatus.textContent = 'Could not save camera frame: ' + error.message;
            });
          return;
        }
        form.submit();
      }, 'image/jpeg', 0.92);
    });
    async function compareLiveFrame() {
      if (!liveMatching || !cameraStream) return;
      if (cameraPreview.readyState < 2) {
        window.setTimeout(compareLiveFrame, 150);
        return;
      }
      const maxDimension = 720;
      const scale = Math.min(1, maxDimension / Math.max(
        cameraPreview.videoWidth, cameraPreview.videoHeight
      ));
      cameraCanvas.width = Math.max(1, Math.round(cameraPreview.videoWidth * scale));
      cameraCanvas.height = Math.max(1, Math.round(cameraPreview.videoHeight * scale));
      cameraCanvas.getContext('2d').drawImage(
        cameraPreview, 0, 0, cameraCanvas.width, cameraCanvas.height
      );
      const blob = await new Promise(resolve =>
        cameraCanvas.toBlob(resolve, 'image/jpeg', 0.8)
      );
      if (!blob || !liveMatching) return;
      const body = new FormData();
      body.append('frame', blob, 'live-camera-frame.jpg');
      try {
        const response = await fetch('/dataset/match-frame', { method: 'POST', body });
        const result = await response.json();
        if (!liveMatching) return;
        if (!response.ok) throw new Error(result.error || 'Frame comparison failed.');
        cameraResult.classList.remove('hidden');
        if (!result.sample) {
          cameraResultText.textContent = 'Dataset is empty. Add an image or video to start matching.';
          cameraSampleFigure.classList.add('hidden');
          cameraMatchesFigure.classList.add('hidden');
        } else {
          cameraResultText.textContent = result.accepted
            ? 'MATCH: ' + result.sample + ' (' + result.inliers +
              ' geometric inliers from ' + result.matches + ' ratio matches)'
            : 'No match. Closest: ' + result.sample + ' (' + result.inliers +
              ' geometric inliers from ' + result.matches + ' ratio matches)';
          cameraSampleImage.src = 'data:image/png;base64,' + result.sample_image;
          cameraMatchesImage.src = 'data:image/png;base64,' + result.matches_image;
          cameraSampleFigure.classList.remove('hidden');
          cameraMatchesFigure.classList.remove('hidden');
        }
      } catch (error) {
        if (liveMatching) cameraStatus.textContent = 'Live comparison failed: ' + error.message;
      }
      if (liveMatching) window.setTimeout(compareLiveFrame, 500);
    }
    updateFields();
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return _render()
    try:
        operation = request.form.get("operation", "")
        if operation in ("dataset-add", "camera-add"):
            if operation == "camera-add":
                image = _read_uploaded_image("image1")
                entry = VISUAL_DATASET.capture_image("live-camera-frame.jpg", image)
                return _render(
                    "Live camera frame added to the dataset.",
                    "Name: {}\nType: {}\nDataset size: {}".format(
                        entry["name"], entry["source_type"], VISUAL_DATASET.count()),
                )
            upload = request.files.get("dataset_source")
            if upload is None or not upload.filename:
                raise ValueError("Choose an image or video for the dataset.")
            data = upload.read()
            extension = Path(secure_filename(upload.filename)).suffix.lower()
            if extension in ALLOWED_VIDEO_EXTENSIONS:
                entry = VISUAL_DATASET.capture_video(upload.filename, data, extension)
            else:
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("{} is not a readable image or supported video.".format(
                        secure_filename(upload.filename)))
                if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
                    raise ValueError("Image is too large; maximum supported size is 25 megapixels.")
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                entry = VISUAL_DATASET.capture_image(upload.filename, _fit_processing_image(rgb))
            return _render(
                "Dataset sample added.",
                "Name: {}\nType: {}\nCaptured frames: {}\nDataset size: {}".format(
                    entry["name"], entry["source_type"], entry["frame_count"], VISUAL_DATASET.count()),
            )
        if operation in ("dataset-match", "camera-match"):
            image = _read_uploaded_image("image1")
            best = VISUAL_DATASET.find_matches(image, min_matches=12)
            if best is None:
                return _render(
                    "Dataset is empty.",
                    "Add an image or video to the dataset before running a comparison.",
                    error=True,
                ), 400
            if best.accepted:
                message = "A match was found in the dataset."
            else:
                message = "No matching dataset sample was found."
            visualization = draw_matches(
                image, best.sample_image, best.query_points, best.sample_points, best.matches
            )
            return _render(
                message,
                "Best dataset sample: {}\nSource type: {}\nCaptured frames: {}\n"
                "Reciprocal ratio-test matches: {}\nGeometric inliers: {}\n"
                "Match threshold: more than 12 geometric inliers".format(
                    best.name, best.source_type, best.frame_count, best.ratio_matches,
                    best.geometric_inliers),
                _png_base64(visualization),
            )
        if operation in ("detect", "camera"):
            image = _read_uploaded_image("image1")
            result = sift(image, INTERACTIVE_SIFT)
            visualization = draw_keypoints(image, result.keypoints)
            stages = result.stages
            metrics = (
                "Raw DoG extrema: {}\nAfter contrast rejection: {}\n"
                "After edge rejection: {}\nOriented keypoints: {}\nDescriptors: {} x {}"
            ).format(stages.raw_extrema, stages.after_contrast, stages.after_edge,
                     len(result.keypoints), *result.descriptors.shape)
            return _render("SIFT detection complete.", metrics, _png_base64(visualization))
        if operation == "scale":
            image = _read_uploaded_image("image1")
            gray = to_gray_float(image)
            small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            harris1, _ = harris_corners(gray)
            harris2, _ = harris_corners(small)
            sift1, sift2 = sift(gray, INTERACTIVE_SIFT), sift(small, INTERACTIVE_SIFT)
            points1 = np.asarray([[kp.image_x, kp.image_y] for kp in sift1.keypoints])
            points2 = np.asarray([[kp.image_x * 4, kp.image_y * 4] for kp in sift2.keypoints])
            harris_distance = _symmetric_nearest(harris1, harris2 * 4.0)
            sift_distance = _symmetric_nearest(points1, points2)
            return _render(
                "Scale repeatability comparison complete.",
                "Symmetric mean nearest-neighbor distance (original-image pixels)\n"
                "Harris: {:.3f} ({} vs {} points)\nSIFT: {:.3f} ({} vs {} points)".format(
                    harris_distance, len(harris1), len(harris2),
                    sift_distance, len(points1), len(points2)),
            )
        if operation == "localize":
            query = _read_uploaded_image("image1")
            references = _read_uploaded_references()
            map_scale = float(request.form.get("map_scale", "0.10"))
            query_scale = float(request.form.get("query_scale", "0.25"))
            estimate = localize_against_references(
                query, references, min_matches=15,
                map_scale=map_scale, query_scale=query_scale,
                config=INTERACTIVE_SIFT,
            )
            if estimate is None:
                raise ValueError("No readable geotagged reference images were uploaded.")
            if estimate.accepted:
                message = "Location candidate accepted (more than 15 ratio-test matches)."
                location = "Estimated reference GPS: {:.7f}, {:.7f}".format(
                    estimate.latitude, estimate.longitude)
            else:
                message = "No location accepted: the best reference did not reach 15 matches."
                location = "No coordinates reported."
            metrics = (
                "{}\nBest reference: {}\nRatio-test matches: {}\n"
                "Geometric inliers: {}\nMap/query scales: {:.0%}/{:.0%}\n"
                "Processing time: {:.2f}s"
            ).format(location, estimate.reference_name, estimate.matches,
                     estimate.geometric_inliers, map_scale, query_scale,
                     estimate.processing_seconds)
            return _render(message, metrics)
        if operation in ("match", "panorama"):
            image1 = _read_uploaded_image("image1")
            image2 = _read_uploaded_image("image2")
            if operation == "match":
                first, second = (sift(to_gray_float(image1), INTERACTIVE_SIFT),
                                 sift(to_gray_float(image2), INTERACTIVE_SIFT))
                matches = sift_match(first.descriptors, second.descriptors, ratio_test=True)
                points1 = np.asarray([[kp.image_x, kp.image_y] for kp in first.keypoints])
                points2 = np.asarray([[kp.image_x, kp.image_y] for kp in second.keypoints])
                visualization = draw_matches(image1, image2, points1, points2, matches)
                metrics = "SIFT keypoints: {} / {}\nRatio-test matches: {}".format(
                    len(first.keypoints), len(second.keypoints), len(matches))
                return _render("SIFT matching complete.", metrics, _png_base64(visualization))
            panorama, inliers, matches = stitch_pair(image1, image2, INTERACTIVE_SIFT)
            metrics = "SIFT matches: {}\nRANSAC inliers: {} ({:.1%})".format(
                len(matches), int(inliers.sum()), float(inliers.mean()) if len(inliers) else 0.0)
            return _render("Panorama stitching complete.", metrics, _png_base64(panorama))
        if operation == "track":
            frames = _read_uploaded_video()
            frames = [_fit_processing_image(frame) for frame in frames[:MAX_TRACKING_FRAMES]]
            tracker = request.form.get("tracker", "klt")
            result = (klt_track(frames, max_corners=250, window_size=15)
                      if tracker == "klt"
                      else sift_track(frames, INTERACTIVE_SIFT))
            visualization = _draw_tracks(frames[0], result.points, result.starts)
            metrics = "Decoded frames: {}\nTracker: {}\nStarting tracks: {}\nTracks reaching final frame: {}".format(
                len(frames), tracker.upper(), len(result.starts), result.surviving_tracks)
            return _render("Video tracking complete.", metrics, _png_base64(visualization))
        raise ValueError("Select one of the listed experiments.")
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        return _render(str(error), error=True), 400


@app.route("/dataset/match-frame", methods=["POST"])
def match_live_frame():
    upload = request.files.get("frame")
    if upload is None or not upload.filename:
        return jsonify(error="No camera frame was received."), 400
    data = np.frombuffer(upload.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="The camera frame is not a readable image."), 400
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        return jsonify(error="Camera frame exceeds the image size limit."), 400
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = _fit_processing_image(image)
    result = VISUAL_DATASET.find_matches(image, min_matches=12)
    if result is None:
        return jsonify(sample=None, matches=0, inliers=0, accepted=False)
    matches_image = draw_matches(
        image,
        result.sample_image,
        result.query_points,
        result.sample_points,
        result.matches,
    )
    return jsonify(
        sample=result.name,
        matches=result.ratio_matches,
        inliers=result.geometric_inliers,
        accepted=result.accepted,
        sample_image=_png_base64(result.sample_image),
        matches_image=_png_base64(matches_image),
    )


def _render(message="", metrics="", result_image="", error=False):
    return render_template_string(PAGE, message=message, metrics=metrics,
                                  result_image=result_image, error=error,
                                  max_frames=MAX_VIDEO_FRAMES)


def _read_uploaded_image(field_name):
    upload = request.files.get(field_name)
    if upload is None or not upload.filename:
        raise ValueError("Choose an image file before running this experiment.")
    data = np.frombuffer(upload.read(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("{} is not a readable image.".format(secure_filename(upload.filename)))
    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError("Image is too large; maximum supported size is 25 megapixels.")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return _fit_processing_image(rgb)


def _read_uploaded_video():
    upload = request.files.get("video")
    if upload is None or not upload.filename:
        raise ValueError("Choose a video file before running tracking.")
    extension = Path(secure_filename(upload.filename)).suffix.lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError("Unsupported video type. Use MP4, AVI, MOV, MKV, or M4V.")
    frames = []
    with tempfile.NamedTemporaryFile(suffix=extension) as temp_file:
        upload.save(temp_file.name)
        capture = cv2.VideoCapture(temp_file.name)
        if not capture.isOpened():
            capture.release()
            raise ValueError("The uploaded video could not be opened.")
        try:
            while len(frames) < MAX_VIDEO_FRAMES:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape[0] * frame.shape[1] > MAX_VIDEO_FRAME_PIXELS:
                    frame = cv2.resize(
                        frame,
                        _processing_dimensions(frame),
                        interpolation=cv2.INTER_AREA,
                    )
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            capture.release()
    if len(frames) < 2:
        raise ValueError("Video must contain at least two readable frames.")
    return frames


def _read_uploaded_references():
    uploads = request.files.getlist("references")
    references = []
    skipped = []
    for upload in uploads:
        if len(references) >= MAX_REFERENCES:
            skipped.append(upload.filename)
            continue
        if not upload.filename:
            continue
        data = upload.read()
        coordinates = gps_coordinates_from_bytes(data)
        if coordinates is None:
            skipped.append(upload.filename)
            continue
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            skipped.append(upload.filename)
            continue
        if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
            raise ValueError("{} exceeds the 25-megapixel image limit.".format(upload.filename))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        references.append(ReferenceImage(upload.filename, _fit_processing_image(image), *coordinates))
    if not references:
        detail = " Reference images need readable EXIF GPS tags."
        if skipped:
            detail += " Skipped files: {}.".format(", ".join(skipped[:5]))
        raise ValueError("No geotagged reference images were uploaded." + detail)
    return references


def _processing_dimensions(image):
    height, width = image.shape[:2]
    scale = min(
        1.0,
        MAX_PROCESSING_DIMENSION / float(max(height, width)),
        (MAX_PROCESSING_PIXELS / float(height * width)) ** 0.5,
    )
    return (max(1, int(round(width * scale))), max(1, int(round(height * scale))))


def _fit_processing_image(image):
    height, width = image.shape[:2]
    if height * width <= MAX_PROCESSING_PIXELS and max(height, width) <= MAX_PROCESSING_DIMENSION:
        return image
    return cv2.resize(image, _processing_dimensions(image), interpolation=cv2.INTER_AREA)


def _symmetric_nearest(first, second):
    if not len(first) or not len(second):
        return float("nan")
    distances = cdist(first, second)
    return float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) * 0.5)


def _draw_tracks(image, tracks, starts):
    canvas = image.copy()
    for track in tracks:
        valid = np.isfinite(track[:, 0]) & np.isfinite(track[:, 1])
        points = np.round(track[valid]).astype(int)
        if len(points) > 1:
            cv2.polylines(canvas, [points.reshape(-1, 1, 2)], False, (0, 255, 0), 1, cv2.LINE_AA)
    for x, y in np.round(starts).astype(int):
        cv2.drawMarker(canvas, (int(x), int(y)), (255, 255, 0), cv2.MARKER_STAR,
                       9, 1, cv2.LINE_AA)
    return canvas


def _png_base64(image):
    rgb = image
    if rgb.ndim == 3:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", rgb)
    if not ok:
        raise RuntimeError("Could not encode the experiment visualization.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def main():
    parser = argparse.ArgumentParser(description="Run the local SIFT image-upload web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
