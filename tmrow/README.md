# SIFT from scratch: image matching and tracking

This repository contains a modular NumPy/SciPy/OpenCV implementation of the
Scale Invariant Feature Transform (SIFT), a Harris + SSD baseline, a pyramidal
Lucas-Kanade tracker, SIFT descriptor tracking, and RANSAC panorama stitching.
The custom feature detector, orientation assignment, and descriptor do **not**
call `cv2.SIFT_create`; OpenCV SIFT is used only as the reference in E3.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
pytest
```

The package requires Python 3.9+, NumPy, SciPy, OpenCV, and Matplotlib.

## Browser upload interface

Start the local upload page from the repository root:

```powershell
python -m sift_project.web
```

Open `http://127.0.0.1:8765/`. The page accepts image uploads for SIFT
detection, Harris-vs-SIFT scale comparison, two-image matching, or panorama
stitching, and localization against multiple EXIF-GPS-tagged reference
photos. It also accepts a video upload for KLT or SIFT point tracking.
It also provides a live camera mode: start the camera, wait for the preview,
and click "Run experiment" to capture a frame and run SIFT keypoint detection.
Camera access requires a secure context (`localhost` or HTTPS) and browser
permission.
The app also includes a persistent visual dataset under `data/dataset/`.
Use **Add an image or video to the dataset** to store and index samples; video
uploads are sampled into up to eight frames. Use **Check a new image against
the dataset** or **Check a live camera frame against the dataset** to find the
best sample using Lowe-ratio SIFT matches. Select **Save a live camera frame
to the dataset**, start the camera, and click **Run experiment** to save the
current frame as a new image sample. Dataset comparisons require reciprocal
Lowe-ratio matches and use RANSAC homography verification; a match is accepted
only when more than 12 geometrically consistent inliers remain. Both
comparison modes show the closest stored image and a SIFT keypoint
correspondence visualization. In live camera matching mode, starting the
camera continuously compares frames with the dataset; no image file selection
or capture button is needed.
Video processing uses at most the first 120 decoded frames; uploads are kept
in temporary storage and are not added to the project. The server binds to
localhost by default. Change the bind address only when you intend to expose
the upload service to other machines.

## Implementation outline

The default `SIFTConfig` follows the assignment's four octaves and two
intervals: five Gaussian levels and four adjacent Difference-of-Gaussian (DoG)
levels per octave, with `k = 2 ** (1 / intervals)`. The default preprocessing
blurs by sigma 0.5 then doubles the image. Extrema are detected across 26
neighbors, localized by a finite-difference 3-D Taylor fit, rejected below the
0.03 contrast threshold, and filtered by the Hessian edge-response ratio.
Orientations use a smoothed 36-bin magnitude histogram; peaks at least 80% of
the largest peak produce oriented copies. Descriptors use 4x4 cells, 8 bins
per cell, trilinear interpolation, unit normalization, 0.2 clipping, and a
second normalization.

All the exposed detector and descriptor settings live in `SIFTConfig`.
`sift_pyramid`, `sift_keypoints`, `sift_orientation`, `sift_descriptor`, and
`sift_match` are separately callable. `save_sift_cache` and `load_sift_cache`
persist keypoints and descriptor arrays in compressed, non-pickle NPZ files.
Keypoint `x`/`y` coordinates are in octave pixels; `image_x`/`image_y` convert
them back to the original input image.

The Harris baseline builds the second-moment matrix from image gradients and
uses `det(C) - kappa * trace(C)^2`, thresholding, and non-maximum suppression.
Its SSD matcher compares fixed-size patches inside a translation search
window; it does not compensate for scale or rotation. KLT uses OpenCV's
pyramidal Lucas-Kanade solver, checks the local minimum structure-tensor
eigenvalue, optionally filters affine residuals, and rejects displacement
outliers above a 3.25 z-score. Both trackers return per-track coordinate
matrices `U` and `V` (`TrackResult.U`, `TrackResult.V`), with missing frames as
NaNs.

## Experiments

Run commands from the repository root after installing the package. Every
experiment saves figures under `results/` by default; `--output` changes the
destination.

| Experiment | Command |
|---|---|
| E1: Gaussian/DoG pyramid, rejection-stage counts, orientation arrows | `python experiments\e1_pipeline.py --image data\lena.jpg` |
| E2: Harris vs SIFT scale repeatability distance | `python experiments\e2_scale_invariance.py --image data\lena.jpg` |
| E3: custom SIFT vs OpenCV SIFT reference matches | `python experiments\e3_matching_correctness.py --image1 data\object_a.png --image2 data\object_b.png` |
| E4: scale matching and Harris translation sanity check | `python experiments\e4_scale_matching.py --image data\lena.jpg` |
| E5: compare SIFT and KLT on a sequence | `python experiments\e5_tracking.py --sequence data\hotel --label hotel` |
| E6: SIFT/RANSAC panorama | `python experiments\e6_panorama.py --image1 data\panorama_left.jpg --image2 data\panorama_right.jpg` |
| E7: paper-inspired offline GPS-tagged image localization | `python experiments\e7_geolocation.py --query data\current_frame.jpg --references data\geotagged_reference_images` |

### GPS-tagged visual localization extension

The accompanying GPS-denied UAV paper describes matching a current camera
frame against previously captured, GPS-tagged map/reference images. Its
selection threshold is more than 15 feature matches; this project implements
the threshold as more than 15 Lowe-ratio-test matches, ranks references by
match count, and reports RANSAC geometric inliers as an additional diagnostic.
The estimated coordinates are the EXIF GPS coordinates of the selected
reference image, matching the paper's center-of-view assumption. This is an
offline place-recognition demonstration only: it does not estimate full camera
pose, map coordinates within an orthomosaic, or control a vehicle.

E7 and the browser's "Locate query image in geotagged references" operation
require reference photos with readable EXIF GPS latitude/longitude tags
(including geotagged JPEG/TIFF files). The browser accepts multiple reference
images at once. The CLI reads tagged image files from a directory:

```powershell
python experiments\e7_geolocation.py --query data\current_frame.jpg --references data\geotagged_reference_images
```

`--map-scale` and `--query-scale` expose the paper's map/UAV image downscaling
experiment (fractions in `(0, 1]`, defaulting to `0.10` and `0.25`). E7 reports
the chosen scales and processing time alongside its best-match diagnostics.

GeoTIFFs that store only projected map-coordinate tags, rather than EXIF GPS
latitude/longitude per image, are not interpreted as WGS84 positions by this
extension. Add/export reference images with EXIF GPS coordinates for this
workflow.

E2 reports the symmetric average of the two directed nearest-neighbor
distances in original-image pixels. E4 reports match-line crossing fraction
(based on vertical order reversal) and geometric inlier fraction against the
known 0.25 resize or synthetic translation. E3's OpenCV matches are a reference
visualization, not independent ground-truth labels; true matching correctness
requires manually verified correspondences or a labeled dataset.

### Input data still needed

No images or sequences were included in the workspace. Add your own files (or
standard public dataset files) at these paths, or pass their actual locations
on the command line:

* `data\lena.jpg` (or any standard test image) for E1, E2, and E4.
* `data\object_a.png` and `data\object_b.png` for two views of the same object
  with clutter for E3.
* `data\hotel\` for the roughly 100-frame clean lab sequence and
  `data\castle\` for the roughly 13-frame noisy outdoor sequence for E5.
  Put frames directly in each folder, with sortable names such as
  `0001.jpg`, `0002.jpg`, etc.
* `data\panorama_left.jpg` and `data\panorama_right.jpg` for E6.
* `data\current_frame.jpg` and a directory of EXIF-GPS-tagged reference
  photos for E7.

The scripts stop with an explicit read/path error when required images are
missing. No public dataset has been downloaded or synthesized for experiment
results.

To run both tracking examples once the sequences are present:

```powershell
python experiments\e5_tracking.py --sequence data\hotel --label hotel
python experiments\e5_tracking.py --sequence data\castle --label castle
```

## Results and discussion

The reference paper reports 1294 raw DoG extrema, 605 after contrast
rejection, and 328 after edge rejection for its image and settings. The counts
below are intentionally not filled with those reference values: they must be
measured with the selected local image and this implementation.

| Measurement | Paper/reference or expected trend | This workspace |
|---|---|---|
| E1 raw / contrast-pass / edge-pass | 1294 / 605 / 328 (paper reference) | Pending image input |
| E2 Harris / SIFT distance | 20.79 / 4.50 px (paper reference) | Pending image input |
| E3 inlier/match comparison | Custom SIFT should yield geometrically coherent matches | Pending image pair |
| E4 scale matching | SIFT should outperform fixed-scale Harris + SSD | Pending image input |
| E4 translation sanity check | Harris + SSD should find local translation matches | Pending image input |
| E5 hotel / castle survivors | KLT expected to favor clean small motion; SIFT expected to favor noisy large motion | Pending sequences |
| E6 panorama | RANSAC should reject mismatches and align overlap | Pending image pair |

SIFT's scale-space extrema and orientation-normalized descriptors are designed
to tolerate scale and in-plane rotation, and descriptor matching plus RANSAC
can tolerate some viewpoint change, noise, and illumination variation. Harris
corners are not scale invariant, and fixed-size SSD patches are especially
sensitive to scale, rotation, and lighting changes. KLT is computationally
efficient and typically effective for small inter-frame motion, but can drift
or lose points with large motion, occlusion, clutter, noise, or illumination
change. The E2/E4/E5 results are needed to verify these trends on actual data;
the reference-paper metrics are not guaranteed for different images,
preprocessing, or implementation details.

## Tests

`tests/test_sift.py` covers Gaussian/DoG level counts, a synthetic DoG blob,
descriptor invariance to a quarter-turn and brightness/contrast changes,
ratio-test behavior, and output descriptor shape/finite values.

