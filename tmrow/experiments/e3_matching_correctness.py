"""E3: compare custom SIFT matching with OpenCV SIFT reference matches."""

import argparse

import cv2
import numpy as np

from sift_project import sift
from sift_project.matching import sift_match
from sift_project.utils import draw_matches, load_image, to_gray_float
from common import output_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image1", required=True, help="First view of the same object")
    parser.add_argument("--image2", required=True, help="Second view, ideally with clutter")
    parser.add_argument("--output", default="results/e3")
    args = parser.parse_args()
    image1, image2 = load_image(args.image1), load_image(args.image2)
    result1, result2 = sift(to_gray_float(image1)), sift(to_gray_float(image2))
    custom_unfiltered = sift_match(result1.descriptors, result2.descriptors, ratio_test=False)
    custom_matches = sift_match(result1.descriptors, result2.descriptors, ratio_test=True)
    custom_points1 = np.asarray([[kp.image_x, kp.image_y] for kp in result1.keypoints])
    custom_points2 = np.asarray([[kp.image_x, kp.image_y] for kp in result2.keypoints])
    custom_canvas = draw_matches(image1, image2, custom_points1, custom_points2, custom_unfiltered)
    ratio_canvas = draw_matches(image1, image2, custom_points1, custom_points2, custom_matches)

    detector = cv2.SIFT_create()
    gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY) if image1.ndim == 3 else image1
    gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY) if image2.ndim == 3 else image2
    cv_points1, cv_desc1 = detector.detectAndCompute(gray1, None)
    cv_points2, cv_desc2 = detector.detectAndCompute(gray2, None)
    if cv_desc1 is None or cv_desc2 is None:
        reference_matches = []
    else:
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(cv_desc1, cv_desc2, k=2)
        reference_matches = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    reference_canvas = draw_matches(
        image1, image2,
        np.asarray([point.pt for point in cv_points1], dtype=np.float32).reshape(-1, 2),
        np.asarray([point.pt for point in cv_points2], dtype=np.float32).reshape(-1, 2),
        [(match.queryIdx, match.trainIdx) for match in reference_matches],
    )
    output = output_folder(args.output)
    cv2.imwrite(str(output / "custom_sift_no_ratio.png"), cv2.cvtColor(custom_canvas, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output / "custom_sift_ratio.png"), cv2.cvtColor(ratio_canvas, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output / "opencv_sift_reference.png"), cv2.cvtColor(reference_canvas, cv2.COLOR_RGB2BGR))
    print("Custom SIFT: {} keypoints / {} nearest matches / {} ratio-test matches".format(
        len(result1.keypoints), len(custom_unfiltered), len(custom_matches)))
    print("OpenCV reference: {} keypoints / {} ratio-test matches".format(
        len(cv_points1), len(reference_matches)))
    print("Saved side-by-side match visualizations to {}".format(output.resolve()))


if __name__ == "__main__":
    main()

