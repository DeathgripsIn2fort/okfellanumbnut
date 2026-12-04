"""E2: compare scale-repeatability distances for Harris and SIFT."""

import argparse

import cv2
from scipy.spatial.distance import cdist

from sift_project import sift
from sift_project.harris import harris_corners
from sift_project.utils import load_image, to_gray_float
from common import output_folder


def symmetric_nearest_distance(first, second):
    if len(first) == 0 or len(second) == 0:
        return float("nan")
    distances = cdist(first, second)
    return float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) * 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="results/e2")
    args = parser.parse_args()
    image = load_image(args.image, grayscale=True)
    small = cv2.resize(image, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    harris1, _ = harris_corners(image)
    harris2, _ = harris_corners(small)
    harris_distance = symmetric_nearest_distance(harris1, harris2 * 4.0)
    sift1 = sift(to_gray_float(image))
    sift2 = sift(to_gray_float(small))
    sift_points1 = np.asarray([[kp.image_x, kp.image_y] for kp in sift1.keypoints])
    sift_points2 = np.asarray([[kp.image_x * 4, kp.image_y * 4] for kp in sift2.keypoints])
    sift_distance = symmetric_nearest_distance(sift_points1, sift_points2)
    output_folder(args.output)
    print("Symmetric average nearest-neighbor distance in original-image pixels")
    print("Harris: {:.4f} ({} vs {} points)".format(harris_distance, len(harris1), len(harris2)))
    print("SIFT:   {:.4f} ({} vs {} points)".format(sift_distance, len(sift_points1), len(sift_points2)))
    print("SIFT is lower: {}".format(sift_distance < harris_distance))


if __name__ == "__main__":
    main()

