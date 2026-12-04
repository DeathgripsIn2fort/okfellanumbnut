"""E6: estimate a SIFT/RANSAC homography and blend overlapping photos."""

import argparse

import cv2

from sift_project.stitching import stitch_pair
from sift_project.utils import load_image
from common import output_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image1", required=True, help="Left/reference overlapping photo")
    parser.add_argument("--image2", required=True, help="Right/second overlapping photo")
    parser.add_argument("--output", default="results/e6")
    args = parser.parse_args()
    image1, image2 = load_image(args.image1), load_image(args.image2)
    panorama, inliers, matches = stitch_pair(image1, image2)
    output = output_folder(args.output)
    destination = output / "panorama.png"
    cv2.imwrite(str(destination), cv2.cvtColor(panorama, cv2.COLOR_RGB2BGR))
    print("RANSAC inliers: {}/{} ({:.3f})".format(
        int(inliers.sum()), len(matches), float(inliers.mean()) if len(inliers) else 0.0))
    print("Saved {}".format(destination.resolve()))


if __name__ == "__main__":
    main()

