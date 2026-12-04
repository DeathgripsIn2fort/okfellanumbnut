"""E4: compare Harris+SSD and SIFT on scale change and translation."""

import argparse

import cv2
import numpy as np

from sift_project import sift
from sift_project.harris import harris_corners, harris_match
from sift_project.matching import sift_match
from sift_project.utils import draw_matches, load_image, to_gray_float
from common import output_folder


def crossing_fraction(points1, points2, matches, image1_width):
    crossings, pairs = 0, 0
    for a in range(len(matches)):
        i, j = matches[a]
        for b in range(a + 1, len(matches)):
            k, l = matches[b]
            pairs += 1
            a0, a1 = points1[i], points2[j] + np.array([image1_width, 0])
            b0, b1 = points1[k], points2[l] + np.array([image1_width, 0])
            if _segments_cross(a0, a1, b0, b1):
                crossings += 1
    return crossings / pairs if pairs else float("nan")


def _segments_cross(a, b, c, d):
    def orientation(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return orientation(a, b, c) * orientation(a, b, d) < 0 and \
        orientation(c, d, a) * orientation(c, d, b) < 0


def report(label, points1, points2, matches, transform, image1_width):
    errors = []
    for i, j in matches:
        predicted = transform(points1[i])
        errors.append(np.linalg.norm(predicted - points2[j]))
    inliers = sum(error <= 4.0 for error in errors)
    print("{}: matches={}, crossing fraction={:.4f}, inliers={}/{} ({:.3f})".format(
        label, len(matches), crossing_fraction(points1, points2, matches, image1_width),
        inliers, len(matches), inliers / len(matches) if matches else 0.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="results/e4")
    args = parser.parse_args()
    image = load_image(args.image)
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(1, width // 4), max(1, height // 4)), interpolation=cv2.INTER_AREA)
    gray, small_gray = to_gray_float(image), to_gray_float(small)
    h1, _ = harris_corners(gray)
    h2, _ = harris_corners(small_gray)
    hm = harris_match(gray, small_gray, h1, h2, search_radius=20)
    sift1, sift2 = sift(gray), sift(small_gray)
    sm = sift_match(sift1.descriptors, sift2.descriptors, ratio_test=True)
    sp1 = np.asarray([[kp.image_x, kp.image_y] for kp in sift1.keypoints])
    sp2 = np.asarray([[kp.image_x, kp.image_y] for kp in sift2.keypoints])
    hp1, hp2 = h1, h2
    output = output_folder(args.output)
    cv2.imwrite(str(output / "harris_scale_matches.png"), cv2.cvtColor(
        draw_matches(image, small, hp1, hp2, hm), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(output / "sift_scale_matches.png"), cv2.cvtColor(
        draw_matches(image, small, sp1, sp2, sm), cv2.COLOR_RGB2BGR))
    report("Harris+SSD scale", hp1, hp2, hm, lambda p: p * 0.25, width)
    report("SIFT scale", sp1, sp2, sm, lambda p: p * 0.25, width)

    dx, dy = 10, 7
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    translated = cv2.warpAffine(image, matrix, (width, height))
    translated_gray = to_gray_float(translated)
    ht, _ = harris_corners(translated_gray)
    translation_matches = harris_match(gray, translated_gray, h1, ht,
                                       search_radius=max(abs(dx), abs(dy)) + 8)
    cv2.imwrite(str(output / "harris_translation_matches.png"), cv2.cvtColor(
        draw_matches(image, translated, h1, ht, translation_matches), cv2.COLOR_RGB2BGR))
    report("Harris+SSD translation", h1, ht, translation_matches,
           lambda p: p + np.array([dx, dy]), width)
    print("Figures saved in {}".format(output.resolve()))


if __name__ == "__main__":
    main()

