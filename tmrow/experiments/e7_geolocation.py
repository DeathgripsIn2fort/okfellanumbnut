"""E7: locate a query frame using SIFT matches to geotagged reference photos."""

import argparse

from sift_project.geolocation import load_reference_directory, localize_against_references
from sift_project.utils import load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="Current camera frame/image")
    parser.add_argument("--references", required=True, help="Directory of EXIF-GPS-tagged images")
    parser.add_argument("--min-matches", type=int, default=15)
    parser.add_argument("--map-scale", type=float, default=0.10)
    parser.add_argument("--query-scale", type=float, default=0.25)
    args = parser.parse_args()

    references = load_reference_directory(args.references)
    estimate = localize_against_references(
        load_image(args.query), references, min_matches=args.min_matches,
        map_scale=args.map_scale, query_scale=args.query_scale,
    )
    if estimate is None:
        raise RuntimeError("No reference images were available for matching.")
    print("Reference images: {}".format(len(references)))
    print("Best match: {}".format(estimate.reference_name))
    print("Ratio-test matches: {}".format(estimate.matches))
    print("Geometric inliers: {}".format(estimate.geometric_inliers))
    print("Map/query scales: {:.0%}/{:.0%}".format(args.map_scale, args.query_scale))
    print("Processing time: {:.2f}s".format(estimate.processing_seconds))
    if estimate.accepted:
        print("Estimated reference GPS: {:.7f}, {:.7f}".format(
            estimate.latitude, estimate.longitude))
        print("Location candidate meets the {}-match threshold.".format(args.min_matches))
    else:
        print("No location accepted; best candidate did not meet the {}-match threshold.".format(
            args.min_matches))


if __name__ == "__main__":
    main()

