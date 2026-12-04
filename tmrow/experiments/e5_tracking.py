"""E5: compare SIFT descriptor tracking with pyramidal KLT on a sequence."""

import argparse

from sift_project.klt import klt_track
from sift_project.trackers import sift_track
from common import load_sequence, output_folder, track_plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", required=True, help="Folder of ordered sequence frames")
    parser.add_argument("--label", default="sequence", help="e.g. hotel-clean or castle-outdoor")
    parser.add_argument("--output", default="results/e5")
    args = parser.parse_args()
    frames = load_sequence(args.sequence)
    output = output_folder(args.output)
    sift_result = sift_track(frames)
    klt_result = klt_track(frames)
    track_plot(frames[0], sift_result, "{} SIFT".format(args.label),
               str(output / "{}_sift_tracks.png".format(args.label)))
    track_plot(frames[0], klt_result, "{} KLT".format(args.label),
               str(output / "{}_klt_tracks.png".format(args.label)))
    print("{} frames: {}".format(args.label, len(frames)))
    print("SIFT surviving tracks: {}".format(sift_result.surviving_tracks))
    print("KLT surviving tracks: {}".format(klt_result.surviving_tracks))
    print("Figures saved in {}".format(output.resolve()))


if __name__ == "__main__":
    main()

