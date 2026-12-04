"""E1: visualize scale space, DoG extrema, rejection stages, and orientations."""

import argparse

import matplotlib.pyplot as plt

from sift_project import SIFTConfig, sift
from sift_project.utils import draw_keypoints, load_image
from common import output_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to a standard test image")
    parser.add_argument("--output", default="results/e1")
    args = parser.parse_args()
    image = load_image(args.image)
    result = sift(image, SIFTConfig())
    output = output_folder(args.output)
    images, titles = [], []
    for octave, levels in enumerate(result.pyramid.gaussian):
        for level, layer in enumerate(levels):
            images.append(layer)
            titles.append("Gaussian O{} L{}".format(octave, level))
    for octave, levels in enumerate(result.pyramid.dog):
        for level, layer in enumerate(levels):
            images.append(layer)
            titles.append("DoG O{} L{}".format(octave, level))
    cols = 5
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3 * rows), squeeze=False)
    for ax, layer, title in zip(axes.flat, images, titles):
        ax.imshow(layer, cmap="gray")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    for ax in axes.flat[len(images):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "scale_space.png", dpi=160)
    plt.close(fig)
    overlay = draw_keypoints(image, result.keypoints)
    plt.imsave(output / "orientations.png", overlay)
    stages = result.stages
    print("Raw DoG extrema: {}".format(stages.raw_extrema))
    print("After contrast rejection: {}".format(stages.after_contrast))
    print("After edge rejection: {}".format(stages.after_edge))
    print("Oriented keypoints/descriptors: {}".format(len(result.keypoints)))
    print("Figures saved in {}".format(output.resolve()))


if __name__ == "__main__":
    main()

