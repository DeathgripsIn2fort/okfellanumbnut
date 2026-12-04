"""Shared command-line helpers for the experiment scripts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sift_project.utils import ensure_dir, load_image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_files(folder):
    files = sorted(path for path in Path(folder).iterdir()
                   if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise FileNotFoundError("No supported images found in {}".format(folder))
    return files


def load_sequence(folder):
    return [load_image(str(path)) for path in image_files(folder)]


def track_plot(image, result, title, output_path):
    canvas = image.copy()
    if canvas.ndim == 2:
        canvas = np.repeat(canvas[:, :, None], 3, axis=2)
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas * (255.0 if canvas.max() <= 1 else 1), 0, 255).astype(np.uint8)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(canvas)
    points = result.points
    for track in points:
        valid = np.isfinite(track[:, 0])
        if np.count_nonzero(valid) < 2:
            continue
        ax.plot(track[valid, 0], track[valid, 1], color="lime", linewidth=0.8, alpha=0.7)
    ax.scatter(result.starts[:, 0], result.starts[:, 1], marker="*", c="yellow", s=18)
    ax.set_title("{} (survive to final frame: {})".format(title, result.surviving_tracks))
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def output_folder(path):
    return ensure_dir(path)

