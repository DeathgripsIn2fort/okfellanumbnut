"""Image I/O, display helpers, and common array conversions."""

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_image(path: str, grayscale: bool = False) -> np.ndarray:
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError("Could not read image: {}".format(path))
    if not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def to_gray_float(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    gray = gray.astype(np.float32)
    if gray.size and gray.max() > 1.0:
        gray /= 255.0
    return np.clip(gray, 0.0, 1.0)


def ensure_dir(path: str) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def draw_keypoints(image: np.ndarray, keypoints: Sequence, scale: float = 1.0) -> np.ndarray:
    canvas = _rgb_u8(image).copy()
    for kp in keypoints:
        x, y = int(round(kp.x * scale)), int(round(kp.y * scale))
        radius = max(2, int(round(kp.scale * scale)))
        cv2.circle(canvas, (x, y), radius, (255, 40, 30), 1, cv2.LINE_AA)
        if kp.orientation is not None:
            end = (int(round(x + radius * np.cos(kp.orientation))),
                   int(round(y + radius * np.sin(kp.orientation))))
            cv2.arrowedLine(canvas, (x, y), end, (30, 230, 40), 1,
                            cv2.LINE_AA, tipLength=0.25)
    return canvas


def draw_matches(
    image1: np.ndarray,
    image2: np.ndarray,
    points1: np.ndarray,
    points2: np.ndarray,
    matches: Iterable[Tuple[int, int]],
    color: Tuple[int, int, int] = (40, 220, 40),
) -> np.ndarray:
    left, right = _rgb_u8(image1), _rgb_u8(image2)
    height = max(left.shape[0], right.shape[0])
    canvas = np.zeros((height, left.shape[1] + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    offset = left.shape[1]
    canvas[:right.shape[0], offset:] = right
    for i, j in matches:
        p1 = tuple(np.round(points1[i]).astype(int))
        p2 = tuple(np.round(points2[j]).astype(int) + np.array([offset, 0]))
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 3, color, -1, cv2.LINE_AA)
    return canvas


def plot_image_grid(images, titles, output_path: Optional[str] = None, cols: int = 4):
    rows = int(np.ceil(len(images) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    for ax in axes.flat[len(images):]:
        ax.axis("off")
    fig.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    return fig


def _rgb_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.dtype == np.uint8:
        return image
    return np.clip(image * (255.0 if image.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)

