"""Configuration shared by the SIFT pipeline stages."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SIFTConfig:
    octaves: int = 4
    intervals: int = 2
    sigma: float = 1.6
    preblur_sigma: float = 0.5
    double_image: bool = True
    contrast_threshold: float = 0.03
    edge_ratio: float = 10.0
    orientation_bins: int = 36
    orientation_peak_ratio: float = 0.8
    descriptor_size: int = 4
    descriptor_bins: int = 8
    descriptor_clamp: float = 0.2
    descriptor_scale: float = 3.0
    ratio_threshold: float = 0.8

    def __post_init__(self):
        if self.octaves < 1 or self.intervals < 1:
            raise ValueError("octaves and intervals must be positive")
        if self.sigma <= 0 or self.contrast_threshold < 0:
            raise ValueError("sigma must be positive and contrast threshold nonnegative")
        if self.edge_ratio <= 0 or self.descriptor_size < 1 or self.descriptor_bins < 1:
            raise ValueError("edge ratio and descriptor dimensions must be positive")
        if not 0 < self.orientation_peak_ratio <= 1:
            raise ValueError("orientation_peak_ratio must be in (0, 1]")
        if self.descriptor_clamp <= 0 or self.descriptor_scale <= 0:
            raise ValueError("descriptor clamp and scale must be positive")

