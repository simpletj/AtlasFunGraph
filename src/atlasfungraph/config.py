"""Settings for the paper pipeline and its operational limits."""

from dataclasses import dataclass, field
from math import isfinite

REMOTE_MODES = ("fixed_connection", "scene_control", "resource_transfer", "other")


def positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def number(value, name, minimum=0.0, maximum=float("inf")):
    if type(value) not in (int, float) or not isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a finite number in [{minimum}, {maximum}]")
    return float(value)


@dataclass(frozen=True)
class Settings:
    preview_count: int = 8
    update_interval: int = 8
    max_updates: int = 6
    max_update_labels: int = 8
    global_part_search: bool = True
    roi_part_search: bool = True
    detection_score: float = 0.5
    duplicate_iou: float = 0.6
    roi_padding: float = 0.1
    mask_dilation_px: int = 3
    depth_min_m: float = 0.1
    depth_max_m: float = 10.0
    depth_band_m: float = 0.04
    min_points: int = 8
    max_points: int = 20000
    voxel_m: float = 0.004
    min_box_extent_m: float = 0.004
    appearance_alpha: float = 0.3
    min_node_frames: int = 2
    checkpoint_interval: int = 5
    capacity_confidence: float = 0.85
    max_remote_templates: int = 24
    max_remote_candidates: int = 96
    remote_targets: dict[str, int] = field(
        default_factory=lambda: dict(zip(REMOTE_MODES, (2, 12, 8, 2)))
    )

    def __post_init__(self):
        for name in ("global_part_search", "roi_part_search"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in (
            "preview_count",
            "update_interval",
            "max_update_labels",
            "min_points",
            "max_points",
            "min_node_frames",
            "checkpoint_interval",
        ):
            positive_int(getattr(self, name), name)
        for name in (
            "max_updates",
            "mask_dilation_px",
            "max_remote_templates",
            "max_remote_candidates",
        ):
            positive_int(getattr(self, name), name, minimum=0)
        for name in ("detection_score", "roi_padding", "appearance_alpha", "capacity_confidence"):
            number(getattr(self, name), name, maximum=1)
        number(self.duplicate_iou, "duplicate_iou", minimum=1e-9, maximum=1)
        for name in ("depth_min_m", "depth_max_m", "depth_band_m", "voxel_m", "min_box_extent_m"):
            number(getattr(self, name), name, minimum=1e-9)
        if self.depth_max_m <= self.depth_min_m or self.max_points < self.min_points:
            raise ValueError("Invalid depth interval or point limits")
        if not isinstance(self.remote_targets, dict) or set(self.remote_targets) != set(
            REMOTE_MODES
        ):
            raise ValueError(f"remote_targets must define {', '.join(REMOTE_MODES)}")
        for mode, limit in self.remote_targets.items():
            positive_int(limit, f"remote_targets.{mode}", minimum=0)
