"""Deterministic demonstration with synthetic RGB-D and model responses."""

import numpy as np

from .config import Settings
from .data.frames import Frame
from .pipeline import build

COLORS = {"cabinet": 60, "handle": 120, "switch": 180, "light fixture": 240}


class DemoSequence:
    def __len__(self):
        return 5

    def rgb(self, index):
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        if index < 2:
            image[10:52, 8:43, 0] = COLORS["cabinet"]
            image[20:27, 31:39, 0] = COLORS["handle"]
            image[18:29, 65:74, 0] = COLORS["switch"]
        else:
            image[16:37, 69:88, 0] = COLORS["light fixture"]
        return image

    def __getitem__(self, index):
        rgb = self.rgb(index)
        depth = np.ones(rgb.shape[:2], dtype=np.float32)
        depth[rgb[:, :, 0] == COLORS["handle"]] = 0.998
        pose = np.eye(4)
        pose[0, 3] = 0.001 * index
        return Frame(
            str(index), rgb, depth, np.array([[100, 0, 48], [0, 100, 32], [0, 0, 1]]), pose
        )


class DemoPerception:
    def tag(self, rgb):
        return [category for category, value in COLORS.items() if np.any(rgb[:, :, 0] == value)]

    def segment(self, rgb, queries):
        for category in queries:
            mask = rgb[:, :, 0] == COLORS[category]
            if category == "cabinet":
                mask |= rgb[:, :, 0] == COLORS["handle"]
            if mask.any():
                score = 0.95 if category == "handle" and rgb.shape[1] < 96 else 0.85
                yield category, score, mask

    def describe(self, rgb, detections):
        descriptors = [
            np.eye(len(COLORS))[list(COLORS).index(item.category)] for item in detections
        ]
        return descriptors, descriptors


class DemoSemantics:
    def initialize(self, preview):
        return {
            "scene_type": "synthetic room",
            "objects": [{"name": "cabinet", "origin": "visual"}],
            "parts": [
                {"name": "handle", "origin": "visual"},
                {"name": "switch", "origin": "visual"},
            ],
            "ownership": [{"part": "handle", "host": "cabinet"}],
            "local": [
                {"part": "handle", "host": "cabinet", "predicate": "pull to open", "semantic": 0.95}
            ],
        }

    def extend(self, atlas, tags):
        return (
            {"objects": [{"name": "light fixture", "origin": "rampp_update"}]}
            if "light fixture" in tags
            else {}
        )

    def remote(self, atlas, context):
        return {
            "remote": [
                {
                    "source": "switch",
                    "source_kind": "part",
                    "target": "light fixture",
                    "target_kind": "object",
                    "predicate": "turn on",
                    "semantic": 0.95,
                    "mode": "scene_control",
                }
            ]
        }


def demo():
    return build(
        DemoSequence(),
        DemoPerception(),
        DemoSemantics(),
        Settings(preview_count=2, update_interval=2),
    )
