"""Recorded pose landmarks ("fixtures") and how to turn them into angle streams.

A fixture is the MediaPipe Pose output for one of the exercise videos that
ship with the GeomPT frontend, reduced to the twelve limb landmarks the app
uses. Storing landmarks instead of video keeps the fixtures tiny, lets the
evaluation and CI run without MediaPipe, and makes results reproducible.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from rom.geometry import MIN_SEGMENT_RATIO, is_foreshortened, joint_angle

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "fixtures")

# MediaPipe Pose landmark indices for the limbs GeomPT measures.
MEDIAPIPE_INDEX = {
    "LEFT_SHOULDER": 11, "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13, "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15, "RIGHT_WRIST": 16,
    "LEFT_HIP": 23, "RIGHT_HIP": 24,
    "LEFT_KNEE": 25, "RIGHT_KNEE": 26,
    "LEFT_ANKLE": 27, "RIGHT_ANKLE": 28,
}  # fmt: skip
LANDMARK_NAMES = list(MEDIAPIPE_INDEX)

# Same table as opencv_logic.MODE_TO_LANDMARKS (vertex is the middle entry).
JOINTS = {
    "knee": ["HIP", "KNEE", "ANKLE"],
    "elbow": ["SHOULDER", "ELBOW", "WRIST"],
    "shoulder": ["ELBOW", "SHOULDER", "HIP"],
}

# opencv_logic.process_frame reports no angle below this landmark visibility.
MIN_VISIBILITY = 0.3

Sample = Tuple[float, Optional[float], Optional[float]]


@dataclass
class Fixture:
    name: str
    fps: float
    width: int
    height: int
    times: np.ndarray  # (frames,)
    xyv: np.ndarray  # (frames, 12, 3): normalised x, y and visibility; NaN if no pose

    def column(self, side: str, part: str) -> np.ndarray:
        return self.xyv[:, LANDMARK_NAMES.index(f"{side}_{part}"), :]

    def angle_stream(self, joint: str, side: str, view_guard: bool = False) -> List[Sample]:
        """The (time, angle, confidence) samples the server would have seen.

        ``view_guard`` applies the server's foreshortening check
        (``rom.geometry.is_foreshortened``). It is off by default so that the
        evaluation compares the two capture algorithms on identical input.
        """
        a, b, c = (self.column(side, part) for part in JOINTS[joint])
        scale = np.array([self.width, self.height], dtype=float)
        samples: List[Sample] = []
        for i, t in enumerate(self.times):
            if np.isnan(a[i, 0]):  # no pose detected in this frame
                samples.append((float(t), None, None))
                continue
            confidence = float(min(a[i, 2], b[i, 2], c[i, 2]))
            angle = None
            if confidence >= MIN_VISIBILITY:
                points = (a[i, :2] * scale, b[i, :2] * scale, c[i, :2] * scale)
                if not (view_guard and is_foreshortened(*points, min_ratio=MIN_SEGMENT_RATIO[joint])):
                    angle = joint_angle(*points)
            samples.append((float(t), angle, confidence))
        return samples


def load_fixture(path: str) -> Fixture:
    data = np.load(path)
    return Fixture(
        name=os.path.splitext(os.path.basename(path))[0],
        fps=float(data["fps"]),
        width=int(data["width"]),
        height=int(data["height"]),
        times=data["times"],
        xyv=data["xyv"],
    )


def load_fixtures(directory: str = FIXTURE_DIR) -> List[Fixture]:
    return [load_fixture(p) for p in sorted(glob.glob(os.path.join(directory, "*.npz")))]


def all_streams(directory: str = FIXTURE_DIR) -> Iterator[Tuple[str, float, List[Sample]]]:
    """Every (fixture, joint, side) angle stream: 12 videos x 3 joints x 2 sides."""
    for fixture in load_fixtures(directory):
        for joint in JOINTS:
            for side in ("RIGHT", "LEFT"):
                label = f"{fixture.name} | {joint} | {side.lower()}"
                yield label, fixture.fps, fixture.angle_stream(joint, side)
