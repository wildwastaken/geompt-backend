"""Pose landmarks -> angle, with a fake pose estimator (no MediaPipe needed)."""

import math
import types

import numpy as np
import pytest

from opencv_logic import LANDMARK_INDEX, process_frame


class FakePose:
    """Returns whatever landmarks the test placed, like MediaPipe's Pose.process."""

    def __init__(self, points=None, visibility=0.9):
        self.points, self.visibility = points, visibility

    def process(self, rgb):
        if self.points is None:
            return types.SimpleNamespace(pose_landmarks=None)
        landmarks = [types.SimpleNamespace(x=0.5, y=0.5, visibility=0.0) for _ in range(33)]
        for name, (x, y) in self.points.items():
            visibility = self.visibility.get(name, 0.9) if isinstance(self.visibility, dict) else self.visibility
            landmarks[LANDMARK_INDEX[name]] = types.SimpleNamespace(x=x, y=y, visibility=visibility)
        return types.SimpleNamespace(pose_landmarks=types.SimpleNamespace(landmark=landmarks))


def frame():
    return np.zeros((720, 1280, 3), np.uint8)


def arm(side, degrees):
    """Shoulder above elbow; forearm rotated ``degrees`` away from the upper arm."""
    radians = math.radians(degrees)
    # Work in pixels, then normalise, so the angle is exact in image space.
    elbow = (640, 360)
    shoulder = (640, 160)
    wrist = (640 + 200 * math.sin(radians), 360 - 200 * math.cos(radians))
    to_norm = lambda p: (p[0] / 1280, p[1] / 720)
    return {f"{side}_SHOULDER": to_norm(shoulder), f"{side}_ELBOW": to_norm(elbow), f"{side}_WRIST": to_norm(wrist)}


@pytest.mark.parametrize("degrees", [30, 90, 150])
def test_elbow_angle_is_measured_in_pixel_space(degrees):
    _, angle, confidence = process_frame(frame(), "elbow", FakePose(arm("RIGHT", degrees)))
    assert angle == pytest.approx(degrees, abs=0.01)
    assert confidence == pytest.approx(0.9)


def test_left_side_is_measured_when_asked():
    points = {**arm("RIGHT", 40), **arm("LEFT", 110)}
    assert process_frame(frame(), "elbow", FakePose(points), "right")[1] == pytest.approx(40, abs=0.01)
    assert process_frame(frame(), "elbow", FakePose(points), "left")[1] == pytest.approx(110, abs=0.01)
    # Default stays the hackathon behaviour.
    assert process_frame(frame(), "elbow", FakePose(points))[1] == pytest.approx(40, abs=0.01)


def test_low_visibility_gives_no_angle_but_reports_confidence():
    pose = FakePose(arm("RIGHT", 90), visibility={"RIGHT_WRIST": 0.2})
    _, angle, confidence = process_frame(frame(), "elbow", pose)
    assert angle is None
    assert confidence == pytest.approx(0.2)


def test_no_person_in_frame():
    assert process_frame(frame(), "knee", FakePose(None))[1:] == (None, None)


def test_unknown_mode_is_a_passthrough():
    assert process_frame(frame(), "default", FakePose(arm("RIGHT", 90)))[1:] == (None, None)


def test_elbow_horizontal_is_mirrored_for_the_left_arm():
    # Forearm pointing 30 degrees above the horizontal, towards image-right.
    elbow, wrist = (640, 360), (640 + 173.2, 360 - 100)
    to_norm = lambda p: (p[0] / 1280, p[1] / 720)
    for side in ("RIGHT", "LEFT"):
        points = {f"{side}_ELBOW": to_norm(elbow), f"{side}_WRIST": to_norm(wrist)}
        _, angle, _ = process_frame(frame(), "elbow-horizontal", FakePose(points), side.lower())
        # Right arm: measured against a ray to image-right (as at HackMIT).
        # Left arm: the mirror image, so the reference ray points to image-left.
        assert angle == pytest.approx(30.0 if side == "RIGHT" else 150.0, abs=0.1)


def test_coincident_landmarks_do_not_crash():
    points = {"RIGHT_SHOULDER": (0.5, 0.5), "RIGHT_ELBOW": (0.5, 0.5), "RIGHT_WRIST": (0.6, 0.6)}
    image, angle, _ = process_frame(frame(), "elbow", FakePose(points))
    assert angle is None and image.shape == (720, 1280, 3)


def test_limb_pointing_at_the_camera_is_not_measured():
    # Upper arm foreshortened to a stub: MediaPipe still reports 0.9 visibility,
    # but the 2-D elbow angle is noise, so no angle is produced.
    to_norm = lambda p: (p[0] / 1280, p[1] / 720)
    points = {"RIGHT_SHOULDER": to_norm((640, 340)), "RIGHT_ELBOW": to_norm((640, 360)), "RIGHT_WRIST": to_norm((840, 360))}
    _, angle, confidence = process_frame(frame(), "elbow", FakePose(points))
    assert angle is None
    assert confidence == pytest.approx(0.9)
