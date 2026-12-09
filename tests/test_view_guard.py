"""The view guard on real footage (landmark fixtures from the repo's own videos)."""

import pytest

from evaluation.landmarks import load_fixtures
from evaluation.scoring import run
from rom import EventType, RomCapture

FIXTURES = {fixture.name: fixture for fixture in load_fixtures()}


def capture(name, joint, side, begin, view_guard):
    """Press Begin ``begin`` seconds into the recording and see what gets saved."""
    stream = FIXTURES[name].angle_stream(joint, side, view_guard=view_guard)
    return run(RomCapture(), [(t - begin, a, c) for t, a, c in stream if begin <= t <= begin + 20])


@pytest.mark.parametrize("joint", ["elbow", "shoulder"])
def test_arm_pointing_at_the_camera_saves_nothing(joint):
    # Supine shoulder external rotation: the upper arm points at the lens, the
    # projected elbow angle swings between 2 and 180 degrees at 0.98 visibility.
    name = "supine_assisted_shoulder_external_rotation"
    unguarded = capture(name, joint, "RIGHT", begin=0, view_guard=False)
    assert unguarded.type is EventType.CAPTURED and unguarded.peak_angle > 155  # a confident wrong number

    guarded = capture(name, joint, "RIGHT", begin=0, view_guard=True)
    assert guarded.type is EventType.FAILED


@pytest.mark.parametrize("begin, expected", [(19, 153.3), (31, 150.9), (43, 160.2)])
def test_clean_side_on_reps_are_unaffected(begin, expected):
    # Three clean shoulder abduction reps in the frontal plane.
    name = "wand_shoulder_abduction_pursuit_physical_therapy"
    for view_guard in (False, True):
        event = capture(name, "shoulder", "LEFT", begin, view_guard)
        assert event.type is EventType.CAPTURED
        assert event.peak_angle == pytest.approx(expected, abs=0.5)
