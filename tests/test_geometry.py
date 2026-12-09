import math

import pytest

from rom.geometry import angle_from_horizontal, joint_angle


def test_right_angle():
    assert joint_angle([1, 0], [0, 0], [0, 1]) == pytest.approx(90.0)


def test_straight_limb_is_180():
    assert joint_angle([-1, 0], [0, 0], [2, 0]) == pytest.approx(180.0)


def test_folded_limb_is_0():
    assert joint_angle([1, 0], [0, 0], [3, 0]) == pytest.approx(0.0)


@pytest.mark.parametrize("degrees", [5, 30, 45, 90, 120, 175])
def test_known_angles(degrees):
    c = [math.cos(math.radians(degrees)), math.sin(math.radians(degrees))]
    assert joint_angle([1, 0], [0, 0], c) == pytest.approx(degrees, abs=1e-6)


def test_scale_and_translation_invariant():
    # The same pose seen at a different resolution / position gives the same angle.
    a, b, c = [3.0, 1.0], [1.0, 1.0], [1.0, 4.0]
    moved = [[100 + 720 * x, 50 + 720 * y] for x, y in (a, b, c)]
    assert joint_angle(a, b, c) == pytest.approx(joint_angle(*moved))


def test_works_in_3d():
    assert joint_angle([1, 0, 0], [0, 0, 0], [0, 0, 1]) == pytest.approx(90.0)


def test_degenerate_limb_returns_none():
    # Two landmarks on top of each other do not define a direction.
    assert joint_angle([0, 0], [0, 0], [1, 1]) is None
    assert joint_angle([1, 1], [0, 0], [0, 0]) is None


def test_never_nan_for_collinear_points():
    # Floating point can push the cosine slightly past 1; arccos would give NaN.
    angle = joint_angle([0.1, 0.1], [0.2, 0.2], [0.3, 0.3])
    assert angle == pytest.approx(180.0)
    assert not math.isnan(angle)


def test_angle_from_horizontal_mirrors_for_the_other_arm():
    elbow, wrist_up_right = [0.0, 0.0], [1.0, -1.0]  # image y grows downward
    assert angle_from_horizontal(elbow, wrist_up_right, toward_positive_x=True) == pytest.approx(45.0)
    assert angle_from_horizontal(elbow, wrist_up_right, toward_positive_x=False) == pytest.approx(135.0)
    wrist_up_left = [-1.0, -1.0]
    assert angle_from_horizontal(elbow, wrist_up_left, toward_positive_x=False) == pytest.approx(45.0)
