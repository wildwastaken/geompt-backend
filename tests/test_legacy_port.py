"""``rom.legacy.LegacyCapture`` must behave exactly like the code that ran at HackMIT.

The evaluation compares the new capture algorithm against the old one, so the
comparison is only honest if the "old one" really is the old one. This test
drives the port and a verbatim copy of the original handler logic
(``reference_legacy.py``) with the same random streams and requires identical
outcomes on every frame.
"""

import random

import pytest

from rom import EventType, LegacyCapture
from tests import reference_legacy


def random_stream(seed, n=900):
    """A messy stream: plateaus, ramps, spikes, missing frames, varying confidence."""
    rng = random.Random(seed)
    t, angle = 0.0, rng.uniform(5, 170)
    for _ in range(n):
        t += rng.uniform(0.02, 0.12)
        roll = rng.random()
        if roll < 0.05:
            angle = rng.uniform(0, 180)  # jump
        else:
            angle = max(0.0, min(180.0, angle + rng.gauss(0, 6)))
        if rng.random() < 0.06:
            yield t, None, None
        else:
            yield t, angle, rng.choice([0.2, 0.35, 0.45, 0.6, 0.9, 0.99])


@pytest.mark.parametrize("seed", range(300))
def test_port_matches_original_frame_for_frame(seed):
    port, state = LegacyCapture(), reference_legacy.new_state()
    for t, angle, confidence in random_stream(seed):
        expected = reference_legacy.step(state, t, angle, confidence)
        event = port.update(t, angle, confidence)
        if expected is None:
            assert event is None
            continue
        assert event is not None
        if expected[0] == "captured":
            assert event.type is EventType.CAPTURED
            assert event.peak_angle == expected[1]
            assert event.peak_time == expected[2]
        else:
            assert event.type is EventType.FAILED
            assert event.reason == expected[1]
        break  # the original popped the state here


def test_the_random_streams_exercise_every_outcome():
    outcomes = set()
    for seed in range(300):
        state = reference_legacy.new_state()
        for t, angle, confidence in random_stream(seed):
            result = reference_legacy.step(state, t, angle, confidence)
            if result is not None:
                outcomes.add(result[0] if result[0] == "captured" else result[1])
                break
        else:
            outcomes.add("no_result")
    assert {"captured", "low_confidence", "missing_landmarks"} <= outcomes
