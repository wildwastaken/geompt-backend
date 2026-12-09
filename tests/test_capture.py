"""Behaviour of the ROM auto-capture state machine, one rule per test.

Most tests run the same motion through the hackathon algorithm
(``LegacyCapture``) as well, to pin down exactly what changed and why.
"""

import pytest

from evaluation.synth import NoiseSpec, RepSpec, make_trace
from rom import CaptureConfig, EventType, LegacyCapture, Phase, RomCapture

QUIET = NoiseSpec(jitter_sd=0.0, timing_jitter=0.0)
REALISTIC = NoiseSpec(jitter_sd=1.0)


def run(capture, trace):
    """Feed a whole trace; return the terminal event (or None if it never ended)."""
    for t, angle, confidence in trace:
        event = capture.update(t, angle, confidence)
        if event is not None and event.type is not EventType.TRACKING_STARTED:
            return event
    return None


def inject(trace, at_time, value, frames=1):
    """Overwrite ``frames`` samples starting at ``at_time`` with ``value``."""
    out, left = [], 0
    for t, angle, confidence in trace:
        if left == 0 and t >= at_time and frames > 0:
            left, frames = frames, 0
        if left > 0:
            left -= 1
            out.append((t, value, confidence if value is not None else None))
        else:
            out.append((t, angle, confidence))
    return out


# --------------------------------------------------------------- happy path


def test_clean_rep_is_captured_at_its_peak():
    spec = RepSpec(baseline=20, excursion=100)
    event = run(RomCapture(), make_trace(spec, QUIET))
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(120.0, abs=0.5)
    assert event.excursion == pytest.approx(100.0, abs=0.5)
    # The peak was reached during the hold, and the capture fired during the fall.
    hold_start = spec.rise_start + spec.rise_s
    assert hold_start - 0.3 <= event.peak_time <= hold_start + spec.hold_s + 0.3
    assert event.time > hold_start + spec.hold_s


def test_realistic_jitter_stays_within_two_degrees():
    for seed in range(40):
        spec = RepSpec(baseline=15, excursion=90)
        event = run(RomCapture(), make_trace(spec, REALISTIC, seed=seed))
        assert event.type is EventType.CAPTURED
        assert abs(event.peak_angle - spec.true_peak) < 2.0


def test_emits_tracking_started_once_then_nothing_after_done():
    capture = RomCapture()
    events = [capture.update(t, a, c) for t, a, c in make_trace(RepSpec(20, 80), QUIET)]
    kinds = [e.type for e in events if e is not None]
    assert kinds == [EventType.TRACKING_STARTED, EventType.CAPTURED]
    assert capture.phase is Phase.DONE
    assert capture.update(999.0, 50.0, 0.9) is None


def test_countdown_remaining_counts_down():
    capture = RomCapture()
    assert capture.countdown_remaining(0.0) == 3.0
    capture.update(0.0, 20.0, 0.9)
    assert capture.countdown_remaining(1.0) == pytest.approx(2.0)
    capture.update(3.1, 20.0, 0.9)
    assert capture.countdown_remaining(3.2) == 0.0


def test_nothing_is_measured_during_the_countdown():
    # A big movement during "3, 2, 1" must not count as the repetition.
    trace = [(i / 30, 150.0 if 1.0 < i / 30 < 2.0 else 20.0, 0.9) for i in range(30 * 8)]
    assert run(RomCapture(CaptureConfig(timeout_s=4.0)), trace).reason == "no_movement"


# ------------------------------------------------- glitches (median vs mean)


def test_single_frame_glitch_at_the_top_does_not_inflate_the_peak():
    spec = RepSpec(baseline=20, excursion=100)  # true peak 120
    hold_middle = spec.rise_start + spec.rise_s + spec.hold_s / 2
    trace = inject(make_trace(spec, QUIET), hold_middle, 178.0, frames=1)

    new = run(RomCapture(), trace)
    assert new.type is EventType.CAPTURED
    assert new.peak_angle == pytest.approx(120.0, abs=0.5)

    old = run(LegacyCapture(), trace)
    assert old.type is EventType.CAPTURED
    # One bad frame out of five: (4*120 + 178) / 5 = 131.6
    assert old.peak_angle == pytest.approx(131.6, abs=0.5)


def test_glitch_dip_during_the_hold_does_not_end_the_rep_early():
    # The landmark flaps to ~10 degrees for 3 frames while the patient is
    # still on the way up; the rep must not be cut short at that point.
    spec = RepSpec(baseline=20, excursion=100, rise_s=2.0)
    mid_rise = spec.rise_start + 1.2
    trace = inject(make_trace(spec, QUIET), mid_rise, 10.0, frames=3)
    event = run(RomCapture(), trace)
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(120.0, abs=0.5)


# ------------------------------------------------------- limited-ROM patients


def test_small_range_of_motion_is_captured():
    spec = RepSpec(baseline=30, excursion=18)  # a stiff post-op joint
    trace = make_trace(spec, QUIET)

    new = run(RomCapture(), trace)
    assert new.type is EventType.CAPTURED
    assert new.peak_angle == pytest.approx(48.0, abs=0.5)

    # The original needs a 20 degree drop from the peak, which an 18 degree
    # movement can never produce: it would sit on "Measuring..." forever.
    assert run(LegacyCapture(), trace) is None


def test_movement_below_the_minimum_excursion_is_not_a_rep():
    spec = RepSpec(baseline=30, excursion=12)
    event = run(RomCapture(CaptureConfig(timeout_s=8.0)), make_trace(spec, QUIET))
    assert event.type is EventType.FAILED
    assert event.reason == "no_movement"


def test_the_sensitivity_dial_can_be_lowered_for_a_very_stiff_joint():
    spec = RepSpec(baseline=30, excursion=12)
    limited = CaptureConfig(min_excursion_deg=8.0)
    event = run(RomCapture(limited), make_trace(spec, QUIET))
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(42.0, abs=0.5)


def test_a_fidget_before_the_rep_is_ignored():
    # A 10 degree shuffle while getting comfortable, then the real rep.
    spec = RepSpec(baseline=20, excursion=90, lead_in_s=2.0, fidget_deg=10.0)
    event = run(RomCapture(), make_trace(spec, QUIET))
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(110.0, abs=0.5)


def test_required_drop_scales_with_the_rise():
    capture = RomCapture()
    for rise, expected in [(8, 6.0), (16, 8.0), (30, 15.0), (40, 20.0), (120, 20.0)]:
        capture._lowest, capture.peak_angle = 10.0, 10.0 + rise
        assert capture._required_drop() == pytest.approx(expected)


# ------------------------------------------------------ settling into position


def test_settling_into_position_is_not_mistaken_for_a_rep():
    # The countdown ends while the patient is still lowering their arm from
    # 60 to 20 degrees; then they do a real rep to 110.
    spec = RepSpec(baseline=20, excursion=90, settle_from=40, settle_s=1.2)
    trace = make_trace(spec, QUIET)

    new = run(RomCapture(), trace)
    assert new.type is EventType.CAPTURED
    assert new.peak_angle == pytest.approx(110.0, abs=0.5)

    # The original records the starting position as the "maximum" as soon as
    # the arm has come down 20 degrees.
    old = run(LegacyCapture(), trace)
    assert old.type is EventType.CAPTURED
    assert old.peak_angle < 65.0
    assert old.time < spec.rise_start


def test_second_effort_higher_than_the_first_wins():
    # 20 -> 80, dips to 72, pushes on to 100, comes down.
    def angle(t):
        knots = [(0, 20), (4, 20), (5.5, 80), (6.0, 72), (7.0, 100), (7.5, 100), (9, 20), (12, 20)]
        for (t0, a0), (t1, a1) in zip(knots, knots[1:]):
            if t0 <= t <= t1:
                return a0 + (a1 - a0) * (t - t0) / (t1 - t0)
        return 20.0

    trace = [(i / 30, angle(i / 30), 0.9) for i in range(30 * 12)]
    event = run(RomCapture(), trace)
    assert event.peak_angle == pytest.approx(100.0, abs=0.5)


# ------------------------------------------------------- frame-rate independence


@pytest.mark.parametrize("fps", [30.0, 15.0, 10.0, 8.0])
def test_same_motion_gives_same_peak_at_any_frame_rate(fps):
    spec = RepSpec(baseline=20, excursion=100)
    event = run(RomCapture(), make_trace(spec, QUIET, fps=fps))
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(120.0, abs=1.0)


def test_capture_latency_does_not_stretch_at_low_frame_rate():
    spec = RepSpec(baseline=20, excursion=100)
    fall_start = spec.rise_start + spec.rise_s + spec.hold_s
    delay = {}
    for fps in (30.0, 10.0):
        trace = make_trace(spec, QUIET, fps=fps)
        delay[fps] = (
            run(RomCapture(), trace).time - fall_start,
            run(LegacyCapture(), trace).time - fall_start,
        )
    new_30, old_30 = delay[30.0]
    new_10, old_10 = delay[10.0]
    # New: seconds-based, so roughly the same wait at any frame rate.
    assert abs(new_10 - new_30) < 0.25
    # Old: "10 frames below threshold" is 0.33 s at 30 fps but 1 s at 10 fps.
    assert old_10 - old_30 > 0.5


# ------------------------------------------------------------- failing loudly


def test_losing_the_joint_fails_fast_with_a_reason():
    spec = RepSpec(baseline=20, excursion=100)
    trace = make_trace(spec, QUIET)
    lost_from = spec.rise_start + 0.5
    trace = [(t, None, None) if t >= lost_from else (t, a, c) for t, a, c in trace]
    event = run(RomCapture(), trace)
    assert event.type is EventType.FAILED
    assert event.reason == "landmarks_lost"
    assert 1.0 <= event.time - lost_from < 1.2  # max_gap_s, not a 30 s timeout


def test_short_dropouts_are_tolerated():
    spec = RepSpec(baseline=20, excursion=100)
    trace = make_trace(spec, QUIET)
    for at in (spec.rise_start + 0.4, spec.rise_start + spec.rise_s + 0.2, spec.rise_start + 4.2):
        trace = inject(trace, at, None, frames=8)  # ~270 ms each
    event = run(RomCapture(), trace)
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(120.0, abs=1.0)


def test_scattered_dropouts_do_not_add_up_to_a_failure():
    # The original counted missing frames cumulatively and never reset: 30
    # scattered single-frame dropouts killed the attempt.
    spec = RepSpec(baseline=20, excursion=100, lead_in_s=1.0, rise_s=3.0, hold_s=3.0, fall_s=3.0)
    trace = [
        (t, None, None) if (i % 6 == 0 and t > 3.2) else (t, a, c)
        for i, (t, a, c) in enumerate(make_trace(spec, QUIET))
    ]
    assert run(LegacyCapture(), trace).reason == "missing_landmarks"
    new = run(RomCapture(), trace)
    assert new.type is EventType.CAPTURED
    assert new.peak_angle == pytest.approx(120.0, abs=1.0)


def test_low_confidence_at_the_peak_is_rejected():
    spec = RepSpec(baseline=20, excursion=100)
    hold_start = spec.rise_start + spec.rise_s
    trace = [
        (t, a, 0.4 if hold_start - 1.0 <= t <= hold_start + spec.hold_s else c)
        for t, a, c in make_trace(spec, QUIET)
    ]
    event = run(RomCapture(), trace)
    assert event.type is EventType.FAILED
    assert event.reason == "low_confidence"


def test_never_moving_times_out_instead_of_hanging():
    trace = [(i / 30, 20.0, 0.9) for i in range(30 * 40)]
    event = run(RomCapture(), trace)
    assert event.type is EventType.FAILED
    assert event.reason == "no_movement"
    assert event.time == pytest.approx(33.0, abs=0.2)  # 3 s countdown + 30 s
    # The original has no timeout at all.
    assert run(LegacyCapture(), trace) is None


def test_holding_a_long_stretch_still_yields_the_peak():
    # Rise to 110 and stay there (a 30-second hold): the peak is known even
    # though the patient never comes back down inside the time limit.
    spec = RepSpec(baseline=20, excursion=90, hold_s=60.0, tail_s=0.0)
    event = run(RomCapture(), make_trace(spec, QUIET))
    assert event.type is EventType.CAPTURED
    assert event.peak_angle == pytest.approx(110.0, abs=0.5)
