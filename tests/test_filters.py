import pytest

from rom.filters import RollingMedian


def feed(f, values, fps=30.0, start=0.0):
    out = []
    for i, v in enumerate(values):
        out.append(f.push(start + i / fps, v))
    return out


def test_warms_up_before_reporting():
    f = RollingMedian(window_s=0.25, min_samples=3)
    assert feed(f, [10, 10, 10]) == [None, None, 10.0]


def test_single_frame_glitch_is_ignored():
    f = RollingMedian(window_s=0.25)
    out = feed(f, [90] * 10 + [5] + [90] * 10)
    assert all(v == 90.0 for v in out if v is not None)


def test_three_frame_glitch_is_ignored_at_30fps():
    f = RollingMedian(window_s=0.25)  # ~8 samples at 30 fps
    out = feed(f, [90] * 10 + [170, 170, 170] + [90] * 10)
    assert max(v for v in out if v is not None) == 90.0


def test_mean_would_have_been_dragged_by_the_same_glitch():
    # Documents why the hackathon's 5-frame mean was replaced.
    values = [90] * 10 + [170] + [90] * 10
    window, worst = [], 0.0
    for v in values:
        window.append(v)
        window[:] = window[-5:]
        worst = max(worst, sum(window) / len(window))
    assert worst == pytest.approx(106.0)  # 16 degrees of phantom motion


def test_window_is_time_based():
    f = RollingMedian(window_s=0.25, min_samples=3)
    # 30 fps: after a step change the output flips once more than half of the
    # 0.25 s window has seen the new value, i.e. within ~0.15 s.
    out = feed(f, [0] * 30 + [100] * 30, fps=30.0)
    first_high = next(i for i, v in enumerate(out) if v == 100.0)
    assert 30 < first_high <= 30 + 5


def test_slow_stream_still_votes_with_three_samples():
    f = RollingMedian(window_s=0.25, min_samples=3)
    out = feed(f, [50, 50, 50, 170, 50, 50], fps=8.0)  # 125 ms apart
    assert all(v == 50.0 for v in out if v is not None)


def test_resets_after_a_long_gap():
    f = RollingMedian(window_s=0.25, min_samples=3, reset_gap_s=0.5)
    feed(f, [10, 10, 10, 10])
    # 2 s later the pose is different; stale samples must not be mixed in.
    assert f.push(2.0, 150.0) is None
    assert f.push(2.03, 150.0) is None
    assert f.push(2.06, 150.0) == 150.0


def test_min_confidence_tracks_the_window():
    f = RollingMedian(window_s=0.25, min_samples=3)
    f.push(0.00, 10, 0.9)
    f.push(0.03, 10, 0.4)
    f.push(0.06, 10, 0.8)
    assert f.min_confidence() == pytest.approx(0.4)
