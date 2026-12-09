"""Synthetic repetitions with exact ground truth.

A real webcam session never tells you what the true peak angle was, so it
cannot be used to score a capture algorithm. Here the peak is known by
construction, and noise is layered on top to mimic what MediaPipe actually
produces. The noise levels are not guesses: ``evaluation/noise_profile.py``
measures them on the pose traces in ``evaluation/fixtures``.

A trace is a list of ``(time_s, angle_deg_or_None, confidence)`` samples,
which is exactly what both capture state machines consume.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

Sample = Tuple[float, Optional[float], Optional[float]]

COUNTDOWN_S = 3.0


@dataclass(frozen=True)
class RepSpec:
    """One repetition: rest -> rise -> hold -> fall -> rest."""

    baseline: float  # resting joint angle (deg)
    excursion: float  # rise from rest to peak (deg)
    rise_s: float = 1.5
    hold_s: float = 1.0
    fall_s: float = 1.5
    lead_in_s: float = 1.0  # rest between end of countdown and start of rise
    tail_s: float = 4.0  # rest after the fall
    # "Still getting into position when the countdown ends": the patient
    # starts ``settle_from`` degrees above rest and takes ``settle_s`` seconds
    # after the countdown to come down to the start position.
    settle_from: float = 0.0
    settle_s: float = 0.0
    # A small shuffle (up and back down) in the middle of the lead-in, e.g.
    # the patient adjusting their posture before the real repetition.
    fidget_deg: float = 0.0
    fidget_s: float = 0.8

    @property
    def true_peak(self) -> float:
        return self.baseline + self.excursion

    @property
    def rise_start(self) -> float:
        return COUNTDOWN_S + self.settle_s + self.lead_in_s

    @property
    def duration(self) -> float:
        return self.rise_start + self.rise_s + self.hold_s + self.fall_s + self.tail_s


@dataclass(frozen=True)
class NoiseSpec:
    """Noise is specified per second / per minute so it means the same at any fps."""

    jitter_sd: float = 0.8  # Gaussian jitter on every frame (deg)
    glitches_per_min: float = 0.0  # landmark mis-tracks ("the wrist jumped to the hip")
    # Glitch duration is exponential with this mean, capped at glitch_max_s:
    # most are one or two frames, a few last long enough to defeat any filter.
    glitch_mean_s: float = 0.09
    glitch_max_s: float = 0.47
    # A glitch moves the angle by at least this much...
    glitch_min_deg: float = 15.0
    # ...plus an exponentially distributed excess with this mean. Measured on
    # the fixtures: median glitch 25 deg, 90th percentile 77 deg.
    glitch_mean_excess_deg: float = 22.0
    glitch_up_fraction: float = 0.45
    dropouts_per_min: float = 0.0  # joint not detected at all
    dropout_mean_s: float = 0.5  # exponential, capped at dropout_max_s
    dropout_max_s: float = 2.0
    confidence: float = 0.9
    timing_jitter: float = 0.1  # +-10% frame interval jitter


def _min_jerk(x: float) -> float:
    """Smooth 0->1 ramp; human point-to-point movements look like this."""
    x = max(0.0, min(1.0, x))
    return 10 * x**3 - 15 * x**4 + 6 * x**5


def clean_angle(spec: RepSpec, t: float) -> float:
    """The noise-free joint angle at time ``t`` (t=0 is the button press)."""
    angle = spec.baseline
    if spec.settle_from > 0 and spec.settle_s > 0:
        settle_end = COUNTDOWN_S + spec.settle_s
        settle_start = COUNTDOWN_S - 0.5
        progress = (t - settle_start) / (settle_end - settle_start)
        angle += spec.settle_from * (1.0 - _min_jerk(progress))
    t_rise = spec.rise_start
    if spec.fidget_deg > 0:
        fidget_start = t_rise - spec.lead_in_s / 2 - spec.fidget_s / 2
        phase = (t - fidget_start) / spec.fidget_s
        if 0.0 < phase < 1.0:
            up_then_down = phase * 2 if phase < 0.5 else (1.0 - phase) * 2
            angle += spec.fidget_deg * _min_jerk(up_then_down)
    t_hold = t_rise + spec.rise_s
    t_fall = t_hold + spec.hold_s
    if t_rise <= t < t_hold:
        angle += spec.excursion * _min_jerk((t - t_rise) / spec.rise_s)
    elif t_hold <= t < t_fall:
        angle += spec.excursion
    elif t >= t_fall:
        angle += spec.excursion * (1.0 - _min_jerk((t - t_fall) / spec.fall_s))
    return angle


def make_trace(
    spec: RepSpec, noise: NoiseSpec, fps: float = 30.0, seed: int = 0
) -> List[Sample]:
    """Sample the repetition at ``fps`` and corrupt it with ``noise``."""
    rng = random.Random(seed)
    glitch_start_p = noise.glitches_per_min / 60.0 / fps
    dropout_start_p = noise.dropouts_per_min / 60.0 / fps
    samples: List[Sample] = []
    t = 0.0
    glitch_until, glitch_offset = -1.0, 0.0
    dropout_until = -1.0
    while t < spec.duration:
        angle: Optional[float] = clean_angle(spec, t) + rng.gauss(0.0, noise.jitter_sd)

        if t >= glitch_until and rng.random() < glitch_start_p:
            glitch_until = t + min(noise.glitch_max_s, rng.expovariate(1.0 / noise.glitch_mean_s))
            size = noise.glitch_min_deg + rng.expovariate(1.0 / noise.glitch_mean_excess_deg)
            glitch_offset = size if rng.random() < noise.glitch_up_fraction else -size
            angle += glitch_offset
        elif t < glitch_until:
            angle += glitch_offset
        angle = max(0.0, min(180.0, angle))

        if t >= dropout_until and rng.random() < dropout_start_p:
            dropout_until = t + min(noise.dropout_max_s, rng.expovariate(1.0 / noise.dropout_mean_s))
        if t < dropout_until:
            angle = None

        samples.append((t, angle, noise.confidence if angle is not None else None))
        jitter = 1.0 + rng.uniform(-noise.timing_jitter, noise.timing_jitter)
        t += jitter / fps
    return samples
