"""Automatic capture of a patient's peak range of motion (ROM).

The patient cannot press a button at the top of a repetition, so the server
has to decide on its own, from a noisy stream of joint angles, when a
repetition has peaked and what the peak was.

The rule, in one sentence:

    A repetition is a rise of at least 16 degrees above the lowest position
    seen so far, followed by coming back down by half of that rise (never
    less than 6 or more than 20 degrees) for a third of a second. The peak
    is the highest *median-filtered* angle in between.

Everything is measured in seconds, not frames, so the behaviour is the same
at 30 fps on a laptop and 10 fps on a slow phone connection.

This module is deliberately free of Flask, Socket.IO, OpenCV and MediaPipe:
it takes ``(time, angle, confidence)`` samples and returns events, which is
what makes it possible to replay recorded motion through it in ``evaluation/`` and
to unit-test every rule in ``tests/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .events import CaptureEvent, EventType
from .filters import RollingMedian


@dataclass(frozen=True)
class CaptureConfig:
    countdown_s: float = 3.0
    # Median window. 0.4 s is ~12 frames at 30 fps: it out-votes glitches of
    # up to 5 consecutive frames and adds ~200 ms of lag. Chosen by the sweep
    # in evaluation/REPORT.md, not by feel.
    smooth_window_s: float = 0.4
    # The sensitivity dial. Movements smaller than this are treated as
    # fidgeting, so this is also the smallest range of motion that can be
    # measured. 16 is the highest setting that still measures every
    # repetition in the benchmark's stiff-joint scenario (evaluation/REPORT.md,
    # "the dial"); one degree more starts locking those patients out. Lower it
    # for a patient known to have very limited motion.
    min_excursion_deg: float = 16.0
    # "Came back down" = dropped by this fraction of the rise, clamped to
    # [min_drop_deg, max_drop_deg]. For any rise of 40 degrees or more this
    # is the hackathon's fixed 20 degrees; below that it scales down, because
    # a patient with 18 degrees of motion can never drop 20.
    drop_fraction: float = 0.5
    min_drop_deg: float = 6.0
    max_drop_deg: float = 20.0
    # The drop must be sustained this long (was: 10 frames).
    confirm_s: float = 0.33
    # Losing the joint for longer than this in one stretch fails the attempt.
    # Same tolerance as the original at 30 fps (30 frames), but the original
    # counted missing frames cumulatively and never reset the counter.
    max_gap_s: float = 1.0
    # Never leave the patient staring at "Measuring..." forever.
    timeout_s: float = 30.0
    # Below this landmark visibility the peak is not trustworthy enough to save.
    min_peak_confidence: float = 0.5


class Phase(str, Enum):
    COUNTDOWN = "countdown"
    WAITING_FOR_RISE = "waiting_for_rise"
    PEAKING = "peaking"
    DONE = "done"


class RomCapture:
    """Feed it samples with :meth:`update`; it returns an event when something happens."""

    def __init__(self, config: Optional[CaptureConfig] = None) -> None:
        self.config = config or CaptureConfig()
        self.phase = Phase.COUNTDOWN
        self.filtered_angle: Optional[float] = None
        self.peak_angle: Optional[float] = None
        self.peak_time: Optional[float] = None
        self.peak_confidence: Optional[float] = None
        self._filter = RollingMedian(window_s=self.config.smooth_window_s)
        self._start_time: Optional[float] = None
        self._tracking_start: Optional[float] = None
        self._last_valid_time: Optional[float] = None
        self._lowest: Optional[float] = None  # lowest filtered angle so far
        self._below_since: Optional[float] = None

    # ------------------------------------------------------------------ API

    def countdown_remaining(self, t: float) -> float:
        """Seconds of countdown left (0 once tracking has started)."""
        if self.phase is not Phase.COUNTDOWN:
            return 0.0
        if self._start_time is None:
            return self.config.countdown_s
        return max(0.0, self.config.countdown_s - (t - self._start_time))

    def update(
        self, t: float, angle: Optional[float], confidence: Optional[float] = None
    ) -> Optional[CaptureEvent]:
        """Process one sample.

        ``angle`` is None when the joint was not detected in this frame.
        Returns ``TRACKING_STARTED`` once, then ``CAPTURED`` or ``FAILED``
        exactly once; None otherwise.
        """
        if self.phase is Phase.DONE:
            return None

        if self.phase is Phase.COUNTDOWN:
            if self._start_time is None:
                self._start_time = t
            if t - self._start_time < self.config.countdown_s:
                return None
            self.phase = Phase.WAITING_FOR_RISE
            self._tracking_start = t
            self._last_valid_time = t
            return CaptureEvent(type=EventType.TRACKING_STARTED, time=t)

        assert self._tracking_start is not None and self._last_valid_time is not None

        if t - self._tracking_start > self.config.timeout_s:
            return self._on_timeout(t)

        if angle is None:
            if t - self._last_valid_time > self.config.max_gap_s:
                return self._finish(EventType.FAILED, t, reason="landmarks_lost")
            return None
        self._last_valid_time = t

        filtered = self._filter.push(t, angle, confidence)
        if filtered is None:  # filter still warming up
            return None
        self.filtered_angle = filtered

        if self.phase is Phase.WAITING_FOR_RISE:
            # Follow the patient down while they settle into the start
            # position; a repetition only begins once they rise clearly
            # above the lowest point we have seen.
            if self._lowest is None or filtered < self._lowest:
                self._lowest = filtered
            if filtered - self._lowest >= self.config.min_excursion_deg:
                self.phase = Phase.PEAKING
                self._set_peak(t, filtered)
            return None

        # Phase.PEAKING
        assert self.peak_angle is not None and self._lowest is not None
        if filtered > self.peak_angle:
            self._set_peak(t, filtered)
            return None

        if filtered <= self.peak_angle - self._required_drop():
            if self._below_since is None:
                self._below_since = t
            elif t - self._below_since >= self.config.confirm_s:
                return self._capture(t)
        else:
            self._below_since = None
        return None

    # ------------------------------------------------------------ internals

    def _set_peak(self, t: float, filtered: float) -> None:
        self.peak_angle = filtered
        self.peak_time = t
        self.peak_confidence = self._filter.min_confidence()
        self._below_since = None

    def _required_drop(self) -> float:
        assert self.peak_angle is not None and self._lowest is not None
        rise = self.peak_angle - self._lowest
        drop = self.config.drop_fraction * rise
        return max(self.config.min_drop_deg, min(self.config.max_drop_deg, drop))

    def _on_timeout(self, t: float) -> CaptureEvent:
        # A patient holding a long stretch at the top has still shown us
        # their peak; someone who never moved has not.
        if self.phase is Phase.PEAKING:
            return self._capture(t)
        return self._finish(EventType.FAILED, t, reason="no_movement")

    def _capture(self, t: float) -> CaptureEvent:
        if (
            self.peak_confidence is not None
            and self.peak_confidence < self.config.min_peak_confidence
        ):
            return self._finish(EventType.FAILED, t, reason="low_confidence")
        return self._finish(EventType.CAPTURED, t)

    def _finish(
        self, kind: EventType, t: float, reason: Optional[str] = None
    ) -> CaptureEvent:
        self.phase = Phase.DONE
        captured = kind is EventType.CAPTURED
        rise = (
            self.peak_angle - self._lowest
            if self.peak_angle is not None and self._lowest is not None
            else None
        )
        return CaptureEvent(
            type=kind,
            time=t,
            peak_angle=self.peak_angle if captured else None,
            peak_time=self.peak_time if captured else None,
            confidence=self.peak_confidence,
            excursion=rise if captured else None,
            reason=reason,
        )
