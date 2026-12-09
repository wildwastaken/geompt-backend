"""The original HackMIT auto-capture logic, ported line-for-line.

At the hackathon this logic lived inline in the ``send_frame`` Socket.IO
handler in ``main.py`` (upstream commit 55a48e9, lines 285-372), tangled up
with frame encoding and Firebase uploads, which made it impossible to test.
The capture logic at that commit (Hector's April 2025 cleanup) is the logic
that ran at HackMIT: diffed against the last September 2024 version of
``main.py`` (commit 275b3d0, Sep 15 2024), the handler differs only in
variable names, logging and JPEG quality.

It is preserved here *unchanged in behaviour* for one reason: so the
evaluation harness in ``evaluation/`` can replay the exact same motion through the
old algorithm and the new one (``rom.capture.RomCapture``) and report the
difference with numbers instead of opinions. The server does not use this
class.

Quirks that are reproduced on purpose (each is covered by a test):

* Every window is counted in frames, so behaviour changes with frame rate.
* ``missing_landmarks_counter`` never resets: 30 missing frames in total,
  not 30 in a row, fail the measurement.
* The capture only fires after a fixed 20 degree drop from the peak, so a
  patient with less than 20 degrees of motion can never complete one.
* Low confidence is only checked after the whole repetition is finished.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .events import CaptureEvent, EventType

# Values copied from the original handler and opencv_logic.py.
COUNTDOWN_SECONDS = 3
ANGLE_HISTORY_SIZE = 5  # frames in the moving average
DROP_DEGREES = 20  # how far below the peak counts as "coming back down"
REQUIRED_BELOW_THRESHOLD_FRAMES = 10
MAX_MISSING_LANDMARK_FRAMES = 30
FRAME_CONFIDENCE_THRESHOLD = 0.3  # opencv_logic: below this, no angle is produced
SAVE_CONFIDENCE_THRESHOLD = 0.5  # save_measurement: below this, the result is discarded


@dataclass
class LegacyCapture:
    """Frame-driven port of the hackathon state machine."""

    measurement_started: bool = False
    countdown_started: bool = True
    countdown_start_time: Optional[float] = None
    max_angle: Optional[float] = None
    max_angle_time: Optional[float] = None
    max_angle_confidence: Optional[float] = None
    below_threshold_counter: int = 0
    missing_landmarks_counter: int = 0
    finished: bool = False

    def __post_init__(self) -> None:
        self.angle_history: List[float] = []

    def update(
        self, t: float, angle: Optional[float], confidence: Optional[float]
    ) -> Optional[CaptureEvent]:
        """Feed one frame; returns an event when the measurement ends."""
        if self.finished:
            return None

        # opencv_logic.process_frame returned angle=None below this visibility.
        if confidence is not None and confidence < FRAME_CONFIDENCE_THRESHOLD:
            angle = None

        if self.countdown_started:
            if self.countdown_start_time is None:
                self.countdown_start_time = t
            remaining = COUNTDOWN_SECONDS - (t - self.countdown_start_time)
            if remaining <= 0:
                self.countdown_started = False
                self.measurement_started = True
            return None

        if not self.measurement_started:
            return None

        if angle is None:
            self.missing_landmarks_counter += 1
            if self.missing_landmarks_counter >= MAX_MISSING_LANDMARK_FRAMES:
                return self._finish(EventType.FAILED, t, reason="missing_landmarks")
            return None

        self.angle_history.append(angle)
        if len(self.angle_history) > ANGLE_HISTORY_SIZE:
            self.angle_history.pop(0)
        smoothed = sum(self.angle_history) / len(self.angle_history)

        if self.max_angle is None or smoothed > self.max_angle:
            self.max_angle = smoothed
            self.max_angle_time = t
            self.max_angle_confidence = confidence
            self.below_threshold_counter = 0
        elif self.max_angle - smoothed >= DROP_DEGREES:
            self.below_threshold_counter += 1
            if self.below_threshold_counter >= REQUIRED_BELOW_THRESHOLD_FRAMES:
                if (
                    self.max_angle_confidence is None
                    or self.max_angle_confidence < SAVE_CONFIDENCE_THRESHOLD
                ):
                    return self._finish(EventType.FAILED, t, reason="low_confidence")
                return self._finish(EventType.CAPTURED, t)
        else:
            self.below_threshold_counter = 0
        return None

    def _finish(
        self, kind: EventType, t: float, reason: Optional[str] = None
    ) -> CaptureEvent:
        self.finished = True
        self.measurement_started = False
        return CaptureEvent(
            type=kind,
            time=t,
            peak_angle=self.max_angle if kind is EventType.CAPTURED else None,
            peak_time=self.max_angle_time if kind is EventType.CAPTURED else None,
            confidence=self.max_angle_confidence,
            reason=reason,
        )
