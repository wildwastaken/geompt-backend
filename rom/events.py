"""Events emitted by the capture state machines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class EventType(str, Enum):
    TRACKING_STARTED = "tracking_started"  # countdown finished
    CAPTURED = "captured"  # a repetition's peak was measured
    FAILED = "failed"  # the attempt ended without a trustworthy number


@dataclass(frozen=True)
class CaptureEvent:
    type: EventType
    time: float  # when the event fired (seconds, same clock as the samples)
    peak_angle: Optional[float] = None  # degrees
    peak_time: Optional[float] = None  # when the peak happened
    confidence: Optional[float] = None  # landmark visibility at the peak
    excursion: Optional[float] = None  # rise from start position to peak
    reason: Optional[str] = None  # machine-readable failure reason
