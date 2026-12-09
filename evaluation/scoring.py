"""Run a capture algorithm over a trace and score the result against the truth."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Callable, Dict, Iterable, List, Optional

from rom import CaptureEvent, EventType

# A capture counts as correct within this many degrees. Five degrees is the
# classic rule of thumb for hand-held goniometry: Boone et al. (Phys Ther
# 1978) found that different testers need a change of more than 5-6 degrees
# before it means anything, and later studies put the figure at 6-10 degrees
# for the knee and up to 15 for the shoulder. "Within 5" is therefore at
# least as tight as the tool a clinician uses today.
TOLERANCE_DEG = 5.0


def run(capture, samples: Iterable) -> Optional[CaptureEvent]:
    """Feed samples until the algorithm ends the attempt; None if it never does."""
    for t, angle, confidence in samples:
        event = capture.update(t, angle, confidence)
        if event is not None and event.type is not EventType.TRACKING_STARTED:
            return event
    return None


@dataclass
class Outcome:
    label: str  # correct | too_low | too_high | no_result
    error: Optional[float] = None  # captured minus truth (deg)
    reason: Optional[str] = None  # why there was no result
    delay: Optional[float] = None  # seconds from start of the fall to the capture


def score(
    event: Optional[CaptureEvent], truth: float, fall_start: Optional[float] = None
) -> Outcome:
    if event is None:
        return Outcome("no_result", reason="never_finished")
    if event.type is EventType.FAILED:
        return Outcome("no_result", reason=event.reason)
    error = event.peak_angle - truth
    if abs(error) <= TOLERANCE_DEG:
        label = "correct"
    else:
        label = "too_high" if error > 0 else "too_low"
    delay = event.time - fall_start if fall_start is not None else None
    return Outcome(label, error=error, delay=delay)


def summarise(outcomes: List[Outcome]) -> Dict:
    n = len(outcomes)
    errors = [abs(o.error) for o in outcomes if o.error is not None]
    signed = [o.error for o in outcomes if o.error is not None]
    delays = [o.delay for o in outcomes if o.delay is not None and o.label == "correct"]
    reasons: Dict[str, int] = {}
    for o in outcomes:
        if o.reason:
            reasons[o.reason] = reasons.get(o.reason, 0) + 1

    def pct(label: str) -> float:
        return round(100.0 * sum(o.label == label for o in outcomes) / n, 1)

    return dict(
        n=n,
        correct_pct=pct("correct"),
        too_low_pct=pct("too_low"),
        too_high_pct=pct("too_high"),
        no_result_pct=pct("no_result"),
        median_abs_error_deg=round(median(errors), 2) if errors else None,
        p95_abs_error_deg=round(sorted(errors)[int(0.95 * (len(errors) - 1))], 2) if errors else None,
        mean_signed_error_deg=round(sum(signed) / len(signed), 2) if signed else None,
        worst_underestimate_deg=round(min(signed), 2) if signed else None,
        median_capture_delay_s=round(median(delays), 2) if delays else None,
        no_result_reasons=reasons,
    )


def compare(
    traces: Iterable, algorithms: Dict[str, Callable[[], object]]
) -> Dict[str, Dict]:
    """``traces`` yields (samples, truth, fall_start); returns a summary per algorithm."""
    traces = list(traces)
    return {
        name: summarise([score(run(factory(), t[0]), t[1], t[2]) for t in traces])
        for name, factory in algorithms.items()
    }
