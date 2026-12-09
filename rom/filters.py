"""Small real-time filters for noisy joint-angle streams."""

from __future__ import annotations

from collections import deque
from statistics import median
from typing import Deque, Optional, Tuple


class RollingMedian:
    """Median of the samples from the last ``window_s`` seconds.

    Why a median and not the hackathon's 5-frame mean: pose estimators do not
    fail gently. A landmark occasionally jumps to the wrong limb for a frame
    or two, which shows up as a spike in the angle (in the repo's real pose
    output: about 25 degrees at the median, up to about 150). A mean lets
    one spike drag the output by spike/5; a median ignores it completely as
    long as fewer than half of the samples in the window are bad.

    Why seconds and not frames: the server does not see a fixed frame rate.
    A frame-count window silently becomes a longer or shorter time window
    whenever the client or network slows down.
    """

    def __init__(
        self, window_s: float = 0.25, min_samples: int = 3, reset_gap_s: float = 0.5
    ) -> None:
        self.window_s = window_s
        self.min_samples = min_samples
        self.reset_gap_s = reset_gap_s
        self._samples: Deque[Tuple[float, float, Optional[float]]] = deque()

    def push(
        self, t: float, value: float, confidence: Optional[float] = None
    ) -> Optional[float]:
        """Add a sample; returns the filtered value, or None while warming up."""
        # After a long gap the old samples describe a different pose. Start
        # over instead of mixing them with the new ones.
        if self._samples and t - self._samples[-1][0] > self.reset_gap_s:
            self._samples.clear()
        self._samples.append((t, value, confidence))
        # Drop samples that fell out of the time window, but always keep
        # ``min_samples`` so a slow stream (e.g. 8 fps) can still out-vote a
        # single glitch.
        while (
            len(self._samples) > self.min_samples
            and self._samples[0][0] <= t - self.window_s
        ):
            self._samples.popleft()
        if len(self._samples) < self.min_samples:
            return None
        return float(median(v for _, v, _ in self._samples))

    def min_confidence(self) -> Optional[float]:
        """Lowest confidence among the samples currently in the window."""
        confidences = [c for _, _, c in self._samples if c is not None]
        return min(confidences) if confidences else None

    def clear(self) -> None:
        self._samples.clear()
