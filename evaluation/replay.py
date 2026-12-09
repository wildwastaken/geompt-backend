"""Replay real repetitions from the fixtures through the capture algorithms.

The fixtures are instructional videos, not patient sessions, so nobody
pressed "Begin" before each repetition and there is no ground truth. This
module does the next best thing, mechanically and without hand-picking:

1. Build a hindsight reference for each angle stream: a 0.7 s centred median,
   i.e. the plateau a person would read off a plot of the whole recording.
2. Call every peak of that reference with at least 20 degrees of prominence
   a repetition (same bar as the hackathon's 20 degree rule).
3. For each one, pretend the patient pressed "Begin" 3.5 s before the rise,
   feed the raw frames to the algorithm, and compare what it captured with
   the reference peak.

Because the reference is itself a median filter it is biased towards the new
algorithm, so these numbers are a sanity check on real pose noise, not the
headline. The synthetic benchmark, where the truth is exact, is the headline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List

import numpy as np
from scipy.signal import find_peaks

from evaluation.landmarks import Sample, all_streams
from evaluation.noise_profile import _centred_median, _runs

REFERENCE_WINDOW_S = 0.7
MIN_PROMINENCE_DEG = 20.0
MAX_BRIDGED_GAP_S = 0.3  # the reference interpolates across gaps up to this long
LEAD_TIME_S = 3.5  # "Begin" is pressed this long before the rise starts
TAIL_S = 4.0


@dataclass
class RealRep:
    stream: str
    peak_time: float
    reference_peak: float
    prominence: float
    samples: List[Sample]  # re-timed so the button press is t = 0
    start_time: float  # where the excerpt starts in the original recording


def find_reps(label: str, fps: float, samples: List[Sample]) -> Iterator[RealRep]:
    times = np.array([t for t, _, _ in samples])
    angle = np.array([np.nan if a is None else a for _, a, _ in samples])
    valid = ~np.isnan(angle)
    if valid.sum() < 150:
        return
    index = np.arange(len(angle))
    filled = np.interp(index, index[valid], angle[valid])
    usable = np.ones(len(angle), dtype=bool)
    for start, end in _runs(~valid):
        if (end - start) / fps > MAX_BRIDGED_GAP_S:
            usable[start:end] = False
    reference = _centred_median(filled, int(round(REFERENCE_WINDOW_S * fps)) | 1)
    searchable = np.where(usable, reference, -1e3)
    peaks, properties = find_peaks(searchable, prominence=MIN_PROMINENCE_DEG, distance=int(fps))
    for peak, prominence in zip(peaks, properties["prominences"]):
        if not usable[peak] or prominence > 500:  # "prominence" against a data gap
            continue
        # The repetition spans the samples within 90% of the prominence of the peak.
        floor = reference[peak] - 0.9 * prominence
        left = peak
        while left > 0 and usable[left - 1] and reference[left - 1] > floor:
            left -= 1
        right = peak
        while right < len(angle) - 1 and usable[right + 1] and reference[right + 1] > floor:
            right += 1
        if not usable[max(left - 1, 0)] or not usable[min(right + 1, len(angle) - 1)]:
            continue  # cut off by a scene change or lost tracking
        around = slice(max(0, left - int(fps)), min(len(angle), right + int(fps)))
        if usable[around].mean() < 0.98:
            continue
        begin = times[left] - LEAD_TIME_S
        if begin < 0:
            continue  # not enough recording before the rise for the countdown
        end = min(times[-1], times[right] + TAIL_S)
        excerpt = [
            (t - begin, a, c) for t, a, c in samples if begin <= t <= end
        ]
        yield RealRep(label, float(times[peak]), float(reference[peak]), float(prominence), excerpt, float(begin))


def all_reps() -> List[RealRep]:
    reps: List[RealRep] = []
    for label, fps, samples in all_streams():
        reps.extend(find_reps(label, fps, samples))
    return reps
