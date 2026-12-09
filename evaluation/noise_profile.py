"""Measure how noisy real MediaPipe joint angles are.

    python -m evaluation.noise_profile

For every (video, joint, side) angle stream in the fixtures this separates
three kinds of imperfection, because they need different defences:

* jitter   - small frame-to-frame wobble around the true angle
* glitches - the tracker briefly puts a landmark on the wrong body part,
             so the angle jumps by tens of degrees for a few frames
* dropouts - the joint is not detected at all for a short while

The synthetic benchmark uses the median / 75th / 90th percentile stream as
its "typical" / "rough" / "worst decile" noise levels, so its noise is
measured rather than assumed.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import numpy as np

from evaluation.landmarks import Sample, all_streams
from evaluation.synth import NoiseSpec

REFERENCE_WINDOW_S = 0.5  # centred median used as "what the joint was really doing"
GLITCH_THRESHOLD_DEG = 15.0  # further than this from the reference = a glitch
MAX_DROPOUT_S = 2.0  # longer gaps are scene cuts / leaving the frame, not dropouts
MIN_VALID_SAMPLES = 300
MIN_VALID_FRACTION = 0.5


def _runs(mask: np.ndarray) -> List[tuple]:
    """(start, end) index pairs of consecutive True values."""
    padded = np.concatenate([[False], mask, [False]]).astype(int)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def _centred_median(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)


def profile_stream(samples: List[Sample], fps: float) -> Optional[Dict]:
    angle = np.array([np.nan if a is None else a for _, a, _ in samples])
    valid = ~np.isnan(angle)
    if valid.sum() < MIN_VALID_SAMPLES or valid.mean() < MIN_VALID_FRACTION:
        return None
    window = int(round(REFERENCE_WINDOW_S * fps)) | 1
    residuals, glitch_lengths, glitch_sizes = [], [], []
    for start, end in _runs(valid):
        if end - start < window:
            continue
        residual = angle[start:end] - _centred_median(angle[start:end], window)
        residuals.append(residual)
        is_glitch = np.abs(residual) > GLITCH_THRESHOLD_DEG
        glitch_lengths += [e - s for s, e in _runs(is_glitch)]
        glitch_sizes += list(residual[is_glitch])
    if not residuals:
        return None
    residual = np.concatenate(residuals)
    minutes = len(residual) / fps / 60.0
    gaps = [e - s for s, e in _runs(~valid) if s > 0 and e < len(valid)]
    dropouts = [g / fps for g in gaps if g / fps <= MAX_DROPOUT_S]
    return dict(
        frames=int(len(residual)),
        jitter_sd=float(np.std(residual[np.abs(residual) <= GLITCH_THRESHOLD_DEG])),
        glitches_per_min=len(glitch_lengths) / minutes,
        glitch_frame_pct=100.0 * float(np.mean(np.abs(residual) > GLITCH_THRESHOLD_DEG)),
        dropouts_per_min=len(dropouts) / (valid.sum() / fps / 60.0),
        _glitch_lengths_s=[n / fps for n in glitch_lengths],
        _glitch_sizes=[float(x) for x in glitch_sizes],
        _dropout_lengths_s=dropouts,
    )


def measure() -> Dict:
    rows = []
    for label, fps, samples in all_streams():
        row = profile_stream(samples, fps)
        if row is not None:
            rows.append(dict(stream=label, **row))
    if not rows:
        raise SystemExit("No fixtures found. Run evaluation.extract_landmarks first.")

    def percentile(key: str, q: float) -> float:
        return float(np.percentile([r[key] for r in rows], q))

    sizes = np.abs(np.concatenate([r["_glitch_sizes"] for r in rows]))
    signs = np.concatenate([r["_glitch_sizes"] for r in rows]) > 0
    lengths = np.concatenate([r["_glitch_lengths_s"] for r in rows])
    dropout_lengths = np.concatenate([r["_dropout_lengths_s"] for r in rows])
    levels = {
        name: dict(
            jitter_sd=round(percentile("jitter_sd", q), 2),
            glitches_per_min=round(percentile("glitches_per_min", q), 1),
            dropouts_per_min=round(percentile("dropouts_per_min", q), 1),
        )
        for name, q in (("typical", 50), ("rough", 75), ("worst_decile", 90))
    }
    return dict(
        streams=len(rows),
        frames=int(sum(r["frames"] for r in rows)),
        levels=levels,
        glitch=dict(
            count=int(len(sizes)),
            median_deg=round(float(np.median(sizes)), 1),
            p90_deg=round(float(np.percentile(sizes, 90)), 1),
            max_deg=round(float(sizes.max()), 1),
            mean_excess_deg=round(float((sizes - GLITCH_THRESHOLD_DEG).mean()), 1),
            up_fraction=round(float(signs.mean()), 2),
            median_length_s=round(float(np.median(lengths)), 3),
            mean_length_s=round(float(lengths.mean()), 3),
            p90_length_s=round(float(np.percentile(lengths, 90)), 3),
            max_length_s=round(float(lengths.max()), 3),
        ),
        dropout=dict(
            count=int(len(dropout_lengths)),
            median_length_s=round(float(np.median(dropout_lengths)), 2),
            mean_length_s=round(float(dropout_lengths.mean()), 2),
            p90_length_s=round(float(np.percentile(dropout_lengths, 90)), 2),
        ),
        per_stream=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("_")} for r in rows],
    )


def noise_levels(profile: Dict) -> Dict[str, NoiseSpec]:
    """Turn the measured profile into the benchmark's three noise levels."""
    glitch, dropout = profile["glitch"], profile["dropout"]
    return {
        name: NoiseSpec(
            jitter_sd=level["jitter_sd"],
            glitches_per_min=level["glitches_per_min"],
            glitch_mean_s=glitch["mean_length_s"],
            glitch_max_s=glitch["max_length_s"],
            glitch_min_deg=GLITCH_THRESHOLD_DEG,
            glitch_mean_excess_deg=glitch["mean_excess_deg"],
            glitch_up_fraction=glitch["up_fraction"],
            dropouts_per_min=level["dropouts_per_min"],
            dropout_mean_s=dropout["mean_length_s"],
            dropout_max_s=MAX_DROPOUT_S,
        )
        for name, level in profile["levels"].items()
    }


if __name__ == "__main__":
    result = measure()
    print(json.dumps({k: v for k, v in result.items() if k != "per_stream"}, indent=2))
