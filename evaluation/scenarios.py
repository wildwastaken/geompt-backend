"""The synthetic benchmark: what situations the capture logic is tested in.

Each scenario is a population of repetitions drawn from stated ranges. The
first six are situations the hackathon version met in practice or would meet
with real patients. The last two exist to keep the comparison honest: they
probe the price of the new algorithm's extra sensitivity.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

from evaluation.synth import NoiseSpec, RepSpec, Sample, make_trace

# Seeds below this are for tuning (the median-window sweep); the reported
# numbers use seeds from here up, which no parameter was ever tuned on.
TEST_SEED_OFFSET = 100_000


class Trace(NamedTuple):
    samples: List[Sample]
    truth: float  # the true peak angle (deg)
    fall_start: Optional[float] = None  # when the patient starts coming back down


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    why: str
    noise: str = "typical"  # typical | rough | worst_decile
    excursion: Tuple[float, float] = (40.0, 150.0)
    fps: Tuple[float, ...] = (30.0,)
    settle_from: Tuple[float, float] = (0.0, 0.0)
    fidget: Tuple[float, float] = (0.0, 0.0)


SCENARIOS: List[Scenario] = [
    Scenario(
        "standard_typical", "Standard rep, typical tracking",
        "The demo case: a healthy range of motion on a good webcam.",
    ),
    Scenario(
        "standard_rough", "Standard rep, rough tracking",
        "Noise of the 75th-percentile stream: loose clothing, poor light.",
        noise="rough",
    ),
    Scenario(
        "standard_worst", "Standard rep, worst-decile tracking",
        "Noise of the 90th-percentile stream: partial occlusion, lying down.",
        noise="worst_decile",
    ),
    Scenario(
        "limited_rom", "Stiff joint (16-24 deg of motion)",
        "The patients who most need tracking move the least.",
        excursion=(16.0, 24.0),
    ),
    Scenario(
        "settling", "Still getting into position at 'go'",
        "The countdown ends while the patient is lowering the limb 20-45 deg to the start position.",
        settle_from=(20.0, 45.0),
    ),
    Scenario(
        "slow_stream", "Slow connection (8-15 fps)",
        "A phone on home wifi does not deliver 30 frames a second.",
        fps=(8.0, 10.0, 12.0, 15.0),
    ),
    Scenario(
        "small_fidget", "Small fidget (6-14 deg) before the rep",
        "A posture shuffle that neither algorithm should mistake for the rep.",
        fidget=(6.0, 14.0),
    ),
    Scenario(
        "large_fidget", "Large fidget (15-19 deg) before the rep",
        "Too small for the original's 20 deg rule to notice, big enough to pass for a stiff patient's rep: the trade-off made visible.",
        fidget=(15.0, 19.0),
    ),
]


def draw_rep(scenario: Scenario, rng: random.Random) -> Tuple[RepSpec, float]:
    settle_from = rng.uniform(*scenario.settle_from)
    fidget = rng.uniform(*scenario.fidget)
    spec = RepSpec(
        baseline=rng.uniform(5.0, 25.0),
        excursion=rng.uniform(*scenario.excursion),
        rise_s=rng.uniform(1.0, 3.0),
        hold_s=rng.uniform(0.3, 2.5),
        fall_s=rng.uniform(1.0, 3.0),
        lead_in_s=rng.uniform(1.6, 2.6) if fidget else rng.uniform(0.5, 2.0),
        settle_from=settle_from,
        settle_s=rng.uniform(0.5, 1.5) if settle_from else 0.0,
        fidget_deg=fidget,
    )
    return spec, rng.choice(scenario.fps)


def traces(
    scenario: Scenario, noise_levels: Dict[str, NoiseSpec], count: int, seed_offset: int
) -> Iterator[Trace]:
    """Yield ``count`` traces for a scenario."""
    for i in range(count):
        seed = seed_offset + i
        spec, fps = draw_rep(scenario, random.Random(f"{scenario.key}-{seed}"))
        samples = make_trace(spec, noise_levels[scenario.noise], fps=fps, seed=seed)
        yield Trace(samples, spec.true_peak, spec.rise_start + spec.rise_s + spec.hold_s)


def quick_reps(count: int, seed_offset: int, jitter_sd: float) -> Iterator[Trace]:
    """Fast repetitions with no hold at the top: the worst case for a wide filter."""
    for i in range(count):
        rng = random.Random(f"quick-{seed_offset + i}")
        spec = RepSpec(
            baseline=rng.uniform(5.0, 25.0),
            excursion=rng.uniform(30.0, 120.0),
            rise_s=rng.uniform(0.6, 1.0),
            hold_s=0.0,
            fall_s=rng.uniform(0.6, 1.0),
        )
        samples = make_trace(spec, NoiseSpec(jitter_sd=jitter_sd), seed=seed_offset + i)
        yield Trace(samples, spec.true_peak, spec.rise_start + spec.rise_s)
