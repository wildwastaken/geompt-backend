"""Evaluate the ROM auto-capture: hackathon logic vs. the hardened one.

    python -m evaluation.run_eval            # full run, rewrites results/ and REPORT.md
    python -m evaluation.run_eval --reps 100 --sweep-reps 50 --no-write   # quick smoke run (CI)

Three parts, in increasing order of realism and decreasing order of rigour:

1. Synthetic benchmark - exact ground truth, noise levels measured from real
   pose output. This is where the headline numbers come from.
2. Parameter sweeps on separate "dev" seeds - how the two tunable choices
   (median window, sensitivity floor) were made, including what each costs.
3. Replay of every repetition found in the real fixtures - no ground truth,
   only a hindsight reference; a sanity check that the synthetic story holds
   on real pose noise.
4. Sensitivity - how much two published numbers depend on choices made in
   the simulator rather than measured (the fidget's duration, the stiff-joint
   band's lower edge).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
from typing import Callable, Dict

from evaluation import noise_profile, replay, scenarios
from evaluation.synth import make_trace
from evaluation.scoring import TOLERANCE_DEG, compare, run, score, summarise
from rom import CaptureConfig, LegacyCapture, RomCapture

HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "results")

ALGORITHMS: Dict[str, Callable[[], object]] = {
    "hackathon": LegacyCapture,
    "hardened": RomCapture,
}
WINDOWS_S = [0.15, 0.25, 0.33, 0.4, 0.5, 0.6, 0.8]
FLOORS_DEG = [8.0, 10.0, 12.0, 14.0, 15.0, 16.0, 17.0, 18.0, 20.0]
FIDGET_DURATIONS_S = [0.8, 1.2, 1.6]  # the scenario's own fidget lasts 0.8 s
SENSITIVITY_FLOORS_DEG = [15.0, 16.0, 18.0]
STIFF_BANDS_DEG = [(16.0, 24.0), (12.0, 24.0), (12.0, 16.0)]  # the scenario's own band is 16-24
BY_KEY = {s.key: s for s in scenarios.SCENARIOS}


def synthetic_benchmark(levels, reps: int) -> Dict:
    out = {}
    for scenario in scenarios.SCENARIOS:
        traces = scenarios.traces(scenario, levels, reps, scenarios.TEST_SEED_OFFSET)
        out[scenario.key] = dict(title=scenario.title, why=scenario.why, **compare(traces, ALGORITHMS))
    return out


def _evaluate(factory, traces) -> Dict:
    return summarise([score(run(factory(), t.samples), t.truth, t.fall_start) for t in traces])


def window_sweep(levels, reps: int) -> Dict:
    """Dev seeds only: how wide should the median window be?

    Wider rejects longer glitches (fewer wrong numbers under bad tracking)
    but flattens a fast repetition that is not held at the top.
    """
    out = {}
    jitter = levels["typical"].jitter_sd
    for window in WINDOWS_S:
        factory = lambda w=window: RomCapture(CaptureConfig(smooth_window_s=w))
        rough = _evaluate(factory, scenarios.traces(BY_KEY["standard_rough"], levels, reps, 0))
        worst = _evaluate(factory, scenarios.traces(BY_KEY["standard_worst"], levels, reps, 0))
        quick = _evaluate(factory, scenarios.quick_reps(reps, 0, jitter))
        typical = _evaluate(factory, scenarios.traces(BY_KEY["standard_typical"], levels, reps, 0))
        out[str(window)] = dict(
            rough_wrong_pct=round(rough["too_low_pct"] + rough["too_high_pct"], 1),
            worst_decile_wrong_pct=round(worst["too_low_pct"] + worst["too_high_pct"], 1),
            quick_rep_worst_underestimate_deg=quick["worst_underestimate_deg"],
            quick_rep_correct_pct=quick["correct_pct"],
            median_capture_delay_s=typical["median_capture_delay_s"],
        )
    return out


def floor_sweep(levels, reps: int) -> Dict:
    """Dev seeds only: the sensitivity dial and what each setting costs."""
    out = {}
    for floor in FLOORS_DEG:
        factory = lambda f=floor: RomCapture(CaptureConfig(min_excursion_deg=f))
        out[str(floor)] = {
            key: _evaluate(factory, scenarios.traces(BY_KEY[key], levels, reps, 0))["correct_pct"]
            for key in ("limited_rom", "small_fidget", "large_fidget")
        }
    return out


def _variant_traces(scenario, levels, reps: int, seed_offset: int, **rep_overrides):
    """Like scenarios.traces(), with fields of every drawn RepSpec overridden."""
    for i in range(reps):
        seed = seed_offset + i
        spec, fps = scenarios.draw_rep(scenario, random.Random(f"{scenario.key}-{seed}"))
        spec = dataclasses.replace(spec, **rep_overrides) if rep_overrides else spec
        samples = make_trace(spec, levels[scenario.noise], fps=fps, seed=seed)
        yield scenarios.Trace(samples, spec.true_peak, spec.rise_start + spec.rise_s + spec.hold_s)


def sensitivity(levels, reps: int) -> Dict:
    """Held-out seeds: how two published numbers move with simulator choices.

    Nothing here is tuned; it reports how much the large-fidget cost depends
    on how quick the simulated fidget is, and what a patient whose range of
    motion falls below the stiff-joint scenario's band would get.
    """
    floors: Dict[str, Callable[[], object]] = {"hackathon": LegacyCapture}
    for floor in SENSITIVITY_FLOORS_DEG:
        floors[f"{floor:g}"] = lambda f=floor: RomCapture(CaptureConfig(min_excursion_deg=f))
    fidget = {}
    for duration in FIDGET_DURATIONS_S:
        traces = list(_variant_traces(BY_KEY["large_fidget"], levels, reps, scenarios.TEST_SEED_OFFSET, fidget_s=duration))
        fidget[str(duration)] = {name: _wrong(_evaluate(factory, traces)) for name, factory in floors.items()}
    bands = {}
    for low, high in STIFF_BANDS_DEG:
        scenario = dataclasses.replace(BY_KEY["limited_rom"], excursion=(low, high))
        traces = list(scenarios.traces(scenario, levels, reps, scenarios.TEST_SEED_OFFSET))
        bands[f"{low:g}-{high:g}"] = {name: _evaluate(factory, traces)["correct_pct"] for name, factory in ALGORITHMS.items()}
    return dict(large_fidget_wrong_pct_by_duration=fidget, stiff_joint_correct_pct_by_band=bands)


def real_replay() -> Dict:
    reps = replay.all_reps()
    summary = compare(((r.samples, r.reference_peak, None) for r in reps), ALGORITHMS)
    detail = []
    for rep in reps:
        row = dict(stream=rep.stream, peak_time=round(rep.peak_time, 1), reference=round(rep.reference_peak, 1))
        for name, factory in ALGORITHMS.items():
            outcome = score(run(factory(), rep.samples), rep.reference_peak)
            row[name] = outcome.label if outcome.error is None else round(outcome.error, 1)
        detail.append(row)
    return dict(reps=len(reps), streams=len({r.stream for r in reps}), summary=summary, detail=detail)


# ------------------------------------------------------------------ report


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _wrong(summary: Dict) -> float:
    return round(summary["too_low_pct"] + summary["too_high_pct"], 1)


def write_report(result: Dict, path: str) -> None:
    profile, bench = result["noise_profile"], result["synthetic"]
    glitch, dropout = profile["glitch"], profile["dropout"]
    lines = [
        "# ROM auto-capture evaluation",
        "",
        "_Generated by `python -m evaluation.run_eval`. Do not edit by hand._",
        "",
        "**hackathon** = the capture logic that ran at HackMIT 2024, ported line-for-line "
        "(`rom/legacy.py`; `tests/test_legacy_port.py` proves the port is exact).  ",
        "**hardened** = `rom/capture.py`.",
        "",
        f"A capture is *correct* when it lands within {TOLERANCE_DEG:.0f} degrees of the true peak, "
        "*wrong* when a number was saved that is further off than that, and *none* when the attempt "
        "failed or never finished. In this benchmark a wrong number counts as worse than none.",
        "",
        "## 1. How noisy is real pose output?",
        "",
        f"Measured on {profile['streams']} joint-angle streams ({profile['frames']:,} angle samples, one per video frame "
        f"per stream) from {len({r['stream'].split(' | ')[0] for r in profile['per_stream']})} of the 12 exercise videos "
        "that ship with the frontend; a video whose streams are mostly untracked is left out (`evaluation/noise_profile.py`).",
        "",
        _row(["Noise level", "Jitter SD (deg)", "Glitches / min", "Dropouts / min"]),
        _row(["---"] * 4),
    ]
    for name, label in (("typical", "Typical (median stream)"), ("rough", "Rough (75th percentile)"), ("worst_decile", "Worst decile (90th percentile)")):
        level = profile["levels"][name]
        lines.append(_row([label, level["jitter_sd"], level["glitches_per_min"], level["dropouts_per_min"]]))
    lines += [
        "",
        f"A *glitch* is a frame more than 15 degrees away from a 0.5 s centred median. Across {glitch['count']} glitch "
        f"frames the median jump was {glitch['median_deg']} degrees, the 90th percentile {glitch['p90_deg']} and the "
        f"largest {glitch['max_deg']}. Glitches lasted {glitch['mean_length_s']} s on average, 90% lasted "
        f"{glitch['p90_length_s']} s or less, the longest {glitch['max_length_s']} s. "
        f"Dropouts (joint not detected) lasted {dropout['mean_length_s']} s on average.",
        "",
        "## 2. Synthetic benchmark (exact ground truth)",
        "",
        f"{result['reps_per_scenario']} repetitions per scenario, on seeds never used for tuning.",
        "",
        _row(["Scenario", "hackathon: correct / wrong / none", "hardened: correct / wrong / none", "median abs. error (deg)", "capture delay (s)"]),
        _row(["---"] * 5),
    ]
    for row in bench.values():
        old, new = row["hackathon"], row["hardened"]
        cell = lambda s: f"{s['correct_pct']}% / {_wrong(s)}% / {s['no_result_pct']}%"
        lines.append(_row([row["title"], cell(old), f"**{cell(new)}**",
                           f"{old['median_abs_error_deg']} → {new['median_abs_error_deg']}",
                           f"{old['median_capture_delay_s']} → {new['median_capture_delay_s']}"]))
    lines += [
        "",
        "Capture delay = median seconds from the moment the patient starts coming back down to the capture firing "
        "(correct captures only).",
        "",
        "## 3. How the two tunable choices were made (dev seeds)",
        "",
        "### Median window: glitch rejection vs. flattening a fast rep",
        "",
        _row(["Window (s)", "Wrong numbers, rough tracking", "Wrong numbers, worst decile", "Quick unheld rep: worst underestimate (deg)", "Quick unheld rep: correct", "Capture delay (s)"]),
        _row(["---"] * 6),
    ]
    for window, row in result["window_sweep"].items():
        lines.append(_row([window, f"{row['rough_wrong_pct']}%", f"{row['worst_decile_wrong_pct']}%",
                           row["quick_rep_worst_underestimate_deg"], f"{row['quick_rep_correct_pct']}%", row["median_capture_delay_s"]]))
    lines += [
        "",
        "### Sensitivity floor (`min_excursion_deg`): the dial",
        "",
        "Lower hears stiffer joints but is fooled by bigger fidgets. No setting wins every column.",
        "",
        _row(["Floor (deg)", "Stiff joint 16-24 deg correct", "Small fidget 6-14 deg correct", "Large fidget 15-19 deg correct"]),
        _row(["---"] * 4),
    ]
    for floor, row in result["floor_sweep"].items():
        lines.append(_row([floor, f"{row['limited_rom']}%", f"{row['small_fidget']}%", f"{row['large_fidget']}%"]))
    sens = result["sensitivity"]
    names = list(next(iter(sens["large_fidget_wrong_pct_by_duration"].values())))
    lines += [
        "",
        "## 4. How much two numbers depend on the simulator (held-out seeds)",
        "",
        "### The large-fidget cost depends on how quick the fidget is",
        "",
        "Share of large-fidget (15-19 deg) attempts where the fidget was saved as the repetition, by how long the "
        "simulated fidget takes to go up and back down. The scenario above uses 0.8 s. The 0.4 s median flattens a "
        "brief movement, so a quick fidget has to be bigger to count; a slow one is not flattened.",
        "",
        _row(["Fidget duration (s)"] + [n if n == "hackathon" else f"floor {n} deg" for n in names]),
        _row(["---"] * (len(names) + 1)),
    ]
    for duration, row in sens["large_fidget_wrong_pct_by_duration"].items():
        lines.append(_row([duration] + [f"{row[n]}%" for n in names]))
    lines += [
        "",
        "### Patients below the stiff-joint band",
        "",
        "Share measured correctly when the stiff-joint scenario is drawn with a different range of motion. "
        "The scenario above uses 16-24 deg, and its lower edge sits at the default floor.",
        "",
        _row(["Range of motion (deg)", "hackathon", "hardened"]),
        _row(["---"] * 3),
    ]
    for band, row in sens["stiff_joint_correct_pct_by_band"].items():
        lines.append(_row([band, f"{row['hackathon']}%", f"{row['hardened']}%"]))
    real = result["real_replay"]
    old, new = real["summary"]["hackathon"], real["summary"]["hardened"]
    lines += [
        "",
        "## 5. Replay of real repetitions",
        "",
        f"{real['reps']} repetition-like movements found mechanically in the fixtures ({real['streams']} streams). "
        "The reference is a 0.7 s hindsight median, not ground truth, and it is biased towards any median-based "
        "method; the footage is edited instructional video, not patient sessions. Treat as a sanity check.",
        "",
        _row(["", "within 5 deg of reference", "too high", "too low", "no result"]),
        _row(["---"] * 5),
        _row(["hackathon", f"{old['correct_pct']}%", f"{old['too_high_pct']}%", f"{old['too_low_pct']}%", f"{old['no_result_pct']}%"]),
        _row(["hardened", f"{new['correct_pct']}%", f"{new['too_high_pct']}%", f"{new['too_low_pct']}%", f"{new['no_result_pct']}%"]),
        "",
    ]
    with open(path, "w") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reps", type=int, default=1000, help="repetitions per scenario")
    parser.add_argument("--sweep-reps", type=int, default=400)
    parser.add_argument("--no-write", action="store_true", help="print the summary only; leave REPORT.md and results/ alone")
    args = parser.parse_args()

    profile = noise_profile.measure()
    levels = noise_profile.noise_levels(profile)
    result = dict(
        tolerance_deg=TOLERANCE_DEG,
        reps_per_scenario=args.reps,
        noise_profile=profile,
        synthetic=synthetic_benchmark(levels, args.reps),
        window_sweep=window_sweep(levels, args.sweep_reps),
        floor_sweep=floor_sweep(levels, args.sweep_reps),
        sensitivity=sensitivity(levels, args.reps),
        real_replay=real_replay(),
    )
    if not args.no_write:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "summary.json"), "w") as handle:
            json.dump(result, handle, indent=1)
        write_report(result, os.path.join(HERE, "REPORT.md"))

    print(f"{'':44s} {'hackathon':>22s}   {'hardened':>22s}   (correct / wrong / none, %)")
    for row in result["synthetic"].values():
        cell = lambda s: f"{s['correct_pct']:5.1f} / {_wrong(s):4.1f} / {s['no_result_pct']:4.1f}"
        print(f"{row['title']:44s} {cell(row['hackathon']):>22s}   {cell(row['hardened']):>22s}")
    real = result["real_replay"]["summary"]
    print(f"{'Real replay (' + str(result['real_replay']['reps']) + ' reps), within 5 deg':44s} {real['hackathon']['correct_pct']:>21.1f}%   {real['hardened']['correct_pct']:>21.1f}%")
    if not args.no_write:
        print(f"Report: {os.path.join(HERE, 'REPORT.md')}")


if __name__ == "__main__":
    main()
