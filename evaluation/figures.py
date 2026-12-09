"""Charts for the evaluation report.

    python -m evaluation.figures            # README-sized PNGs in evaluation/results/
    python -m evaluation.figures --scale 1.6 --out /some/dir   # larger text, e.g. for slides

Reads ``results/summary.json`` (run ``python -m evaluation.run_eval`` first);
every number drawn here is also in REPORT.md as a table.

Colour is used for meaning, consistently: grey = the hackathon logic, blue =
the hardened logic; green / red / light grey = a correct / wrong / missing
measurement.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402

from evaluation import replay  # noqa: E402
from evaluation.scoring import TOLERANCE_DEG, run, score  # noqa: E402
from rom import EventType, LegacyCapture, RomCapture  # noqa: E402

HERE = os.path.dirname(__file__)
TITLES = True  # --no-titles: leave the heading to whatever embeds the image (a slide)
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
OLD, NEW = "#9c9c9c", "#257de0"  # hackathon (context), hardened (the point)
ORANGE, AQUA = "#f47230", "#00b894"
GOOD, CRITICAL, NONE = "#0aac23", "#dc3c3d", "#c2c2c2"

SHORT_TITLES = {
    "standard_typical": "Standard rep, typical tracking",
    "standard_rough": "Standard rep, rough tracking",
    "standard_worst": "Standard rep, worst-decile tracking",
    "limited_rom": "Stiff joint (16-24° of motion)",
    "settling": "Still moving into position at 'go'",
    "slow_stream": "Slow connection (8-15 fps)",
    "small_fidget": "Small fidget (6-14°) before the rep",
    "large_fidget": "Large fidget (15-19°) before the rep",
}


def style(scale: float) -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10 * scale,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 12.5 * scale,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 200,
        }
    )


def _wrong(summary: Dict) -> float:
    return summary["too_low_pct"] + summary["too_high_pct"]


def outcomes(result: Dict, path: str, scale: float) -> None:
    """Every scenario, both algorithms, split into correct / wrong / no result."""
    bench = result["synthetic"]
    fig, ax = plt.subplots(figsize=(9.2, 0.92 * len(bench) + 1.3))
    bar, gap, y, ticks = 0.30, 0.012, 0.0, []
    for key, row in bench.items():
        for offset, name in ((0.19, "hackathon"), (-0.19, "hardened")):
            summary, left = row[name], 0.0
            for value, colour in ((summary["correct_pct"], GOOD), (_wrong(summary), CRITICAL), (summary["no_result_pct"], NONE)):
                if value <= 0:
                    continue
                # The white edge is the 2 px surface gap between stacked segments.
                ax.barh(y + offset, value, left=left, height=bar, color=colour, edgecolor=SURFACE, linewidth=1.6)
                if value >= 9:
                    ax.text(left + value / 2, y + offset, f"{value:.0f}%", ha="center", va="center",
                            color="#ffffff" if colour != NONE else INK, fontsize=8.2 * scale)
                left += value
            ax.text(-1.5, y + offset, name, ha="right", va="center", color=INK_2, fontsize=8.6 * scale)
        ax.text(-17, y, SHORT_TITLES.get(key, row["title"]), ha="right", va="center", fontsize=9.6 * scale)
        ticks.append(y)
        y -= 1.0
    ax.set_xlim(0, 100)
    ax.set_ylim(y + 0.45, 0.6)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (GOOD, CRITICAL, NONE)]
    ax.legend(handles, [f"correct (within {TOLERANCE_DEG:.0f}°)", "wrong number saved", "no result"],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.6)
    if TITLES:
        fig.suptitle(f"What happened to {result['reps_per_scenario']:,} simulated repetitions per scenario",
                     x=0.02, ha="left", fontsize=12.5 * scale, fontweight="semibold")
    fig.subplots_adjust(left=0.46, right=0.97, top=0.86 if TITLES else 0.93, bottom=0.07)
    fig.savefig(path)
    plt.close(fig)


def correct_rate(result: Dict, path: str, scale: float) -> None:
    """Before -> after per scenario (a dumbbell): the one-glance version."""
    bench = result["synthetic"]
    keys = list(bench)
    fig, ax = plt.subplots(figsize=(9.2, 0.58 * len(keys) + 1.5))
    for i, key in enumerate(keys):
        old, new = bench[key]["hackathon"]["correct_pct"], bench[key]["hardened"]["correct_pct"]
        y = -i
        ax.plot([old, new], [y, y], color=AXIS, linewidth=2.0, solid_capstyle="round", zorder=1)
        ax.scatter([old], [y], s=95, color=OLD, edgecolor=SURFACE, linewidth=1.6, zorder=3)
        ax.scatter([new], [y], s=95, color=NEW, edgecolor=SURFACE, linewidth=1.6, zorder=4)
        if abs(new - old) < 0.5:
            ax.text(new - 3, y, f"{new:.0f}%  (no change)", ha="right", va="center", color=INK_2, fontsize=9 * scale)
        else:
            low, high = sorted((old, new))
            ax.text(low - 2.6, y, f"{low:.0f}%", ha="right", va="center", fontsize=9 * scale)
            ax.text(high + 2.6, y, f"{high:.0f}%", ha="left", va="center", fontsize=9 * scale)
    ax.set_yticks([-i for i in range(len(keys))], [SHORT_TITLES.get(k, bench[k]["title"]) for k in keys])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9.6 * scale, pad=8)
    ax.set_xlim(0, 112)
    ax.set_ylim(-len(keys) + 0.4, 0.7)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=c) for c in (OLD, NEW)]
    ax.legend(handles, ["hackathon logic", "hardened logic"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              handletextpad=0.3, columnspacing=1.8)
    if TITLES:
        fig.suptitle(f"Repetitions measured correctly (within {TOLERANCE_DEG:.0f}° of the true peak)",
                     x=0.02, ha="left", fontsize=12.5 * scale, fontweight="semibold")
    fig.subplots_adjust(left=0.40, right=0.97, top=0.84 if TITLES else 0.90, bottom=0.10)
    fig.savefig(path)
    plt.close(fig)


def dial(result: Dict, path: str, scale: float) -> None:
    """The sensitivity floor: no setting wins every column."""
    sweep = result["floor_sweep"]
    floors = [float(f) for f in sweep]
    series = [
        ("limited_rom", "Stiff joint (16-24°) measured", NEW),
        ("small_fidget", "Small fidget (6-14°) ignored", ORANGE),
        ("large_fidget", "Large fidget (15-19°) ignored", AQUA),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for chosen, label in ((16.0, "chosen: 16°"), (20.0, "≈ hackathon: 20°")):
        ax.plot([chosen, chosen], [-4, 110], color=AXIS, linewidth=1.0, zorder=1)
        ax.text(chosen, 112, label, ha="center", va="bottom", color=INK_2, fontsize=9 * scale)
    label_y = {}
    for key, label, colour in series:
        values = [sweep[str(f)][key] for f in floors]
        ax.plot(floors, values, color=colour, linewidth=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.scatter(floors, values, s=62, color=colour, edgecolor=SURFACE, linewidth=1.6, zorder=4)
        label_y[key] = values[-1]
    # Direct labels at the right edge; nudge apart the two that end at 100%.
    label_y["small_fidget"] += 4.0
    label_y["large_fidget"] -= 4.0
    for key, label, colour in series:
        ax.plot([20.25, 20.6], [label_y[key]] * 2, color=colour, linewidth=2.0)
        ax.text(20.75, label_y[key], label, va="center", fontsize=9 * scale)
    ax.set_xlim(7.4, 26.6)
    ax.set_ylim(-4, 120)
    ax.set_xticks(floors, [f"{f:.0f}°" for f in floors])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Sensitivity floor: movements smaller than this are treated as fidgeting", labelpad=8)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    if TITLES:
        ax.set_title("The dial: hearing stiff joints vs. being fooled by fidgets", pad=26)
    handles = [plt.Line2D([], [], color=c, linewidth=2.0, marker="o", markersize=6) for _, _, c in series]
    ax.legend(handles, [label for _, label, _ in series], loc="lower left", bbox_to_anchor=(0.0, 0.02),
              handlelength=1.6, fontsize=8.6 * scale)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84 if TITLES else 0.93, bottom=0.15)
    fig.savefig(path)
    plt.close(fig)


def _filtered_series(samples: List) -> Dict[str, List]:
    """Replay a real excerpt and record what each algorithm believed at every frame."""
    old, new = LegacyCapture(), RomCapture()
    out = {"t": [], "raw": [], "old": [], "new": []}
    events = {}
    for t, angle, confidence in samples:
        for name, capture in (("old", old), ("new", new)):
            event = capture.update(t, angle, confidence)
            if event is not None and event.type is not EventType.TRACKING_STARTED and name not in events:
                events[name] = event
        out["t"].append(t)
        out["raw"].append(angle if angle is not None else float("nan"))
        history = old.angle_history
        out["old"].append(sum(history) / len(history) if history and "old" not in events else float("nan"))
        out["new"].append(new.filtered_angle if new.filtered_angle is not None and "new" not in events else float("nan"))
    out["events"] = events
    return out


def real_examples(path: str, scale: float, count: int = 3) -> None:
    """Real footage, chosen by a fixed rule rather than by eye.

    The rule: among the real repetitions the hardened logic measured
    correctly, the ``count`` on which the hackathon logic was furthest off.
    """
    candidates = []
    for rep in replay.all_reps():
        old = score(run(LegacyCapture(), rep.samples), rep.reference_peak)
        new = score(run(RomCapture(), rep.samples), rep.reference_peak)
        if old.error is not None and new.label == "correct":
            candidates.append((abs(old.error), rep))
    candidates.sort(key=lambda c: -c[0])
    chosen = [rep for _, rep in candidates[:count]]
    if not chosen:
        return

    fig, axes = plt.subplots(1, len(chosen), figsize=(4.6 * len(chosen), 4.4), sharey=True)
    for ax, rep in zip(axes if len(chosen) > 1 else [axes], chosen):
        series = _filtered_series(rep.samples)
        events = series["events"]
        last = max(e.time for e in events.values()) + 1.0
        ax.axhline(rep.reference_peak, color=AXIS, linewidth=1.0, zorder=1)
        ax.plot(series["t"], series["raw"], color="#d4d4d4", linewidth=0.9, zorder=2)
        ax.plot(series["t"], series["old"], color=OLD, linewidth=2.0, zorder=3)
        ax.plot(series["t"], series["new"], color=NEW, linewidth=2.0, zorder=4)
        for name, colour, label in (("old", OLD, "hackathon"), ("new", NEW, "hardened")):
            event = events.get(name)
            if event is None or event.peak_angle is None:
                continue
            ax.scatter([event.peak_time], [event.peak_angle], s=70, color=colour, edgecolor=SURFACE, linewidth=1.6, zorder=6)
            below = event.peak_angle < rep.reference_peak - 12
            ax.annotate(f"{label} saved {event.peak_angle:.0f}°", (event.peak_time, event.peak_angle),
                        xytext=(10, -16 if below else 12), textcoords="offset points", fontsize=8.8 * scale,
                        # A surface-coloured halo keeps the label readable where it crosses a line.
                        path_effects=[withStroke(linewidth=3.5, foreground=SURFACE)], zorder=7)
        ax.text(last, rep.reference_peak + 2.5, f"hindsight {rep.reference_peak:.0f}°", ha="right", va="bottom",
                color=INK_2, fontsize=8 * scale)
        ax.set_xlim(3.0, last)
        ax.set_ylim(0, 198)
        ax.set_xlabel("seconds after pressing Begin")
        joint = rep.stream.split(" | ")
        ax.set_title(f"{joint[1]}, {joint[2]} side", fontsize=9.6 * scale, fontweight="normal", color=INK_2)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    (axes[0] if len(chosen) > 1 else axes).set_ylabel("joint angle (degrees)")
    handles = [plt.Line2D([], [], color=c, linewidth=w) for c, w in (("#d4d4d4", 0.9), (OLD, 2.0), (NEW, 2.0))]
    fig.legend(handles, ["raw angle from MediaPipe", "hackathon: 5-frame mean", "hardened: 0.4 s median"],
               loc="upper left", bbox_to_anchor=(0.015, 0.91), ncol=3, handlelength=1.6, columnspacing=1.6)
    if TITLES:
        fig.suptitle("Real footage: the hackathon logic ends the measurement at the first dip",
                     x=0.02, ha="left", fontsize=12.5 * scale, fontweight="semibold")
    fig.text(0.02, 0.015, f"Real pose output from the exercise videos in the repo. Chosen by rule, not by eye: the {len(chosen)} real "
             "repetitions on which the hackathon logic was furthest off, among those the hardened logic got right.",
             color=INK_2, fontsize=7.6 * scale)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.78, bottom=0.19, wspace=0.06)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument("--scale", type=float, default=1.0, help="text size multiplier")
    parser.add_argument("--no-titles", action="store_true", help="omit the headline (for slides that have their own)")
    args = parser.parse_args()
    global TITLES
    TITLES = not args.no_titles
    with open(os.path.join(HERE, "results", "summary.json")) as handle:
        result = json.load(handle)
    os.makedirs(args.out, exist_ok=True)
    style(args.scale)
    outcomes(result, os.path.join(args.out, "outcomes.png"), args.scale)
    correct_rate(result, os.path.join(args.out, "correct_rate.png"), args.scale)
    dial(result, os.path.join(args.out, "dial.png"), args.scale)
    real_examples(os.path.join(args.out, "real_examples.png"), args.scale)
    print("wrote figures to", args.out)


if __name__ == "__main__":
    main()
