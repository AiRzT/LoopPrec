"""Paired ablations on 24 held-out harmonic systems at the training resolution."""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_palette import CLAY, DEEP, EDGE, FINE, GOLD, GRAY, INK, ROSE, TEAL, mix


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "ncs_evidence" / "mechanism"
VARIANTS = (
    ("full", "Full LoopPrec", TEAL),
    ("head", "No diagonal skip", ROSE),
    ("skip", "Diagonal skip only", ROSE),
    ("no_deep", "No deepest path", GOLD),
    ("no_cross", "No cross-block transfer", GOLD),
    ("wrong_k", "Mismatched gates", GOLD),
    ("jac_damped", "Damped Jacobi", mix(GRAY, EDGE, .38)),
)


def records(filename):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def paired_data():
    # The optimal complex step absorbs any nonzero scalar damping of a direction,
    # so the Jacobi direction used in panel a also describes 0.4 times that vector.
    direction = {}
    for row in records("common_step.csv"):
        if row["rule"] == "weighted" and row["prior_jac"] == "1":
            key = row["method"], (row["group"], row["case"])
            assert key not in direction
            direction[key] = float(row["field_sq_pct"])
    effort = {}
    for row in records("fgmres.csv"):
        key = row["method"], (row["group"], row["case"])
        assert key not in effort
        reached = max(float(row[k]) for k in ("independent_ru", "independent_rq")) <= .003
        assert reached == (row["passed"] == "True")
        steps = int(row["steps"])
        assert reached or steps == 480
        effort[key] = steps if reached else np.nan
    ids = sorted(k for m, k in effort if m == "full")
    assert [g for g, _ in ids] == ["ID"] * 12 + ["OOD"] * 12
    for name, label, color in VARIANTS:
        probe = "jac" if name == "jac_damped" else name
        first = np.array([direction[probe, k] for k in ids])
        steps = np.array([effort[name, k] for k in ids])
        assert np.all(np.isfinite(first))
        assert np.isnan(steps).all() if name == "head" else np.isfinite(steps).all()
        yield label, color, first, steps


def interval(ax, row, values, color, fmt):
    if np.isnan(values).all():
        ax.text(.50, row, "0 of 24 converged by step 480",
                transform=ax.get_yaxis_transform(), ha="center", va="center",
                size=7.45, color=CLAY, weight="medium",
                bbox=dict(facecolor="white", edgecolor="none", pad=.65))
        return
    lo, q1, mid, q3, hi = np.percentile(values, [0, 25, 50, 75, 100])
    stroke = mix(color, INK, .37)
    ax.hlines(row, lo, hi, color=stroke, lw=.8)
    ax.vlines([lo, hi], row-.12, row+.12, color=stroke, lw=.75)
    ax.hlines(row, q1, q3, color=color, lw=6)
    ax.vlines(mid, row-.235, row+.235, color=INK, lw=1.0)
    ax.text(1.0, row, format(mid, fmt), transform=ax.get_yaxis_transform(),
            ha="right", va="center", color=DEEP if row == 0 else INK,
            weight="bold" if row == 0 else "normal", size=8)


def draw():
    data = list(paired_data())
    n = len(data)
    width = 135 * 72 / 25.4
    height = n * 18 + 58
    style = {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8,
             "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": EDGE,
             "xtick.color": EDGE, "xtick.labelsize": 7.5, "axes.linewidth": .55}
    with mpl.rc_context(style):
        fig = plt.figure(figsize=(width / 72, height / 72))
        left, gap, right = 98., 15., 3.
        length = (width - left - right - gap) / 2
        bottom, top = 34., 24.
        panel = []
        fig.text(2 / width, 1 - 9 / height, "Middle stage", va="center",
                 weight="bold", size=8.2)
        for i, (title, unit, limit, ticks) in enumerate([
                ("a    One correction", "Squared field error reduction (%)", 79, range(0, 61, 15)),
                ("b    Full solve", "FGMRES steps to tolerance", 108, range(0, 91, 15))]):
            x = left + i * (length + gap)
            ax = fig.add_axes((x / width, bottom / height, length / width,
                               (height - top - bottom) / height))
            panel.append(ax)
            ax.set(xlim=(0, limit), ylim=(n - .5, -.5), xticks=list(ticks), yticks=[])
            ax.set_axisbelow(True)
            ax.grid(axis="x", lw=.48, color=FINE)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_bounds(0, ticks[-1])
            ax.tick_params(axis="x", length=2.2, width=.5, pad=2.8)
            fig.text(x / width, 1 - 9 / height, title, va="center", weight="bold", size=8.65)
            fig.text((x+length) / width, 1 - 9 / height, "Median",
                     va="center", ha="right", size=7.65, color=EDGE)
            fig.text((x + length / 2) / width, 7 / height, unit,
                     va="center", ha="center", size=7.8)
        for row, (label, color, effect, steps) in enumerate(data):
            panel[0].text((2-left) / length, row, label, transform=panel[0].get_yaxis_transform(),
                          va="center", ha="left", color=DEEP if row == 0 else INK,
                          size=7.75, weight="bold" if row == 0 else "normal")
            interval(panel[0], row, effect, color, ".2f")
            interval(panel[1], row, steps, color, ".0f")
        fig.savefig(HERE / "figures" / "ablation.pdf",
                    metadata={"CreationDate": None, "Title": "LoopPrec component ablations"})
        plt.close(fig)


if __name__ == "__main__":
    draw()
