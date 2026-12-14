"""Regenerate the 135 mm vector figure using the two solver CSVs."""
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple


HERE = Path(__file__).resolve().parent
from paper_palette import TEAL, ROSE, GOLD, GRAY as GREY, SAND, MINT, BLUSH, FINE, DEEP, CLAY


def read_table(relative_path):
    with (HERE.parent / relative_path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def paired_steps():
    rows = read_table("ncs_evidence/mechanism/fgmres.csv")
    pairs = {}
    for r in rows:
        if r["method"] not in ("full", "jac_damped"):
            continue
        assert r["passed"] == "True"
        assert max(float(r[k]) for k in ("independent_ru", "independent_rq")) <= 0.003
        pair = pairs.setdefault((r["group"], int(r["case"])), {})
        assert r["method"] not in pair
        pair[r["method"]] = int(r["steps"])
    keys = sorted(pairs)
    assert [k[0] for k in keys] == ["ID"] * 12 + ["OOD"] * 12
    return tuple([pairs[k][method] for k in keys] for method in ("full", "jac_damped"))


def timings():
    runs = [r for r in read_table("ncs_dual/results/comparison.csv")
            if r["environment"] == "host" and r["gpus"] == "2"]
    assert len(runs) == 2
    data = {}
    for r in runs:
        assert r["free_complex"] == "103050746" and float(r["target"]) == 1e-8
        assert max(float(r[k]) for k in ("cpu_u", "cpu_q")) <= 1e-8
        times = [float(r[k]) for k in ("grid_s", "setup_s", "solve_s")]
        assert abs(sum(times) - float(r["total_stages_s"])) < 1e-8
        data[r["method"]] = times
    return data["Looped-LBR"], data["Schur-SA-AMG-mf"]


def draw():
    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "font.size": 8, "axes.labelsize": 8.25, "axes.linewidth": 0.6,
                         "xtick.major.size": 2.7, "ytick.major.size": 2.7,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.pad": 3, "ytick.major.pad": 3,
                         "legend.frameon": False, "legend.borderaxespad": 0,
                         "legend.borderpad": 0, "legend.handletextpad": 0.45,
                         "legend.columnspacing": 1.05, "legend.handlelength": 1.25})
    width, height = 135 / 25.4, 63 / 25.4
    fig = plt.figure(figsize=(width, height))
    a = fig.add_axes((0.092, 0.202, 0.391, 0.565))
    b = fig.add_axes((0.557, 0.202, 0.427, 0.565))
    for left, title in [(0.012, "(a)  Paired iteration counts"),
                        (0.535, "(b)  Two-GPU timings")]:
        fig.text(left, 0.979, title, weight="bold", fontsize=9, va="top")
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color=FINE, alpha=.86, lw=.45)

    # A separate abscissa for each field keeps repeated step counts visible.
    jnj, jjj = paired_steps()
    i = list(range(1, len(jnj) + 1))
    a.set(xlim=(0.3, 24.7), ylim=(0, 102), xlabel="Held-out field",
          ylabel="FGMRES steps", xticks=[1, 4, 8, 12, 16, 20, 24],
          yticks=[0, 20, 40, 60, 80])
    a.axvline(12.5, color=GREY, lw=0.65, ls=(0, (3, 2)))
    for center, group in [(6.5, "ID"), (18.5, "OOD")]:
        a.text(center, 95, group, ha="center", va="center")
    a.vlines(i, jnj, jjj, color=GREY, lw=0.95)
    handles = []
    for y, marker, c, label in [(jnj, "o", TEAL, "J–N–J"), (jjj, "s", ROSE, "J–J–J")]:
        a.scatter(i, y, s=15, marker=marker, color=MINT if c==TEAL else BLUSH, edgecolor=c, linewidths=.65, zorder=3)
        handles.append(Line2D([], [], color=c, markerfacecolor=MINT if c==TEAL else BLUSH, marker=marker, markersize=4.5,
                              label=label, linewidth=0, markeredgewidth=.6))
    a.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 1.13), ncol=2)

    # All segment widths are the unrounded elapsed times, even for subsecond setup.
    b.set(xlim=(0, 515), ylim=(0, 2), xticks=range(0, 501, 100),
          xlabel="Elapsed time (s)", yticks=[])
    b.spines["left"].set_visible(False)
    for y, parts, c, name in zip((1.33, 0.36), timings(), (MINT, ROSE),
                                 ("LoopPrec + LBR", "Schur–AMG")):
        offset = 0
        for duration, color in zip(parts, (GREY, SAND, c)):
            b.barh(y, duration, left=offset, height=0.305, color=color, linewidth=0)
            offset += duration
        backing = dict(facecolor="white", edgecolor="none", pad=0.8)
        b.text(0, y + 0.27, name, va="bottom", bbox=backing)
        b.text(505, y + 0.27, f"{offset:.2f} s", ha="right", va="bottom",
               weight="bold", color=DEEP if c==MINT else CLAY, bbox=backing)
    b.legend([Patch(fc=GREY), Patch(fc=SAND), (Patch(fc=MINT), Patch(fc=ROSE))],
             ["Grid", "Setup", "Iteration"], ncol=3, loc="center",
             bbox_to_anchor=(0.5, 1.13), handler_map={tuple: HandlerTuple(ndivide=2, pad=0)})
    fig.savefig(HERE / "figures" / "solver_comparison.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
