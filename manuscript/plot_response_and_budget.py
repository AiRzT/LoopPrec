"""Render pressure, force and iteration budgets and export their complete numerical series."""
import argparse
import csv
import json
from pathlib import Path

import paper_palette as pal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, ScalarFormatter
from matplotlib.transforms import Bbox
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "realistic_3d"


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_panels(fig, figdir, names, legend=None):
    """Export the same plotted series as aligned panels for LaTeX subcaptions."""
    axes = fig.axes
    for ax in axes:
        ax.set_title("", loc="left")
    if legend is not None:
        for ax in axes:
            ax.set_visible(False)
        fig.savefig(figdir / "budget_legend.pdf", bbox_inches="tight", pad_inches=.015)
        legend.set_visible(False)
        for ax in axes:
            ax.set_visible(True)
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.set_xlabel("Iterations, $K$")
            ax.set_ylabel("Relative field error (%)")

    # A shared margin keeps data frames aligned even when tick widths differ.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = Bbox.union([ax.get_tightbbox(renderer).translated(-ax.bbox.x0, -ax.bbox.y0)
                         for ax in axes]).padded(.035 * fig.dpi)
    for panel, name in zip(axes, names, strict=True):
        for ax in axes:
            ax.set_visible(ax is panel)
        rect = bounds.translated(panel.bbox.x0, panel.bbox.y0)
        fig.savefig(figdir / f"{name}.pdf", bbox_inches=rect.transformed(fig.dpi_scale_trans.inverted()))


def response(figdir, datadir):
    with (REAL / "results/operator_vs_comsol_summary.json").open(encoding="utf-8") as stream:
        result = json.load(stream)
    sun, transient = (result["cases"][name] for name in ["sun", "time"])
    angles = result["theta_wall_deg"]
    fine, looped = (sun["midspan_abs_q"][key] for key in ["fine", "k20"])
    write_csv(datadir / "wall.csv", ["wall_angle_deg", "fine_abs_p_over_P0",
              "looped_K20_abs_p_over_P0"], zip(angles, fine, looped, strict=True))

    with (REAL / "comsol_verification/sun2019_test10_sensors.csv").open(encoding="utf-8-sig") as stream:
        sensors = list(csv.DictReader(stream))
    sensor_angles = [float(s["angle_deg"]) for s in sensors]
    measured = [float(s["measured_abs_p_over_P0"]) for s in sensors]
    assert [s["sensor_id"] for s in sensors] == sun["sensor_ids"]
    np.testing.assert_allclose(sensor_angles, sun["sensor_angles_deg"], rtol=0, atol=0.0000005)
    np.testing.assert_allclose(measured, sun["measured_abs_p_over_P0"], rtol=0, atol=0)
    write_csv(datadir / "sensors.csv", ["sensor_id", "angle_deg", "measured_abs_p_over_P0"],
              zip(sun["sensor_ids"], sensor_angles, measured, strict=True))

    times = np.asarray(transient["time_s"])
    periods = times / transient["period_s"]
    force_fine, force_looped = (transient["fz_N"][key] for key in ["fine", "k16"])
    write_csv(datadir / "force.csv", ["time_s", "t_over_T", "fine_Fz_N", "looped_K16_Fz_N"],
              zip(times, periods, force_fine, force_looped, strict=True))

    fig, (wall, force) = plt.subplots(1, 2, figsize=(7.23, 3.00))
    fig.subplots_adjust(left=.082, right=.985, bottom=.173, top=.895, wspace=.30)
    # The 360-degree endpoint closes the periodic curve. The CSV has 64 unique samples.
    wall.plot([*angles, 360], [*fine, fine[0]], color=pal.ROSE, lw=1.7, label="Fine FEM")
    wall.plot([*angles, 360], [*looped, looped[0]], "--", color=pal.TEAL, lw=1.55, label="LoopPrec ($K=20$)")
    wall.plot(sensor_angles, measured, "o", color=pal.SAND, mec=pal.OCHRE, mew=.65, ms=4.6, label="Flume sensors")
    wall.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], ylim=(0, 1.3),
             yticks=np.arange(0, 1.26, .25), xlabel=r"Wall angle $\theta$ (deg)",
             ylabel=r"Pressure amplitude $|p|/P_0$")
    force.plot(periods, force_fine, color=pal.ROSE, lw=1.7, label="Fine FEM")
    force.plot(periods, force_looped, "o", color=pal.TEAL, mfc="white", ms=3.8, mew=1,
               label="LoopPrec ($K=16$)")
    force.set(xlim=(0, 3.02), xticks=np.arange(0, 3.01, .5), ylim=(-11, 15),
              yticks=[-10, -5, 0, 5, 10, 15], xlabel=r"Wave periods $t/T$",
              ylabel=r"Vertical pressure force $F_z$ (N)")
    for ax, title in [(wall, "(a)   Sun Test 10"), (force, r"(b)   Transient trench, 574 $\times$ contrast")]:
        ax.set_title(title, loc="left", fontsize=9, weight="bold")
        ax.legend(loc="upper left", frameon=False, fontsize=7)
        ax.grid(axis="y", color=pal.FINE, alpha=.86, linewidth=.5)
    fig.savefig(figdir/"pressure_and_force.pdf")
    save_panels(fig, figdir, ["sun_pressure", "transient_force"])
    plt.close(fig)


def budget(figdir, datadir):
    with (REAL/"results/ablation/ablation_3d_results.json").open(encoding="utf-8") as stream:
        experiments = json.load(stream)["suite2_test_time_scaling"]
    cases = [
        ("Trench3D_HardOOD_840x", "840× trench"), ("Zhai2018_Fig14c_109x_ZeroShot", "109.5× flume case"),
    ]
    methods = [
        ("krylov", "LoopPrec–FGMRES", "-", "o", pal.DEEP, pal.MINT),
        ("minres", "One-direction update", "--", "D", pal.OCHRE, "white"),
        ("jacobi", "Jacobi FGMRES", ":", "s", pal.ROSE, pal.BLUSH),
    ]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(6.09, 4.66))
    fig.subplots_adjust(left=.103, right=.982, bottom=.105, top=.856, wspace=.12, hspace=.34)
    rows = []
    for row, (case, name) in enumerate(cases):
        values = experiments[case]
        for method, label, *_ in methods:
            for k, pressure, displacement in zip(values["K"], values[method+"_q"], values[method+"_d"], strict=True):
                rows.append([case, label, k, pressure, displacement])
        for col, (field, field_name) in enumerate([("q", "pore pressure"), ("d", "displacement")]):
            ax = axes[row, col]
            letter = "abcd"[row*2+col]
            ax.set_title(f"({letter})  {name}, {field_name}", fontsize=8.3, weight="bold", loc="left")
            for method, label, line, marker, color, face in methods:
                ax.plot(values["K"], values[f"{method}_{field}"], color=color, ls=line, marker=marker,
                        mfc=face, ms=3.65, mew=.8, lw=1.7 if method=="krylov" else 1.23, label=label)
            ax.set(yscale="log", ylim=(.65, 140), xticks=[1, 4, 8, 12, 16, 20, 28],
                   yticks=[1, 3, 10, 30, 100])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.grid(axis="y", color=pal.FINE, alpha=.86, lw=.5)
    for ax in axes[-1]:
        ax.set_xlabel("Iterations, $K$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Relative field error (%)")
    legend = fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
                        frameon=False, fontsize=8)
    fig.savefig(figdir/"krylov_budget.pdf")
    save_panels(fig, figdir, [f"budget_{case}_{field}" for case in ("trench", "flume")
                              for field in ("pressure", "displacement")], legend)
    plt.close(fig)
    write_csv(datadir / "budget.csv", ["case", "method", "K", "pressure_pct", "displacement_pct"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=ROOT/"manuscript"/"figures")
    parser.add_argument("--data-dir", type=Path, default=ROOT/"manuscript"/"figure_data")
    args = parser.parse_args()
    for directory in [args.figure_dir, args.data_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.edgecolor": pal.EDGE, "axes.linewidth":.62, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})
    response(args.figure_dir, args.data_dir)
    budget(args.figure_dir, args.data_dir)
    print(f"Saved two composites, six panels and one legend in {args.figure_dir} "
          f"and four source-data CSVs in {args.data_dir}")
