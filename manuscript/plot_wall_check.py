"""Unwrapped pipe-wall pressures for the 404-fold oblique trench.

Each sample holds a complex pressure divided by P0. Compare the complex
fields before taking the modulus. The extra column closes the angular seam
for plotting and is never included in the norms.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import paper_palette as pal

HERE = Path(__file__).resolve().parent
DATA = HERE / "figure_data" / "dense_wall.npz"
NATIVE = HERE.parent / "comsol_id_native" / "comparison.npz"


def load_probes():
    with np.load(DATA) as saved:
        theta = saved["theta"]
        y = saved["y"]
        fem, mpm = saved["p2f"], saved["lbr"]
    # The portable bundle contains the dense probes. In the full project
    # also check these against the original native comparison arrays.
    if NATIVE.exists():
        with np.load(NATIVE) as raw:
            assert raw["soil_count"].item() == 6048
            np.testing.assert_array_equal(theta, raw["dense_theta_rad"])
            np.testing.assert_array_equal(y, raw["dense_y_sections_m"])
            for name, q in (("p2f", fem), ("lbr", mpm)):
                np.testing.assert_array_equal(q.ravel(), raw[name][3, 6048 + 576:])
    np.testing.assert_allclose(theta, 2 * np.pi * np.arange(512) / 512)
    np.testing.assert_allclose(y, np.linspace(-.504, .504, 65))
    assert fem.shape == mpm.shape == (65, 512)
    return np.rad2deg(theta), y, fem, mpm


def draw():
    theta, y, fem, mpm = load_probes()
    relative = 100 * np.linalg.norm(mpm - fem) / np.linalg.norm(fem)
    deviation = 100 * np.abs(mpm - fem)
    assert np.isclose(relative, 2.97465, atol=.0001)
    assert 0 <= deviation.min() <= deviation.max() <= 6.1
    for pressure in (fem, mpm):
        assert .60 <= np.abs(pressure).min() <= np.abs(pressure).max() <= 1.
    print(f"Dense wall norm {relative:.6f}% / local difference "
          f"{deviation.min():.4f} to {deviation.max():.4f}% of P0")
    x = np.r_[theta, 360.]
    mid = len(y) // 2
    fig = plt.figure(figsize=(135/25.4, 104/25.4))
    left, right, width, height = .113, .560, .322, .316
    top, bottom = .589, .111
    panels = []
    for letter, title, col, row in [
        ("a", "COMSOL P2/P2", left, top),
        ("b", "LoopPrec + LBR", right, top),
        ("c", r"Midspan at $y=0$", left, bottom),
        ("d", "Complex difference", right, bottom),
    ]:
        ax = fig.add_axes([col, row, width, height])
        fig.text(col-.012, row+height+.051, letter, fontsize=10, weight="bold",
                 va="center", ha="left")
        fig.text(col+.030, row+height+.051, title, fontsize=8.5, weight="medium",
                 va="center", ha="left")
        ax.set(xlim=(0,360), xticks=np.arange(0,361,90))
        panels.append(ax)
    ref, calc, profile, error = panels
    for ax in (profile, error):
        ax.set_xlabel(r"Wall angle $\theta$ (deg)", labelpad=2)
    for ax in (ref, calc, error):
        ax.set(ylim=(y[0],y[-1]), yticks=np.arange(-.5,.51,.25))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}".replace("-", "−")))
    for ax in (ref, error):
        ax.set_ylabel(r"Axial position $y$ (m)", labelpad=1)
    for ax, values, palette, upper, lower, contours in (
            (ref, np.abs(fem), pal.AMPLITUDE, 1., .6, np.arange(.65,.95,.05)),
            (calc, np.abs(mpm), pal.AMPLITUDE, 1., .6, np.arange(.65,.95,.05)),
            (error, deviation, pal.DEVIATION, 6.1, 0., [2., 4.])):
        field = np.c_[values, values[:,0]]
        surface = ax.pcolormesh(x, y, field, shading="nearest", cmap=palette,
                                vmin=lower, vmax=upper, rasterized=True)
        ax.contour(x, y, field, levels=contours, colors=pal.INK, linewidths=.31,
                   linestyles="solid", alpha=.25 if ax is error else .43)
        ax.axhline(0, color="white", ls=(0,(4,3)), lw=1.35)
        ax.axhline(0, color=pal.INK, ls=(0,(4,3)), lw=.56)
        if ax is ref:
            continue
        cax = fig.add_axes([.898, top if ax is calc else bottom, .016, height])
        ticks = [.6,.7,.8,.9,1.] if ax is calc else [0,2,4,6]
        colorbar = fig.colorbar(surface, cax=cax, ticks=ticks)
        colorbar.ax.tick_params(pad=1.6,length=1.8)
        colorbar.outline.set_visible(False)
        label = r"$|p|/P_0$" if ax is calc else r"$100\,|\Delta p|/P_0$ (%)"
        colorbar.set_label(label, labelpad=2.5)
    profile.set_axisbelow(True)
    profile.grid(axis="y", color=pal.FINE, lw=.5)
    profile.spines[["top","right"]].set_visible(False)
    for q, label, color, style in [
        (fem, "COMSOL P2/P2", pal.CLAY, "-"),
        (mpm, "LoopPrec + LBR", pal.TEAL, (0,(3,1.6))),
    ]:
        profile.plot(x, np.abs(np.r_[q[mid],q[mid,0]]), color=color, ls=style,
                     linewidth=1.35, label=label)
    profile.set(ylim=(.6,1.), yticks=[.6,.7,.8,.9,1.], ylabel=r"$|p|/P_0$")
    profile.legend(loc="lower left", frameon=False, fontsize=7.0, borderpad=0,
                   handlelength=1.43, handletextpad=.4, labelspacing=.25,
                   borderaxespad=.43)
    fig.savefig(HERE / "figures" / "wall_check.pdf", dpi=500,
                metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    with mpl.rc_context({
        "font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":8,
        "axes.linewidth":.53, "axes.edgecolor":pal.EDGE, "text.color":pal.INK,
        "axes.labelcolor":pal.INK, "xtick.color":pal.INK, "ytick.color":pal.INK,
        "xtick.major.size":2.5, "ytick.major.size":2.5, "xtick.major.width":.53,
        "ytick.major.width":.53, "xtick.major.pad":2, "ytick.major.pad":2,
        "xtick.labelsize":7.1, "ytick.labelsize":7.1,
    }):
        draw()

