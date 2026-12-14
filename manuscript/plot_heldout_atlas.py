"""Render the 40 held-out, direct MPM pressure fields as a multipage PDF."""

import argparse
from pathlib import Path

import paper_palette as pal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import RegularGridInterpolator


HERE = Path(__file__).resolve().parent
GROUPS = (
    ("Freq_ID", "Harmonic response", "In-distribution", 12),
    ("Freq_HardOOD", "Harmonic response", "Out-of-distribution", 12),
    ("Time_ID", "Transient response", "In-distribution", 8),
    ("Time_HardOOD", "Transient response", "Out-of-distribution", 8),
)
PIPE_RADIUS = 0.05
STEP = 36
STEPS_PER_PERIOD = 16


def face_grid(u, v, normal_axis, fixed):
    """Cartesian quadrilaterals on a surface of the stepped cutaway."""
    a, b = np.meshgrid(u, v, indexing="ij")
    coordinate = np.full_like(a, fixed)
    xyz = {
        "z": (a, b, coordinate),
        "y": (a, coordinate, b),
        "x": (coordinate, a, b),
    }[normal_axis]
    points = np.stack(xyz, axis=-1)
    quads = np.stack((points[:-1, :-1], points[1:, :-1],
                      points[1:, 1:], points[:-1, 1:]), axis=2)
    return quads.reshape(-1, 4, 3)


def exposed_soil_faces(x, y, z):
    # Remove the upper front half of the soil, retaining the entire deeper block.
    y_front, y_cut, y_back = y[0], 0.0, y[-1]
    z_base, z_cut, z_top = z[0], z[10], z[-1]
    xs = np.unique(np.concatenate([np.linspace(a, b, 6) for a, b in zip(x[:-1], x[1:])]))
    yf = np.linspace(y_front, y_cut, 22)
    yb = np.linspace(y_cut, y_back, 22)
    zl = np.linspace(z_base, z_cut, 22)
    zh = np.linspace(z_cut, z_top, 17)
    return np.concatenate([
        face_grid(xs, yb, "z", z_top),
        face_grid(xs, yf, "z", z_cut),
        face_grid(xs, zh, "y", y_cut),
        face_grid(xs, zl, "y", y_front),
        face_grid(yb, np.r_[zl, zh[1:]], "x", x[-1]),
        face_grid(yf, zl, "x", x[-1]),
    ])


def pipe_surface(xc, zc, y_front):
    """Exposed cylindrical wall and its near circular cross-section."""
    theta = np.linspace(0, 2 * np.pi, 65)
    circle = np.column_stack((xc + PIPE_RADIUS * np.cos(theta),
                              np.full(theta.size, y_front),
                              zc + PIPE_RADIUS * np.sin(theta)))
    far = circle.copy()
    far[:, 1] = 0.0
    quads = np.stack([circle[:-1], circle[1:], far[1:], far[:-1]], axis=1)
    light = (0.5 + 0.5 * np.maximum(0, np.cos(theta[:-1] - 1.4)))[:, None]
    rgb = np.array([0.67, 0.67, 0.67]) * light
    rgba = np.column_stack([rgb, np.ones(len(rgb))])
    return list(quads) + [circle[:-1]], np.vstack([rgba, to_rgba(pal.EDGE)])


def plot_case(ax, case, tag, grid, soil_faces, cmap, norm, is_time):
    x, y, z = grid
    with np.load(case) as ds:
        if is_time:
            field = ds["q_hist"][0, STEP] if "q_hist" in ds else ds[f"q_step{STEP}"]
        else:
            field = np.abs(ds["q"][0])
        active = ds["active_node"][0]
        xc = float(ds["xc"].item())
        zc = float(ds["zc"].item())
        contrast = float(ds["contrast"].item())
    if field.shape != (len(z), len(y), len(x)):
        raise ValueError(f"Reference field and physical coordinates disagree for {case}")

    soil_nodes = active & ((x[None, None, :] - xc)**2 +
                           (z[:, None, None] - zc)**2 >= PIPE_RADIUS**2)
    interpolator = RegularGridInterpolator((z, y, x),
                                          np.stack([np.where(soil_nodes, field, 0.),
                                                    soil_nodes], axis=-1))
    centers = soil_faces.mean(axis=1)
    outside = (centers[:, 0] - xc)**2 + (centers[:, 2] - zc)**2 >= PIPE_RADIUS**2
    faces = soil_faces[outside]
    values, weights = interpolator(centers[outside, ::-1]).T
    supported = weights > 1e-8
    colors = cmap(norm(values[supported] / weights[supported]))
    pipe, gray = pipe_surface(xc, zc, y[0])
    mesh = Poly3DCollection(list(faces[supported]) + pipe,
                            facecolors=np.vstack([colors, gray]),
                            edgecolors="none", linewidths=0, antialiaseds=False,
                            rasterized=True)
    ax.add_collection3d(mesh)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(z[0], z[-1]),
           xticks=[-1, 0, 1], yticks=[-.4, 0, .4], zticks=[.1, .3, .5])
    ax.set_xlabel("x (m)", labelpad=6)
    ax.set_ylabel("y (m)", labelpad=3)
    ax.set_zlabel("z (m)", labelpad=0)
    ax.view_init(elev=28, azim=-64)
    ax.set_proj_type("ortho")
    ax.set_box_aspect((np.ptp(x), np.ptp(y), np.ptp(z)), zoom=1.02)
    ax.tick_params(labelsize=8.7, pad=-.5)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((1, 1, 1, 0))
        axis.line.set_color(pal.GRAY)
    # Mark the exposed edges without shading the scalar colormap.
    for yy, zz in ((0., z[-1]), (y[0], z[10])):
        ax.plot([x[0], x[-1]], [yy, yy], [zz, zz], linewidth=.35,
                color=pal.EDGE, alpha=.60, zorder=10)
    # Split the rear edge at the pipe to preserve its foreground occlusion.
    for xl, xr in ((x[0], xc-.11), (xc+.11, x[-1])):
        ax.plot([xl, xr], [0.,0.], [z[10],z[10]], linewidth=.32,
                color=pal.EDGE, alpha=.45, zorder=10)
    ax.text2D(.02, .84, tag, transform=ax.transAxes, fontsize=11,
              weight="bold", color=pal.INK)
    ax.text2D(.02, .77, f"Conductivity contrast  {contrast:,.0f}×",
              transform=ax.transAxes, fontsize=9, color=pal.EDGE)


def render(cases, nodes, output):
    with np.load(nodes) as reference:
        grid = tuple(reference[k] for k in ("x_nodes", "y_nodes", "z_nodes"))
    soil_faces = exposed_soil_faces(*grid)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "pdf.fonttype":42,"axes.labelsize":9.2})
    output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output, metadata={"Title": "LoopPrec | Three-dimensional reference fields",
                                   "Subject": "Forty held-out seabeds"}) as pdf:
        page = 0
        for prefix, heading, population, count in GROUPS:
            is_time = prefix.startswith("Time")
            cmap = plt.get_cmap(pal.SIGNED if is_time else pal.AMPLITUDE)
            norm = Normalize(-1., 1.) if is_time else Normalize(0., 1.02)
            quantity = (f"Signed pore pressure at t/T = {STEP / STEPS_PER_PERIOD:.2f} "
                        f"(step {STEP} of 48)" if is_time else "Pore-pressure amplitude")
            for start in range(1, count + 1, 4):
                page += 1
                fig = plt.figure(figsize=(10., 7.8), facecolor="white")
                fig.text(.055, .945, heading, fontsize=21, fontweight="bold", color=pal.TEAL)
                fig.text(.055, .901, f"{population} seabeds  |  {quantity}", fontsize=12)
                fig.text(.945, .948, f"LoopPrec    /    SUPPLEMENTARY ATLAS     {page} / 10", ha="right",
                         fontsize=9, color=pal.EDGE)
                for panel, index in enumerate(range(start, start + 4)):
                    row, col = divmod(panel, 2)
                    left = .035 + .48*col
                    bottom = .453 - .36*row
                    ax = fig.add_axes([left, bottom, .465, .42], projection="3d")
                    tag = f"{prefix}_{index}"
                    plot_case(ax, cases / (tag + ".npz"), tag, grid,
                              soil_faces, cmap, norm, is_time)
                cax = fig.add_axes([.10, .091, .31, .016])
                ticks = [-1, -.5, 0, .5, 1] if is_time else [0, .25, .5, .75, 1]
                cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                                  orientation="horizontal", ticks=ticks)
                cb.outline.set_linewidth(.45)
                cb.ax.tick_params(labelsize=8, length=3, pad=2)
                cb.set_label("Pressure / wave-pressure amplitude" if is_time
                             else "Pressure amplitude / wave-pressure amplitude",
                             labelpad=2, fontsize=9)
                fig.text(.48, .087, "Direct MPM reference on the native 40 × 12 × 20 grid.\n"
                         "The cutaway exposes the near half of the buried pipe (gray).\n"
                         "Distances are measured from the bed base on the vertical axis.",
                         fontsize=9, linespacing=1.45, va="center", color=pal.INK)
                pdf.savefig(fig, dpi=185)
                plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path,
                        help="Directory with Freq_ID_1.npz through Time_HardOOD_8.npz.")
    parser.add_argument("--nodes", type=Path,
                        default=HERE.parent / "realistic_3d/results/realistic_mpm_3d_refs.npz",
                        help="NPZ containing x_nodes, y_nodes and z_nodes in metres.")
    parser.add_argument("--output", type=Path, default=HERE / "Looped_MPM_Biot_3D_Atlas.pdf")
    args = parser.parse_args()
    render(args.cases, args.nodes, args.output)
