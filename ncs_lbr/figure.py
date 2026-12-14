"""Render the 103 million degree-of-freedom solution with an orthographic camera.

The six visible cutaway planes and pipe are ray-traced in metres. Both
image-plane axes have the same scale. Only the field raster is embedded in
the PDF. Labels, ticks, edges and the colour scales remain vector artwork.
"""
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm
import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from realistic_3d.realistic_mpm_3d import RealisticFlume3DConfig, build_stretched_nodes_1d

OUT = Path(os.getenv("LBR_RESULTS",HERE / "results"))
SOURCE = OUT / "polished/g14_case-1_packed_lbr_r1.npy"
INK = "#193643"
az, el = np.deg2rad([23., 24.])
sa, ca, se, ce = np.sin(az), np.cos(az), np.sin(el), np.cos(el)
RIGHT = np.array([ca, sa, 0.])
UP = np.array([-sa*se, ca*se, ce])
VIEW = np.cross(RIGHT, UP)
PROJECTION = np.stack([RIGHT, UP])


def intersections(s, t, case):
    """Each ray is s*RIGHT + t*UP + depth*VIEW. Larger depth is nearer."""
    X, Y, H = case["lx"]/2, case["ly"]/2, case["hs"]
    xc, zc, r = case["xc"], case["zc"], case["pipe_radius"]
    cut = .40*H
    xyz = [a*s+b*t for a, b in zip(RIGHT, UP)]
    depth = np.full_like(xyz[0], -np.inf)
    shade = np.zeros_like(depth)

    def plane(axis, fixed, i, lower, upper, j, bottom, top):
        d = (fixed-xyz[axis])/VIEW[axis]
        u, v = xyz[i]+d*VIEW[i], xyz[j]+d*VIEW[j]
        valid = (u >= lower) & (u <= upper) & (v >= bottom) & (v <= top)
        np.maximum(depth, d, out=depth, where=valid)

    for ylo, yhi, floor, roof in ((-Y, 0., 0., cut), (0., Y, cut, H)):
        plane(2, roof, 0, -X, X, 1, ylo, yhi)
        plane(1, ylo, 0, -X, X, 2, floor, roof)
        plane(0, X, 1, ylo, yhi, 2, 0., roof)

    # Exact circular cylinder parallel to y. Only the exposed half is visible.
    vx, vy, vz = VIEW
    x, y, z = xyz
    a = vx*vx+vz*vz
    b = vx*(x-xc)+vz*(z-zc)
    disc = b*b-a*((x-xc)**2+(z-zc)**2-r*r)
    d = (-b+np.sqrt(np.maximum(0., disc)))/a
    mask = (disc >= 0.) & (y+d*vy >= -Y) & (y+d*vy <= 0.) & (d > depth)
    depth[mask] = d[mask]
    shade[mask] = .56+.22*(z+d*vz-zc)[mask]/r
    d = (-Y-y)/vy
    cap = (x+d*vx-xc)**2+(z+d*vz-zc)**2 <= r*r
    cap &= d > depth
    depth[cap] = d[cap]
    shade[cap] = .40
    soil = np.isfinite(depth) & (shade == 0.)
    pts = [c[soil]+depth[soil]*v for c, v in zip(xyz, VIEW)]
    return soil, pts, shade


def render(field, axes, case, width=2600):
    """Interpolate complex amplitudes at the physical intersection, then take norms."""
    vertices = np.array(np.meshgrid(*[(a[0], a[-1]) for a in axes])).reshape(3, -1)
    u, v = PROJECTION @ vertices
    pitch = np.ptp(u)/width
    height = int(np.ceil(np.ptp(v)/pitch))
    extent = (u.min(), u.max(), v.min(), v.min()+pitch*height)
    s = u.min()+pitch*(np.arange(width)+.5)
    t = v.min()+pitch*(np.arange(height)+.5)
    amplitude = np.full((2, height, width), np.nan)
    pipe = np.zeros((height, width))
    for start in range(0, height, 96):
        sl = slice(start, start+96)
        valid, pts, shade = intersections(s[None, :], t[sl, None], case)
        pipe[sl] = shade
        indices = np.array([np.interp(p, a, np.arange(len(a)))
                            for p, a in zip(pts, axes)])[::-1]
        def interp(i):
            return map_coordinates(field[i], indices, order=1, mode="nearest", prefilter=False)
        pressure = np.abs(interp(3))
        disp = np.sqrt(sum(np.abs(interp(i))**2 for i in range(3)))
        if not (np.isfinite(pressure).all() and np.isfinite(disp).all()):
            raise ValueError("Nonfinite field value on a visible surface")
        amplitude[0, sl][valid] = pressure
        amplitude[1, sl][valid] = disp*(1.e6*case["p0_pa"]/case["G0_pa"])
    return amplitude, pipe, extent


def decorate(ax, case):
    X, Y, H = case["lx"]/2, case["ly"]/2, case["hs"]
    cut = .40*H
    def line(a, b, lw=.45, color="#60737c"):
        ax.plot(*np.stack([a, b], axis=1), color=color, lw=lw, solid_capstyle="round")
    for yy, zz in ((-Y, cut), (0., H)):
        line(PROJECTION @ [-X, yy, zz], PROJECTION @ [X, yy, zz], .30)
    for y0, y1, h in ((-Y, 0., cut), (0., Y, H)):
        line(PROJECTION @ [X, y0, h], PROJECTION @ [X, y1, h], .30)
        line(PROJECTION @ [X, y0, cut if y0 == 0 else 0.], PROJECTION @ [X, y0, h], .30)

    def axis(a, b, lo, hi, ticks, label, fmt):
        origin, target = PROJECTION @ a, PROJECTION @ b
        delta = target-origin
        tangent = delta/np.linalg.norm(delta)
        normal = np.array([tangent[1], -tangent[0]])
        line(origin, target, .60, INK)
        tick_pad, title_pad = (.11,.245) if label.startswith("$z") else (.078,.186)
        for val in ticks:
            p = origin+delta*((val-lo)/(hi-lo))
            line(p, p+.022*normal, .60, INK)
            txt = fmt.format(val).replace("-", "−")
            ax.text(*(p+tick_pad*normal), txt, color=INK, ha="center", va="center", fontsize=8.4)
        ax.text(*((origin+target)/2+title_pad*normal), label, ha="center", va="center",
                rotation=np.rad2deg(np.arctan2(tangent[1], tangent[0])), fontsize=9.5, color=INK)

    axis([-X,-Y,0], [X,-Y,0], -X, X, np.linspace(-X, X, 5), "$x$ (m)", "{:.1f}")
    axis([X,-Y,0], [X,Y,0], -Y, Y, [-Y/2, 0., Y/2], "$y$ (m)", "{:.1f}")
    axis([X,Y,0], [X,Y,H], 0., H, [0., H/2, H], "$z$ (m)", "{:.2f}")
    ax.set_axis_off()
    ax.set_aspect("equal", adjustable="box")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":10,
                         "text.color":INK, "xtick.color":INK, "ytick.color":INK})
    manifest = ROOT/"realistic_3d/comsol_verification/cases_manifest.json"
    case = next(c for c in json.loads(manifest.read_text())["cases"]
                if c["case_id"] == "Trench3D_ID_Oblique")
    cfg = RealisticFlume3DConfig(nx_node=560, ny_node=168, nz_node=280)
    axes = build_stretched_nodes_1d(cfg)
    field = np.load(SOURCE, mmap_mode="r", allow_pickle=False)
    if field.shape != (4, 280, 168, 560) or field.dtype != np.complex128:
        raise ValueError((field.shape, field.dtype))
    planes, pipe, extent = render(field, axes, case)
    fig = plt.figure(figsize=(7.25, 8.4))
    titles = ("Pore-pressure amplitude", "Displacement amplitude")
    units = (r"$|p/P_0|$", r"$\|\mathbf{u}\|_2$ ($\mu$m)")
    for i, data in enumerate(planes):
        top = .955-.49*i
        cmap = plt.get_cmap(("viridis", "magma")[i])
        peak = float(np.nanmax(data))
        increment = 10.**np.floor(np.log10(peak))/10.
        upper = np.ceil(peak/increment-1.e-10)*increment
        norm = colors.Normalize(0., upper)
        image = cmap(norm(data))
        grey = pipe > 0.
        image[grey, :3] = pipe[grey, None]*[.86, .94, 1.]
        image[grey, 3] = 1.
        ax = fig.add_axes([.016, top-.449, .965, .413])
        ax.imshow(image, origin="lower", extent=extent, interpolation="bilinear")
        ax.set_xlim(extent[0]-.105, extent[1]+.315)
        ax.set_ylim(extent[2]-.24, extent[3]+.032)
        decorate(ax, case)
        fig.text(.038, top, "ab"[i], weight="bold", fontsize=14, va="center")
        fig.text(.082, top, titles[i], weight="bold", fontsize=11.5, va="center")
        fig.text(.562, top, units[i], ha="right", va="center", fontsize=10)
        cax = fig.add_axes([.59, top-.003, .369, .013])
        bar = fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap), cax=cax,
                           orientation="horizontal", ticks=np.linspace(0.,upper,6))
        bar.outline.set_linewidth(.4)
        bar.ax.tick_params(labelsize=8.1, length=2, pad=1.5)
        print(titles[i], "visible peak", peak, "scale maximum", upper, flush=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT/("field14"+suffix), dpi=360, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
