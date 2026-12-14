"""Render the harmonic and transient literature reconstructions from the original arrays."""
import json
from pathlib import Path
import paper_palette as pal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.cm import ScalarMappable
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "realistic_3d" / "literature_benchmarks"
REFS = BENCH / "comsol_verification"
DEST = HERE / "figures"
INK = pal.INK
EDGE = pal.EDGE
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.4, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def cases_for(filename):
    cases = json.loads((REFS / filename).read_text(encoding="utf-8"))["cases"]
    return {c["case_id"]: c for c in cases}


def cutaway(ax, archive, case, field, xlim, zlim, cmap, norm, amplitude):
    """Show midspan, upper surface and downstream face in parallel projection."""
    cid = case["case_id"]
    x, y, z = (archive[f"{cid}_{axis}_nodes"] for axis in "xyz")
    assert field.shape == (len(z), len(y), len(x))
    interp = RegularGridInterpolator((z, y, x), field)
    xmin, xmax = xlim
    zmin, zmax = zlim
    ymin, ymax = 0., y[-1]

    # Rotate the physical coordinates in metres into an orthonormal camera
    # frame, then apply one magnification to the entire panel.
    yaw, elevation = np.deg2rad([22., 18.])
    right = np.array([np.cos(yaw), np.sin(yaw), 0.])
    up = np.array([-np.sin(yaw)*np.sin(elevation),
                   np.cos(yaw)*np.sin(elevation), np.cos(elevation)])
    dx, dy = xmax-xmin, ymax-ymin
    projected_width = right[0]*dx + right[1]*dy

    def project(xx, yy, zz):
        rx, ry, rz = xx-xmin, yy-ymin, zz-zmin
        u = (right[0]*rx + right[1]*ry) / projected_width
        v = (up[0]*(rx-dx) + up[1]*ry + up[2]*rz) / projected_width
        return u, v

    def surface(xx, yy, zz):
        xx, yy, zz = np.broadcast_arrays(xx, yy, zz)
        def centers(v):
            return (v[:-1,:-1]+v[1:,:-1]+v[:-1,1:]+v[1:,1:]) * 0.25
        sx, sy, sz = (centers(a) for a in (xx, yy, zz))
        # Some saved axes are float32, while the manifest gives decimal bounds.
        v = interp((sz.clip(z[0],z[-1]), sy.clip(y[0],y[-1]),
                    sx.clip(x[0],x[-1]))) * case["p0_pa"]/1000
        if amplitude:
            v = np.abs(v)
        if case["pipe_radius"] > 0:
            inside = (sx-case["xc"])**2 + (sz-case["zc"])**2 < case["pipe_radius"]**2
            v = np.ma.masked_where(inside, v)
        X, Y = project(xx, yy, zz)
        ax.pcolormesh(X, Y, v, cmap=cmap, norm=norm, shading="flat",
                      antialiased=False, rasterized=True)
        for sel in (np.s_[0,:], np.s_[-1,:], np.s_[:,0], np.s_[:,-1]):
            ax.plot(X[sel], Y[sel], lw=0.40, color=EDGE, zorder=3)

    xx, zz = np.meshgrid(np.linspace(xmin, xmax, 145), np.linspace(zmin, zmax, 91))
    surface(xx, ymin, zz)
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 145), np.linspace(ymin, ymax, 33))
    surface(xx, yy, zmax)
    yy, zz = np.meshgrid(np.linspace(ymin, ymax, 33), np.linspace(zmin, zmax, 91))
    surface(xmax, yy, zz)
    if case["pipe_radius"] > 0:
        theta = np.linspace(0, 2*np.pi, 200)
        circle = project(case["xc"]+case["pipe_radius"]*np.cos(theta), ymin,
                         case["zc"]+case["pipe_radius"]*np.sin(theta))
        ax.fill(*circle, facecolor="white", edgecolor=EDGE, lw=0.7, zorder=4)

    def tick(xx, yy, zz, xoff, yoff, ha, va, value):
        uv = project(xx, yy, zz)
        ax.annotate(f"{value:.3g}", xy=uv, xytext=(xoff, yoff),
                    textcoords="offset points", ha=ha, va=va, fontsize=7)

    for pos in (xmin, 0, xmax):
        tick(pos, ymin, zmin, 0, -3, "center", "top", pos)
    for pos in (zmin, (zmin+zmax)/2, zmax):
        tick(xmin, ymin, pos, -4, 0, "right", "center", pos)
    tick(xmax, ymax, zmin, 4, 0, "left", "center", ymax)
    for label, xyz, offset, ha, va in (
        ("$x$ (m)", ((xmin+xmax)/2, ymin, zmin), (0,-12), "center", "top"),
        ("$z$ (m)", (xmin, ymin, zmax), (-2,6), "right", "bottom"),
        ("$y$ (m)", (xmax, ymax, zmin), (4,5), "left", "bottom"),
    ):
        ax.annotate(label, xy=project(*xyz), xytext=offset, textcoords="offset points",
                    ha=ha, va=va, fontsize=8)
    upper = .77 if amplitude else .52
    ax.set(xlim=(-.16, 1.16), ylim=(-.18,upper), aspect="equal")
    ax.axis("off")


def title(ax, letter, heading, detail):
    ax.text(0.0, 1.12, letter, weight="bold", fontsize=12, transform=ax.transAxes)
    ax.text(.09, 1.12, heading, weight="bold", fontsize=10, transform=ax.transAxes)
    ax.text(.09, 1.02, detail, fontsize=8, transform=ax.transAxes)


def colorbar(fig, rect, cmap, norm, ticks, label):
    ax = fig.add_axes(rect)
    cb = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap), cax=ax,
                      orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2, pad=1.7)
    cb.set_label(label, labelpad=2.7, fontsize=8)


def zhai():
    cases = cases_for("zhai2018_manifest.json")
    cmap, norm = pal.AMPLITUDE, colors.Normalize(0, .185)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.65))
    fig.subplots_adjust(left=.045, right=.985, bottom=.17, top=.865, wspace=.03, hspace=.52)
    with np.load(BENCH / "results/zhai2018_mpm_and_zeroshot.npz") as a:
        for ax, case, letter, test in zip(axes.flat, cases.values(), "abcd",
                                          ("14a","14b","14c","18c")):
            cid = case["case_id"]
            assert f"Fig{test}" in cid
            q = a[f"{cid}_k36_q"]
            cutaway(ax, a, case, q, (-.30,.30), (.27,.58), cmap, norm, True)
            diameter = 200 * case["pipe_radius"]
            contrast = f"{case['k_contrast']:.1f}".removesuffix(".0")
            title(ax, letter, f"Zhai, Fig. {test}",
                  f"$D$ = {diameter:g} cm, conductivity contrast {contrast}×")
    colorbar(fig, [.265,.106,.47,.021], cmap, norm, [0,.05,.10,.15,.185],
             "Harmonic pore-pressure amplitude (kPa)")
    fig.savefig(DEST / "literature_zhai_fields.pdf", dpi=320)
    plt.close(fig)


def transient():
    cases = cases_for("liquefaction_manifest.json")
    ids = ("Sumer2006_Test10_Exp", "Sassa1999_P4_1_Centrifuge",
           "Sassa1999_P5_1_Centrifuge", "Sassa1999_P5_1_Centrifuge")
    limits = [(-.5,1.1),(-5,5),(-5,40),(-5,40)]
    ticks = [[-.5,0,.5,1],[-5,0,5],[-5,0,10,20,30,40]]
    cmap = pal.SIGNED
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.42))
    fig.subplots_adjust(left=.045, right=.985, top=.88, bottom=.15, wspace=.03, hspace=.86)
    with np.load(BENCH / "results/phaseB_liquefaction_mpm_and_zeroshot.npz") as a, \
         np.load(REFS / "comsol_lit_results.npz") as ref:
        for i, (ax, cid) in enumerate(zip(axes.flat, ids)):
            case = cases[cid]
            t = a[f"{cid}_times_sub"][-1]
            assert np.isclose(t, case["n_waves"] * case["period"])
            if i == 3:
                np.testing.assert_allclose(ref[f"{cid}_times_sub"], a[f"{cid}_times_sub"])
                q = ref[f"{cid}_fine_q"][-1]
            else:
                q = a[f"{cid}_q_op"][-1]
            norm = colors.TwoSlopeNorm(0, *limits[i])
            cutaway(ax, a, case, q, (-case["lx"]/2,case["lx"]/2), (0,case["hs"]),
                    cmap, norm, False)
            name = ("Sumer Test 10","Sassa P4-1","Sassa P5-1","Sassa P5-1")[i]
            method = "COMSOL Fine" if i == 3 else "LoopPrec"
            title(ax, "abcd"[i], name, f"{method}, $t$ = {t:g} s")
            if i < 2:
                colorbar(fig, [(.108,.603)[i], .577, .28,.014], cmap, norm, ticks[i],
                         "Excess pore pressure (kPa)")
            elif i == 3:
                colorbar(fig, [.266,.084,.47,.018], cmap, norm, ticks[2],
                         "P5-1 excess pore pressure (kPa)")
    fig.savefig(DEST / "literature_transient_fields.pdf", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    zhai()
    transient()
