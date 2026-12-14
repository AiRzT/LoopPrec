"""Compare independent extruded H8 fields with the 103M LBR field and COMSOL.

From the project root:
python -B fem_100m/compare_fields.py --fields 4:f4.npy 5:f5.npy --out fem_100m/comparison
Archive only the common fixed evaluations, never copies of the large fields.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from mesh import make, load_case

ROOT = Path(__file__).resolve().parents[1]
COM = ROOT / "realistic_3d/comsol_verification"
LBR = ROOT / "ncs_lbr/results/polished/g14_case-1_packed_lbr_r1.npy"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def linear(grid, points):
    if points.min() < grid[0]-1e-12 or points.max() > grid[-1]+1e-12:
        raise ValueError("Interpolation outside domain")
    j = np.clip(np.searchsorted(grid, points, side="right") - 1, 0, len(grid)-2)
    t = np.clip((points-grid[j]) / (grid[j+1]-grid[j]), 0., 1.)
    return j, t


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def q1(s, t):
    return np.stack(((1-s)*(1-t), s*(1-t), s*t, (1-s)*t), axis=-1)


def fem_stencil(g, xz):
    """Locate physical points and invert the bilinear map in each x,z cell."""
    quad = g["quad"]
    corners = g["p"][quad]
    tree = cKDTree(corners.mean(axis=1))
    lo, hi = corners.min(axis=1)-1e-12, corners.max(axis=1)+1e-12
    ids = np.empty((len(xz), 4), int)
    weights = np.empty_like(ids, float)
    for offset in range(0, len(xz), 8192):
        pts = xz[offset:offset+8192]
        cand = tree.query(pts, k=min(len(quad), 16))[1]
        rows, cols = np.nonzero(((lo[cand] <= pts[:, None, :]) &
                                 (pts[:, None, :] <= hi[cand])).all(axis=-1))
        el = cand[rows, cols]
        a, b, c, d = corners[el].transpose(1, 0, 2)
        e, h, r = b-a, d-a, c-b-d+a
        s = np.full(len(rows), .5)
        t = s.copy()
        for _ in range(7):
            u, v = e+t[:, None]*r, h+s[:, None]*r
            delta = pts[rows] - a - s[:, None]*e - t[:, None]*v
            jac = cross(u, v)
            s += cross(delta, v)/jac
            t += cross(u, delta)/jac
        ok = (s >= -1e-9) & (s <= 1+1e-9) & (t >= -1e-9) & (t <= 1+1e-9)
        found, first = np.unique(rows[ok], return_index=True)
        if len(found) != len(pts):
            raise ValueError(f"Could not locate {len(pts)-len(found)} points on this FEM mesh")
        sel = np.flatnonzero(ok)[first]
        ids[offset+found] = quad[el[sel]]
        weights[offset+found] = q1(np.clip(s[sel], 0., 1.), np.clip(t[sel], 0., 1.))
    np.testing.assert_allclose(np.einsum("ij,ijk->ik", weights, g["p"][ids]), xz, atol=2e-12, rtol=0)
    return ids, weights


def lumped_area(g, c):
    """Integrate N_i |J| on each quadrilateral at the four Gauss points."""
    a, b, f, d = g["p"][g["quad"]].transpose(1, 0, 2)
    varying = f-b-d+a
    loc = np.zeros((len(a), 4))
    gp = .5 + np.array([-1., 1.]) / (2*math.sqrt(3.))
    for s in gp:
        for t in gp:
            jac = cross(b-a+t*varying, d-a+s*varying)
            if jac.min() <= 0:
                raise ValueError("Nonpositive FEM Jacobian")
            loc += jac[:, None]*q1(s, t)/4
    area = np.bincount(g["quad"].ravel(), weights=loc.ravel())
    sides = len(g["wall_order"])
    hole = .5*sides*c["pipe_radius"]**2*np.sin(2*np.pi/sides)
    np.testing.assert_allclose(area.sum(), c["lx"]*c["hs"]-hole, atol=1.e-12, rtol=0)
    return area


def lbr_source(c):
    info = read(LBR.with_suffix(".json"))
    assert info["seed"] == -1 and info["scale"] == 14 and info["dof"] == 103050746
    assert info["method"] == "lbr" and info["passed"] and info["cpu_pass"]
    assert sha(LBR) == info["npy_sha256"]
    field = np.load(LBR, mmap_mode="r", allow_pickle=False)
    nx, ny, nz = info["shape"]
    assert field.shape == (4, nz, ny, nx) and field.dtype == np.complex128
    x = c["lx"]/2*np.sinh(2.9*np.linspace(-1, 1, nx))/math.sinh(2.9)
    y = np.linspace(-c["ly"]/2, c["ly"]/2, ny)
    z = c["hs"]*(1-np.sinh(1.45*(1-np.linspace(0, 1, nz)))/math.sinh(1.45))
    np.testing.assert_allclose(field[3, -1], np.exp(-1j*(c["kx"]*x[None, :]+c["ky"]*y[:, None])),
                               atol=1e-13, rtol=0)
    # Keep [component, z, x, y] as a strided view of the memory-mapped data.
    values = field.transpose(0, 1, 3, 2)
    return dict(y=y, x=x, z=z, values=values, sha=info["npy_sha256"], dof=info["dof"])


def stencil(src, xz):
    if "quad" in src:
        return fem_stencil(src, xz)
    ix, s = linear(src["x"], xz[:, 0])
    iz, t = linear(src["z"], xz[:, 1])
    return (np.stack([iz, iz, iz+1, iz+1], axis=1),
            np.stack([ix, ix+1, ix+1, ix], axis=1)), q1(s, t)


def sample(src, xyz):
    idx, w = stencil(src, xyz[:, [0, 2]])
    j, t = linear(src["y"], xyz[:, 1])
    indices = idx if isinstance(idx, tuple) else (idx,)
    val = np.zeros((4, len(xyz)), complex)
    zeros = np.zeros(len(xyz))
    for k, a in enumerate(src["values"]):
        for jy, wy in ((j, 1-t), (j+1, t)):
            v = a[indices + (jy[:, None],)]
            val[k] += wy * np.sum(w*v, axis=1)
            if k == 3:
                zeros += wy * np.sum(w*(v == 0), axis=1)
    return val, zeros


def dense(candidate, ref, c):
    """Volume-lumped L2 on FEM reference nodes, including the true wall."""
    p, y = ref["p"], ref["y"]
    dist = np.hypot(p[:, 0]-c["xc"], p[:, 1]-c["zc"]) - c["pipe_radius"]
    if dist.min() < -1e-12:
        raise ValueError("Interior pipe node in the target mesh")
    area = lumped_area(ref, c)
    dy = np.diff(y)
    wy = .5*(np.r_[0., dy] + np.r_[dy, 0.])
    j, t = linear(candidate["y"], y)
    idx, w = stencil(candidate, p)
    indices = idx if isinstance(idx, tuple) else (idx,)
    # Keep zeros in the primary comparison, quantify sensitivity separately.
    regions = ["soil", "within_5cm"]
    if "quad" not in candidate:
        regions.append("within_5cm_no_zero_support")
    sums = {r:np.zeros((4, 2), float) for r in regions}
    size = {r:0 for r in regions}
    volume = {r:0.0 for r in regions}
    zero_max = 0.
    for start in range(0, len(p), 1024):
        b = slice(start, start+1024)
        weight = area[b, None] * wy
        near = dist[b, None] <= .05+1e-12
        weights = [weight, weight*near]
        for k in (3, 0, 1, 2):
            a = candidate["values"][k]
            accum = np.zeros((len(w[b]), len(candidate["y"])), complex)
            check_zero = len(regions) > 2 and k == 3
            if check_zero:
                zero = np.zeros_like(accum, float)
            for d in range(4):
                v = a[tuple(q[b, d] for q in indices)]
                accum += w[b, d, None]*v
                if check_zero:
                    zero += w[b, d, None]*(v == 0)
            val = accum[:, j]*(1-t) + accum[:, j+1]*t
            if check_zero:
                share = zero[:, j]*(1-t) + zero[:, j+1]*t
                zero_max = max(zero_max, float(share.max()))
                weights.append(weight*near*(share <= 1e-12))
            truth = ref["values"][k, b]
            diff2, ref2 = np.abs(val-truth)**2, np.abs(truth)**2
            for r, wt in zip(regions, weights):
                sums[r][k] += np.sum(wt*diff2), np.sum(wt*ref2)
                if k == 3:
                    size[r] += int(np.count_nonzero(wt))
                    volume[r] += float(wt.sum())
    out = {}
    for r, s in sums.items():
        du, u = s[:3].sum(axis=0)
        dq, q = s[3]
        out[r] = dict(points=size[r], lumped_volume_m3=volume[r],
                      displacement=100*math.sqrt(du/u), pressure=100*math.sqrt(dq/q))
    if len(regions) > 2:
        out["max_zero_support_weight"] = zero_max
    return out

def fixed_sites(c):
    meta = read(COM/"comsol_mesh_sensitivity.json")
    for f in ["cases_manifest.json", "eval_grid.npz", "log10k_trench_id.txt"]:
        assert sha(COM/f) == meta["inputs_sha256"][f]
    grid = np.load(COM/"eval_grid.npz")
    z, y, x = np.meshgrid(*(grid[k+"_nodes"] for k in "zyx"), indexing="ij")
    mask = np.hypot(x-c["xc"], z-c["zc"]) >= c["pipe_radius"]
    angles, ys = np.deg2rad(grid["theta_wall_deg"]), grid["y_sec"]
    theta, sections = np.meshgrid(angles, ys)
    radius = c["pipe_radius"]+.0001
    ring = np.column_stack([(c["xc"]-radius*np.cos(theta)).ravel(), sections.ravel(),
                            (c["zc"]+radius*np.sin(theta)).ravel()])
    xyz = np.fromfile(COM/"work/inputs/id.xyz", dtype=">f8").reshape(-1, 3)
    np.testing.assert_allclose(xyz, np.vstack([np.column_stack([x[mask], y[mask], z[mask]]), ring]),
                               atol=1e-14, rtol=0)
    raw = np.fromfile(COM/"work/raw/id_fine.bin", dtype=">c16").astype(complex).reshape(4, len(xyz))
    assert sha(COM/"comsol_results.npz") == "2059a89143dfc8f5a38409d61ac7a5866f7206df4de0815bd6c82ce2ab040377"
    n = int(mask.sum())
    with np.load(COM/"comsol_results.npz") as saved:
        np.testing.assert_array_equal(raw[:, :n], np.stack([saved["id_fine_"+k][mask] for k in "uvwq"]))
        np.testing.assert_array_equal(raw[3, n:], saved["id_fine_qw"].ravel())
    return xyz, angles, ys, raw, n, meta["cases"][c["case_id"]]["tiers"]["fine"]["dofs"]


def pressure_force(c, wall, angles, ys):
    normal = np.column_stack((np.cos(angles), -np.sin(angles)))
    by_section = (wall.reshape(len(ys), -1) @ normal) * (c["p0_pa"]*c["pipe_radius"]*2*np.pi/len(angles))
    return np.trapezoid(by_section, ys, axis=0)


def rel(a, ref):
    return float(100*np.linalg.norm(a-ref)/np.linalg.norm(ref))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fields", nargs="+", required=True, metavar="LEVEL:FILE")
    ap.add_argument("--out", type=Path, required=True, help="prefix for .json and .npz")
    args = ap.parse_args()
    inputs = sorted((int(k), Path(v)) for k, v in (s.split(":", 1) for s in args.fields))
    if len({k for k, _ in inputs}) != len(inputs):
        raise ValueError("Supply one field per level")
    c = load_case()
    lbr = lbr_source(c)
    xyz, angles, ys, comsol, n, comsol_dof = fixed_sites(c)
    val, zero = sample(lbr, xyz)
    keep = zero[n:] <= 1.e-12
    arrays = dict(xyz=xyz, soil_count=n, theta_rad=angles, y_sections_m=ys,
                  lbr=val, comsol=comsol, lbr_pressure_zero_weight=zero)
    out = dict(case=c["case_id"], norms="100 * complex L2(candidate - reference) / L2(reference). "
               "Second field is reference. Joint displacement and joint x,z pressure force.",
               lbr_dof=lbr["dof"], lbr_sha256=lbr["sha"], comsol_fine_dof=comsol_dof,
               soil_samples=n, ring_samples=len(keep), radius_m=c["pipe_radius"]+.0001,
               ring_zero_support=int((~keep).sum()), ring_max_zero_weight=float(zero[n:].max()),
               fem_fields={}, fixed_samples_percent={}, lumped_nodal_percent={})

    def compare(a, b):
        x, y = arrays[a], arrays[b]
        out["fixed_samples_percent"][f"{a}_vs_{b}"] = dict(
            displacement=rel(x[:3, :n], y[:3, :n]), pressure=rel(x[3, :n], y[3, :n]),
            wall_pressure=rel(x[3, n:], y[3, n:]),
            pressure_force_xz=rel(arrays[a+"_force_N"], arrays[b+"_force_N"]),
            wall_pressure_no_lbr_zero_support=rel(x[3, n:][keep], y[3, n:][keep]))

    for name in ("lbr", "comsol"):
        arrays[name+"_force_N"] = pressure_force(c, arrays[name][3, n:], angles, ys)
    compare("lbr", "comsol")
    previous = None
    for level, path in inputs:
        g = make(level)
        field = np.load(path, mmap_mode="r", allow_pickle=False)
        p, y = g["p"], g["y"]
        if field.shape != (4, len(p), len(y)) or field.dtype != np.complex128:
            raise ValueError(f"{path}: expected (4, {len(p)}, {len(y)}) complex128")
        top = np.isclose(p[:, 1], c["hs"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(field[3, top, :],
                                   np.exp(-1j*(c["kx"]*p[top, 0, None]+c["ky"]*y)),
                                   atol=5e-11, rtol=0)
        g["values"] = field
        tag = f"fem{level}"
        out["fem_fields"][tag] = dict(file=path.name, sha256=sha(path), nodes=len(p)*len(y),
                                        elements=len(g["quad"])*(len(y)-1))
        arrays[tag], _ = sample(g, xyz)
        arrays[tag+"_force_N"] = pressure_force(c, arrays[tag][3, n:], angles, ys)
        compare("lbr", tag)
        compare(tag, "comsol")
        print(f"Integrating LBR vs {tag} over {len(p)*len(y):,} FEM nodes", flush=True)
        out["lumped_nodal_percent"]["lbr_vs_"+tag] = dense(lbr, g, c)
        if previous is not None:
            prior_tag, coarse = previous
            compare(prior_tag, tag)
            print(f"Integrating {prior_tag} vs {tag}", flush=True)
            out["lumped_nodal_percent"][prior_tag+"_vs_"+tag] = dense(coarse, g, c)
        previous = tag, g
    txt = json.dumps(out, indent=2, allow_nan=False)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(str(args.out)+".npz", **arrays)
    Path(str(args.out)+".json").write_text(txt+"\n", encoding="utf8")
    print(txt)


if __name__ == "__main__":
    main()

