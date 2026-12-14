"""CPU heat-transfer benchmark based on lu-group/noem, heat_transfer.

Run python -B heat_bench.py then python -B heat_validate.py next to the
separately downloaded upstream/ tree. Versions and the weights hash are
recorded in heat_outputs/heat_info.json. Gmsh must include its native DLL.
P1 scalar FEM with exact Dirichlet elimination. NOEM Newton assembly follows
don_solver_v3, caching the trunk Gram matrix and batching the branch derivatives.
heat_1 denotes the first sample of the scalability series. For any case,
load fields.npz into d, grid.npz into g and P.npz as a SciPy CSR matrix P.
Given free values u, reconstruct U = P[:, d['free']] @ u + P[:, d['fixed']]
@ d['bc']. The grid error in percent is 100 * rel(U, g['reference']).
The frozen NOE is decoded directly on all of its subdomains when calculating
the grid and node scores. The supplied visualization routines are checked
separately by heat_validate.py. NOEM_decode_to_free_s includes the Delaunay
interpolation and branch/trunk evaluation on the full FEM free-node set.
"""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
OUT = D / "heat_outputs"
U = D / "upstream"
H = U / "heat_transfer"
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["MPLBACKEND"] = "Agg"
sys.path[:0] = [str(D / "_heat_deps"), str(U)]
from time import perf_counter as now

import gmsh
import numpy as np
import scipy
import scipy.sparse as sp
import torch
from heat_transfer.fem_solver import don_solver_v3
from heat_transfer.fem_solver.element import don_element, trielement
from heat_transfer.multi_hole_problem import get_don_mesh as dm
from heat_transfer.multi_hole_problem import get_fem_mesh as fm
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
from src.util.deeponet import DeepONet
from src.util.fcnn import BaseNetwork

torch.set_num_threads(1)


def rel(v, ref):
    return float(np.linalg.norm(v - ref) / np.linalg.norm(ref))


def getnet():
    path = H / "deeponet.pth"
    with torch.serialization.safe_globals(
        [DeepONet, BaseNetwork, torch.nn.Sequential, torch.nn.Tanh, torch.nn.Linear]
    ):
        net = torch.load(path, map_location="cpu", weights_only=True)
    net.eval().requires_grad_(False)
    info = don_element.DON_info
    info.net, info.device, info.x_len, info.y_len, info.r, info.is_zeromean = (
        net,
        "cpu",
        0.8,
        0.8,
        0.15,
        True,
    )
    return net


def assemble(xy, tri):
    p = xy[tri]
    ds = np.roll(p, -1, 1) - np.roll(p, 1, 1)
    area2 = ds[:, 1, 0] * ds[:, 2, 1] - ds[:, 1, 1] * ds[:, 2, 0]
    assert area2.min() > 0
    data = (ds @ ds.transpose(0, 2, 1)) / (2 * area2[:, None, None])
    np.testing.assert_allclose(data[0], trielement.get_elek(p[0], 1), atol=1.0e-12)
    return sp.csr_matrix(
        (data.ravel(), (tri.repeat(3, axis=1).ravel(), np.tile(tri, (1, 3)).ravel())),
        shape=(len(xy), len(xy)),
    )


def boundary(xy, idx, w):
    m = round(w / 0.1)
    assert len(idx) == 4 * m
    fixed = np.r_[idx[3 * m :], idx[:1], idx[m : 2 * m + 1]].astype(int)
    np.testing.assert_allclose(xy[fixed, 0], np.repeat([0.0, w], m + 1))
    np.testing.assert_allclose(
        xy[fixed, 1], np.r_[np.linspace(w, 0, m + 1), np.linspace(0, w, m + 1)], atol=5.0e-8
    )
    return fixed


def geometry(n, fig4=False):
    w = 1.6 if fig4 else n * 1.5
    d = (np.arange(n) + 0.5) / n * w
    centres = np.stack(np.meshgrid(d, d), -1).reshape(-1, 2)
    cx, cy = centres.T
    t = now()
    xy, tri, e = fm.get_mesh(0.1, w, w, cx, cy, [0.15] * len(cx), 0.01 if fig4 else 0.02)
    i = boundary(xy, e, w)
    t1 = now()
    sizes = [0.8] * len(cx)
    z, tz, ess, hh = dm.generate_don_mesh(0.1, w, w, sizes, sizes, cx, cy, 0.05)
    j = boundary(z, ess, w)
    holes = np.asarray(hh, dtype=int)
    assert holes.shape == (n * n, 64)
    np.testing.assert_allclose(z[holes[:, 0]], centres - 0.4, atol=1.0e-8)
    return xy, tri, i, z, tz, j, holes, centres, t1 - t, now() - t1


class Frozen:
    def __init__(self, net):
        self.net = net
        self.cfg = {
            k: torch.tensor(v, dtype=torch.float32)
            for k, v in net.config.items()
            if k.endswith(("_min", "_max"))
        }
        self.span = self.cfg["output_max"] - self.cfg["output_min"]
        # Same cell-centred 50 by 50 quadrature and material volume as one_energy().
        a = ((torch.arange(50) + 0.5) / 50) * 0.8
        q = torch.cartesian_prod(a, a)
        q = q[(q - 0.4).square().sum(1) >= 0.15**2]
        jt = torch.vmap(torch.func.jacfwd(self.trunk))(q)
        jt = jt.transpose(1, 2).reshape(-1, jt.shape[1])
        self.gram = (jt.T @ jt) * ((0.8**2 - np.pi * 0.15**2) / len(q)) * self.span.square()

        def energy(u):
            v = self.branch(u)
            return 0.5 * torch.dot(v, self.gram @ v)

        self.q = torch.vmap(torch.func.grad(energy))
        self.k = torch.vmap(torch.func.jacrev(torch.func.grad(energy)), chunk_size=10)

    def norm(self, x, name):
        lo = self.cfg[name + "_input_min"]
        return (x - lo) / (self.cfg[name + "_input_max"] - lo)

    def trunk(self, q):
        return self.net.trunk_net(self.norm(q, "trunk"))

    def branch(self, u):
        return self.net.branch_net(self.norm(u, "branch"))

    def evaluate(self, u, mode):
        # As in upstream, remove the mean before differentiating the branch energy.
        v = u.astype("f")
        v -= v.mean(axis=1, keepdims=True)
        return getattr(self, mode)(torch.from_numpy(v)).detach().numpy()

    @torch.no_grad()
    def decode(self, z, values, centres, points):
        n = round(len(centres) ** 0.5)
        width = centres[0, 0] * 2.0
        ij = np.clip((points / width).astype(int), 0, n - 1)
        idx = ij[:, 0] + n * ij[:, 1]
        off = points - centres[idx]
        mask = np.max(np.abs(off), axis=1) < 0.4 - 1.0e-11
        val = np.zeros(len(points))
        ids = np.where(mask)[0]
        mean = values.mean(axis=1, keepdims=True)
        beta = self.branch(torch.as_tensor(values - mean, dtype=torch.float32))
        for start in range(0, len(ids), 8192):
            sl = ids[start : start + 8192]
            tr = self.trunk(torch.as_tensor(off[sl] + 0.4, dtype=torch.float32))
            val[sl] = (
                (tr * beta[idx[sl]]).sum(1) * self.span + self.cfg["output_min"]
            ).numpy() + mean[idx[sl], 0]
        return mask, val


def noem_solve(model, F, z, bc, fixed, holes):
    # Matches don_solver_v3.one_solver, including its 1e7 penalty, update criteria and cap.
    u = np.zeros(len(z))
    f = np.zeros_like(u)
    rows = holes.repeat(64, axis=1).ravel()
    cols = np.tile(holes, (1, 64)).ravel()
    for j in range(11):
        t = model.evaluate(u[holes], "k")
        K = F + sp.csr_matrix((t.ravel(), (rows, cols)), shape=F.shape)
        beta = 1e7 * K.diagonal().max()
        K[fixed, fixed] = beta
        f[fixed] = beta * bc if j == 0 else 0.0
        du = spsolve(K, f, permc_spec="COLAMD")
        u += du
        f = -(F @ u)
        f[holes] -= model.evaluate(u[holes], "q")
        f[fixed] = 0
        update = np.linalg.norm(du) / np.linalg.norm(u)
        if update < 0.001:
            break
    return u, j + 1, float(update), float(np.linalg.norm(f))


def interp(src, dest):
    # Reusable linear griddata weights, including triangulation of the outer mesh.
    de = Delaunay(src)
    ic = de.find_simplex(dest)
    assert ic.min() >= 0
    tt = de.transform[ic]
    ww = np.einsum("ijk,ik->ij", tt[:, :2, :], dest - tt[:, 2])
    v = np.column_stack([ww, 1.0 - ww.sum(1)])
    return sp.csr_matrix(
        (v.ravel(), de.simplices[ic].ravel(), np.arange(0, 3 * (len(v) + 1), 3)),
        shape=(len(dest), len(src)),
    )


def sample_grid(w, centres):
    xyz = np.linspace(0.1, 1.5, 500) if w == 1.6 else np.linspace(0, w, 300)
    p = np.stack(np.meshgrid(xyz, xyz), -1).reshape(-1, 2)
    n = round(len(centres) ** 0.5)
    ij = np.clip((p / (w / n)).astype(int), 0, n - 1)
    return p[((p - centres[ij[:, 0] + n * ij[:, 1]]) ** 2).sum(1) > 0.15**2]


def query(model, z, u, holes, centres, points):
    mask, v = model.decode(z, u[holes], centres, points)
    v[~mask] = interp(z, points[~mask]) @ u
    return mask, v


def run(model, n, case, sample=0, check=False):
    fig4 = case.startswith("fig")
    xy, tri, i, z, tz, j, holes, centres, fmesh, nmesh = geometry(n, fig4)
    print("mesh", case, len(xy), len(z), fmesh, nmesh, flush=True)
    if fig4:
        d = np.load(H / "single_hole_problem" / ("bc" + case[-1] + ".npz"))
        bc = np.r_[d["left_T_BC"], d["right_T_BC"]]
    else:
        d = np.load(H / "multi_hole_problem" / "bc_set" / f"HoleNum_{n}BCs.npz")
        bc = np.r_[d["left_T_BC_list"][sample], d["right_T_BC_list"][sample]]
    assert bc.shape == i.shape == j.shape
    t = now()
    F = assemble(xy, tri)
    free = np.setdiff1d(np.arange(len(xy)), i)
    A = F[free][:, free].tocsr()
    b = -(F[free][:, i] @ bc)
    t1 = now()
    ref = spsolve(A, b, permc_spec="COLAMD")
    t2 = now()
    ev = np.linalg.norm(b - A @ ref) / np.linalg.norm(b)
    assert ev < 1.0e-9
    tf = now()
    G = assemble(z, tz)
    tn = now()
    u, it, update, eq = noem_solve(model, G, z, bc, j, holes)
    te = now()
    mask, noem = query(model, z, u, holes, centres, xy[free])
    tr = now()
    print(
        "solve",
        case,
        ev,
        it,
        update,
        rel(noem, ref),
        "TIMES",
        t1 - t,
        t2 - t1,
        tn - tf,
        te - tn,
        tr - te,
        flush=True,
    )
    np.savez_compressed(
        OUT / (case + "_fields.npz"),
        b=b,
        ref=ref,
        noem=noem,
        x=xy[free, 0],
        y=xy[free, 1],
        mask=mask,
        xy=xy,
        tri=tri,
        fixed=i,
        bc=bc,
        free=free,
        centres=centres,
        outer_nodes=z,
        outer_triangles=tz,
        outer_T=u,
        interface=holes,
    )
    sp.save_npz(OUT / (case + "_A.npz"), A)
    points = sample_grid(xy.max(), centres)
    P = interp(xy, points)
    rg = P[:, free] @ ref + P[:, i] @ bc
    gm, ng = query(model, z, u, holes, centres, points)
    np.savez_compressed(OUT / (case + "_grid.npz"), points=points, reference=rg, noem=ng, mask=gm)
    sp.save_npz(OUT / (case + "_P.npz"), P)
    rec = {
        "case": case,
        "sample": sample,
        "holes": n * n,
        "FEM_nodes": len(xy),
        "NOEM_nodes": len(z),
        "FEM_free": len(free),
        "NOEM_free": len(z) - len(j),
        "FEM_mesh_s": fmesh,
        "FEM_assemble_s": t1 - t,
        "FEM_solve_s": t2 - t1,
        "NOEM_mesh_s": nmesh,
        "NOEM_assemble_s": tn - tf,
        "NOEM_Newton_s": te - tn,
        "NOEM_decode_to_free_s": tr - te,
        "NOEM_iterations": it,
        "last_relative_update": update,
        "free_interface_residual_abs": eq,
        "converged": update < 0.001,
        "FEM_relative_residual": ev,
        "NOEM_error_free_pct": 100 * rel(noem, ref),
        "NOEM_error_full_pct": 100
        * np.linalg.norm(noem - ref)
        / np.hypot(np.linalg.norm(ref), np.linalg.norm(bc)),
        "NOEM_error_grid_pct": 100 * rel(ng, rg),
        "NOEM_error_grid_inside_pct": 100 * rel(ng[gm], rg[gm]),
        "NOEM_error_grid_outside_pct": 100 * rel(ng[~gm], rg[~gm]),
        "NOEM_interpolated_FEM_residual": float(np.linalg.norm(A @ noem - b) / np.linalg.norm(b)),
        "upstream_solver_diff_pct": None,
    }
    if check:
        ua, _ = don_solver_v3.one_solver(z, tz, bc, j, [], [], holes, don_element, is_logging=False)
        rec["upstream_solver_diff_pct"] = 100 * rel(u, ua)
        assert rel(u, ua) < 0.001
    print(
        "grid err pct",
        rec["NOEM_error_grid_pct"],
        "upstream solver gap pct",
        rec["upstream_solver_diff_pct"],
        flush=True,
    )
    return rec


def main():
    OUT.mkdir(exist_ok=True)
    t = now()
    net = getnet()
    t1 = now()
    model = Frozen(net)
    t2 = now()
    x = np.random.default_rng(123).normal(size=(1, 64))
    gap_q = rel(model.evaluate(x, "q")[0], don_element.get_q(x[0]))
    gap_k = rel(model.evaluate(x, "k")[0], don_element.get_k(x[0]))
    print("energy gradient and Hessian consistency", gap_q, gap_k, flush=True)
    assert max(gap_q, gap_k) < 1.0e-4
    info = {
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gmsh": gmsh.__version__,
        "scipy": scipy.__version__,
        "weights": hashlib.sha256((H / "deeponet.pth").read_bytes()).hexdigest(),
        "model_read_s": t1 - t,
        "shared_gram_setup_s": t2 - t1,
        "check_gradient_rel": float(gap_q),
        "check_hessian_rel": float(gap_k),
    }
    (OUT / "heat_info.json").write_text(json.dumps(info, indent=2))
    rows = []
    for n, case in [
        (1, "heat_1"),
        (2, "heat_4"),
        (4, "heat_16"),
        (1, "fig4_bc1"),
        (1, "fig4_bc2"),
        (10, "heat_100"),
    ]:
        rows.append(run(model, n, case, check=case == "heat_1"))
        with (OUT / "heat_summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
