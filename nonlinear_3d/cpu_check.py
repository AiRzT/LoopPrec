"""Offline CPU checks of saved nonlinear trajectories at selected time levels.

Run python -B nonlinear_3d/cpu_check.py <results-dir>. The full 3-D free
system is reconstructed using the original SciPy assembly and NumPy G2P.
SuperLU checks the current linear system conditional on the saved history,
damage and source. It is not an independent nonlinear time integration.
"""
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.sparse import bmat
from scipy.sparse.linalg import splu
from case3d import Problem, load
from realistic_3d.realistic_time_mpm_3d import particle_kinematics_g2p_realistic_3d


def relative(err, ref):
    return float(np.linalg.norm(err) / max(np.linalg.norm(ref), 1e-20))


def direct(A, b, s):
    """Tensor-grid nested dissection, following biot_stress/audit/reference.py."""
    def split(nodes):
        if max(nodes.shape) <= 4:
            return nodes.ravel()
        axis = int(np.argmax(nodes.shape))
        mid = nodes.shape[axis] // 2
        lo, sep, hi = np.split(nodes, [mid, mid + 1], axis=axis)
        return np.concatenate([split(lo), split(hi), split(sep)])

    grid = np.arange(s.geom.n_nodes).reshape(s.shape)
    ids = np.full(s.mask.shape, -1, dtype=np.int32)
    ids[s.mask] = np.arange(s.ndof)
    order = ids.reshape(4, -1)[:, split(grid)].T.ravel()
    order = order[order >= 0]
    mat = A[order][:, order].tocsc()
    lu = splu(mat, permc_spec="NATURAL", diag_pivot_thresh=0.01,
              options={"SymmetricMode": True})
    sol = lu.solve(b[order])
    sol += lu.solve(b[order] - mat @ sol)
    result = np.empty_like(sol)
    result[order] = sol
    return result


def check(s, x, d, rate, k, do_lu):
    geom, cfg = s.geom, s.cfg
    p0, T = s.spec.p0_pa, s.spec.period
    z = np.zeros(geom.n_mp)

    def g2p(step):
        if step <= 0:
            return z, z, z
        field = np.zeros(4 * geom.n_nodes)
        field[3 * geom.n_nodes:] = load(s, step)[0]
        field[s.mask] = x[step - 1]
        stiffness = 1. - cfg.softening_alpha * d[step - 1]
        return particle_kinematics_g2p_realistic_3d(
            geom, *field.reshape(4, -1), stiffness)

    lift, bu, _ = load(s, k)
    current, damage, r = x[k-1], d[k-1], rate[k-1]
    previous_d, previous_r = (d[k-2], rate[k-2]) if k > 1 else (z, z)
    q, _, tau = g2p(k)
    effective = np.maximum(0.25 * s.sig, s.sig - 0.45 * np.maximum(p0 * q, 0.))
    csr2 = np.square(p0 * tau / effective)
    r_law = np.where(s.active, (cfg.csr_rate / T) * csr2 /
                     (cfg.csr_half + csr2) * (cfg.max_damage_ru - damage), 0.)
    damage_law = previous_d + 0.5 * s.dt * (previous_r + r_law)
    q1, e1, _ = g2p(k-1)
    q2, e2, _ = g2p(k-2)
    hist = s.cp * q1 + s.ce * e1
    if k > 1:
        hist = 2. * hist - .5 * (s.cp * q2 + s.ce * e2)
    F, Q, B = s.stages_for(1. if k == 1 else 1.5)
    U = s.update((1. - cfg.softening_alpha * damage)[s.active])
    A = bmat([[U, s.C], [B, Q]], format="csr")

    def rhs(rate_now):
        source = s.cp * (s.sig / p0) * s.dt * rate_now
        weights = s.data["vol_mp"] * (hist + source)
        nodal = np.bincount(geom.conn.ravel(), (geom.N * weights[:, None]).ravel(),
                            minlength=geom.n_nodes)
        return np.concatenate((bu, (nodal - F @ lift)[s.qf]))

    b = rhs(r)
    law_b = rhs(r_law)
    ax = A @ current
    u, p = slice(0, s.nu), slice(s.nu, None)
    row = dict(step=int(k), time_s=float(k * s.dt),
               residual_u=relative(ax[u] - b[u], b[u]),
               residual_p=relative(ax[p] - b[p], b[p]),
               residual_p_recomputed_rate=relative(ax[p] - law_b[p], law_b[p]),
               rate_inf_per_s=float(np.max(np.abs(r - r_law))),
               dt_rate_inf=float(s.dt * np.max(np.abs(r - r_law))),
               damage_inf=float(np.max(np.abs(damage - damage_law))),
               trapezoid_inf=float(np.max(np.abs(
                   damage - previous_d - .5 * s.dt * (previous_r + r)))))
    if do_lu:
        ref = direct(A, b, s)
        residual = A @ ref - b
        row.update(lu_rel_u=relative(current[u] - ref[u], ref[u]),
                   lu_rel_p=relative(current[p] - ref[p], ref[p]),
                   lu_residual_u=relative(residual[u], b[u]),
                   lu_residual_p=relative(residual[p], b[p]))
    return row


def main(folder):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    s = Problem(*(meta[key] for key in ("nx", "ny", "nz", "spw")))
    n, spw = meta["steps"], meta["spw"]
    levels = sorted({1, n} | {w * spw for w in (1, 8, 16, 32, 48, 64) if w * spw <= n})
    lu_steps = {1, 8 * spw, n}
    result = dict(ndof=int(s.ndof), numpy=np.__version__, scipy=scipy.__version__,
                  note="Relative L2 norms on free rows or components. SuperLU uses saved history, damage and rate.",
                  checks={}, maxima={})
    for j, name in enumerate(meta["methods"]):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as archive:
            x, d, rate = [archive[key] for key in ("x", "d", "rate")]
        if x.shape != (n, s.ndof) or d.shape != (n, s.geom.n_mp) or rate.shape != d.shape:
            raise ValueError((name, x.shape, d.shape, rate.shape))
        rows = []
        for k in levels:
            row = check(s, x, d, rate, k, j == 0 and k in lu_steps)
            print(name, k, json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
        result["checks"][name] = rows
        result["maxima"][name] = {
            key: max(row[key] for row in rows if key in row)
            for key in rows[0] if key not in ("step", "time_s")}
        del x, d, rate
    (folder / "cpu_check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
