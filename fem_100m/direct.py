"""Complex H8 Galerkin assembly on small levels, with a reusable SuperLU solve."""
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from threadpoolctl import ThreadpoolController


def _conductivity(case):
    path = (Path(__file__).resolve().parents[1] / "realistic_3d" /
            "comsol_verification" / case["log10k_grid_file"])
    txt = path.read_text(encoding="utf-8").splitlines()
    i = txt.index("% Grid")
    xyz = [np.fromstring(line, sep=" ") for line in txt[i+1:i+4]]
    logk = np.fromstring(" ".join(txt[txt.index("% Data")+1:]), sep=" ")
    table = logk.reshape(tuple(len(t) for t in xyz[::-1]))
    lookup = RegularGridInterpolator(xyz[::-1], table)
    lo, hi = np.array([(t[0], t[-1]) for t in xyz]).T
    return lambda points: 10.**lookup(np.clip(points, lo, hi)[..., ::-1])


def _volume(mesh, c):
    """All rows including prescribed values. Local reference axes are x,y,z."""
    p, q, y = mesh["p"], mesh["quad"], mesh["y"]
    ny, n = len(y), len(p)*len(y)
    coords = np.empty((len(p), ny, 3))
    coords[:, :, 0], coords[:, :, 2] = p[:, 0, None], p[:, 1, None]
    coords[:, :, 1] = y
    low = ny*q[:, None, :] + np.arange(ny-1, dtype=np.int32)[None, :, None]
    conn = np.concatenate([low, low+1], axis=2).reshape(-1, 8)
    xyz = coords.reshape(-1, 3)[conn]
    signs = np.array([[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1],
                      [-1,  1, -1], [1,  1, -1], [1,  1, 1], [-1,  1, 1]])
    lam = 2*c["nu"]/(1-2*c["nu"])
    mass = c["G0_pa"]*c["storage_pa_inv"]
    flow = c["G0_pa"]*c["period_s"]/(2*np.pi*c["gamma_w"])
    k = _conductivity(c)
    mat = np.zeros((len(conn), 4, 8, 4, 8), np.complex128)
    for xi in signs/np.sqrt(3.):
        a = 1.+signs*xi
        shape = np.prod(a, axis=1)/8.
        grad_ref = signs*np.roll(a, 1, axis=1)*np.roll(a, -1, axis=1)/8.
        jac = xyz.transpose(0, 2, 1) @ grad_ref
        vol = np.linalg.det(jac)
        if vol.min() <= 0:
            raise ValueError("Nonpositive H8 Jacobian")
        dv = vol[:, None, None]
        grad = grad_ref @ np.linalg.inv(jac)
        stiffness = dv*(grad @ grad.transpose(0, 2, 1))
        for i in range(3):
            mat[:, i, :, i, :] += stiffness
            for j in range(3):
                outer = dv * grad[:, :, i, None]*grad[:, None, :, j]
                mat[:, i, :, j, :] += lam*outer + outer.transpose(0, 2, 1)
            div = dv * grad[:, :, i, None]*shape
            mat[:, i, :, 3, :] -= div
            mat[:, 3, :, i, :] += 1j*div.transpose(0, 2, 1)
        kg = k(shape @ xyz)
        mat[:, 3, :, 3, :] += (flow*kg)[:, None, None]*stiffness
        mat[:, 3, :, 3, :] += 1j*mass*dv*np.outer(shape, shape)
    dofs = (conn[:, None, :] + n*np.arange(4, dtype=np.int32)[None, :, None]).reshape(-1, 32)
    rows = np.repeat(dofs, 32, axis=1).ravel()
    cols = np.tile(dofs, (1, 32)).ravel()
    return coo_matrix((mat.ravel(), (rows, cols)), shape=(4*n, 4*n)).tocsr()


def _boundary(mesh, c):
    p, y = mesh["p"], mesh["y"]
    x, z = p.T
    free = np.ones((4, len(p), len(y)), bool)
    free[:3, (z == 0.) | mesh["wall"], :] = False
    free[0, np.abs(x) == .5*c["lx"], :] = False
    free[1, :, [0, -1]] = False
    top = np.flatnonzero(z == c["hs"])
    top = top[np.argsort(x[top])]
    free[3, top, :] = False
    lift = np.zeros(free.shape, np.complex128)
    lift[3, top, :] = np.exp(-1j*(c["kx"]*x[top, None]+c["ky"]*y))
    # The analytic wave traction is evaluated directly at the four Gauss
    # points of each planar face, separately from the pressure lift.
    traction = np.zeros_like(lift)
    dx, dy = np.diff(x[top]), np.diff(y)
    gauss = .5 + np.array([-1., 1.])/(2*np.sqrt(3.))
    for r in gauss:
        for s in gauss:
            phase = c["kx"]*(x[top[:-1]] + r*dx)[:, None] + c["ky"]*(y[:-1] + s*dy)
            load = -.25*dx[:, None]*dy*np.exp(-1j*phase)
            for i, nx in enumerate((1.-r, r)):
                for j, ny in enumerate((1.-s, s)):
                    traction[2, top[i:i+len(dx)], j:j+len(dy)] += nx*ny*load
    return free, lift, traction


class Coarse:
    """Small-level reference solve and zero-trace correction operator."""

    def __init__(self, mesh, case):
        self._threads = ThreadpoolController()
        with self._threads.limit(limits=1):
            self.free, self.lift, self.traction = _boundary(mesh, case)
            self.matrix = _volume(mesh, case)
            self._idx = np.flatnonzero(self.free)
            reduced = self.matrix[self._idx][:, self._idx].tocsc()
            self._lu = splu(reduced, permc_spec="MMD_AT_PLUS_A")

    def solve(self, rhs):
        """Return the homogeneous correction for an unscaled force/flux defect."""
        b = np.asarray(rhs, dtype=np.complex128).ravel()[self._idx]
        result = np.zeros(self.free.shape, np.complex128)
        with self._threads.limit(limits=1):
            result.ravel()[self._idx] = self._lu.solve(b)
        return result

    def solution(self):
        rhs = self.traction.ravel() - self.matrix @ self.lift.ravel()
        return self.lift + self.solve(rhs)
