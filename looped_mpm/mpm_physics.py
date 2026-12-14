"""2D Two-Phase Coupled Biot MPM Weak-Form Physics Engine & Exact Sparse Solver.

Domain:
  (x, z) in [-Lx/2, Lx/2] x [0, Hs], structured background grid of (Nz_node, Nx_node) = (32, 64) nodes,
  so (31, 63) background cells with (n_sub x n_sub) = 3x3 Lagrangian material points per cell.
  Circular rigid, impermeable buried pipe of radius R centered at (xc, zc).
  Material points inside the pipe have V_p = 0 (cut-cell MPM representation).

Unknowns (dimensionless phasors):
  u_tilde = (G / P0) * u_x   [m]
  w_tilde = (G / P0) * u_z   [m]
  q       = p / P0           [-]
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter
import torch

from .config import BiotMPMConfig  # single source of truth


def solve_dispersion(omega: float, depth: float, g: float = 9.81) -> float:
    """Solve linear wave dispersion omega^2 = g * k * tanh(k * d)."""
    k = omega * omega / g
    for _ in range(25):
        th = math.tanh(k * depth)
        f = g * k * th - omega * omega
        df = g * th + g * k * depth * (1.0 - th * th)
        k -= f / df
    return k


def generate_seabed_case(
    rng: np.random.Generator,
    cfg: BiotMPMConfig,
    hard_ood: bool = False,
) -> Dict[str, np.ndarray | float]:
    """Generate a 2D heterogeneous log10(K) field + wave & buried-pipe parameters."""
    nx_c, nz_c = cfg.nx_node - 1, cfg.nz_node - 1
    dx = cfg.lx / nx_c
    dz = cfg.hs / nz_c

    if not hard_ood:
        period = float(rng.uniform(1.20, 1.85))
        burial_bD = float(rng.uniform(0.95, 1.55))
        xc = float(rng.uniform(-0.14, 0.14))
        beta_deg = float(rng.uniform(-40.0, 40.0))
        mean_log10k = float(rng.uniform(-4.95, -4.10))
        log_std = float(rng.uniform(0.32, 0.58))  # ~10^2 to 10^3 contrast
        corr_x = float(rng.uniform(0.18, 0.48))
        corr_z = float(rng.uniform(0.05, 0.14))
        lens_amp = float(rng.uniform(0.35, 0.60)) if rng.random() < 0.5 else 0.0
    else:
        # Harder OOD regime: 10^4 to 10^5 permeability contrast + sharp asymmetric channels/lenses
        period = float(rng.uniform(1.15, 1.90))
        burial_bD = float(rng.uniform(0.88, 1.62))
        xc = float(rng.uniform(-0.18, 0.18))
        beta_deg = float(rng.uniform(-45.0, 45.0))
        mean_log10k = float(rng.uniform(-5.15, -4.05))
        log_std = float(rng.uniform(0.85, 1.15))  # up to ~10^5 contrast!
        corr_x = float(rng.uniform(0.12, 0.42))
        corr_z = float(rng.uniform(0.035, 0.10))
        lens_amp = float(rng.uniform(0.85, 1.25))

    white = rng.standard_normal((nz_c, nx_c))
    smooth = gaussian_filter(white, sigma=(corr_z / dz, corr_x / dx), mode="reflect")
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-12) * log_std

    D = 2.0 * cfg.pipe_radius
    zc = cfg.hs - burial_bD * D

    xs = -0.5 * cfg.lx + (np.arange(nx_c) + 0.5) * dx
    zs = (np.arange(nz_c) + 0.5) * dz
    XX, ZZ = np.meshgrid(xs, zs, indexing="xy")

    if lens_amp > 0.0:
        angle = float(rng.uniform(-0.65, 0.65))
        sx = float(rng.uniform(0.11, 0.22))
        sz = float(rng.uniform(0.05, 0.11))
        offset = 1.45 * cfg.pipe_radius
        x1, z1 = xc - offset * math.cos(angle), zc - offset * math.sin(angle)
        x2, z2 = xc + offset * math.cos(angle), zc + offset * math.sin(angle)
        sign = 1.0 if rng.random() < 0.5 else -1.0
        lens = sign * lens_amp * (
            np.exp(-0.5 * (((XX - x1) / sx) ** 2 + ((ZZ - z1) / sz) ** 2))
            - np.exp(-0.5 * (((XX - x2) / sx) ** 2 + ((ZZ - z2) / sz) ** 2))
        )
        smooth = smooth + lens

    clip_lim = 2.55 if hard_ood else 1.55
    field = np.clip(smooth - smooth.mean(), -clip_lim, clip_lim)
    field = (field - field.mean() + mean_log10k).astype(np.float32)

    omega = 2.0 * math.pi / period
    kw = solve_dispersion(omega, cfg.water_depth)
    kx = kw * math.cos(math.radians(beta_deg))

    return {
        "log10k": field,  # [nz_c, nx_c]
        "period": period,
        "burial_bD": burial_bD,
        "xc": xc,
        "zc": zc,
        "beta_deg": beta_deg,
        "kw": kw,
        "kx": kx,
    }


class MPMGridGeometry:
    """Precomputed structured background grid & sub-cell Lagrangian material points."""

    def __init__(self, cfg: BiotMPMConfig):
        self.cfg = cfg
        self.nx_n, self.nz_n = cfg.nx_node, cfg.nz_node
        self.nx_c, self.nz_c = cfg.nx_node - 1, cfg.nz_node - 1
        self.dx = cfg.lx / self.nx_c
        self.dz = cfg.hs / self.nz_c
        self.n_nodes = self.nx_n * self.nz_n

        x_nodes = np.linspace(-0.5 * cfg.lx, 0.5 * cfg.lx, self.nx_n)
        z_nodes = np.linspace(0.0, cfg.hs, self.nz_n)
        XN, ZN = np.meshgrid(x_nodes, z_nodes, indexing="xy")  # [nz_n, nx_n]
        self.x_nodes_1d = x_nodes
        self.z_nodes_1d = z_nodes
        self.node_xz = np.stack([XN.ravel(), ZN.ravel()], axis=1)  # [N_nodes, 2]

        # Outer boundary masks on nodes
        self.is_bottom = ZN.ravel() <= 1e-9
        self.is_top = ZN.ravel() >= cfg.hs - 1e-9
        self.is_side = np.abs(XN.ravel()) >= 0.5 * cfg.lx - 1e-9
        self.is_outer_disp_fixed = self.is_bottom | self.is_side
        self.is_top_dirichlet_p = self.is_top

        # Build n_sub x n_sub material points per cell
        sub_1d = (np.arange(cfg.n_sub) + 0.5) / cfg.n_sub  # local xi, eta in (0, 1)
        w_sub = (self.dx * self.dz) / (cfg.n_sub * cfg.n_sub)

        pts_x, pts_z, pts_cell_iz, pts_cell_ix = [], [], [], []
        N_vals, dN_dx, dN_dz, conn = [], [], [], []

        for iz in range(self.nz_c):
            z0 = iz * self.dz
            for ix in range(self.nx_c):
                x0 = -0.5 * cfg.lx + ix * self.dx
                n00 = iz * self.nx_n + ix
                n10 = n00 + 1
                n01 = n00 + self.nx_n
                n11 = n01 + 1
                c_nodes = [n00, n10, n01, n11]
                for eta in sub_1d:
                    for xi in sub_1d:
                        pts_x.append(x0 + xi * self.dx)
                        pts_z.append(z0 + eta * self.dz)
                        pts_cell_iz.append(iz)
                        pts_cell_ix.append(ix)
                        conn.append(c_nodes)
                        N_vals.append([
                            (1.0 - xi) * (1.0 - eta),
                            xi * (1.0 - eta),
                            (1.0 - xi) * eta,
                            xi * eta,
                        ])
                        dN_dx.append([
                            -(1.0 - eta) / self.dx,
                            (1.0 - eta) / self.dx,
                            -eta / self.dx,
                            eta / self.dx,
                        ])
                        dN_dz.append([
                            -(1.0 - xi) / self.dz,
                            -xi / self.dz,
                            (1.0 - xi) / self.dz,
                            xi / self.dz,
                        ])

        self.mp_x = np.asarray(pts_x, dtype=np.float64)
        self.mp_z = np.asarray(pts_z, dtype=np.float64)
        self.mp_iz = np.asarray(pts_cell_iz, dtype=np.int64)
        self.mp_ix = np.asarray(pts_cell_ix, dtype=np.int64)
        self.mp_vol_full = w_sub
        self.conn = np.asarray(conn, dtype=np.int64)      # [P, 4]
        self.N = np.asarray(N_vals, dtype=np.float64)     # [P, 4]
        self.dN_dx = np.asarray(dN_dx, dtype=np.float64)  # [P, 4]
        self.dN_dz = np.asarray(dN_dz, dtype=np.float64)  # [P, 4]
        self.n_mp = len(self.mp_x)

        # Top boundary 3-point Gauss quadrature per top cell edge for wave normal traction
        gp = 0.5 * (1.0 + np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)]))
        gw = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
        top_iz = self.nz_n - 1
        self.top_edge_nodes = []
        self.top_edge_x = []
        self.top_edge_N = []
        self.top_edge_w = []
        for ix in range(self.nx_c):
            x0 = -0.5 * cfg.lx + ix * self.dx
            n_left = top_iz * self.nx_n + ix
            n_right = n_left + 1
            for xi, wi in zip(gp, gw):
                self.top_edge_nodes.append([n_left, n_right])
                self.top_edge_x.append(x0 + xi * self.dx)
                self.top_edge_N.append([1.0 - xi, xi])
                self.top_edge_w.append(wi * self.dx)
        self.top_edge_nodes = np.asarray(self.top_edge_nodes, dtype=np.int64)
        self.top_edge_x = np.asarray(self.top_edge_x, dtype=np.float64)
        self.top_edge_N = np.asarray(self.top_edge_N, dtype=np.float64)
        self.top_edge_w = np.asarray(self.top_edge_w, dtype=np.float64)

    def case_masks_and_params(self, case: Dict) -> Dict[str, np.ndarray | float]:
        """Compute active particle volumes, nodal masks, column init, and Biot numbers."""
        cfg = self.cfg
        xc, zc = float(case["xc"]), float(case["zc"])
        R = cfg.pipe_radius
        log10k_cell = np.asarray(case["log10k"], dtype=np.float64)  # [nz_c, nx_c]

        dist2_mp = (self.mp_x - xc) ** 2 + (self.mp_z - zc) ** 2
        outside_mp = dist2_mp > (R * R)
        vol_mp = np.where(outside_mp, self.mp_vol_full, 0.0)  # [P]

        # Geometric mean conductivity over active soil particles
        log10k_mp = log10k_cell[self.mp_iz, self.mp_ix]
        mean_log10k = float(np.sum(vol_mp * log10k_mp) / np.sum(vol_mp))
        k_ref = 10.0 ** mean_log10k
        kr_mp = 10.0 ** (log10k_mp - mean_log10k)

        omega = 2.0 * math.pi / float(case["period"])
        mp_num = omega * cfg.gamma_w * cfg.storage / k_ref
        me_num = omega * cfg.gamma_w / (k_ref * cfg.shear_modulus)

        # Nodal active volume from P2G
        nodal_vol = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(nodal_vol, self.conn, vol_mp[:, None] * self.N)
        cell_area = self.dx * self.dz
        active_node = nodal_vol > (0.04 * cell_area)

        dist_node = np.hypot(self.node_xz[:, 0] - xc, self.node_xz[:, 1] - zc)
        pipe_disp_pin = dist_node <= (R + 0.45 * min(self.dx, self.dz))

        disp_free = active_node & (~self.is_outer_disp_fixed) & (~pipe_disp_pin)
        flu_free = active_node & (~self.is_top_dirichlet_p)

        # Top mudline wave forcing f_w^top = -int h(x) N_I dx
        kx = float(case["kx"])
        h_edge = np.exp(-1j * kx * self.top_edge_x)
        fw_top = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(
            fw_top,
            self.top_edge_nodes,
            -(self.top_edge_w * h_edge)[:, None] * self.top_edge_N,
        )

        # Prescribed mudline pressure q_top on top nodes
        q_dirichlet = np.zeros(self.n_nodes, dtype=np.complex128)
        q_dirichlet[self.is_top_dirichlet_p] = np.exp(-1j * kx * self.node_xz[self.is_top_dirichlet_p, 0])

        # Analytical 1D column attenuation profile for Step-0 initialization
        s_eff = cfg.storage + 1.0 / ((cfg.lam_star + 2.0) * cfg.shear_modulus)
        k_cell_phys = 10.0 ** log10k_cell
        kw = float(case["kw"])
        kappa_cell = np.sqrt(kw * kw + 1j * omega * cfg.gamma_w * s_eff / k_cell_phys)  # [nz_c, nx_c]
        # Cumulative downward integral from top (z = Hs) to z_node
        col_int_nodes = np.zeros((self.nz_n, self.nx_n), dtype=np.complex128)
        # Pad cell columns to nx_n nodes by nearest edge average
        kappa_nodal_x = np.empty((self.nz_c, self.nx_n), dtype=np.complex128)
        kappa_nodal_x[:, 1:-1] = 0.5 * (kappa_cell[:, :-1] + kappa_cell[:, 1:])
        kappa_nodal_x[:, 0] = kappa_cell[:, 0]
        kappa_nodal_x[:, -1] = kappa_cell[:, -1]
        for iz in range(self.nz_c - 1, -1, -1):
            col_int_nodes[iz] = col_int_nodes[iz + 1] + kappa_nodal_x[iz] * self.dz
        h_nodes = np.exp(-1j * kx * self.node_xz[:, 0]).reshape(self.nz_n, self.nx_n)
        q_col = (h_nodes * np.exp(-col_int_nodes)).ravel()
        q_col = np.where(active_node, q_col, 0.0 + 0.0j)
        q_col[self.is_top_dirichlet_p] = q_dirichlet[self.is_top_dirichlet_p]

        return {
            "vol_mp": vol_mp,
            "kr_mp": kr_mp,
            "mean_log10k": mean_log10k,
            "mp_num": mp_num,
            "me_num": me_num,
            "nodal_vol": nodal_vol,
            "active_node": active_node,
            "disp_free": disp_free,
            "flu_free": flu_free,
            "fw_top": fw_top,
            "q_dirichlet": q_dirichlet,
            "q_col": q_col,
        }


def solve_case_exact_mpm(geom: MPMGridGeometry, case: Dict) -> Dict[str, np.ndarray | float]:
    """Assemble and solve the exact discrete MPM coupled Biot linear system in SciPy."""
    info = geom.case_masks_and_params(case)
    n = geom.n_nodes
    lam = geom.cfg.lam_star
    vol = info["vol_mp"]       # [P]
    kr = info["kr_mp"]         # [P]
    mp_num = info["mp_num"]
    me_num = info["me_num"]

    # Local 12x12 element/particle matrices for [u_0..3, w_0..3, q_0..3] at all particles [P, 4, 4]
    N = geom.N
    gx = geom.dN_dx
    gz = geom.dN_dz
    v = vol[:, None, None]

    gx_gx = np.einsum("pi,pj->pij", gx, gx)
    gz_gz = np.einsum("pi,pj->pij", gz, gz)
    gx_gz = np.einsum("pi,pj->pij", gx, gz)
    gz_gx = np.einsum("pi,pj->pij", gz, gx)
    gx_N = np.einsum("pi,pj->pij", gx, N)
    gz_N = np.einsum("pi,pj->pij", gz, N)
    N_gx = np.einsum("pi,pj->pij", N, gx)
    N_gz = np.einsum("pi,pj->pij", N, gz)
    N_N = np.einsum("pi,pj->pij", N, N)

    K_uu = v * ((lam + 2.0) * gx_gx + gz_gz)
    K_uw = v * (lam * gx_gz + gz_gx)
    K_uq = -v * gx_N

    K_wu = v * (gx_gz + lam * gz_gx)
    K_ww = v * (gx_gx + (lam + 2.0) * gz_gz)
    K_wq = -v * gz_N

    K_qu = (1j * me_num) * v * N_gx
    K_qw = (1j * me_num) * v * N_gz
    K_qq = v * (kr[:, None, None] * (gx_gx + gz_gz) + (1j * mp_num) * N_N)

    # Assemble global 3n x 3n sparse matrix: blocks (0:u, 1:w, 2:q)
    conn = geom.conn  # [P, 4]
    rows_base = np.repeat(conn[:, :, None], 4, axis=2)  # [P, 4, 4]
    cols_base = np.repeat(conn[:, None, :], 4, axis=1)  # [P, 4, 4]

    blocks = [
        (0, 0, K_uu), (0, 1, K_uw), (0, 2, K_uq),
        (1, 0, K_wu), (1, 1, K_ww), (1, 2, K_wq),
        (2, 0, K_qu), (2, 1, K_qw), (2, 2, K_qq),
    ]
    r_list, c_list, d_list = [], [], []
    active_mp = vol > 0.0
    rb = rows_base[active_mp].ravel()
    cb = cols_base[active_mp].ravel()
    for bi, bj, mat in blocks:
        r_list.append(rb + bi * n)
        c_list.append(cb + bj * n)
        d_list.append(mat[active_mp].astype(np.complex128).ravel())

    A_full = sp.coo_matrix(
        (np.concatenate(d_list), (np.concatenate(r_list), np.concatenate(c_list))),
        shape=(3 * n, 3 * n),
    ).tocsr()

    # Right-hand side b_full (3n): [0, fw_top, 0]
    b_full = np.zeros(3 * n, dtype=np.complex128)
    b_full[n : 2 * n] = info["fw_top"]

    # Prescribed vector x_prescribed (only top Dirichlet q is non-zero)
    x_pres = np.zeros(3 * n, dtype=np.complex128)
    x_pres[2 * n : 3 * n] = info["q_dirichlet"]

    free_mask = np.concatenate([info["disp_free"], info["disp_free"], info["flu_free"]])
    rhs_free = (b_full - A_full @ x_pres)[free_mask]
    A_free = A_full[free_mask][:, free_mask]

    sol_free = spla.spsolve(A_free, rhs_free)
    x_sol = x_pres.copy()
    x_sol[free_mask] = sol_free

    u_sol = x_sol[0:n].reshape(geom.nz_n, geom.nx_n).astype(np.complex64)
    w_sol = x_sol[n : 2 * n].reshape(geom.nz_n, geom.nx_n).astype(np.complex64)
    q_sol = x_sol[2 * n : 3 * n].reshape(geom.nz_n, geom.nx_n).astype(np.complex64)

    return {
        "u": u_sol,
        "w": w_sol,
        "q": q_sol,
        "q_col": info["q_col"].reshape(geom.nz_n, geom.nx_n).astype(np.complex64),
        "disp_free": info["disp_free"].reshape(geom.nz_n, geom.nx_n),
        "flu_free": info["flu_free"].reshape(geom.nz_n, geom.nx_n),
        "active_node": info["active_node"].reshape(geom.nz_n, geom.nx_n),
        "nodal_vol": info["nodal_vol"].reshape(geom.nz_n, geom.nx_n).astype(np.float32),
        "fw_top": info["fw_top"].reshape(geom.nz_n, geom.nx_n).astype(np.complex64),
        "vol_mp": info["vol_mp"].astype(np.float32),
        "kr_mp": info["kr_mp"].astype(np.float32),
        "mean_log10k": float(info["mean_log10k"]),
        "mp_num": float(info["mp_num"]),
        "me_num": float(info["me_num"]),
    }


class BatchedMPMBiot2D(torch.nn.Module):
    """Differentiable GPU P2G/G2P Weak-Form Residual & Pipe-Load Operator."""

    def __init__(self, geom: MPMGridGeometry, device: torch.device):
        super().__init__()
        self.cfg = geom.cfg
        self.nx_n, self.nz_n = geom.nx_n, geom.nz_n
        self.n_nodes = geom.n_nodes
        self.n_mp = geom.n_mp
        self.lam = geom.cfg.lam_star
        self.dx, self.dz = geom.dx, geom.dz

        self.register_buffer("conn", torch.as_tensor(geom.conn, dtype=torch.long, device=device))
        self.register_buffer("N", torch.as_tensor(geom.N, dtype=torch.float32, device=device))
        self.register_buffer("gx", torch.as_tensor(geom.dN_dx, dtype=torch.float32, device=device))
        self.register_buffer("gz", torch.as_tensor(geom.dN_dz, dtype=torch.float32, device=device))
        self.register_buffer("N2", (self.N ** 2))
        self.register_buffer("gx2", (self.gx ** 2))
        self.register_buffer("gz2", (self.gz ** 2))

        nx_lin = torch.linspace(-1.0, 1.0, self.nx_n, device=device)
        nz_lin = torch.linspace(0.0, 1.0, self.nz_n, device=device)
        ZZ, XX = torch.meshgrid(nz_lin, nx_lin, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([XX, ZZ], dim=0))  # [2, nz_n, nx_n]

    def _p2g(self, mp_val: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Scatter-add particle values [B, P] * basis [P, 4] -> nodal grid [B, N_nodes]."""
        B = mp_val.shape[0]
        contrib = mp_val.unsqueeze(-1) * basis.unsqueeze(0).to(mp_val.dtype)  # [B, P, 4]
        idx = self.conn.reshape(1, -1).expand(B, -1)
        out = torch.zeros((B, self.n_nodes), dtype=mp_val.dtype, device=mp_val.device)
        return out.scatter_add(1, idx, contrib.reshape(B, -1))

    def precompute_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Precompute exact Jacobi diagonal scalings and static MPM grid features for a batch."""
        vol = batch["vol_mp"]        # [B, P] float32
        kr = batch["kr_mp"]          # [B, P] float32
        mp_num = batch["mp_num"]     # [B] float32
        me_num = batch["me_num"]     # [B] float32
        disp_free = batch["disp_free"]  # [B, nz_n, nx_n] bool
        flu_free = batch["flu_free"]    # [B, nz_n, nx_n] bool

        B = vol.shape[0]
        lam = self.lam

        du = self._p2g(vol, (lam + 2.0) * self.gx2 + self.gz2).view(B, self.nz_n, self.nx_n)
        dw = self._p2g(vol, self.gx2 + (lam + 2.0) * self.gz2).view(B, self.nz_n, self.nx_n)
        dp_cond = self._p2g(vol * kr, self.gx2 + self.gz2)
        dp_stor = mp_num.unsqueeze(1) * self._p2g(vol, self.N2)
        dp = torch.hypot(dp_cond, dp_stor).view(B, self.nz_n, self.nx_n)

        du = torch.where(disp_free, du.clamp_min(1e-12), torch.ones_like(du))
        dw = torch.where(disp_free, dw.clamp_min(1e-12), torch.ones_like(dw))
        dp = torch.where(flu_free, dp.clamp_min(1e-12), torch.ones_like(dp))

        # Project particle log10(kr) onto background grid nodes via P2G
        nodal_vol = batch["nodal_vol"].clamp_min(1e-12)  # [B, nz_n, nx_n]
        log10_kr_mp = torch.log10(kr.clamp_min(1e-12))
        nodal_log_kr = (
            self._p2g(vol * log10_kr_mp, self.N).view(B, self.nz_n, self.nx_n) / nodal_vol
        )
        nodal_log_kr = torch.where(batch["active_node"], nodal_log_kr, torch.zeros_like(nodal_log_kr))

        vol_frac = (batch["nodal_vol"] / (self.dx * self.dz)).clamp(0.0, 1.5)
        log_dp = torch.where(flu_free, torch.log10(dp), torch.zeros_like(dp)) / 4.0

        coords = self.coord_grid.unsqueeze(0).expand(B, -1, -1, -1)
        log_mp = (torch.log10(mp_num.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1).expand(B, 1, self.nz_n, self.nx_n)
        log_me = (torch.log10(me_num.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1).expand(B, 1, self.nz_n, self.nx_n)
        kx_ch = (batch["kx"].view(B, 1, 1, 1) * 0.2).expand(B, 1, self.nz_n, self.nx_n)

        # Static MPM feature tensor [B, 10, 32, 64]
        static_feats = torch.cat([
            nodal_log_kr.unsqueeze(1) / 2.0,
            log_dp.unsqueeze(1),
            vol_frac.unsqueeze(1),
            disp_free.float().unsqueeze(1),
            flu_free.float().unsqueeze(1),
            coords,
            log_mp,
            log_me,
            kx_ch,
        ], dim=1)

        return {
            "du": du,
            "dw": dw,
            "dp": dp,
            "static_feats": static_feats,
        }

    def apply_operator(
        self,
        u: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute homogeneous MPM action A(u, w, q) via G2P -> particle stress/flux -> P2G."""
        B = u.shape[0]
        vol = batch["vol_mp"].to(u.real.dtype)  # [B, P]
        kr = batch["kr_mp"].to(u.real.dtype)    # [B, P]
        mp_num = batch["mp_num"].to(u.real.dtype).unsqueeze(1)
        me_num = batch["me_num"].to(u.real.dtype).unsqueeze(1)
        lam = self.lam

        u_f = u.reshape(B, self.n_nodes)
        w_f = w.reshape(B, self.n_nodes)
        q_f = q.reshape(B, self.n_nodes)

        # G2P: gather 4 corner nodal values for every material point [B, P, 4]
        u_c = u_f[:, self.conn]
        w_c = w_f[:, self.conn]
        q_c = q_f[:, self.conn]

        N = self.N.to(u.dtype).unsqueeze(0)
        gx = self.gx.to(u.dtype).unsqueeze(0)
        gz = self.gz.to(u.dtype).unsqueeze(0)

        du_dx = (u_c * gx).sum(dim=-1)
        du_dz = (u_c * gz).sum(dim=-1)
        dw_dx = (w_c * gx).sum(dim=-1)
        dw_dz = (w_c * gz).sum(dim=-1)
        q_mp = (q_c * N).sum(dim=-1)
        dq_dx = (q_c * gx).sum(dim=-1)
        dq_dz = (q_c * gz).sum(dim=-1)

        # Particle effective stresses & volumetric strain
        ev = du_dx + dw_dz
        sxx = (lam + 2.0) * du_dx + lam * dw_dz
        szz = lam * du_dx + (lam + 2.0) * dw_dz
        txz = du_dz + dw_dx

        # P2G internal forces & fluid mass balance
        au = self._p2g(vol * (sxx - q_mp), self.gx) + self._p2g(vol * txz, self.gz)
        aw = self._p2g(vol * txz, self.gx) + self._p2g(vol * (szz - q_mp), self.gz)
        aq = (
            self._p2g(vol * kr * dq_dx, self.gx)
            + self._p2g(vol * kr * dq_dz, self.gz)
            + 1j * self._p2g(vol * (mp_num * q_mp + me_num * ev), self.N)
        )

        return (
            au.view(B, self.nz_n, self.nx_n),
            aw.view(B, self.nz_n, self.nx_n),
            aq.view(B, self.nz_n, self.nx_n),
        )

    def preconditioned_residual(
        self,
        u: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Jacobi-preconditioned nodal residuals r_tilde = (b - A(X)) / D on free DOFs."""
        au, aw, aq = self.apply_operator(u, w, q, batch)
        ru = torch.where(batch["disp_free"], -au / pre["du"], torch.zeros_like(au))
        rw = torch.where(batch["disp_free"], (batch["fw_top"] - aw) / pre["dw"], torch.zeros_like(aw))
        rq = torch.where(batch["flu_free"], -aq / pre["dp"], torch.zeros_like(aq))
        return ru, rw, rq

    def evaluate_pipe_wall(
        self,
        u: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        xc: torch.Tensor,
        zc: torch.Tensor,
        n_angles: int = 128,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate circumferential wall pore pressure q_w, hydraulic force F_p, and skeletal force F_s."""
        B = q.shape[0]
        device = q.device
        R = self.cfg.pipe_radius
        # Sample on a thin collar r_eval = R + 0.6 * min(dx, dz) outside the cut-cell boundary
        r_eval = R + 0.60 * min(self.dx, self.dz)
        theta = torch.linspace(0.0, 2.0 * math.pi, n_angles + 1, device=device)[:-1]
        cos_t = torch.cos(theta).unsqueeze(0)  # [1, M]
        sin_t = torch.sin(theta).unsqueeze(0)  # [1, M]

        xw = xc.unsqueeze(1) + r_eval * cos_t  # [B, M]
        zw = zc.unsqueeze(1) + r_eval * sin_t  # [B, M]

        # Normalized [-1, 1] coordinates for bilinear grid_sample on nodal grid [B, C, nz_n, nx_n]
        gx_norm = (xw / (0.5 * self.cfg.lx)).clamp(-1.0, 1.0)
        gz_norm = (2.0 * (zw / self.cfg.hs) - 1.0).clamp(-1.0, 1.0)
        sample_grid = torch.stack([gx_norm, gz_norm], dim=-1).unsqueeze(2)  # [B, M, 1, 2]

        # Nodal spatial gradients via central differences on background grid for skeletal stress
        du_dx = torch.gradient(u, spacing=self.dx, dim=-1)[0]
        du_dz = torch.gradient(u, spacing=self.dz, dim=-2)[0]
        dw_dx = torch.gradient(w, spacing=self.dx, dim=-1)[0]
        dw_dz = torch.gradient(w, spacing=self.dz, dim=-2)[0]

        lam = self.lam
        sxx = (lam + 2.0) * du_dx + lam * dw_dz
        szz = lam * du_dx + (lam + 2.0) * dw_dz
        txz = du_dz + dw_dx

        fields_ri = torch.stack([
            q.real, q.imag,
            sxx.real, sxx.imag,
            szz.real, szz.imag,
            txz.real, txz.imag,
        ], dim=1)  # [B, 8, nz_n, nx_n]

        sampled = torch.nn.functional.grid_sample(
            fields_ri, sample_grid, mode="bilinear", align_corners=True
        ).squeeze(-1)  # [B, 8, M]

        qw = torch.complex(sampled[:, 0], sampled[:, 1])
        sxx_w = torch.complex(sampled[:, 2], sampled[:, 3])
        szz_w = torch.complex(sampled[:, 4], sampled[:, 5])
        txz_w = torch.complex(sampled[:, 6], sampled[:, 7])

        dtheta = 2.0 * math.pi / n_angles
        # Hydraulic force per unit pipe length / P0: -R * int q_w * n dtheta
        fp_x = -R * (qw * cos_t).sum(dim=-1) * dtheta
        fp_z = -R * (qw * sin_t).sum(dim=-1) * dtheta
        fp = torch.stack([fp_x, fp_z], dim=-1)  # [B, 2]

        # Skeletal force per unit pipe length / P0: R * int (sigma' * n) dtheta
        fs_x = R * (sxx_w * cos_t + txz_w * sin_t).sum(dim=-1) * dtheta
        fs_z = R * (txz_w * cos_t + szz_w * sin_t).sum(dim=-1) * dtheta
        fs = torch.stack([fs_x, fs_z], dim=-1)  # [B, 2]

        return {
            "qw": qw,
            "fp": fp,
            "fs": fs,
            "ftotal": fp + fs,
        }
