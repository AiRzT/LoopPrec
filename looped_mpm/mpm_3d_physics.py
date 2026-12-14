"""3D Two-Phase Coupled Biot MPM Weak-Form Physics Engine & Exact Sparse Solver.

Domain:
  (x, y, z) in [-Lx/2, Lx/2] x [-Ly/2, Ly/2] x [0, Hs],
  structured H8 background grid of (Nz_node, Ny_node, Nx_node) = (16, 12, 24) nodes,
  with (n_sub^3) = 2x2x2 = 8 Lagrangian material points per cell (30,360 particles).
  Circular rigid, impermeable buried pipe of radius R running along the y-axis at (xc, zc).
  Material points inside the pipe have V_p = 0 (3D cut-cell MPM representation).

Unknowns (dimensionless phasors, time factor exp(+i omega t)):
  u = (G0 / P0) * u_x   [m]
  v = (G0 / P0) * u_y   [m]
  w = (G0 / P0) * u_z   [m]
  q = p / P0            [-]
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter
import torch

from looped_mpm.config import BiotMPM3DConfig
from looped_mpm.mpm_physics import solve_dispersion


def generate_seabed_case_3d(
    rng: np.random.Generator,
    cfg: BiotMPM3DConfig,
    hard_ood: bool = False,
    has_pipe: bool = True,
) -> Dict[str, np.ndarray | float | bool]:
    """Generate a 3D heterogeneous log10(K) field + oblique wave & buried-pipe parameters."""
    nx_c, ny_c, nz_c = cfg.nx_node - 1, cfg.ny_node - 1, cfg.nz_node - 1
    dx = cfg.lx / nx_c
    dy = cfg.ly / ny_c
    dz = cfg.hs / nz_c

    if not hard_ood:
        period = float(rng.uniform(1.25, 1.85))
        burial_bD = float(rng.uniform(0.95, 1.45))
        xc = float(rng.uniform(-0.12, 0.12))
        beta_deg = float(rng.uniform(-38.0, 38.0))
        mean_log10k = float(rng.uniform(-3.6, -2.5))
        log_std = float(rng.uniform(0.35, 0.72))
        corr_x = float(rng.uniform(0.18, 0.36))
        corr_y = float(rng.uniform(0.22, 0.45))
        corr_z = float(rng.uniform(0.10, 0.22))
        lens_amp = float(rng.uniform(0.0, 0.55))
    else:
        period = float(rng.uniform(1.10, 2.05))
        burial_bD = float(rng.uniform(0.85, 1.55))
        xc = float(rng.uniform(-0.14, 0.14))
        beta_deg = float(rng.uniform(-45.0, 45.0))
        mean_log10k = float(rng.uniform(-4.0, -2.2))
        log_std = float(rng.uniform(0.95, 1.35))
        corr_x = float(rng.uniform(0.14, 0.28))
        corr_y = float(rng.uniform(0.18, 0.36))
        corr_z = float(rng.uniform(0.08, 0.16))
        lens_amp = float(rng.uniform(1.35, 1.95))

    white = rng.standard_normal((nz_c, ny_c, nx_c))
    smooth = gaussian_filter(white, sigma=(corr_z / dz, corr_y / dy, corr_x / dx), mode="reflect")
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-12) * log_std

    D = 2.0 * cfg.pipe_radius
    zc = cfg.hs - burial_bD * D

    xs = -0.5 * cfg.lx + (np.arange(nx_c) + 0.5) * dx
    ys = -0.5 * cfg.ly + (np.arange(ny_c) + 0.5) * dy
    zs = (np.arange(nz_c) + 0.5) * dz
    ZZ, YY, XX = np.meshgrid(zs, ys, xs, indexing="ij")

    if lens_amp > 0.0:
        # 3D localized dipole anomaly (e.g., uneven backfill / scour pocket along y)
        angle = float(rng.uniform(-0.60, 0.60))
        ya = float(rng.uniform(-0.22 * cfg.ly, 0.22 * cfg.ly))
        sx = float(rng.uniform(0.14, 0.26))
        sy = float(rng.uniform(0.20, 0.38))
        sz = float(rng.uniform(0.07, 0.13))
        offset = 1.40 * cfg.pipe_radius
        x1, z1 = xc - offset * math.cos(angle), zc - offset * math.sin(angle)
        x2, z2 = xc + offset * math.cos(angle), zc + offset * math.sin(angle)
        y1, y2 = ya - 0.14, ya + 0.14
        sign = 1.0 if rng.random() < 0.5 else -1.0
        lens = sign * lens_amp * (
            np.exp(-0.5 * (((XX - x1) / sx) ** 2 + ((YY - y1) / sy) ** 2 + ((ZZ - z1) / sz) ** 2))
            - np.exp(-0.5 * (((XX - x2) / sx) ** 2 + ((YY - y2) / sy) ** 2 + ((ZZ - z2) / sz) ** 2))
        )
        smooth = smooth + lens

    clip_lim = 2.55 if hard_ood else 1.50
    field = np.clip(smooth - smooth.mean(), -clip_lim, clip_lim)
    field = (field - field.mean() + mean_log10k).astype(np.float32)

    omega = 2.0 * math.pi / period
    kw = solve_dispersion(omega, cfg.water_depth)
    kx = kw * math.cos(math.radians(beta_deg))
    ky = kw * math.sin(math.radians(beta_deg))

    return {
        "log10k": field,  # [nz_c, ny_c, nx_c]
        "period": period,
        "burial_bD": burial_bD,
        "xc": xc,
        "zc": zc,
        "beta_deg": beta_deg,
        "kw": kw,
        "kx": kx,
        "ky": ky,
        "has_pipe": has_pipe,
    }


def hsu_jeng_3d_analytical_seabed(
    z_coords: np.ndarray,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    cfg: BiotMPM3DConfig,
    k_perm: float,
    period: float,
    beta_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form 3D oblique-wave Biot seabed solution (Yamamoto 1978 / Hsu & Jeng 1994).

    Valid for a homogeneous finite-thickness isotropic seabed z in [0, Hs] with rigid impermeable
    bottom (z=0: u=v=w=0, dq/dz=0) and wave-loaded mudline (z=Hs: sigma'_zz=sigma'_xz=sigma'_yz=0,
    q = exp(-i(kx x + ky y))).

    Returns complex dimensionless (u, v, w, q) evaluated at (x_coords, y_coords, z_coords).
    """
    omega = 2.0 * math.pi / period
    kw = solve_dispersion(omega, cfg.water_depth)
    c_b = math.cos(math.radians(beta_deg))
    s_b = math.sin(math.radians(beta_deg))
    kx = kw * c_b
    ky = kw * s_b
    lam = cfg.lam_star
    hs = cfg.hs

    mp = omega * cfg.gamma_w * cfg.storage / k_perm
    me = omega * cfg.gamma_w / (k_perm * cfg.shear_modulus)

    # Characteristic wavenumber delta for consolidation mode: delta^2 = kw^2 + i * (mp + me/(lam+2))
    delta = np.sqrt(kw * kw + 1j * (mp + me / (lam + 2.0)))
    if delta.real < 0.0:
        delta = -delta

    # 6 linearly independent modes for [U_parallel(z), W(z), Q(z)]:
    # Use shifted exponentials exp(m*(z - Hs)) for m>0 and exp(m*z) for m<0 for numerical stability.
    # For elastic modes m = +kw and m = -kw:
    #   Mode 0: exp(kw*(z - Hs)) -> homogeneous shear/irrotational (div u = 0, Q = 0)
    #     (-i kw) U + kw W = 0 => U = -i, W = 1, Q = 0
    #   Mode 1: exp(-kw*z) -> (-i kw) U - kw W = 0 => U = i, W = 1, Q = 0
    #   Mode 2: (A_p + z * B_p) exp(kw*(z - Hs)) with non-zero dilational phi = exp(kw*(z-Hs))
    #   Mode 3: (A_m + z * B_m) exp(-kw*z) with non-zero dilational phi = exp(-kw*z)
    #   Mode 4: exp(delta*(z - Hs)) (consolidation mode)
    #   Mode 5: exp(-delta*z) (consolidation mode)
    #
    # Let's determine exact mode amplitudes algebraically from the 3 coupled ODEs!
    # Wait: for m = +/- delta, phi = (lam+2)*ev - Q = 0 => ev = Q/(lam+2), and momentum gives:
    #   [(lam+2)kw^2 - m^2] U + i(lam+1)kw*m W = i kw Q
    #   i(lam+1)kw*m U + [kw^2 - (lam+2)m^2] W = -m Q
    # Since U = -i kw * psi, W = m * psi => ev = (-i kw)(-i kw)psi + m^2 psi = (m^2 - kw^2) psi
    # Substitute into momentum:
    #   [(lam+2)kw^2 - m^2](-i kw psi) + i(lam+1)kw m^2 psi = i kw [-(lam+2)kw^2 + (lam+2)m^2] psi
    #     = i kw (lam+2)(m^2 - kw^2) psi = i kw (lam+2) ev = i kw Q! Exact!
    #   So for consolidation modes m = +/- delta:
    #     psi = 1 / ((lam + 2) * (m^2 - kw^2))
    #     U = -i kw * psi, W = m * psi, Q = 1.
    def consol_mode(m: complex) -> Tuple[complex, complex, complex]:
        psi = 1.0 / ((lam + 2.0) * (m * m - kw * kw))
        return (-1j * kw * psi, m * psi, 1.0 + 0.0j)

    U4, W4, Q4 = consol_mode(delta)
    U5, W5, Q5 = consol_mode(-delta)

    # For dilational modes with phi = exp(m z), m = +/- kw:
    # From fluid eq: (kw^2 - m^2 + i mp) Q + i me * (Q + phi)/(lam+2) = 0
    # Wait: since m^2 = kw^2, we get: i*(mp + me/(lam+2)) Q = -i*(me/(lam+2)) phi
    # => Q_dil = - (me / ((lam+2)*mp + me)) * phi!
    # And ev = (Q_dil + phi) / (lam+2) = (mp / ((lam+2)*mp + me)) * phi!
    q_dil = -me / ((lam + 2.0) * mp + me)
    ev_dil = mp / ((lam + 2.0) * mp + me)
    # Now find particular solution (U(z), W(z)) = ((u0 + u1*z), (w0 + w1*z)) exp(m z)
    # satisfying div u = ev_dil exp(m z) and momentum with Q = q_dil exp(m z).
    # Choose w0 = 0 (absorbed into modes 0/1); let U = (u0 + u1*z)e^{mz}, W = (w1*z)e^{mz}:
    #   ev = (-i kw u0 + w1) + (-i kw u1 + m w1) z = ev_dil
    #   => m w1 = i kw u1 (so z-term of ev vanishes), and -i kw u0 + w1 = ev_dil.
    # Let s = m / kw (+1 or -1), so u1 = -i s w1.
    # Plug U = (u0 - i s w1 z)e^{mz}, W = w1 z e^{mz} into z-momentum:
    #   d/dz(ev) = m ev_dil e^{mz}, so:
    #   -(lam+1) m ev_dil - (d^2 W/dz^2 - kw^2 W) + m q_dil = 0
    # Wait: check momentum eq directly: -div(sigma' - Q I) = 0 <=>
    #   -(lam+1) grad(ev) - lap(u) + grad(Q) = 0!
    # For z-component: -(lam+1) m ev_dil - (2 m w1) + m q_dil = 0  (since (d^2/dz^2 - kw^2)(z e^{mz}) = 2 m e^{mz}!)
    # => 2 m w1 = m (q_dil - (lam+1) ev_dil) => w1 = 0.5 * (q_dil - (lam+1) ev_dil)!
    # Let's check x-component: -(lam+1)(-i kw) ev_dil - (2 m u1) + (-i kw) q_dil
    #   = i kw ((lam+1) ev_dil - q_dil) - 2 m (-i s w1) = i kw ((lam+1) ev_dil - q_dil + 2 w1) = 0!
    # Because m*s = kw! EXACT!
    # And from -i kw u0 + w1 = ev_dil => u0 = i (ev_dil - w1) / kw!
    w1_dil = 0.5 * (q_dil - (lam + 1.0) * ev_dil)
    u0_dil = 1j * (ev_dil - w1_dil) / kw

    def eval_basis(z: np.ndarray):
        """Evaluate all 6 basis modes and their z-derivatives at array z."""
        z = np.asarray(z, dtype=np.float64)
        e_kp = np.exp(kw * (z - hs))
        e_km = np.exp(-kw * z)
        e_dp = np.exp(delta * (z - hs))
        e_dm = np.exp(-delta * z)

        U = np.empty((6,) + z.shape, dtype=np.complex128)
        W = np.empty((6,) + z.shape, dtype=np.complex128)
        Q = np.empty((6,) + z.shape, dtype=np.complex128)
        dU = np.empty((6,) + z.shape, dtype=np.complex128)
        dW = np.empty((6,) + z.shape, dtype=np.complex128)
        dQ = np.empty((6,) + z.shape, dtype=np.complex128)

        # Mode 0: exp(kw*(z-Hs))
        U[0] = -1j * e_kp; W[0] = e_kp; Q[0] = 0.0
        dU[0] = kw * U[0]; dW[0] = kw * W[0]; dQ[0] = 0.0

        # Mode 1: exp(-kw*z)
        U[1] = 1j * e_km; W[1] = e_km; Q[1] = 0.0
        dU[1] = -kw * U[1]; dW[1] = -kw * W[1]; dQ[1] = 0.0

        # Mode 2: dilational +kw (s = +1, u1 = -i w1)
        u1p = -1j * w1_dil
        U[2] = (u0_dil + u1p * z) * e_kp
        W[2] = (w1_dil * z) * e_kp
        Q[2] = q_dil * e_kp
        dU[2] = (u1p + kw * (u0_dil + u1p * z)) * e_kp
        dW[2] = (w1_dil + kw * w1_dil * z) * e_kp
        dQ[2] = kw * Q[2]

        # Mode 3: dilational -kw (s = -1, u1 = +i w1)
        u1m = 1j * w1_dil
        U[3] = (u0_dil + u1m * z) * e_km
        W[3] = (w1_dil * z) * e_km
        Q[3] = q_dil * e_km
        dU[3] = (u1m - kw * (u0_dil + u1m * z)) * e_km
        dW[3] = (w1_dil - kw * w1_dil * z) * e_km
        dQ[3] = -kw * Q[3]

        # Mode 4: consolidation +delta
        U[4] = U4 * e_dp; W[4] = W4 * e_dp; Q[4] = Q4 * e_dp
        dU[4] = delta * U[4]; dW[4] = delta * W[4]; dQ[4] = delta * Q[4]

        # Mode 5: consolidation -delta
        U[5] = U5 * e_dm; W[5] = W5 * e_dm; Q[5] = Q5 * e_dm
        dU[5] = -delta * U[5]; dW[5] = -delta * W[5]; dQ[5] = -delta * Q[5]

        return U, W, Q, dU, dW, dQ

    # Assemble 6x6 BC matrix:
    # Bottom z=0: U=0, W=0, dQ/dz=0
    # Top z=Hs: sigma'_zz = lam*(-i kw U) + (lam+2)*dW = 0,
    #           sigma'_sz = dU + (-i kw)*W = 0,
    #           Q = 1.0
    U0, W0, Q0, dU0, dW0, dQ0 = eval_basis(np.array([0.0]))
    Ut, Wt, Qt, dUt, dWt, dQt = eval_basis(np.array([hs]))

    M = np.zeros((6, 6), dtype=np.complex128)
    rhs = np.zeros(6, dtype=np.complex128)
    M[0, :] = U0[:, 0]
    M[1, :] = W0[:, 0]
    M[2, :] = dQ0[:, 0]
    M[3, :] = lam * (-1j * kw * Ut[:, 0]) + (lam + 2.0) * dWt[:, 0]
    M[4, :] = dUt[:, 0] + (-1j * kw) * Wt[:, 0]
    M[5, :] = Qt[:, 0]
    rhs[5] = 1.0

    coeffs = np.linalg.solve(M, rhs)

    Uz, Wz, Qz, _, _, _ = eval_basis(z_coords)
    U_val = np.tensordot(coeffs, Uz, axes=([0], [0]))
    W_val = np.tensordot(coeffs, Wz, axes=([0], [0]))
    Q_val = np.tensordot(coeffs, Qz, axes=([0], [0]))

    phase = np.exp(-1j * (kx * x_coords + ky * y_coords))
    u_x = c_b * U_val * phase
    u_y = s_b * U_val * phase
    u_z = W_val * phase
    q_p = Q_val * phase
    return u_x, u_y, u_z, q_p


class MPMGridGeometry3D:
    """Precomputed 3D structured H8 background grid & sub-cell Lagrangian material points."""

    def __init__(self, cfg: BiotMPM3DConfig):
        self.cfg = cfg
        self.nx_n, self.ny_n, self.nz_n = cfg.nx_node, cfg.ny_node, cfg.nz_node
        self.nx_c, self.ny_c, self.nz_c = cfg.nx_node - 1, cfg.ny_node - 1, cfg.nz_node - 1
        self.dx = cfg.lx / self.nx_c
        self.dy = cfg.ly / self.ny_c
        self.dz = cfg.hs / self.nz_c
        self.n_nodes = self.nx_n * self.ny_n * self.nz_n

        x_nodes = np.linspace(-0.5 * cfg.lx, 0.5 * cfg.lx, self.nx_n)
        y_nodes = np.linspace(-0.5 * cfg.ly, 0.5 * cfg.ly, self.ny_n)
        z_nodes = np.linspace(0.0, cfg.hs, self.nz_n)
        ZN, YN, XN = np.meshgrid(z_nodes, y_nodes, x_nodes, indexing="ij")  # [nz_n, ny_n, nx_n]
        self.x_nodes_1d = x_nodes
        self.y_nodes_1d = y_nodes
        self.z_nodes_1d = z_nodes
        self.node_xyz = np.stack([XN.ravel(), YN.ravel(), ZN.ravel()], axis=1)  # [N_nodes, 3]

        self.is_bottom = ZN.ravel() <= 1e-9
        self.is_top = ZN.ravel() >= cfg.hs - 1e-9
        self.is_side_x = np.abs(XN.ravel()) >= 0.5 * cfg.lx - 1e-9
        self.is_side_y = np.abs(YN.ravel()) >= 0.5 * cfg.ly - 1e-9
        self.is_side = self.is_side_x | self.is_side_y
        self.is_outer_disp_fixed = self.is_bottom | self.is_side
        self.is_top_dirichlet_p = self.is_top

        # Build n_sub x n_sub x n_sub material points per H8 cell (vectorized)
        sub_1d = (np.arange(cfg.n_sub) + 0.5) / cfg.n_sub
        w_sub = (self.dx * self.dy * self.dz) / (cfg.n_sub ** 3)
        self.mp_vol_full = w_sub

        # Local reference points (n_sub^3)
        SZ, SY, SX = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing="ij")
        xi_loc = SX.ravel()
        eta_loc = SY.ravel()
        zeta_loc = SZ.ravel()
        n_loc = len(xi_loc)

        # 8 H8 corner shape functions & derivatives at the n_loc sub-cell points
        # Corner order: (dz_bit, dy_bit, dx_bit) in {0,1}^3 -> idx = dz*4 + dy*2 + dx
        N_loc = np.empty((n_loc, 8), dtype=np.float64)
        gx_loc = np.empty((n_loc, 8), dtype=np.float64)
        gy_loc = np.empty((n_loc, 8), dtype=np.float64)
        gz_loc = np.empty((n_loc, 8), dtype=np.float64)
        sx_f = [1.0 - xi_loc, xi_loc]
        sy_f = [1.0 - eta_loc, eta_loc]
        sz_f = [1.0 - zeta_loc, zeta_loc]
        dsx = [-1.0 / self.dx, 1.0 / self.dx]
        dsy = [-1.0 / self.dy, 1.0 / self.dy]
        dsz = [-1.0 / self.dz, 1.0 / self.dz]
        for bz in (0, 1):
            for by in (0, 1):
                for bx in (0, 1):
                    c = bz * 4 + by * 2 + bx
                    N_loc[:, c] = sx_f[bx] * sy_f[by] * sz_f[bz]
                    gx_loc[:, c] = dsx[bx] * sy_f[by] * sz_f[bz]
                    gy_loc[:, c] = sx_f[bx] * dsy[by] * sz_f[bz]
                    gz_loc[:, c] = sx_f[bx] * sy_f[by] * dsz[bz]

        # Broadcast across all (nz_c, ny_c, nx_c) cells
        cz, cy, cx = np.meshgrid(
            np.arange(self.nz_c), np.arange(self.ny_c), np.arange(self.nx_c), indexing="ij"
        )
        cz_f, cy_f, cx_f = cz.ravel(), cy.ravel(), cx.ravel()
        n_cells = len(cx_f)

        x0 = -0.5 * cfg.lx + cx_f * self.dx
        y0 = -0.5 * cfg.ly + cy_f * self.dy
        z0 = cz_f * self.dz

        self.mp_x = (x0[:, None] + xi_loc[None, :] * self.dx).ravel()
        self.mp_y = (y0[:, None] + eta_loc[None, :] * self.dy).ravel()
        self.mp_z = (z0[:, None] + zeta_loc[None, :] * self.dz).ravel()
        self.mp_iz = np.repeat(cz_f, n_loc)
        self.mp_iy = np.repeat(cy_f, n_loc)
        self.mp_ix = np.repeat(cx_f, n_loc)

        stride_z = self.ny_n * self.nx_n
        stride_y = self.nx_n
        base = cz_f * stride_z + cy_f * stride_y + cx_f
        cell_conn = np.stack([
            base + bz * stride_z + by * stride_y + bx
            for bz in (0, 1) for by in (0, 1) for bx in (0, 1)
        ], axis=1)  # [n_cells, 8]
        self.conn = np.repeat(cell_conn, n_loc, axis=0).astype(np.int64)  # [P, 8]
        self.N = np.tile(N_loc, (n_cells, 1))
        self.dN_dx = np.tile(gx_loc, (n_cells, 1))
        self.dN_dy = np.tile(gy_loc, (n_cells, 1))
        self.dN_dz = np.tile(gz_loc, (n_cells, 1))
        self.n_mp = len(self.mp_x)

        # Top boundary 2x2 Gauss quadrature per top face (z = Hs) for wave normal traction
        gp = 0.5 * (1.0 + np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]))
        gw = np.array([0.5, 0.5])
        top_iz = self.nz_n - 1
        top_nodes, top_x, top_y, top_N, top_w = [], [], [], [], []
        for iy in range(self.ny_c):
            y_f0 = -0.5 * cfg.ly + iy * self.dy
            for ix in range(self.nx_c):
                x_f0 = -0.5 * cfg.lx + ix * self.dx
                n00 = top_iz * stride_z + iy * stride_y + ix
                n10 = n00 + 1
                n01 = n00 + stride_y
                n11 = n01 + 1
                for eta, we in zip(gp, gw):
                    for xi, wx in zip(gp, gw):
                        top_nodes.append([n00, n10, n01, n11])
                        top_x.append(x_f0 + xi * self.dx)
                        top_y.append(y_f0 + eta * self.dy)
                        top_N.append([
                            (1.0 - xi) * (1.0 - eta),
                            xi * (1.0 - eta),
                            (1.0 - xi) * eta,
                            xi * eta,
                        ])
                        top_w.append(wx * we * self.dx * self.dy)
        self.top_face_nodes = np.asarray(top_nodes, dtype=np.int64)
        self.top_face_x = np.asarray(top_x, dtype=np.float64)
        self.top_face_y = np.asarray(top_y, dtype=np.float64)
        self.top_face_N = np.asarray(top_N, dtype=np.float64)
        self.top_face_w = np.asarray(top_w, dtype=np.float64)

    def case_masks_and_params(self, case: Dict) -> Dict[str, np.ndarray | float]:
        """Compute active particle volumes, nodal masks, column init, and Biot numbers."""
        cfg = self.cfg
        has_pipe = bool(case.get("has_pipe", True))
        xc, zc = float(case["xc"]), float(case["zc"])
        R = cfg.pipe_radius
        log10k_cell = np.asarray(case["log10k"], dtype=np.float64)  # [nz_c, ny_c, nx_c]

        if has_pipe:
            dist2_mp = (self.mp_x - xc) ** 2 + (self.mp_z - zc) ** 2
            outside_mp = dist2_mp > (R * R)
            vol_mp = np.where(outside_mp, self.mp_vol_full, 0.0)
        else:
            vol_mp = np.full(self.n_mp, self.mp_vol_full, dtype=np.float64)

        log10k_mp = log10k_cell[self.mp_iz, self.mp_iy, self.mp_ix]
        mean_log10k = float(np.sum(vol_mp * log10k_mp) / np.sum(vol_mp))
        k_ref = 10.0 ** mean_log10k
        kr_mp = 10.0 ** (log10k_mp - mean_log10k)

        omega = 2.0 * math.pi / float(case["period"])
        mp_num = omega * cfg.gamma_w * cfg.storage / k_ref
        me_num = omega * cfg.gamma_w / (k_ref * cfg.shear_modulus)

        nodal_vol = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(nodal_vol, self.conn, vol_mp[:, None] * self.N)
        cell_vol = self.dx * self.dy * self.dz
        active_node = nodal_vol > (0.04 * cell_vol)

        if has_pipe:
            dist_node = np.hypot(self.node_xyz[:, 0] - xc, self.node_xyz[:, 2] - zc)
            pipe_disp_pin = dist_node <= (R + 0.45 * min(self.dx, self.dz))
        else:
            pipe_disp_pin = np.zeros(self.n_nodes, dtype=bool)

        disp_free = active_node & (~self.is_outer_disp_fixed) & (~pipe_disp_pin)
        flu_free = active_node & (~self.is_top_dirichlet_p)

        kx = float(case["kx"])
        ky = float(case["ky"])
        h_face = np.exp(-1j * (kx * self.top_face_x + ky * self.top_face_y))
        fw_top = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(
            fw_top,
            self.top_face_nodes,
            -(self.top_face_w * h_face)[:, None] * self.top_face_N,
        )

        q_dirichlet = np.zeros(self.n_nodes, dtype=np.complex128)
        top_m = self.is_top_dirichlet_p
        q_dirichlet[top_m] = np.exp(-1j * (kx * self.node_xyz[top_m, 0] + ky * self.node_xyz[top_m, 1]))

        # Analytical 1D column attenuation profile for Step-0 initialization
        s_eff = cfg.storage + 1.0 / ((cfg.lam_star + 2.0) * cfg.shear_modulus)
        k_cell_phys = 10.0 ** log10k_cell
        kw = float(case["kw"])
        kappa_cell = np.sqrt(kw * kw + 1j * omega * cfg.gamma_w * s_eff / k_cell_phys)  # [nz_c, ny_c, nx_c]

        # Average cell kappa onto (ny_n, nx_n) nodal columns
        kappa_y = np.empty((self.nz_c, self.ny_n, self.nx_c), dtype=np.complex128)
        kappa_y[:, 1:-1, :] = 0.5 * (kappa_cell[:, :-1, :] + kappa_cell[:, 1:, :])
        kappa_y[:, 0, :] = kappa_cell[:, 0, :]
        kappa_y[:, -1, :] = kappa_cell[:, -1, :]
        kappa_yx = np.empty((self.nz_c, self.ny_n, self.nx_n), dtype=np.complex128)
        kappa_yx[:, :, 1:-1] = 0.5 * (kappa_y[:, :, :-1] + kappa_y[:, :, 1:])
        kappa_yx[:, :, 0] = kappa_y[:, :, 0]
        kappa_yx[:, :, -1] = kappa_y[:, :, -1]

        col_int = np.zeros((self.nz_n, self.ny_n, self.nx_n), dtype=np.complex128)
        for iz in range(self.nz_c - 1, -1, -1):
            col_int[iz] = col_int[iz + 1] + kappa_yx[iz] * self.dz
        h_nodes = np.exp(-1j * (kx * self.node_xyz[:, 0] + ky * self.node_xyz[:, 1])).reshape(
            self.nz_n, self.ny_n, self.nx_n
        )
        q_col = (h_nodes * np.exp(-col_int)).ravel()
        q_col = np.where(active_node, q_col, 0.0 + 0.0j)
        q_col[top_m] = q_dirichlet[top_m]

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


def solve_case_exact_mpm_3d(geom: MPMGridGeometry3D, case: Dict) -> Dict[str, np.ndarray | float]:
    """Assemble and solve the exact discrete 3D MPM coupled Biot linear system in SciPy."""
    info = geom.case_masks_and_params(case)
    n = geom.n_nodes
    lam = geom.cfg.lam_star
    vol = info["vol_mp"]
    kr = info["kr_mp"]
    mp_num = info["mp_num"]
    me_num = info["me_num"]

    active_mp = vol > 0.0
    conn = geom.conn[active_mp]
    N = geom.N[active_mp]
    gx = geom.dN_dx[active_mp]
    gy = geom.dN_dy[active_mp]
    gz = geom.dN_dz[active_mp]
    v = vol[active_mp][:, None, None]
    kr_a = kr[active_mp][:, None, None]

    gx_gx = np.einsum("pi,pj->pij", gx, gx)
    gy_gy = np.einsum("pi,pj->pij", gy, gy)
    gz_gz = np.einsum("pi,pj->pij", gz, gz)
    gx_gy = np.einsum("pi,pj->pij", gx, gy)
    gy_gx = np.einsum("pi,pj->pij", gy, gx)
    gx_gz = np.einsum("pi,pj->pij", gx, gz)
    gz_gx = np.einsum("pi,pj->pij", gz, gx)
    gy_gz = np.einsum("pi,pj->pij", gy, gz)
    gz_gy = np.einsum("pi,pj->pij", gz, gy)

    gx_N = np.einsum("pi,pj->pij", gx, N)
    gy_N = np.einsum("pi,pj->pij", gy, N)
    gz_N = np.einsum("pi,pj->pij", gz, N)
    N_gx = np.einsum("pi,pj->pij", N, gx)
    N_gy = np.einsum("pi,pj->pij", N, gy)
    N_gz = np.einsum("pi,pj->pij", N, gz)
    N_N = np.einsum("pi,pj->pij", N, N)

    # Exact symmetric 3D elasticity blocks (0:u, 1:v, 2:w) + Biot coupling (3:q)
    K_uu = v * ((lam + 2.0) * gx_gx + gy_gy + gz_gz)
    K_uv = v * (lam * gx_gy + gy_gx)
    K_uw = v * (lam * gx_gz + gz_gx)
    K_uq = -v * gx_N

    K_vu = v * (lam * gy_gx + gx_gy)
    K_vv = v * (gx_gx + (lam + 2.0) * gy_gy + gz_gz)
    K_vw = v * (lam * gy_gz + gz_gy)
    K_vq = -v * gy_N

    K_wu = v * (lam * gz_gx + gx_gz)
    K_wv = v * (lam * gz_gy + gy_gz)
    K_ww = v * (gx_gx + gy_gy + (lam + 2.0) * gz_gz)
    K_wq = -v * gz_N

    K_qu = (1j * me_num) * v * N_gx
    K_qv = (1j * me_num) * v * N_gy
    K_qw = (1j * me_num) * v * N_gz
    K_qq = v * (kr_a * (gx_gx + gy_gy + gz_gz) + (1j * mp_num) * N_N)

    rb = np.repeat(conn[:, :, None], 8, axis=2).ravel()
    cb = np.repeat(conn[:, None, :], 8, axis=1).ravel()
    blocks = [
        (0, 0, K_uu), (0, 1, K_uv), (0, 2, K_uw), (0, 3, K_uq),
        (1, 0, K_vu), (1, 1, K_vv), (1, 2, K_vw), (1, 3, K_vq),
        (2, 0, K_wu), (2, 1, K_wv), (2, 2, K_ww), (2, 3, K_wq),
        (3, 0, K_qu), (3, 1, K_qv), (3, 2, K_qw), (3, 3, K_qq),
    ]
    r_list, c_list, d_list = [], [], []
    for bi, bj, mat in blocks:
        r_list.append(rb + bi * n)
        c_list.append(cb + bj * n)
        d_list.append(mat.astype(np.complex128).ravel())

    A_full = sp.coo_matrix(
        (np.concatenate(d_list), (np.concatenate(r_list), np.concatenate(c_list))),
        shape=(4 * n, 4 * n),
    ).tocsc()

    b_full = np.zeros(4 * n, dtype=np.complex128)
    b_full[2 * n : 3 * n] = info["fw_top"]

    x_pres = np.zeros(4 * n, dtype=np.complex128)
    x_pres[3 * n : 4 * n] = info["q_dirichlet"]

    free_mask = np.concatenate([info["disp_free"], info["disp_free"], info["disp_free"], info["flu_free"]])
    rhs_free = (b_full - A_full @ x_pres)[free_mask]
    A_free = A_full[free_mask][:, free_mask]

    sol_free = spla.spsolve(A_free, rhs_free)
    x_sol = x_pres.copy()
    x_sol[free_mask] = sol_free

    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    return {
        "u": x_sol[0:n].reshape(sh).astype(np.complex64),
        "v": x_sol[n : 2 * n].reshape(sh).astype(np.complex64),
        "w": x_sol[2 * n : 3 * n].reshape(sh).astype(np.complex64),
        "q": x_sol[3 * n : 4 * n].reshape(sh).astype(np.complex64),
        "q_col": info["q_col"].reshape(sh).astype(np.complex64),
        "disp_free": info["disp_free"].reshape(sh),
        "flu_free": info["flu_free"].reshape(sh),
        "active_node": info["active_node"].reshape(sh),
        "nodal_vol": info["nodal_vol"].reshape(sh).astype(np.float32),
        "fw_top": info["fw_top"].reshape(sh).astype(np.complex64),
        "vol_mp": info["vol_mp"].astype(np.float32),
        "kr_mp": info["kr_mp"].astype(np.float32),
        "mean_log10k": float(info["mean_log10k"]),
        "mp_num": float(info["mp_num"]),
        "me_num": float(info["me_num"]),
    }


class BatchedMPMBiot3D(torch.nn.Module):
    """Differentiable GPU 3D P2G/G2P Weak-Form Residual & 3D Pipe-Load Operator."""

    def __init__(self, geom: MPMGridGeometry3D, device: torch.device):
        super().__init__()
        self.cfg = geom.cfg
        self.nx_n, self.ny_n, self.nz_n = geom.nx_n, geom.ny_n, geom.nz_n
        self.n_nodes = geom.n_nodes
        self.n_mp = geom.n_mp
        self.lam = geom.cfg.lam_star
        self.dx, self.dy, self.dz = geom.dx, geom.dy, geom.dz

        self.register_buffer("conn", torch.as_tensor(geom.conn, dtype=torch.long, device=device))
        self.register_buffer("N", torch.as_tensor(geom.N, dtype=torch.float32, device=device))
        self.register_buffer("gx", torch.as_tensor(geom.dN_dx, dtype=torch.float32, device=device))
        self.register_buffer("gy", torch.as_tensor(geom.dN_dy, dtype=torch.float32, device=device))
        self.register_buffer("gz", torch.as_tensor(geom.dN_dz, dtype=torch.float32, device=device))
        self.register_buffer("N2", self.N ** 2)
        self.register_buffer("gx2", self.gx ** 2)
        self.register_buffer("gy2", self.gy ** 2)
        self.register_buffer("gz2", self.gz ** 2)

        nx_lin = torch.linspace(-1.0, 1.0, self.nx_n, device=device)
        ny_lin = torch.linspace(-1.0, 1.0, self.ny_n, device=device)
        nz_lin = torch.linspace(0.0, 1.0, self.nz_n, device=device)
        ZZ, YY, XX = torch.meshgrid(nz_lin, ny_lin, nx_lin, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([XX, YY, ZZ], dim=0))  # [3, nz, ny, nx]

    def _p2g(self, mp_val: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Scatter-add particle values [B, P] * basis [P, 8] -> nodal grid [B, N_nodes]."""
        B = mp_val.shape[0]
        contrib = mp_val.unsqueeze(-1) * basis.unsqueeze(0).to(mp_val.dtype)
        idx = self.conn.reshape(1, -1).expand(B, -1)
        out = torch.zeros((B, self.n_nodes), dtype=mp_val.dtype, device=mp_val.device)
        return out.scatter_add(1, idx, contrib.reshape(B, -1))

    def precompute_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Precompute exact 3D Jacobi diagonal scalings & static MPM nodal features."""
        vol = batch["vol_mp"]
        kr = batch["kr_mp"]
        mp_num = batch["mp_num"]
        me_num = batch["me_num"]
        disp_free = batch["disp_free"]
        flu_free = batch["flu_free"]

        B = vol.shape[0]
        lam = self.lam
        sh = (B, self.nz_n, self.ny_n, self.nx_n)

        du = self._p2g(vol, (lam + 2.0) * self.gx2 + self.gy2 + self.gz2).view(sh)
        dv = self._p2g(vol, self.gx2 + (lam + 2.0) * self.gy2 + self.gz2).view(sh)
        dw = self._p2g(vol, self.gx2 + self.gy2 + (lam + 2.0) * self.gz2).view(sh)
        dp_cond = self._p2g(vol * kr, self.gx2 + self.gy2 + self.gz2)
        dp_stor = mp_num.unsqueeze(1) * self._p2g(vol, self.N2)
        dp = torch.hypot(dp_cond, dp_stor).view(sh)

        du = torch.where(disp_free, du.clamp_min(1e-12), torch.ones_like(du))
        dv = torch.where(disp_free, dv.clamp_min(1e-12), torch.ones_like(dv))
        dw = torch.where(disp_free, dw.clamp_min(1e-12), torch.ones_like(dw))
        dp = torch.where(flu_free, dp.clamp_min(1e-12), torch.ones_like(dp))

        nodal_vol = batch["nodal_vol"].clamp_min(1e-12)
        logk_mp = torch.log10(kr.clamp_min(1e-12))
        nodal_logk = self._p2g(vol * logk_mp, self.N).view(sh) / nodal_vol
        nodal_logk = torch.where(batch["active_node"], nodal_logk, torch.zeros_like(nodal_logk))

        v_frac = (batch["nodal_vol"] / (self.dx * self.dy * self.dz)).clamp(0.0, 1.0)
        coords = self.coord_grid.unsqueeze(0).expand(B, -1, -1, -1, -1)
        log_mp = (torch.log10(mp_num.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        log_me = (torch.log10(me_num.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        kx_ch = (batch["kx"] / 5.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        ky_ch = (batch["ky"] / 5.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        log_dp = (torch.log10(dp.clamp_min(1e-10)) / 4.0).unsqueeze(1)

        # 12 static 3D channels: [logk, v_frac, disp_free, flu_free, x, y, z, log_mp, log_me, kx, ky, log_dp]
        static_feats = torch.cat([
            (nodal_logk / 2.5).unsqueeze(1),
            v_frac.unsqueeze(1),
            disp_free.float().unsqueeze(1),
            flu_free.float().unsqueeze(1),
            coords,
            log_mp,
            log_me,
            kx_ch,
            ky_ch,
            log_dp,
        ], dim=1)

        return {"du": du, "dv": dv, "dw": dw, "dp": dp, "static_feats": static_feats}

    def apply_operator(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact matrix-free 3D G2P -> constitutive -> P2G Biot operator A * [u, v, w, q]."""
        B = u.shape[0]
        lam = self.lam
        vol = batch["vol_mp"]
        kr = batch["kr_mp"]
        mp_num = batch["mp_num"].unsqueeze(1)
        me_num = batch["me_num"].unsqueeze(1)

        u_f = u.reshape(B, self.n_nodes)
        v_f = v.reshape(B, self.n_nodes)
        w_f = w.reshape(B, self.n_nodes)
        q_f = q.reshape(B, self.n_nodes)

        u_c = u_f[:, self.conn]  # [B, P, 8]
        v_c = v_f[:, self.conn]
        w_c = w_f[:, self.conn]
        q_c = q_f[:, self.conn]

        N = self.N.unsqueeze(0).to(u.dtype)
        gx = self.gx.unsqueeze(0).to(u.dtype)
        gy = self.gy.unsqueeze(0).to(u.dtype)
        gz = self.gz.unsqueeze(0).to(u.dtype)

        du_dx = (u_c * gx).sum(dim=-1)
        du_dy = (u_c * gy).sum(dim=-1)
        du_dz = (u_c * gz).sum(dim=-1)
        dv_dx = (v_c * gx).sum(dim=-1)
        dv_dy = (v_c * gy).sum(dim=-1)
        dv_dz = (v_c * gz).sum(dim=-1)
        dw_dx = (w_c * gx).sum(dim=-1)
        dw_dy = (w_c * gy).sum(dim=-1)
        dw_dz = (w_c * gz).sum(dim=-1)

        q_p = (q_c * N).sum(dim=-1)
        dq_dx = (q_c * gx).sum(dim=-1)
        dq_dy = (q_c * gy).sum(dim=-1)
        dq_dz = (q_c * gz).sum(dim=-1)

        ev = du_dx + dv_dy + dw_dz
        sxx = (lam + 2.0) * du_dx + lam * (dv_dy + dw_dz) - q_p
        syy = (lam + 2.0) * dv_dy + lam * (du_dx + dw_dz) - q_p
        szz = (lam + 2.0) * dw_dz + lam * (du_dx + dv_dy) - q_p
        sxy = du_dy + dv_dx
        sxz = du_dz + dw_dx
        syz = dv_dz + dw_dy

        vc = vol.to(u.dtype)
        krc = kr.to(u.dtype)
        sh = (B, self.nz_n, self.ny_n, self.nx_n)

        au = (self._p2g(vc * sxx, self.gx) + self._p2g(vc * sxy, self.gy) + self._p2g(vc * sxz, self.gz)).view(sh)
        av = (self._p2g(vc * sxy, self.gx) + self._p2g(vc * syy, self.gy) + self._p2g(vc * syz, self.gz)).view(sh)
        aw = (self._p2g(vc * sxz, self.gx) + self._p2g(vc * syz, self.gy) + self._p2g(vc * szz, self.gz)).view(sh)
        aq = (
            self._p2g(vc * krc * dq_dx, self.gx)
            + self._p2g(vc * krc * dq_dy, self.gy)
            + self._p2g(vc * krc * dq_dz, self.gz)
            + self._p2g(vc * (1j * mp_num * q_p + 1j * me_num * ev), self.N)
        ).view(sh)
        return au, av, aw, aq

    def preconditioned_residual(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Jacobi-preconditioned 3D MPM nodal residual r_tilde = D^{-1}(b - A x) on free DOFs."""
        au, av, aw, aq = self.apply_operator(u, v, w, q, batch)
        ru = -au
        rv = -av
        rw = batch["fw_top"] - aw
        rq = -aq
        ru = torch.where(batch["disp_free"], ru / pre["du"], torch.zeros_like(ru))
        rv = torch.where(batch["disp_free"], rv / pre["dv"], torch.zeros_like(rv))
        rw = torch.where(batch["disp_free"], rw / pre["dw"], torch.zeros_like(rw))
        rq = torch.where(batch["flu_free"], rq / pre["dp"], torch.zeros_like(rq))
        return ru, rv, rw, rq

    @torch.no_grad()
    def evaluate_pipe_wall_3d(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        xc: torch.Tensor,
        zc: torch.Tensor,
        n_theta: int = 64,
        n_y_sec: int = 9,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate 3D cylindrical pipe-wall pore pressure q_w(y, theta) and total 3D forces (Fx, Fy, Fz)."""
        B = q.shape[0]
        device = q.device
        R = self.cfg.pipe_radius
        R_sample = R + 0.35 * min(self.dx, self.dz)
        theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / n_theta), n_theta, device=device)
        ys = torch.linspace(-0.42 * self.cfg.ly, 0.42 * self.cfg.ly, n_y_sec, device=device)
        # Grid [B, n_y_sec, n_theta]
        TH, YY = torch.meshgrid(theta, ys, indexing="xy")  # [n_y_sec, n_theta]
        cx = torch.cos(TH)
        sz = torch.sin(TH)
        xw = xc.view(B, 1, 1) + R_sample * cx.unsqueeze(0)
        yw = YY.unsqueeze(0).expand(B, -1, -1)
        zw = zc.view(B, 1, 1) + R_sample * sz.unsqueeze(0)

        gx_n = 2.0 * xw / self.cfg.lx
        gy_n = 2.0 * yw / self.cfg.ly
        gz_n = 2.0 * zw / self.cfg.hs - 1.0
        # grid_sample for 5D expects grid [B, D_out, H_out, W_out, 3] with (x, y, z) ordering
        grid = torch.stack([gx_n, gy_n, gz_n], dim=-1).unsqueeze(1)  # [B, 1, n_y_sec, n_theta, 3]

        def sample_c(f: torch.Tensor) -> torch.Tensor:
            f2 = torch.stack([f.real, f.imag], dim=1)  # [B, 2, nz, ny, nx]
            s = torch.nn.functional.grid_sample(f2, grid, mode="bilinear", padding_mode="border", align_corners=True)
            s = s.squeeze(2)  # [B, 2, n_y_sec, n_theta]
            return torch.complex(s[:, 0], s[:, 1])

        qw = sample_c(q)  # [B, n_y_sec, n_theta]
        # Integrated hydraulic force per unit pipe length averaged along y, and total over Ly_eff
        dth = 2.0 * math.pi / n_theta
        dy_w = (0.84 * self.cfg.ly) / max(n_y_sec - 1, 1)
        # Trapezoidal weights in y
        wy = torch.ones(n_y_sec, device=device) * dy_w
        wy[0] *= 0.5
        wy[-1] *= 0.5
        wy = wy.view(1, n_y_sec, 1)

        # Outward normal of pipe into soil is n = (cos theta, 0, sin theta); force on pipe is -int q n dS
        fx_p = -(qw * cx.unsqueeze(0) * wy).sum(dim=(1, 2)) * (R * dth)
        fz_p = -(qw * sz.unsqueeze(0) * wy).sum(dim=(1, 2)) * (R * dth)
        fp = torch.stack([fx_p, fz_p], dim=-1)  # [B, 2]
        return {"qw": qw, "fp": fp}
