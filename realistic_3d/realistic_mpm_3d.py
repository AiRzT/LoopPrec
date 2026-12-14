"""Realistic 3D Wave-Flume Two-Phase Biot MPM Engine (Frequency-Domain & Time-Domain Overburden Liquefaction).

Key physical & numerical upgrades over the toy 3D box:
  1. Realistic Sun (2019) / Sumer (2006) flume scale:
       Lx = 3.20 m (~1.30 wavelengths for Sun Test 10), Ly = 1.20 m, Hs = 0.58 m, pipe D = 0.10 m (R = 0.05 m).
  2. True physical wave-flume roller lateral BCs:
       - Bottom (z = 0): fixed u = v = w = 0, impermeable dq/dz = 0.
       - x = +/- Lx/2: normal roller u = 0 (v, w free), impermeable dq/dx = 0.
       - y = +/- Ly/2: normal roller v = 0 (u, w free), impermeable dq/dy = 0.
       - Mudline (z = Hs): prescribed p = p_mud(x, y, t) and total traction t = (0, 0, -p_mud) e_z.
  3. Pipe-clustered stretched Cartesian H8 grid (Nz=16, Ny=12, Nx=32) + exact-radius cylindrical
     immersed-boundary penalty integral on r = R (eliminating staircased displacement inflation!).
  4. Realistic engineering permeability fields:
       - Uniform (Sun 2019 Test 10), layered + trapezoidal coarse-sand backfill trench (1x - 300x ID,
         up to 5,000x realistic silt-vs-gravel OOD).
  5. Real physical SI units in Time-Domain liquefaction (Sumer 2006 / Sun 2019):
       - True wave height H_w -> mudline pressure P0 [Pa];
       - Explicit overburden effective stress sigma'_v0(z) = max(gamma' * (Hs - z), 250 Pa);
       - Cyclic Stress Ratio CSR = tau_eq_phys / sigma'_v0(z) driving r_u and G/G0 = 1 - alpha * r_u.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
import torch

from looped_mpm.mpm_physics import solve_dispersion


@dataclass(frozen=True)
class RealisticFlume3DConfig:
    """Realistic 3D Sun (2019) / Sumer (2006) Wave-Flume Configuration."""
    lx: float = 3.20               # flume length along wave [m] (~1.30 Lw for Sun Test 10)
    ly: float = 1.20               # flume width along pipe axis [m]
    hs: float = 0.58               # seabed pit thickness [m] (exact Sun 2019 pit depth)
    water_depth: float = 0.40      # nominal water depth d [m] (exact Sun 2019 Test 10)
    pipe_radius: float = 0.05      # pipe radius R [m] (D = 0.10 m, exact Sun 2019 Test 10)
    nx_node: int = 40              # divisible by 4 for 3D U-Net pooling (40 -> 20 -> 10)
    ny_node: int = 12              # divisible by 4 (12 -> 6 -> 3)
    nz_node: int = 20              # divisible by 4 (20 -> 10 -> 5)
    alpha_x: float = 2.90          # pipe-clustered sinh stretching along x
    alpha_z: float = 1.45          # mudline/pipe-clustered sinh stretching along z
    n_sub: int = 2                 # 2x2x2 = 8 material points per H8 cell
    cut_sub: int = 4               # 4x4 sub-cell volume integration for pipe-cut MPs
    shear_modulus: float = 1.0e7   # G0 [Pa] (10 MPa for Sun Test 10; overridden in time-domain to 3 MPa)
    poisson: float = 0.32
    gamma_w: float = 9810.0
    storage: float = 1.0112e-7     # exact Sun/COMSOL storage: phi*(1/Kw + (1-Sw)/(rho_w*g*0.4))
    penalty_factor: float = 160.0  # exact-radius immersed-boundary pipe stiffness multiplier

    @property
    def lam_star(self) -> float:
        return 2.0 * self.poisson / (1.0 - 2.0 * self.poisson)


@dataclass(frozen=True)
class RealisticTimeFlume3DConfig(RealisticFlume3DConfig):
    """Realistic 3D Time-Domain Wave-Induced Liquefaction Configuration (Sumer 2006 / Sun 2019 scale)."""
    water_depth: float = 0.45
    shear_modulus: float = 3.0e6   # 3.0 MPa loose-to-medium flume sand
    storage: float = 2.0e-7        # nearly saturated silty sand
    gamma_sub: float = 9500.0      # submerged unit weight gamma' [N/m^3]
    sigma_v0_min: float = 250.0    # shallow-crust floor for initial vertical effective stress [Pa]
    steps_per_wave: int = 16       # 2nd-order BDF2 at dt = T/16 (outputs every 2nd step -> 24 COMSOL frames)
    n_steps_train_traj: int = 24   # 1.5 wave cycles
    n_steps_test_rollout: int = 48 # 3.0 wave cycles (2x temporal extrapolation)
    csr_rate: float = 0.65         # cyclic pore-pressure generation rate vs CSR
    csr_half: float = 0.08         # half-saturation CSR^2 scale
    max_damage_ru: float = 0.75
    softening_alpha: float = 0.70  # G / G0 = 1 - 0.70 * r_u
    pipe_spring_k_star: float = 8.0


def build_stretched_nodes_1d(cfg: RealisticFlume3DConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth pipe-clustered Cartesian 1D node coordinates (x, y, z).

    - x in [-Lx/2, Lx/2]: fine spacing (~0.029 m) near pipe |x| <= 0.25 m, stretching smoothly outward.
    - y in [-Ly/2, Ly/2]: uniform spacing (0.109 m).
    - z in [0, Hs]: fine spacing (~0.024 m) in upper trench/pipe zone z >= 0.35 m, coarser near rigid base.
    """
    s_x = np.linspace(-1.0, 1.0, cfg.nx_node)
    alpha_x = cfg.alpha_x
    x_nodes = 0.5 * cfg.lx * np.sinh(alpha_x * s_x) / math.sinh(alpha_x)

    # y: uniform
    y_nodes = np.linspace(-0.5 * cfg.ly, 0.5 * cfg.ly, cfg.ny_node)

    # z: clustered toward mudline / buried pipe region z = Hs
    s_z = np.linspace(0.0, 1.0, cfg.nz_node)
    alpha_z = cfg.alpha_z
    # Map s_z=0 -> 0, s_z=1 -> Hs with smaller dz near s_z=1
    z_nodes = cfg.hs * (1.0 - np.sinh(alpha_z * (1.0 - s_z)) / math.sinh(alpha_z))
    return x_nodes, y_nodes, z_nodes


def load_comsol_grid_log10k(txt_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load COMSOL % Grid log10k file -> (xs, ys, zs, vals[Nz, Ny, Nx])."""
    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    idx = lines.index("% Grid")
    xs = np.fromstring(lines[idx + 1], sep=" ")
    ys = np.fromstring(lines[idx + 2], sep=" ")
    zs = np.fromstring(lines[idx + 3], sep=" ")
    didx = lines.index("% Data")
    vals = np.fromstring(" ".join(lines[didx + 1 :]), sep=" ").reshape(len(zs), len(ys), len(xs))
    return xs, ys, zs, vals


def eval_trilinear_log10k(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, vals: np.ndarray,
    px: np.ndarray, py: np.ndarray, pz: np.ndarray,
) -> np.ndarray:
    """3D trilinear interpolation with constant boundary extrapolation (matches COMSOL % Grid)."""
    interp = RegularGridInterpolator((zs, ys, xs), vals.astype(np.float64), method="linear", bounds_error=False, fill_value=None)
    pts = np.stack([
        np.clip(pz, zs[0], zs[-1]),
        np.clip(py, ys[0], ys[-1]),
        np.clip(px, xs[0], xs[-1]),
    ], axis=-1)
    return interp(pts)


def sun2019_test10_case(cfg: RealisticFlume3DConfig) -> Dict[str, np.ndarray | float]:
    """Exact Sun et al. (2019) Test 10 wave-flume buried-pipe experiment (Zhu 2024 Fig. 15a & Table 7)."""
    nx_c, ny_c, nz_c = cfg.nx_node - 1, cfg.ny_node - 1, cfg.nz_node - 1
    period = 1.40
    water_depth = 0.40
    wave_height = 0.14
    omega = 2.0 * math.pi / period
    kw = solve_dispersion(omega, water_depth)
    p0_pa = cfg.gamma_w * wave_height / (2.0 * math.cosh(kw * water_depth))
    log10k = np.full((nz_c, ny_c, nx_c), math.log10(3.56e-5), dtype=np.float32)
    return {
        "name": "Sun2019_Test10",
        "log10k": log10k,
        "period": period,
        "water_depth": water_depth,
        "wave_height": wave_height,
        "p0_pa": p0_pa,
        "burial_bD": 1.00,  # pipe center 0.10 m below mudline -> 0.05 m cover above crown
        "xc": 0.0,
        "zc": cfg.hs - 1.00 * (2.0 * cfg.pipe_radius),
        "beta_deg": 0.0,
        "kw": kw,
        "kx": kw,
        "ky": 0.0,
        "has_pipe": True,
    }


def generate_realistic_trench_case_3d(
    rng: np.random.Generator,
    cfg: RealisticFlume3DConfig,
    x_cells: np.ndarray,
    y_cells: np.ndarray,
    z_cells: np.ndarray,
    hard_ood: bool = False,
    allow_uniform: bool = True,
) -> Dict[str, np.ndarray | float]:
    """Generate a physically realistic 3D wave-flume seabed + trapezoidal backfill trench case.

    Includes:
      - ~12% uniform / weakly heterogeneous seabeds (so Sun Test 10 lies squarely in-distribution);
      - Layered native silty-sand seabed (vertical stratification + 3D smooth heterogeneity);
      - Trapezoidal excavated trench around the buried pipe backfilled with coarser sand/gravel
        (ID contrast 1x-350x; Hard-OOD contrast 500x-4,000x, realistic silt-to-gravel engineering range).
    """
    D = 2.0 * cfg.pipe_radius
    ZZ, YY, XX = np.meshgrid(z_cells, y_cells, x_cells, indexing="ij")

    if not hard_ood:
        period = float(rng.uniform(1.20, 1.85))
        water_depth = float(rng.uniform(0.38, 0.50))
        wave_height = float(rng.uniform(0.10, 0.16))
        burial_bD = float(rng.uniform(0.85, 1.45))
        xc = float(rng.uniform(-0.08, 0.08))
        beta_deg = float(rng.uniform(-35.0, 35.0))
        k_native_log10 = float(rng.uniform(-4.6, -3.2))  # fine silt to silty sand
        is_uniform = allow_uniform and (rng.random() < 0.14)
        if is_uniform:
            field = np.full_like(XX, k_native_log10, dtype=np.float64)
            xc = 0.0
        else:
            # 1) Mild depth stratification
            strat_amp = float(rng.uniform(-0.45, 0.45))
            field = k_native_log10 + strat_amp * ((ZZ / cfg.hs) - 0.5)
            # 2) Smooth 3D correlated soil heterogeneity
            white = rng.standard_normal(XX.shape)
            sm = gaussian_filter(white, sigma=(1.8, 1.6, 2.2), mode="reflect")
            sm = (sm - sm.mean()) / (sm.std() + 1e-12) * float(rng.uniform(0.15, 0.45))
            field = field + sm
            # 3) Trapezoidal excavated trench backfilled with coarser sand
            trench_contrast = float(rng.uniform(0.4, 1.8))  # 2.5x - 63x backfill contrast
            zc_tmp = cfg.hs - burial_bD * D
            trench_bot = max(0.08, zc_tmp - 1.15 * cfg.pipe_radius)
            half_w_bot = float(rng.uniform(1.5, 2.3)) * cfg.pipe_radius
            slope = float(rng.uniform(0.6, 1.1))
            half_w_z = half_w_bot + slope * np.maximum(ZZ - trench_bot, 0.0)
            # Smooth trench indicator (physically mixed backfill boundary over ~2.5 cm)
            in_x = 0.5 * (1.0 - np.tanh((np.abs(XX - xc) - half_w_z) / 0.025))
            in_z = 0.5 * (1.0 + np.tanh((ZZ - trench_bot) / 0.025))
            # Mild along-y backfill compaction variation
            y_mod = 1.0 + float(rng.uniform(-0.18, 0.18)) * np.sin(math.pi * YY / cfg.ly + float(rng.uniform(0, 6.28)))
            field = field + trench_contrast * in_x * in_z * y_mod
        clip_half = 1.45
    else:
        # Realistic Hard-OOD: strong silt-vs-gravel backfill + 3D scour pocket (contrast ~500x - 4,000x)
        period = float(rng.uniform(1.15, 2.00))
        water_depth = float(rng.uniform(0.36, 0.52))
        wave_height = float(rng.uniform(0.10, 0.17))
        burial_bD = float(rng.uniform(0.85, 1.45))
        xc = float(rng.uniform(-0.08, 0.08))
        beta_deg = float(rng.uniform(-42.0, 42.0))
        k_native_log10 = float(rng.uniform(-4.8, -3.8))
        white = rng.standard_normal(XX.shape)
        sm = gaussian_filter(white, sigma=(1.5, 1.4, 1.8), mode="reflect")
        sm = (sm - sm.mean()) / (sm.std() + 1e-12) * float(rng.uniform(0.45, 0.70))
        zc_tmp = cfg.hs - burial_bD * D
        trench_bot = max(0.08, zc_tmp - 1.2 * cfg.pipe_radius)
        half_w_z = 1.9 * cfg.pipe_radius + 0.9 * np.maximum(ZZ - trench_bot, 0.0)
        in_x = 0.5 * (1.0 - np.tanh((np.abs(XX - xc) - half_w_z) / 0.022))
        in_z = 0.5 * (1.0 + np.tanh((ZZ - trench_bot) / 0.022))
        trench_contrast = float(rng.uniform(2.0, 2.7))  # 100x - 500x trench jump + native spread -> ~1,000-4,000x
        # Localized 3D low-permeability clay pocket / scour lens beside the pipe
        ya = float(rng.uniform(-0.22 * cfg.ly, 0.22 * cfg.ly))
        pocket = -float(rng.uniform(0.7, 1.1)) * np.exp(
            -0.5 * (((XX - (xc + 0.14)) / 0.14) ** 2 + ((YY - ya) / 0.24) ** 2 + ((ZZ - zc_tmp) / 0.09) ** 2)
        )
        field = k_native_log10 + sm + trench_contrast * in_x * in_z + pocket
        clip_half = 1.90

    zc = cfg.hs - burial_bD * D
    f_mean = float(field.mean())
    field = np.clip(field - f_mean, -clip_half, clip_half) + f_mean
    field = np.clip(field, -5.5, -1.3).astype(np.float32)  # strictly physical silt (3e-6) to gravel (5e-2 m/s)

    omega = 2.0 * math.pi / period
    kw = solve_dispersion(omega, water_depth)
    kx = kw * math.cos(math.radians(beta_deg))
    ky = kw * math.sin(math.radians(beta_deg))
    p0_pa = cfg.gamma_w * wave_height / (2.0 * math.cosh(kw * water_depth))

    return {
        "log10k": field,
        "period": period,
        "water_depth": water_depth,
        "wave_height": wave_height,
        "p0_pa": p0_pa,
        "burial_bD": burial_bD,
        "xc": xc,
        "zc": zc,
        "beta_deg": beta_deg,
        "kw": kw,
        "kx": kx,
        "ky": ky,
        "has_pipe": True,
    }


class StretchedMPMGeometry3D:
    """3D Stretched Cartesian H8 Background Grid + Sub-Cell Material Points + Exact-Cylinder Penalty."""

    def __init__(self, cfg: RealisticFlume3DConfig):
        self.cfg = cfg
        self.nx_n, self.ny_n, self.nz_n = cfg.nx_node, cfg.ny_node, cfg.nz_node
        self.nx_c, self.ny_c, self.nz_c = cfg.nx_node - 1, cfg.ny_node - 1, cfg.nz_node - 1
        self.n_nodes = self.nx_n * self.ny_n * self.nz_n

        self.x_nodes_1d, self.y_nodes_1d, self.z_nodes_1d = build_stretched_nodes_1d(cfg)
        self.dx_c = np.diff(self.x_nodes_1d)
        self.dy_c = np.diff(self.y_nodes_1d)
        self.dz_c = np.diff(self.z_nodes_1d)
        self.x_cells_1d = 0.5 * (self.x_nodes_1d[:-1] + self.x_nodes_1d[1:])
        self.y_cells_1d = 0.5 * (self.y_nodes_1d[:-1] + self.y_nodes_1d[1:])
        self.z_cells_1d = 0.5 * (self.z_nodes_1d[:-1] + self.z_nodes_1d[1:])

        ZN, YN, XN = np.meshgrid(self.z_nodes_1d, self.y_nodes_1d, self.x_nodes_1d, indexing="ij")
        self.node_xyz = np.stack([XN.ravel(), YN.ravel(), ZN.ravel()], axis=1)

        self.is_bottom = ZN.ravel() <= 1e-9
        self.is_top = ZN.ravel() >= cfg.hs - 1e-9
        self.is_side_x = np.abs(XN.ravel()) >= 0.5 * cfg.lx - 1e-9
        self.is_side_y = np.abs(YN.ravel()) >= 0.5 * cfg.ly - 1e-9

        # Build n_sub^3 material points per stretched H8 cell
        sub_1d = (np.arange(cfg.n_sub) + 0.5) / cfg.n_sub
        SZ, SY, SX = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing="ij")
        xi_loc, eta_loc, zeta_loc = SX.ravel(), SY.ravel(), SZ.ravel()
        n_loc = len(xi_loc)

        # Local basis N and reference gradients dN/dxi, dN/deta, dN/dzeta [n_loc, 8]
        N_loc = np.empty((n_loc, 8), dtype=np.float64)
        gxi_loc = np.empty((n_loc, 8), dtype=np.float64)
        geta_loc = np.empty((n_loc, 8), dtype=np.float64)
        gzeta_loc = np.empty((n_loc, 8), dtype=np.float64)
        sx_f = [1.0 - xi_loc, xi_loc]; sy_f = [1.0 - eta_loc, eta_loc]; sz_f = [1.0 - zeta_loc, zeta_loc]
        ds = [-1.0, 1.0]
        for bz in (0, 1):
            for by in (0, 1):
                for bx in (0, 1):
                    c = bz * 4 + by * 2 + bx
                    N_loc[:, c] = sx_f[bx] * sy_f[by] * sz_f[bz]
                    gxi_loc[:, c] = ds[bx] * sy_f[by] * sz_f[bz]
                    geta_loc[:, c] = sx_f[bx] * ds[by] * sz_f[bz]
                    gzeta_loc[:, c] = sx_f[bx] * sy_f[by] * ds[bz]

        cz, cy, cx = np.meshgrid(np.arange(self.nz_c), np.arange(self.ny_c), np.arange(self.nx_c), indexing="ij")
        cz_f, cy_f, cx_f = cz.ravel(), cy.ravel(), cx.ravel()
        n_cells = len(cx_f)

        dx_e = self.dx_c[cx_f]; dy_e = self.dy_c[cy_f]; dz_e = self.dz_c[cz_f]
        x0 = self.x_nodes_1d[cx_f]; y0 = self.y_nodes_1d[cy_f]; z0 = self.z_nodes_1d[cz_f]

        self.mp_x = (x0[:, None] + xi_loc[None, :] * dx_e[:, None]).ravel()
        self.mp_y = (y0[:, None] + eta_loc[None, :] * dy_e[:, None]).ravel()
        self.mp_z = (z0[:, None] + zeta_loc[None, :] * dz_e[:, None]).ravel()
        self.mp_iz = np.repeat(cz_f, n_loc)
        self.mp_iy = np.repeat(cy_f, n_loc)
        self.mp_ix = np.repeat(cx_f, n_loc)
        self.mp_vol_full = np.repeat((dx_e * dy_e * dz_e) / (cfg.n_sub ** 3), n_loc)

        stride_z = self.ny_n * self.nx_n
        stride_y = self.nx_n
        base = cz_f * stride_z + cy_f * stride_y + cx_f
        cell_conn = np.stack([
            base + bz * stride_z + by * stride_y + bx
            for bz in (0, 1) for by in (0, 1) for bx in (0, 1)
        ], axis=1)
        self.conn = np.repeat(cell_conn, n_loc, axis=0).astype(np.int64)
        self.N = np.tile(N_loc, (n_cells, 1))
        inv_dx = np.repeat(1.0 / dx_e, n_loc)[:, None]
        inv_dy = np.repeat(1.0 / dy_e, n_loc)[:, None]
        inv_dz = np.repeat(1.0 / dz_e, n_loc)[:, None]
        self.dN_dx = np.tile(gxi_loc, (n_cells, 1)) * inv_dx
        self.dN_dy = np.tile(geta_loc, (n_cells, 1)) * inv_dy
        self.dN_dz = np.tile(gzeta_loc, (n_cells, 1)) * inv_dz
        self.n_mp = len(self.mp_x)

        # Nodal reference volumes (when full, no pipe) for clean volume-fraction normalization
        self.nodal_vol_full = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(self.nodal_vol_full, self.conn, self.mp_vol_full[:, None] * self.N)

        # Top boundary 2x2 Gauss quadrature per stretched top face (z = Hs)
        gp = 0.5 * (1.0 + np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]))
        gw = np.array([0.5, 0.5])
        top_iz = self.nz_n - 1
        top_nodes, top_x, top_y, top_N, top_w = [], [], [], [], []
        for iy in range(self.ny_c):
            yf0, dyi = self.y_nodes_1d[iy], self.dy_c[iy]
            for ix in range(self.nx_c):
                xf0, dxi = self.x_nodes_1d[ix], self.dx_c[ix]
                n00 = top_iz * stride_z + iy * stride_y + ix
                n10 = n00 + 1; n01 = n00 + stride_y; n11 = n01 + 1
                for eta, we in zip(gp, gw):
                    for xi, wx in zip(gp, gw):
                        top_nodes.append([n00, n10, n01, n11])
                        top_x.append(xf0 + xi * dxi)
                        top_y.append(yf0 + eta * dyi)
                        top_N.append([(1.0 - xi) * (1.0 - eta), xi * (1.0 - eta), (1.0 - xi) * eta, xi * eta])
                        top_w.append(wx * we * dxi * dyi)
        self.top_face_nodes = np.asarray(top_nodes, dtype=np.int64)
        self.top_face_x = np.asarray(top_x, dtype=np.float64)
        self.top_face_y = np.asarray(top_y, dtype=np.float64)
        self.top_face_N = np.asarray(top_N, dtype=np.float64)
        self.top_face_w = np.asarray(top_w, dtype=np.float64)

        self.h_pipe_min = float(min(self.dx_c.min(), self.dz_c.min()))

    def build_pipe_surface_penalty(
        self, xc: float, zc: float, n_theta: int = 96, n_y: int = 32
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Locate exact quadrature points on cylinder r = R and return (conn [S,8], N [S,8], weight [S])."""
        R = self.cfg.pipe_radius
        # Place quadrature points at exact physical radius R (+ tiny eps into soil so inside active cells)
        R_q = R + 1e-5
        thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False) + math.pi / n_theta
        ys = np.linspace(-0.5 * self.cfg.ly, 0.5 * self.cfg.ly, n_y, endpoint=False) + 0.5 * self.cfg.ly / n_y
        TH, YY = np.meshgrid(thetas, ys, indexing="xy")  # [n_y, n_theta]
        px = (xc - R_q * np.cos(TH)).ravel()
        py = YY.ravel()
        pz = (zc + R_q * np.sin(TH)).ravel()

        ix = np.clip(np.searchsorted(self.x_nodes_1d, px, side="right") - 1, 0, self.nx_c - 1)
        iy = np.clip(np.searchsorted(self.y_nodes_1d, py, side="right") - 1, 0, self.ny_c - 1)
        iz = np.clip(np.searchsorted(self.z_nodes_1d, pz, side="right") - 1, 0, self.nz_c - 1)

        xi = np.clip((px - self.x_nodes_1d[ix]) / self.dx_c[ix], 0.0, 1.0)
        eta = np.clip((py - self.y_nodes_1d[iy]) / self.dy_c[iy], 0.0, 1.0)
        zeta = np.clip((pz - self.z_nodes_1d[iz]) / self.dz_c[iz], 0.0, 1.0)

        stride_z = self.ny_n * self.nx_n
        stride_y = self.nx_n
        base = iz * stride_z + iy * stride_y + ix
        conn = np.stack([
            base + bz * stride_z + by * stride_y + bx
            for bz in (0, 1) for by in (0, 1) for bx in (0, 1)
        ], axis=1).astype(np.int64)

        sx_f = [1.0 - xi, xi]; sy_f = [1.0 - eta, eta]; sz_f = [1.0 - zeta, zeta]
        N = np.stack([
            sx_f[bx] * sy_f[by] * sz_f[bz]
            for bz in (0, 1) for by in (0, 1) for bx in (0, 1)
        ], axis=1)

        dA = (R * (2.0 * math.pi / n_theta)) * (self.cfg.ly / n_y)
        gamma_pen = self.cfg.penalty_factor * (self.cfg.lam_star + 2.0) / self.h_pipe_min
        w_pen = np.full(len(px), gamma_pen * dA, dtype=np.float64)
        return conn, N, w_pen

    def case_masks_and_params(self, case: Dict) -> Dict[str, np.ndarray | float]:
        cfg = self.cfg
        xc, zc = float(case["xc"]), float(case["zc"])
        R = cfg.pipe_radius

        # 1) Exact sub-cell volume integration for pipe-cut material points (cut_sub x cut_sub)
        dx_mp = self.dx_c[self.mp_ix] / cfg.n_sub
        dz_mp = self.dz_c[self.mp_iz] / cfg.n_sub
        r_mp = np.sqrt((self.mp_x - xc) ** 2 + (self.mp_z - zc) ** 2)
        half_diag = 0.55 * np.sqrt(dx_mp ** 2 + dz_mp ** 2)
        is_cut = np.abs(r_mp - R) <= half_diag
        vol_mp = np.where(r_mp > R, self.mp_vol_full, 0.0)
        if cfg.cut_sub > 1 and np.any(is_cut):
            offs = (np.arange(cfg.cut_sub) + 0.5) / cfg.cut_sub - 0.5
            OX, OZ = np.meshgrid(offs, offs, indexing="xy")
            cx = self.mp_x[is_cut][:, None] + OX.ravel()[None, :] * dx_mp[is_cut][:, None]
            cz = self.mp_z[is_cut][:, None] + OZ.ravel()[None, :] * dz_mp[is_cut][:, None]
            frac = np.mean(((cx - xc) ** 2 + (cz - zc) ** 2) > (R * R), axis=1)
            vol_mp[is_cut] = self.mp_vol_full[is_cut] * frac

        # 2) Continuous 3D trilinear log10k evaluation at material points (matches COMSOL % Grid)
        if "log10k_grid" in case and case["log10k_grid"] is not None:
            gxs, gys, gzs, gvals = case["log10k_grid"]
            log10k_mp = eval_trilinear_log10k(gxs, gys, gzs, gvals, self.mp_x, self.mp_y, self.mp_z)
            # Also sample at current cell centers for analytical 1D column init
            ZZc, YYc, XXc = np.meshgrid(self.z_cells_1d, self.y_cells_1d, self.x_cells_1d, indexing="ij")
            log10k_cell = eval_trilinear_log10k(gxs, gys, gzs, gvals, XXc.ravel(), YYc.ravel(), ZZc.ravel()).reshape(XXc.shape)
        else:
            log10k_cell = np.asarray(case["log10k"], dtype=np.float64)
            log10k_mp = eval_trilinear_log10k(
                self.x_cells_1d, self.y_cells_1d, self.z_cells_1d, log10k_cell,
                self.mp_x, self.mp_y, self.mp_z,
            )

        mean_log10k = float(np.sum(vol_mp * log10k_mp) / np.sum(vol_mp))
        k_ref = 10.0 ** mean_log10k
        kr_mp = 10.0 ** (log10k_mp - mean_log10k)

        omega = 2.0 * math.pi / float(case["period"])
        mp_num = omega * cfg.gamma_w * cfg.storage / k_ref
        me_num = omega * cfg.gamma_w / (k_ref * cfg.shear_modulus)

        nodal_vol = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(nodal_vol, self.conn, vol_mp[:, None] * self.N)
        active_node = nodal_vol > (0.005 * self.nodal_vol_full)

        # True physical wave-flume roller lateral BCs + fixed bottom!
        # Pipe displacement is enforced at EXACT r=R via surface penalty (not staircased node pinning).
        u_free = active_node & (~self.is_bottom) & (~self.is_side_x)
        v_free = active_node & (~self.is_bottom) & (~self.is_side_y)
        w_free = active_node & (~self.is_bottom)
        flu_free = active_node & (~self.is_top)

        pen_conn, pen_N, pen_w = self.build_pipe_surface_penalty(xc, zc)

        kx, ky = float(case["kx"]), float(case["ky"])
        h_face = np.exp(-1j * (kx * self.top_face_x + ky * self.top_face_y))
        fw_top = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(fw_top, self.top_face_nodes, -(self.top_face_w * h_face)[:, None] * self.top_face_N)

        q_dir = np.zeros(self.n_nodes, dtype=np.complex128)
        q_dir[self.is_top] = np.exp(-1j * (kx * self.node_xyz[self.is_top, 0] + ky * self.node_xyz[self.is_top, 1]))

        # 1D analytical column init (with non-uniform dz_c)
        s_eff = cfg.storage + 1.0 / ((cfg.lam_star + 2.0) * cfg.shear_modulus)
        k_cell_phys = 10.0 ** log10k_cell
        kw = float(case["kw"])
        kappa_cell = np.sqrt(kw * kw + 1j * omega * cfg.gamma_w * s_eff / k_cell_phys)
        kappa_y = np.empty((self.nz_c, self.ny_n, self.nx_c), dtype=np.complex128)
        kappa_y[:, 1:-1, :] = 0.5 * (kappa_cell[:, :-1, :] + kappa_cell[:, 1:, :])
        kappa_y[:, 0, :] = kappa_cell[:, 0, :]; kappa_y[:, -1, :] = kappa_cell[:, -1, :]
        kappa_yx = np.empty((self.nz_c, self.ny_n, self.nx_n), dtype=np.complex128)
        kappa_yx[:, :, 1:-1] = 0.5 * (kappa_y[:, :, :-1] + kappa_y[:, :, 1:])
        kappa_yx[:, :, 0] = kappa_y[:, :, 0]; kappa_yx[:, :, -1] = kappa_y[:, :, -1]

        col_int = np.zeros((self.nz_n, self.ny_n, self.nx_n), dtype=np.complex128)
        for iz in range(self.nz_c - 1, -1, -1):
            col_int[iz] = col_int[iz + 1] + kappa_yx[iz] * self.dz_c[iz]
        h_nodes = np.exp(-1j * (kx * self.node_xyz[:, 0] + ky * self.node_xyz[:, 1])).reshape(self.nz_n, self.ny_n, self.nx_n)
        q_col = (h_nodes * np.exp(-col_int)).ravel()
        q_col = np.where(active_node, q_col, 0.0 + 0.0j)
        q_col[self.is_top] = q_dir[self.is_top]

        return {
            "vol_mp": vol_mp, "kr_mp": kr_mp, "mean_log10k": mean_log10k,
            "mp_num": mp_num, "me_num": me_num, "nodal_vol": nodal_vol,
            "active_node": active_node, "u_free": u_free, "v_free": v_free,
            "w_free": w_free, "flu_free": flu_free, "fw_top": fw_top,
            "q_dirichlet": q_dir, "q_col": q_col,
            "pen_conn": pen_conn, "pen_N": pen_N, "pen_w": pen_w,
        }


def solve_realistic_freq_exact_3d(geom: StretchedMPMGeometry3D, case: Dict) -> Dict[str, np.ndarray | float]:
    """Exact sparse solver for realistic 3D wave-flume frequency-domain Biot MPM."""
    info = geom.case_masks_and_params(case)
    n = geom.n_nodes
    lam = geom.cfg.lam_star
    vol = info["vol_mp"]; kr = info["kr_mp"]
    mp_num, me_num = info["mp_num"], info["me_num"]

    act = vol > 0.0
    conn = geom.conn[act]; N = geom.N[act]
    gx = geom.dN_dx[act]; gy = geom.dN_dy[act]; gz = geom.dN_dz[act]
    v = vol[act][:, None, None]; kr_a = kr[act][:, None, None]

    gx_gx = np.einsum("pi,pj->pij", gx, gx); gy_gy = np.einsum("pi,pj->pij", gy, gy); gz_gz = np.einsum("pi,pj->pij", gz, gz)
    gx_gy = np.einsum("pi,pj->pij", gx, gy); gy_gx = np.einsum("pi,pj->pij", gy, gx)
    gx_gz = np.einsum("pi,pj->pij", gx, gz); gz_gx = np.einsum("pi,pj->pij", gz, gx)
    gy_gz = np.einsum("pi,pj->pij", gy, gz); gz_gy = np.einsum("pi,pj->pij", gz, gy)
    gx_N = np.einsum("pi,pj->pij", gx, N); gy_N = np.einsum("pi,pj->pij", gy, N); gz_N = np.einsum("pi,pj->pij", gz, N)
    N_gx = np.einsum("pi,pj->pij", N, gx); N_gy = np.einsum("pi,pj->pij", N, gy); N_gz = np.einsum("pi,pj->pij", N, gz)
    N_N = np.einsum("pi,pj->pij", N, N)

    blocks = [
        (0, 0, v * ((lam + 2.0) * gx_gx + gy_gy + gz_gz)),
        (0, 1, v * (lam * gx_gy + gy_gx)),
        (0, 2, v * (lam * gx_gz + gz_gx)),
        (0, 3, -v * gx_N),
        (1, 0, v * (lam * gy_gx + gx_gy)),
        (1, 1, v * (gx_gx + (lam + 2.0) * gy_gy + gz_gz)),
        (1, 2, v * (lam * gy_gz + gz_gy)),
        (1, 3, -v * gy_N),
        (2, 0, v * (lam * gz_gx + gx_gz)),
        (2, 1, v * (lam * gz_gy + gy_gz)),
        (2, 2, v * (gx_gx + gy_gy + (lam + 2.0) * gz_gz)),
        (2, 3, -v * gz_N),
        (3, 0, (1j * me_num) * v * N_gx),
        (3, 1, (1j * me_num) * v * N_gy),
        (3, 2, (1j * me_num) * v * N_gz),
        (3, 3, v * (kr_a * (gx_gx + gy_gy + gz_gz) + (1j * mp_num) * N_N)),
    ]

    rb = np.repeat(conn[:, :, None], 8, axis=2).ravel()
    cb = np.repeat(conn[:, None, :], 8, axis=1).ravel()
    r_list, c_list, d_list = [], [], []
    for bi, bj, mat in blocks:
        r_list.append(rb + bi * n)
        c_list.append(cb + bj * n)
        d_list.append(mat.astype(np.complex128).ravel())

    # Exact-radius cylindrical pipe displacement penalty on u, v, w
    p_conn, p_N, p_w = info["pen_conn"], info["pen_N"], info["pen_w"]
    p_mat = p_w[:, None, None] * np.einsum("pi,pj->pij", p_N, p_N)
    prb = np.repeat(p_conn[:, :, None], 8, axis=2).ravel()
    pcb = np.repeat(p_conn[:, None, :], 8, axis=1).ravel()
    p_vals = p_mat.astype(np.complex128).ravel()
    for bi in (0, 1, 2):
        r_list.append(prb + bi * n)
        c_list.append(pcb + bi * n)
        d_list.append(p_vals)

    A_full = sp.coo_matrix(
        (np.concatenate(d_list), (np.concatenate(r_list), np.concatenate(c_list))),
        shape=(4 * n, 4 * n),
    ).tocsc()

    b_full = np.zeros(4 * n, dtype=np.complex128)
    b_full[2 * n : 3 * n] = info["fw_top"]
    x_pres = np.zeros(4 * n, dtype=np.complex128)
    x_pres[3 * n : 4 * n] = info["q_dirichlet"]

    free_mask = np.concatenate([info["u_free"], info["v_free"], info["w_free"], info["flu_free"]])
    sol_free = spla.spsolve(A_full[free_mask][:, free_mask], (b_full - A_full @ x_pres)[free_mask])
    x_sol = x_pres.copy()
    x_sol[free_mask] = sol_free

    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    return {
        "u": x_sol[0:n].reshape(sh).astype(np.complex64),
        "v": x_sol[n : 2 * n].reshape(sh).astype(np.complex64),
        "w": x_sol[2 * n : 3 * n].reshape(sh).astype(np.complex64),
        "q": x_sol[3 * n : 4 * n].reshape(sh).astype(np.complex64),
        "q_col": info["q_col"].reshape(sh).astype(np.complex64),
        "u_free": info["u_free"].reshape(sh),
        "v_free": info["v_free"].reshape(sh),
        "w_free": info["w_free"].reshape(sh),
        "flu_free": info["flu_free"].reshape(sh),
        "active_node": info["active_node"].reshape(sh),
        "nodal_vol": info["nodal_vol"].reshape(sh).astype(np.float32),
        "fw_top": info["fw_top"].reshape(sh).astype(np.complex64),
        "vol_mp": vol.astype(np.float32),
        "kr_mp": kr.astype(np.float32),
        "pen_conn": p_conn,
        "pen_N": p_N.astype(np.float32),
        "pen_w": p_w.astype(np.float32),
        "mean_log10k": float(info["mean_log10k"]),
        "mp_num": float(mp_num),
        "me_num": float(me_num),
    }


def eval_field_on_points_3d(
    geom: StretchedMPMGeometry3D,
    field: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    pz: np.ndarray,
) -> np.ndarray:
    """Exact H8 trilinear evaluation of any 3D nodal field [Nz, Ny, Nx] at arbitrary coordinates (px, py, pz)."""
    ix = np.clip(np.searchsorted(geom.x_nodes_1d, px, side="right") - 1, 0, geom.nx_c - 1)
    iy = np.clip(np.searchsorted(geom.y_nodes_1d, py, side="right") - 1, 0, geom.ny_c - 1)
    iz = np.clip(np.searchsorted(geom.z_nodes_1d, pz, side="right") - 1, 0, geom.nz_c - 1)
    xi = np.clip((px - geom.x_nodes_1d[ix]) / geom.dx_c[ix], 0.0, 1.0)
    eta = np.clip((py - geom.y_nodes_1d[iy]) / geom.dy_c[iy], 0.0, 1.0)
    zeta = np.clip((pz - geom.z_nodes_1d[iz]) / geom.dz_c[iz], 0.0, 1.0)

    f_flat = field.ravel()
    stride_z = geom.ny_n * geom.nx_n
    stride_y = geom.nx_n
    base = iz * stride_z + iy * stride_y + ix
    sx_f = [1.0 - xi, xi]; sy_f = [1.0 - eta, eta]; sz_f = [1.0 - zeta, zeta]
    val = np.zeros(len(px), dtype=field.dtype)
    for bz in (0, 1):
        for by in (0, 1):
            for bx in (0, 1):
                val = val + (sx_f[bx] * sy_f[by] * sz_f[bz]) * f_flat[base + bz * stride_z + by * stride_y + bx]
    return val


def sample_pipe_wall_angles_3d(
    geom: StretchedMPMGeometry3D,
    q_grid: np.ndarray,
    xc: float,
    zc: float,
    angles_deg: np.ndarray,
    y_val: float = 0.0,
) -> np.ndarray:
    """Exact H8 trilinear interpolation of q at Sun (2019) pipe-wall angles (0 deg = upstream x=xc-R, 90 deg = crown)."""
    R_q = geom.cfg.pipe_radius + 1e-4
    th = np.radians(angles_deg)
    px = xc - R_q * np.cos(th)
    pz = zc + R_q * np.sin(th)
    py = np.full_like(px, y_val)
    return eval_field_on_points_3d(geom, q_grid, px, py, pz)
