from __future__ import annotations
import math, hashlib
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
import torch
def solve_dispersion(omega: float, depth: float, g: float=9.81) -> float:
    k = omega * omega / g
    for _ in range(25):
        th = math.tanh(k * depth)
        f = g * k * th - omega * omega
        df = g * th + g * k * depth * (1.0 - th * th)
        k -= f / df
    return k
@dataclass(frozen=True)
class RealisticFlume3DConfig:
    lx: float = 3.2
    ly: float = 1.2
    hs: float = 0.58
    water_depth: float = 0.4
    pipe_radius: float = 0.05
    nx_node: int = 40
    ny_node: int = 12
    nz_node: int = 20
    alpha_x: float = 2.9
    alpha_z: float = 1.45
    n_sub: int = 2
    cut_sub: int = 4
    shear_modulus: float = 10000000.0
    poisson: float = 0.32
    gamma_w: float = 9810.0
    storage: float = 1.0112e-07
    penalty_factor: float = 160.0

    @property
    def lam_star(self) -> float:
        return 2.0 * self.poisson / (1.0 - 2.0 * self.poisson)

def build_stretched_nodes_1d(cfg: RealisticFlume3DConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s_x = np.linspace(-1.0, 1.0, cfg.nx_node)
    alpha_x = cfg.alpha_x
    x_nodes = 0.5 * cfg.lx * np.sinh(alpha_x * s_x) / math.sinh(alpha_x)
    y_nodes = np.linspace(-0.5 * cfg.ly, 0.5 * cfg.ly, cfg.ny_node)
    s_z = np.linspace(0.0, 1.0, cfg.nz_node)
    alpha_z = cfg.alpha_z
    z_nodes = cfg.hs * (1.0 - np.sinh(alpha_z * (1.0 - s_z)) / math.sinh(alpha_z))
    return (x_nodes, y_nodes, z_nodes)

def load_comsol_grid_log10k(txt_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]
    idx = lines.index('% Grid')
    xs = np.fromstring(lines[idx + 1], sep=' ')
    ys = np.fromstring(lines[idx + 2], sep=' ')
    zs = np.fromstring(lines[idx + 3], sep=' ')
    didx = lines.index('% Data')
    vals = np.fromstring(' '.join(lines[didx + 1:]), sep=' ').reshape(len(zs), len(ys), len(xs))
    return (xs, ys, zs, vals)

def eval_trilinear_log10k(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, vals: np.ndarray, px: np.ndarray, py: np.ndarray, pz: np.ndarray) -> np.ndarray:
    interp = RegularGridInterpolator((zs, ys, xs), vals.astype(np.float64), method='linear', bounds_error=False, fill_value=None)
    pts = np.stack([np.clip(pz, zs[0], zs[-1]), np.clip(py, ys[0], ys[-1]), np.clip(px, xs[0], xs[-1])], axis=-1)
    return interp(pts)

def generate_realistic_trench_case_3d(rng: np.random.Generator, cfg: RealisticFlume3DConfig, x_cells: np.ndarray, y_cells: np.ndarray, z_cells: np.ndarray, hard_ood: bool=False, allow_uniform: bool=True) -> Dict[str, np.ndarray | float]:
    D = 2.0 * cfg.pipe_radius
    ZZ, YY, XX = np.meshgrid(z_cells, y_cells, x_cells, indexing='ij')
    if not hard_ood:
        period = float(rng.uniform(1.2, 1.85))
        water_depth = float(rng.uniform(0.38, 0.5))
        wave_height = float(rng.uniform(0.1, 0.16))
        burial_bD = float(rng.uniform(0.85, 1.45))
        xc = float(rng.uniform(-0.08, 0.08))
        beta_deg = float(rng.uniform(-35.0, 35.0))
        k_native_log10 = float(rng.uniform(-4.6, -3.2))
        is_uniform = allow_uniform and rng.random() < 0.14
        if is_uniform:
            field = np.full_like(XX, k_native_log10, dtype=np.float64)
            xc = 0.0
        else:
            strat_amp = float(rng.uniform(-0.45, 0.45))
            field = k_native_log10 + strat_amp * (ZZ / cfg.hs - 0.5)
            white = rng.standard_normal(XX.shape)
            sm = gaussian_filter(white, sigma=(1.8, 1.6, 2.2), mode='reflect')
            sm = (sm - sm.mean()) / (sm.std() + 1e-12) * float(rng.uniform(0.15, 0.45))
            field = field + sm
            trench_contrast = float(rng.uniform(0.4, 1.8))
            zc_tmp = cfg.hs - burial_bD * D
            trench_bot = max(0.08, zc_tmp - 1.15 * cfg.pipe_radius)
            half_w_bot = float(rng.uniform(1.5, 2.3)) * cfg.pipe_radius
            slope = float(rng.uniform(0.6, 1.1))
            half_w_z = half_w_bot + slope * np.maximum(ZZ - trench_bot, 0.0)
            in_x = 0.5 * (1.0 - np.tanh((np.abs(XX - xc) - half_w_z) / 0.025))
            in_z = 0.5 * (1.0 + np.tanh((ZZ - trench_bot) / 0.025))
            y_mod = 1.0 + float(rng.uniform(-0.18, 0.18)) * np.sin(math.pi * YY / cfg.ly + float(rng.uniform(0, 6.28)))
            field = field + trench_contrast * in_x * in_z * y_mod
        clip_half = 1.45
    else:
        period = float(rng.uniform(1.15, 2.0))
        water_depth = float(rng.uniform(0.36, 0.52))
        wave_height = float(rng.uniform(0.1, 0.17))
        burial_bD = float(rng.uniform(0.85, 1.45))
        xc = float(rng.uniform(-0.08, 0.08))
        beta_deg = float(rng.uniform(-42.0, 42.0))
        k_native_log10 = float(rng.uniform(-4.8, -3.8))
        white = rng.standard_normal(XX.shape)
        sm = gaussian_filter(white, sigma=(1.5, 1.4, 1.8), mode='reflect')
        sm = (sm - sm.mean()) / (sm.std() + 1e-12) * float(rng.uniform(0.45, 0.7))
        zc_tmp = cfg.hs - burial_bD * D
        trench_bot = max(0.08, zc_tmp - 1.2 * cfg.pipe_radius)
        half_w_z = 1.9 * cfg.pipe_radius + 0.9 * np.maximum(ZZ - trench_bot, 0.0)
        in_x = 0.5 * (1.0 - np.tanh((np.abs(XX - xc) - half_w_z) / 0.022))
        in_z = 0.5 * (1.0 + np.tanh((ZZ - trench_bot) / 0.022))
        trench_contrast = float(rng.uniform(2.0, 2.7))
        ya = float(rng.uniform(-0.22 * cfg.ly, 0.22 * cfg.ly))
        pocket = -float(rng.uniform(0.7, 1.1)) * np.exp(-0.5 * (((XX - (xc + 0.14)) / 0.14) ** 2 + ((YY - ya) / 0.24) ** 2 + ((ZZ - zc_tmp) / 0.09) ** 2))
        field = k_native_log10 + sm + trench_contrast * in_x * in_z + pocket
        clip_half = 1.9
    zc = cfg.hs - burial_bD * D
    f_mean = float(field.mean())
    field = np.clip(field - f_mean, -clip_half, clip_half) + f_mean
    field = np.clip(field, -5.5, -1.3).astype(np.float32)
    omega = 2.0 * math.pi / period
    kw = solve_dispersion(omega, water_depth)
    kx = kw * math.cos(math.radians(beta_deg))
    ky = kw * math.sin(math.radians(beta_deg))
    p0_pa = cfg.gamma_w * wave_height / (2.0 * math.cosh(kw * water_depth))
    return {'log10k': field, 'period': period, 'water_depth': water_depth, 'wave_height': wave_height, 'p0_pa': p0_pa, 'burial_bD': burial_bD, 'xc': xc, 'zc': zc, 'beta_deg': beta_deg, 'kw': kw, 'kx': kx, 'ky': ky, 'has_pipe': True}

class StretchedMPMGeometry3D:

    def __init__(self, cfg: RealisticFlume3DConfig):
        self.cfg = cfg
        self.nx_n, self.ny_n, self.nz_n = (cfg.nx_node, cfg.ny_node, cfg.nz_node)
        self.nx_c, self.ny_c, self.nz_c = (cfg.nx_node - 1, cfg.ny_node - 1, cfg.nz_node - 1)
        self.n_nodes = self.nx_n * self.ny_n * self.nz_n
        self.x_nodes_1d, self.y_nodes_1d, self.z_nodes_1d = build_stretched_nodes_1d(cfg)
        self.dx_c = np.diff(self.x_nodes_1d)
        self.dy_c = np.diff(self.y_nodes_1d)
        self.dz_c = np.diff(self.z_nodes_1d)
        self.x_cells_1d = 0.5 * (self.x_nodes_1d[:-1] + self.x_nodes_1d[1:])
        self.y_cells_1d = 0.5 * (self.y_nodes_1d[:-1] + self.y_nodes_1d[1:])
        self.z_cells_1d = 0.5 * (self.z_nodes_1d[:-1] + self.z_nodes_1d[1:])
        ZN, YN, XN = np.meshgrid(self.z_nodes_1d, self.y_nodes_1d, self.x_nodes_1d, indexing='ij')
        self.node_xyz = np.stack([XN.ravel(), YN.ravel(), ZN.ravel()], axis=1)
        self.is_bottom = ZN.ravel() <= 1e-09
        self.is_top = ZN.ravel() >= cfg.hs - 1e-09
        self.is_side_x = np.abs(XN.ravel()) >= 0.5 * cfg.lx - 1e-09
        self.is_side_y = np.abs(YN.ravel()) >= 0.5 * cfg.ly - 1e-09
        sub_1d = (np.arange(cfg.n_sub) + 0.5) / cfg.n_sub
        SZ, SY, SX = np.meshgrid(sub_1d, sub_1d, sub_1d, indexing='ij')
        xi_loc, eta_loc, zeta_loc = (SX.ravel(), SY.ravel(), SZ.ravel())
        n_loc = len(xi_loc)
        N_loc = np.empty((n_loc, 8), dtype=np.float64)
        gxi_loc = np.empty((n_loc, 8), dtype=np.float64)
        geta_loc = np.empty((n_loc, 8), dtype=np.float64)
        gzeta_loc = np.empty((n_loc, 8), dtype=np.float64)
        sx_f = [1.0 - xi_loc, xi_loc]
        sy_f = [1.0 - eta_loc, eta_loc]
        sz_f = [1.0 - zeta_loc, zeta_loc]
        ds = [-1.0, 1.0]
        for bz in (0, 1):
            for by in (0, 1):
                for bx in (0, 1):
                    c = bz * 4 + by * 2 + bx
                    N_loc[:, c] = sx_f[bx] * sy_f[by] * sz_f[bz]
                    gxi_loc[:, c] = ds[bx] * sy_f[by] * sz_f[bz]
                    geta_loc[:, c] = sx_f[bx] * ds[by] * sz_f[bz]
                    gzeta_loc[:, c] = sx_f[bx] * sy_f[by] * ds[bz]
        cz, cy, cx = np.meshgrid(np.arange(self.nz_c), np.arange(self.ny_c), np.arange(self.nx_c), indexing='ij')
        cz_f, cy_f, cx_f = (cz.ravel(), cy.ravel(), cx.ravel())
        n_cells = len(cx_f)
        dx_e = self.dx_c[cx_f]
        dy_e = self.dy_c[cy_f]
        dz_e = self.dz_c[cz_f]
        x0 = self.x_nodes_1d[cx_f]
        y0 = self.y_nodes_1d[cy_f]
        z0 = self.z_nodes_1d[cz_f]
        self.mp_x = (x0[:, None] + xi_loc[None, :] * dx_e[:, None]).ravel()
        self.mp_y = (y0[:, None] + eta_loc[None, :] * dy_e[:, None]).ravel()
        self.mp_z = (z0[:, None] + zeta_loc[None, :] * dz_e[:, None]).ravel()
        self.mp_iz = np.repeat(cz_f, n_loc)
        self.mp_iy = np.repeat(cy_f, n_loc)
        self.mp_ix = np.repeat(cx_f, n_loc)
        self.mp_vol_full = np.repeat(dx_e * dy_e * dz_e / cfg.n_sub ** 3, n_loc)
        stride_z = self.ny_n * self.nx_n
        stride_y = self.nx_n
        base = cz_f * stride_z + cy_f * stride_y + cx_f
        cell_conn = np.stack([base + bz * stride_z + by * stride_y + bx for bz in (0, 1) for by in (0, 1) for bx in (0, 1)], axis=1)
        self.conn = np.repeat(cell_conn, n_loc, axis=0).astype(np.int64)
        self.N = np.tile(N_loc, (n_cells, 1))
        inv_dx = np.repeat(1.0 / dx_e, n_loc)[:, None]
        inv_dy = np.repeat(1.0 / dy_e, n_loc)[:, None]
        inv_dz = np.repeat(1.0 / dz_e, n_loc)[:, None]
        self.dN_dx = np.tile(gxi_loc, (n_cells, 1)) * inv_dx
        self.dN_dy = np.tile(geta_loc, (n_cells, 1)) * inv_dy
        self.dN_dz = np.tile(gzeta_loc, (n_cells, 1)) * inv_dz
        self.n_mp = len(self.mp_x)
        self.nodal_vol_full = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(self.nodal_vol_full, self.conn, self.mp_vol_full[:, None] * self.N)
        gp = 0.5 * (1.0 + np.array([-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]))
        gw = np.array([0.5, 0.5])
        top_iz = self.nz_n - 1
        top_nodes, top_x, top_y, top_N, top_w = ([], [], [], [], [])
        for iy in range(self.ny_c):
            yf0, dyi = (self.y_nodes_1d[iy], self.dy_c[iy])
            for ix in range(self.nx_c):
                xf0, dxi = (self.x_nodes_1d[ix], self.dx_c[ix])
                n00 = top_iz * stride_z + iy * stride_y + ix
                n10 = n00 + 1
                n01 = n00 + stride_y
                n11 = n01 + 1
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

    def build_pipe_surface_penalty(self, xc: float, zc: float, n_theta: int=96, n_y: int=32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        R = self.cfg.pipe_radius
        R_q = R + 1e-05
        thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False) + math.pi / n_theta
        ys = np.linspace(-0.5 * self.cfg.ly, 0.5 * self.cfg.ly, n_y, endpoint=False) + 0.5 * self.cfg.ly / n_y
        TH, YY = np.meshgrid(thetas, ys, indexing='xy')
        px = (xc - R_q * np.cos(TH)).ravel()
        py = YY.ravel()
        pz = (zc + R_q * np.sin(TH)).ravel()
        ix = np.clip(np.searchsorted(self.x_nodes_1d, px, side='right') - 1, 0, self.nx_c - 1)
        iy = np.clip(np.searchsorted(self.y_nodes_1d, py, side='right') - 1, 0, self.ny_c - 1)
        iz = np.clip(np.searchsorted(self.z_nodes_1d, pz, side='right') - 1, 0, self.nz_c - 1)
        xi = np.clip((px - self.x_nodes_1d[ix]) / self.dx_c[ix], 0.0, 1.0)
        eta = np.clip((py - self.y_nodes_1d[iy]) / self.dy_c[iy], 0.0, 1.0)
        zeta = np.clip((pz - self.z_nodes_1d[iz]) / self.dz_c[iz], 0.0, 1.0)
        stride_z = self.ny_n * self.nx_n
        stride_y = self.nx_n
        base = iz * stride_z + iy * stride_y + ix
        conn = np.stack([base + bz * stride_z + by * stride_y + bx for bz in (0, 1) for by in (0, 1) for bx in (0, 1)], axis=1).astype(np.int64)
        sx_f = [1.0 - xi, xi]
        sy_f = [1.0 - eta, eta]
        sz_f = [1.0 - zeta, zeta]
        N = np.stack([sx_f[bx] * sy_f[by] * sz_f[bz] for bz in (0, 1) for by in (0, 1) for bx in (0, 1)], axis=1)
        dA = R * (2.0 * math.pi / n_theta) * (self.cfg.ly / n_y)
        gamma_pen = self.cfg.penalty_factor * (self.cfg.lam_star + 2.0) / self.h_pipe_min
        w_pen = np.full(len(px), gamma_pen * dA, dtype=np.float64)
        return (conn, N, w_pen)

    def case_masks_and_params(self, case: Dict) -> Dict[str, np.ndarray | float]:
        cfg = self.cfg
        xc, zc = (float(case['xc']), float(case['zc']))
        R = cfg.pipe_radius
        dx_mp = self.dx_c[self.mp_ix] / cfg.n_sub
        dz_mp = self.dz_c[self.mp_iz] / cfg.n_sub
        r_mp = np.sqrt((self.mp_x - xc) ** 2 + (self.mp_z - zc) ** 2)
        half_diag = 0.55 * np.sqrt(dx_mp ** 2 + dz_mp ** 2)
        is_cut = np.abs(r_mp - R) <= half_diag
        vol_mp = np.where(r_mp > R, self.mp_vol_full, 0.0)
        if cfg.cut_sub > 1 and np.any(is_cut):
            offs = (np.arange(cfg.cut_sub) + 0.5) / cfg.cut_sub - 0.5
            OX, OZ = np.meshgrid(offs, offs, indexing='xy')
            cx = self.mp_x[is_cut][:, None] + OX.ravel()[None, :] * dx_mp[is_cut][:, None]
            cz = self.mp_z[is_cut][:, None] + OZ.ravel()[None, :] * dz_mp[is_cut][:, None]
            frac = np.mean((cx - xc) ** 2 + (cz - zc) ** 2 > R * R, axis=1)
            vol_mp[is_cut] = self.mp_vol_full[is_cut] * frac
        if 'log10k_grid' in case and case['log10k_grid'] is not None:
            gxs, gys, gzs, gvals = case['log10k_grid']
            log10k_mp = eval_trilinear_log10k(gxs, gys, gzs, gvals, self.mp_x, self.mp_y, self.mp_z)
            ZZc, YYc, XXc = np.meshgrid(self.z_cells_1d, self.y_cells_1d, self.x_cells_1d, indexing='ij')
            log10k_cell = eval_trilinear_log10k(gxs, gys, gzs, gvals, XXc.ravel(), YYc.ravel(), ZZc.ravel()).reshape(XXc.shape)
        else:
            log10k_cell = np.asarray(case['log10k'], dtype=np.float64)
            log10k_mp = eval_trilinear_log10k(self.x_cells_1d, self.y_cells_1d, self.z_cells_1d, log10k_cell, self.mp_x, self.mp_y, self.mp_z)
        mean_log10k = float(np.sum(vol_mp * log10k_mp) / np.sum(vol_mp))
        k_ref = 10.0 ** mean_log10k
        kr_mp = 10.0 ** (log10k_mp - mean_log10k)
        omega = 2.0 * math.pi / float(case['period'])
        mp_num = omega * cfg.gamma_w * cfg.storage / k_ref
        me_num = omega * cfg.gamma_w / (k_ref * cfg.shear_modulus)
        nodal_vol = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(nodal_vol, self.conn, vol_mp[:, None] * self.N)
        active_node = nodal_vol > 0.005 * self.nodal_vol_full
        u_free = active_node & ~self.is_bottom & ~self.is_side_x
        v_free = active_node & ~self.is_bottom & ~self.is_side_y
        w_free = active_node & ~self.is_bottom
        flu_free = active_node & ~self.is_top
        pen_conn, pen_N, pen_w = self.build_pipe_surface_penalty(xc, zc)
        kx, ky = (float(case['kx']), float(case['ky']))
        h_face = np.exp(-1j * (kx * self.top_face_x + ky * self.top_face_y))
        fw_top = np.zeros(self.n_nodes, dtype=np.complex128)
        np.add.at(fw_top, self.top_face_nodes, -(self.top_face_w * h_face)[:, None] * self.top_face_N)
        q_dir = np.zeros(self.n_nodes, dtype=np.complex128)
        q_dir[self.is_top] = np.exp(-1j * (kx * self.node_xyz[self.is_top, 0] + ky * self.node_xyz[self.is_top, 1]))
        s_eff = cfg.storage + 1.0 / ((cfg.lam_star + 2.0) * cfg.shear_modulus)
        k_cell_phys = 10.0 ** log10k_cell
        kw = float(case['kw'])
        kappa_cell = np.sqrt(kw * kw + 1j * omega * cfg.gamma_w * s_eff / k_cell_phys)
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
            col_int[iz] = col_int[iz + 1] + kappa_yx[iz] * self.dz_c[iz]
        h_nodes = np.exp(-1j * (kx * self.node_xyz[:, 0] + ky * self.node_xyz[:, 1])).reshape(self.nz_n, self.ny_n, self.nx_n)
        q_col = (h_nodes * np.exp(-col_int)).ravel()
        q_col = np.where(active_node, q_col, 0.0 + 0j)
        q_col[self.is_top] = q_dir[self.is_top]
        return {'vol_mp': vol_mp, 'kr_mp': kr_mp, 'mean_log10k': mean_log10k, 'mp_num': mp_num, 'me_num': me_num, 'nodal_vol': nodal_vol, 'active_node': active_node, 'u_free': u_free, 'v_free': v_free, 'w_free': w_free, 'flu_free': flu_free, 'fw_top': fw_top, 'q_dirichlet': q_dir, 'q_col': q_col, 'pen_conn': pen_conn, 'pen_N': pen_N, 'pen_w': pen_w}
class BatchedRealisticMPM3D(torch.nn.Module):

    def __init__(self, geom: StretchedMPMGeometry3D, device: torch.device):
        super().__init__()
        self.cfg = geom.cfg
        self.nx_n, self.ny_n, self.nz_n = (geom.nx_n, geom.ny_n, geom.nz_n)
        self.n_nodes = geom.n_nodes
        self.n_mp = geom.n_mp
        self.lam = geom.cfg.lam_star
        self.register_buffer('conn', torch.as_tensor(geom.conn, dtype=torch.long, device=device))
        self.register_buffer('N', torch.as_tensor(geom.N, dtype=torch.float32, device=device))
        self.register_buffer('gx', torch.as_tensor(geom.dN_dx, dtype=torch.float32, device=device))
        self.register_buffer('gy', torch.as_tensor(geom.dN_dy, dtype=torch.float32, device=device))
        self.register_buffer('gz', torch.as_tensor(geom.dN_dz, dtype=torch.float32, device=device))
        self.register_buffer('N2', self.N ** 2)
        self.register_buffer('gx2', self.gx ** 2)
        self.register_buffer('gy2', self.gy ** 2)
        self.register_buffer('gz2', self.gz ** 2)
        self.register_buffer('nodal_vol_full', torch.as_tensor(geom.nodal_vol_full.reshape(self.nz_n, self.ny_n, self.nx_n), dtype=torch.float32, device=device))
        xn = torch.as_tensor(geom.x_nodes_1d / (0.5 * geom.cfg.lx), dtype=torch.float32, device=device)
        yn = torch.as_tensor(geom.y_nodes_1d / (0.5 * geom.cfg.ly), dtype=torch.float32, device=device)
        zn = torch.as_tensor(geom.z_nodes_1d / geom.cfg.hs, dtype=torch.float32, device=device)
        ZZ, YY, XX = torch.meshgrid(zn, yn, xn, indexing='ij')
        self.register_buffer('coord_grid', torch.stack([XX, YY, ZZ], dim=0))

    def _p2g(self, mp_val: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        B = mp_val.shape[0]
        contrib = mp_val.unsqueeze(-1) * basis.unsqueeze(0).to(mp_val.dtype)
        idx = self.conn.reshape(1, -1).expand(B, -1)
        out = torch.zeros((B, self.n_nodes), dtype=mp_val.dtype, device=mp_val.device)
        return out.scatter_add(1, idx, contrib.reshape(B, -1))

    def _p2g_pen(self, val: torch.Tensor, pen_conn: torch.Tensor, pen_N: torch.Tensor) -> torch.Tensor:
        B = val.shape[0]
        contrib = val.unsqueeze(-1) * pen_N.to(val.dtype)
        out = torch.zeros((B, self.n_nodes), dtype=val.dtype, device=val.device)
        return out.scatter_add(1, pen_conn.reshape(B, -1), contrib.reshape(B, -1))

    def precompute_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        vol = batch['vol_mp']
        kr = batch['kr_mp']
        mp_num = batch['mp_num']
        me_num = batch['me_num']
        u_free, v_free, w_free, flu_free = (batch['u_free'], batch['v_free'], batch['w_free'], batch['flu_free'])
        pen_conn, pen_N, pen_w = (batch['pen_conn'], batch['pen_N'], batch['pen_w'])
        B = vol.shape[0]
        lam = self.lam
        sh = (B, self.nz_n, self.ny_n, self.nx_n)
        pen_diag = self._p2g_pen(pen_w, pen_conn, pen_N.square()).view(sh)
        du = self._p2g(vol, (lam + 2.0) * self.gx2 + self.gy2 + self.gz2).view(sh) + pen_diag
        dv = self._p2g(vol, self.gx2 + (lam + 2.0) * self.gy2 + self.gz2).view(sh) + pen_diag
        dw = self._p2g(vol, self.gx2 + self.gy2 + (lam + 2.0) * self.gz2).view(sh) + pen_diag
        dp_cond = self._p2g(vol * kr, self.gx2 + self.gy2 + self.gz2)
        dp_stor = mp_num.unsqueeze(1) * self._p2g(vol, self.N2)
        dp = torch.hypot(dp_cond, dp_stor).view(sh)
        du = torch.where(u_free, du.clamp_min(1e-12), torch.ones_like(du))
        dv = torch.where(v_free, dv.clamp_min(1e-12), torch.ones_like(dv))
        dw = torch.where(w_free, dw.clamp_min(1e-12), torch.ones_like(dw))
        dp = torch.where(flu_free, dp.clamp_min(1e-12), torch.ones_like(dp))
        nodal_vol = batch['nodal_vol'].clamp_min(1e-12)
        logk_mp = torch.log10(kr.clamp_min(1e-12))
        nodal_logk = self._p2g(vol * logk_mp, self.N).view(sh) / nodal_vol
        nodal_logk = torch.where(batch['active_node'], nodal_logk, torch.zeros_like(nodal_logk))
        v_frac = (batch['nodal_vol'] / self.nodal_vol_full.unsqueeze(0).clamp_min(1e-12)).clamp(0.0, 1.0)
        coords = self.coord_grid.unsqueeze(0).expand(B, -1, -1, -1, -1)
        log_mp = torch.tanh(torch.log10(mp_num.clamp_min(1e-08)) / 3.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        log_me = torch.tanh(torch.log10(me_num.clamp_min(1e-08)) / 3.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        kx_ch = (batch['kx'] / 4.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        ky_ch = (batch['ky'] / 4.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        dp_log = torch.log10(dp.clamp_min(1e-10))
        dp_rel = torch.tanh((dp_log - dp_log.mean(dim=(1, 2, 3), keepdim=True)) / 2.0).unsqueeze(1)
        pen_flag = torch.tanh(pen_diag / du.clamp_min(1e-12)).unsqueeze(1)
        static_feats = torch.cat([torch.tanh(nodal_logk / 1.8).unsqueeze(1), v_frac.unsqueeze(1), u_free.float().unsqueeze(1), flu_free.float().unsqueeze(1), pen_flag, coords, log_mp, log_me, kx_ch, ky_ch, dp_rel], dim=1)
        return {'du': du, 'dv': dv, 'dw': dw, 'dp': dp, 'static_feats': static_feats}

    def apply_operator(self, u, v, w, q, batch: Dict[str, torch.Tensor]):
        B = u.shape[0]
        lam = self.lam
        vol = batch['vol_mp']
        kr = batch['kr_mp']
        mp_num = batch['mp_num'].unsqueeze(1)
        me_num = batch['me_num'].unsqueeze(1)
        pen_conn, pen_N, pen_w = (batch['pen_conn'], batch['pen_N'], batch['pen_w'])
        u_f = u.reshape(B, self.n_nodes)
        v_f = v.reshape(B, self.n_nodes)
        w_f = w.reshape(B, self.n_nodes)
        q_f = q.reshape(B, self.n_nodes)
        u_c = u_f[:, self.conn]
        v_c = v_f[:, self.conn]
        w_c = w_f[:, self.conn]
        q_c = q_f[:, self.conn]
        N = self.N.unsqueeze(0).to(u.dtype)
        gx = self.gx.unsqueeze(0).to(u.dtype)
        gy = self.gy.unsqueeze(0).to(u.dtype)
        gz = self.gz.unsqueeze(0).to(u.dtype)
        du_dx = (u_c * gx).sum(-1)
        du_dy = (u_c * gy).sum(-1)
        du_dz = (u_c * gz).sum(-1)
        dv_dx = (v_c * gx).sum(-1)
        dv_dy = (v_c * gy).sum(-1)
        dv_dz = (v_c * gz).sum(-1)
        dw_dx = (w_c * gx).sum(-1)
        dw_dy = (w_c * gy).sum(-1)
        dw_dz = (w_c * gz).sum(-1)
        q_p = (q_c * N).sum(-1)
        dq_dx = (q_c * gx).sum(-1)
        dq_dy = (q_c * gy).sum(-1)
        dq_dz = (q_c * gz).sum(-1)
        ev = du_dx + dv_dy + dw_dz
        sxx = (lam + 2.0) * du_dx + lam * (dv_dy + dw_dz) - q_p
        syy = (lam + 2.0) * dv_dy + lam * (du_dx + dw_dz) - q_p
        szz = (lam + 2.0) * dw_dz + lam * (du_dx + dv_dy) - q_p
        sxy = du_dy + dv_dx
        sxz = du_dz + dw_dx
        syz = dv_dz + dw_dy
        pN_c = pen_N.to(u.dtype)
        pw_c = pen_w.to(u.dtype)
        up_p = (torch.gather(u_f, 1, pen_conn.reshape(B, -1)).view_as(pN_c) * pN_c).sum(-1)
        vp_p = (torch.gather(v_f, 1, pen_conn.reshape(B, -1)).view_as(pN_c) * pN_c).sum(-1)
        wp_p = (torch.gather(w_f, 1, pen_conn.reshape(B, -1)).view_as(pN_c) * pN_c).sum(-1)
        vc = vol.to(u.dtype)
        krc = kr.to(u.dtype)
        sh = (B, self.nz_n, self.ny_n, self.nx_n)
        au = (self._p2g(vc * sxx, self.gx) + self._p2g(vc * sxy, self.gy) + self._p2g(vc * sxz, self.gz) + self._p2g_pen(pw_c * up_p, pen_conn, pen_N)).view(sh)
        av = (self._p2g(vc * sxy, self.gx) + self._p2g(vc * syy, self.gy) + self._p2g(vc * syz, self.gz) + self._p2g_pen(pw_c * vp_p, pen_conn, pen_N)).view(sh)
        aw = (self._p2g(vc * sxz, self.gx) + self._p2g(vc * syz, self.gy) + self._p2g(vc * szz, self.gz) + self._p2g_pen(pw_c * wp_p, pen_conn, pen_N)).view(sh)
        aq = (self._p2g(vc * krc * dq_dx, self.gx) + self._p2g(vc * krc * dq_dy, self.gy) + self._p2g(vc * krc * dq_dz, self.gz) + self._p2g(vc * (1j * mp_num * q_p + 1j * me_num * ev), self.N)).view(sh)
        return (au, av, aw, aq)

    def preconditioned_residual(self, u, v, w, q, batch, pre):
        au, av, aw, aq = self.apply_operator(u, v, w, q, batch)
        z = torch.zeros_like(au)
        ru = torch.where(batch['u_free'], -au / pre['du'], z)
        rv = torch.where(batch['v_free'], -av / pre['dv'], z)
        rw = torch.where(batch['w_free'], (batch['fw_top'] - aw) / pre['dw'], z)
        rq = torch.where(batch['flu_free'], -aq / pre['dp'], z)
        return (ru, rv, rw, rq)
def export_comsol_grid_txt(path: Path, field_zyx: np.ndarray, x_1d: np.ndarray, y_1d: np.ndarray, z_1d: np.ndarray):
    lines = ['% Grid', ' '.join((f'{v:.8f}' for v in x_1d)), ' '.join((f'{v:.8f}' for v in y_1d)), ' '.join((f'{v:.8f}' for v in z_1d)), '% Data']
    nz, ny, _ = field_zyx.shape
    for iz in range(nz):
        for iy in range(ny):
            lines.append(' '.join((f'{v:.8e}' for v in field_zyx[iz, iy])))
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
FREE = ('u_free', 'v_free', 'w_free', 'flu_free')
TAU = 0.003
from time import perf_counter
def now():
    torch.cuda.synchronize()
    return perf_counter()

def build(scale, case):
    geom = StretchedMPMGeometry3D(RealisticFlume3DConfig(nx_node=40 * scale, ny_node=12 * scale, nz_node=20 * scale))
    info = geom.case_masks_and_params(case)
    shape = (1, geom.nz_n, geom.ny_n, geom.nx_n)
    batch = {}
    for k in (*FREE, 'active_node', 'nodal_vol', 'fw_top', 'q_col', 'vol_mp', 'kr_mp', 'pen_conn', 'pen_N', 'pen_w', 'mp_num', 'me_num', 'kx', 'ky', 'xc', 'zc'):
        val = np.asarray(info[k] if k in info else case[k])
        dtype = {'b': torch.bool, 'i': torch.long, 'f': torch.float32, 'c': torch.complex64}[val.dtype.kind]
        x = torch.as_tensor(val, dtype=dtype, device='cuda')
        batch[k] = x.reshape(shape) if val.shape == (geom.n_nodes,) else x.unsqueeze(0)
    mpm = BatchedRealisticMPM3D(geom, torch.device('cuda'))
    x0 = torch.zeros((4, *shape), device='cuda', dtype=torch.complex64)
    x0[3] = batch['q_col']
    lift = torch.zeros_like(x0)
    lift[3] = torch.as_tensor(info['q_dirichlet'].reshape(shape), device='cuda')
    mask = torch.stack([batch[k] for k in FREE])
    rhs = torch.zeros_like(x0)
    rhs[2] = batch['fw_top']

    def apply(x):
        return torch.stack(mpm.apply_operator(*x, batch)) * mask
    b = rhs * mask - apply(lift)
    bu = b[:3].norm()
    bq = b[3].norm()
    weights = torch.stack((bu, bu, bu, bq)).view(4, 1, 1, 1, 1)
    stats = dict(nodes=geom.n_nodes, dof_full=x0.numel(), dof_free=int(mask.sum()), shape_xyz=list(shape[1:][::-1]), material_points=geom.n_mp, bu_norm=float(bu), bq_norm=float(bq))
    return (stats, (mpm, batch, x0, rhs * mask, weights, apply))
EXPECTED = {'id': 'bda9d008081851c0bff713f955bc679e29acef097a21190d5723be283f601315', 'ood': '29984d12a4717bb9d1bc05e01b6e7034b173706f241dc64814b62fa0698c4ac2'}

def reference(label):
    cfg=RealisticFlume3DConfig(nx_node=32, ny_node=12, nz_node=16, alpha_x=2.8, alpha_z=1.35)
    g=StretchedMPMGeometry3D(cfg)
    coords = (g.x_cells_1d, g.y_cells_1d, g.z_cells_1d)
    case=generate_realistic_trench_case_3d(np.random.default_rng({'id':9303,'ood':9404}[label]),
                    cfg,*coords,hard_ood=(label=='ood'),allow_uniform=False)
    path=Path(__file__).parent / ('generated_'+label+'.txt')
    export_comsol_grid_txt(path,case['log10k'],*coords)
    digest=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    print('INPUT',label,digest, flush=True)
    if digest != EXPECTED[label]:
        raise ValueError('input mismatch against frozen manifest grid')
    case['log10k_grid']=load_comsol_grid_log10k(str(path))
    return case
