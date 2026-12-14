"""3D Time-Domain Implicit Two-Phase u-p MPM Engine with Cyclic Liquefaction Softening.

Physics per time step t^n -> t^{n+1} = t^n + dt (Backward-Euler Implicit 3D MPM):
  1. 3D Mechanical equilibrium with degraded tangent shear modulus G_p^n = G0 * g_p^n,
     where g_p^n = 1 - alpha_soft * r_u,p^n:
       div(sigma'^{n+1} - p^{n+1} I) = 0,  mudline traction = -p_mud(x, y, t^{n+1}) e_z.
  2. Backward-Euler coupled 3D fluid mass balance with cyclic buildup source dq_g,p^n:
       -div((K_p / gamma_w) grad p^{n+1}) + S (p^{n+1} - p^n)/dt + (eps_v^{n+1} - eps_v^n)/dt
           = S * dp_g,p^n / dt.
  3. Post-convergence G2P particle update on 30,360 material points:
       - Compute 3D J2 deviatoric shear stress tau_eq,p = sqrt(J2);
       - Advance cyclic liquefaction ratio r_u,p^{n+1}, degraded stiffness g_p^{n+1}, and dq_g,p^{n+1};
       - Evaluate 3D pipe-wall pore pressure q_w(y, theta, t), uplift force F_z(t), and pipe uplift dz_pipe(t).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from looped_mpm.config import BiotMPM3DConfig, TimeBiotMPM3DConfig
from looped_mpm.mpm_3d_physics import MPMGridGeometry3D


def make_time_geometry_3d(tcfg: TimeBiotMPM3DConfig) -> MPMGridGeometry3D:
    bcfg = BiotMPM3DConfig(
        lx=tcfg.lx,
        ly=tcfg.ly,
        hs=tcfg.hs,
        water_depth=tcfg.water_depth,
        pipe_radius=tcfg.pipe_radius,
        nx_node=tcfg.nx_node,
        ny_node=tcfg.ny_node,
        nz_node=tcfg.nz_node,
        n_sub=tcfg.n_sub,
        shear_modulus=tcfg.shear_modulus,
        poisson=tcfg.poisson,
        gamma_w=tcfg.gamma_w,
        storage=tcfg.storage,
    )
    return MPMGridGeometry3D(bcfg)


def mudline_wave_time_3d(
    geom: MPMGridGeometry3D,
    kx: float,
    ky: float,
    omega: float,
    period: float,
    t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (fw_top [N_nodes], q_dirichlet [N_nodes]) for 3D oblique progressive wave at time t."""
    ramp = min(1.0, t / period)
    q_face = ramp * np.sin(omega * t - kx * geom.top_face_x - ky * geom.top_face_y)
    fw_top = np.zeros(geom.n_nodes, dtype=np.float64)
    np.add.at(
        fw_top,
        geom.top_face_nodes,
        -(geom.top_face_w * q_face)[:, None] * geom.top_face_N,
    )
    q_dir = np.zeros(geom.n_nodes, dtype=np.float64)
    top_m = geom.is_top_dirichlet_p
    q_dir[top_m] = ramp * np.sin(omega * t - kx * geom.node_xyz[top_m, 0] - ky * geom.node_xyz[top_m, 1])
    return fw_top, q_dir


def particle_kinematics_g2p_3d(
    geom: MPMGridGeometry3D,
    u_node: np.ndarray,
    v_node: np.ndarray,
    w_node: np.ndarray,
    q_node: np.ndarray,
    g_mp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3D G2P evaluation of particle pore pressure q_mp, volumetric strain ev_mp, and sqrt(J2) shear stress."""
    u_c = u_node.ravel()[geom.conn]
    v_c = v_node.ravel()[geom.conn]
    w_c = w_node.ravel()[geom.conn]
    q_c = q_node.ravel()[geom.conn]

    du_dx = np.sum(u_c * geom.dN_dx, axis=1)
    du_dy = np.sum(u_c * geom.dN_dy, axis=1)
    du_dz = np.sum(u_c * geom.dN_dz, axis=1)
    dv_dx = np.sum(v_c * geom.dN_dx, axis=1)
    dv_dy = np.sum(v_c * geom.dN_dy, axis=1)
    dv_dz = np.sum(v_c * geom.dN_dz, axis=1)
    dw_dx = np.sum(w_c * geom.dN_dx, axis=1)
    dw_dy = np.sum(w_c * geom.dN_dy, axis=1)
    dw_dz = np.sum(w_c * geom.dN_dz, axis=1)
    q_mp = np.sum(q_c * geom.N, axis=1)

    ev_mp = du_dx + dv_dy + dw_dz
    third_ev = ev_mp / 3.0
    exx = du_dx - third_ev
    eyy = dv_dy - third_ev
    ezz = dw_dz - third_ev
    gxy = du_dy + dv_dx
    gxz = du_dz + dw_dx
    gyz = dv_dz + dw_dy
    tau_mp = g_mp * np.sqrt(
        np.maximum(2.0 * (exx * exx + eyy * eyy + ezz * ezz) + gxy * gxy + gxz * gxz + gyz * gyz, 0.0)
    )
    return q_mp, ev_mp, tau_mp


def update_liquefaction_particles_3d(
    geom: MPMGridGeometry3D,
    tcfg: TimeBiotMPM3DConfig,
    ru_mp: np.ndarray,
    tau_mp: np.ndarray,
    vol_mp: np.ndarray,
    dt_over_T: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance 3D cyclic liquefaction damage r_u, degraded stiffness g_mp, and buildup increment dq_g."""
    active = vol_mp > 0.0
    depth_weight = np.exp(-(tcfg.hs - geom.mp_z) / (0.50 * tcfg.hs))
    tau2 = tau_mp * tau_mp
    dru = np.where(
        active,
        tcfg.liq_buildup_rate * dt_over_T * (tau2 / (0.045 + tau2)) * (tcfg.max_damage_ru - ru_mp) * depth_weight,
        0.0,
    )
    ru_next = np.clip(ru_mp + dru, 0.0, tcfg.max_damage_ru)
    g_next = 1.0 - tcfg.softening_alpha * ru_next
    dq_g = 1.35 * dru
    return ru_next, g_next, dq_g


def simulate_time_trajectory_exact_3d(
    geom: MPMGridGeometry3D,
    tcfg: TimeBiotMPM3DConfig,
    case: Dict,
    n_steps: int,
) -> Dict[str, np.ndarray | float]:
    """Run exact multi-step 3D Backward-Euler two-phase MPM simulation with cyclic liquefaction softening."""
    info = geom.case_masks_and_params(case)
    n = geom.n_nodes
    lam = tcfg.lam_star
    vol = info["vol_mp"]
    kr = info["kr_mp"]
    k_ref = 10.0 ** float(info["mean_log10k"])

    period = float(case["period"])
    omega = 2.0 * math.pi / period
    kx = float(case["kx"])
    ky = float(case["ky"])
    dt = period / tcfg.steps_per_wave
    dt_over_T = 1.0 / tcfg.steps_per_wave

    cp_num = tcfg.gamma_w * tcfg.storage / (dt * k_ref)
    ce_num = tcfg.gamma_w / (dt * k_ref * tcfg.shear_modulus)

    disp_free = info["disp_free"]
    flu_free = info["flu_free"]
    free_mask = np.concatenate([disp_free, disp_free, disp_free, flu_free])

    active_mp = vol > 0.0
    conn_a = geom.conn[active_mp]
    N_a = geom.N[active_mp]
    gx_a = geom.dN_dx[active_mp]
    gy_a = geom.dN_dy[active_mp]
    gz_a = geom.dN_dz[active_mp]
    v_a = vol[active_mp][:, None, None]
    kr_a = kr[active_mp][:, None, None]

    gx_gx = np.einsum("pi,pj->pij", gx_a, gx_a)
    gy_gy = np.einsum("pi,pj->pij", gy_a, gy_a)
    gz_gz = np.einsum("pi,pj->pij", gz_a, gz_a)
    gx_gy = np.einsum("pi,pj->pij", gx_a, gy_a)
    gy_gx = np.einsum("pi,pj->pij", gy_a, gx_a)
    gx_gz = np.einsum("pi,pj->pij", gx_a, gz_a)
    gz_gx = np.einsum("pi,pj->pij", gz_a, gx_a)
    gy_gz = np.einsum("pi,pj->pij", gy_a, gz_a)
    gz_gy = np.einsum("pi,pj->pij", gz_a, gy_a)

    gx_N = np.einsum("pi,pj->pij", gx_a, N_a)
    gy_N = np.einsum("pi,pj->pij", gy_a, N_a)
    gz_N = np.einsum("pi,pj->pij", gz_a, N_a)
    N_gx = np.einsum("pi,pj->pij", N_a, gx_a)
    N_gy = np.einsum("pi,pj->pij", N_a, gy_a)
    N_gz = np.einsum("pi,pj->pij", N_a, gz_a)
    N_N = np.einsum("pi,pj->pij", N_a, N_a)

    # Constant blocks independent of softening g_p^n
    K_uq = (-v_a * gx_N).ravel()
    K_vq = (-v_a * gy_N).ravel()
    K_wq = (-v_a * gz_N).ravel()
    K_qu = (ce_num * v_a * N_gx).ravel()
    K_qv = (ce_num * v_a * N_gy).ravel()
    K_qw = (ce_num * v_a * N_gz).ravel()
    K_qq = (v_a * (kr_a * (gx_gx + gy_gy + gz_gz) + cp_num * N_N)).ravel()

    K_uu_base = v_a * ((lam + 2.0) * gx_gx + gy_gy + gz_gz)
    K_uv_base = v_a * (lam * gx_gy + gy_gx)
    K_uw_base = v_a * (lam * gx_gz + gz_gx)
    K_vu_base = v_a * (lam * gy_gx + gx_gy)
    K_vv_base = v_a * (gx_gx + (lam + 2.0) * gy_gy + gz_gz)
    K_vw_base = v_a * (lam * gy_gz + gz_gy)
    K_wu_base = v_a * (lam * gz_gx + gx_gz)
    K_wv_base = v_a * (lam * gz_gy + gy_gz)
    K_ww_base = v_a * (gx_gx + gy_gy + (lam + 2.0) * gz_gz)

    rb = np.repeat(conn_a[:, :, None], 8, axis=2).ravel()
    cb = np.repeat(conn_a[:, None, :], 8, axis=1).ravel()
    rows_all = np.concatenate([rb + bi * n for bi in range(4) for _ in range(4)])
    cols_all = np.concatenate([cb + bj * n for _ in range(4) for bj in range(4)])

    sh = (geom.nz_n, geom.ny_n, geom.nx_n)
    u_cur = np.zeros(sh, dtype=np.float64)
    v_cur = np.zeros(sh, dtype=np.float64)
    w_cur = np.zeros(sh, dtype=np.float64)
    q_cur = np.zeros(sh, dtype=np.float64)

    ru_mp = np.zeros(geom.n_mp, dtype=np.float64)
    g_mp = np.ones(geom.n_mp, dtype=np.float64)
    dq_g_mp = np.zeros(geom.n_mp, dtype=np.float64)

    u_hist = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    v_hist = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    w_hist = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    q_hist = np.zeros((n_steps + 1,) + sh, dtype=np.float32)
    g_hist = np.ones((n_steps + 1, geom.n_mp), dtype=np.float32)
    ru_hist = np.zeros((n_steps + 1, geom.n_mp), dtype=np.float32)
    bq_hist = np.zeros((n_steps,) + sh, dtype=np.float32)
    fw_hist = np.zeros((n_steps,) + sh, dtype=np.float32)
    qdir_hist = np.zeros((n_steps,) + sh, dtype=np.float32)
    times = np.zeros(n_steps + 1, dtype=np.float32)

    for step in range(n_steps):
        t_next = (step + 1) * dt
        times[step + 1] = t_next

        q_mp_n, ev_mp_n, _ = particle_kinematics_g2p_3d(geom, u_cur, v_cur, w_cur, q_cur, g_mp)
        rhs_mp = vol * (cp_num * (q_mp_n + dq_g_mp) + ce_num * ev_mp_n)
        bq_node = np.zeros(n, dtype=np.float64)
        np.add.at(bq_node, geom.conn, rhs_mp[:, None] * geom.N)

        fw_top, q_dir = mudline_wave_time_3d(geom, kx, ky, omega, period, t_next)

        ga = g_mp[active_mp][:, None, None]
        vals_all = np.concatenate([
            (ga * K_uu_base).ravel(), (ga * K_uv_base).ravel(), (ga * K_uw_base).ravel(), K_uq,
            (ga * K_vu_base).ravel(), (ga * K_vv_base).ravel(), (ga * K_vw_base).ravel(), K_vq,
            (ga * K_wu_base).ravel(), (ga * K_wv_base).ravel(), (ga * K_ww_base).ravel(), K_wq,
            K_qu, K_qv, K_qw, K_qq,
        ])
        A_full = sp.coo_matrix((vals_all, (rows_all, cols_all)), shape=(4 * n, 4 * n)).tocsc()

        b_full = np.zeros(4 * n, dtype=np.float64)
        b_full[2 * n : 3 * n] = fw_top
        b_full[3 * n : 4 * n] = bq_node

        x_pres = np.zeros(4 * n, dtype=np.float64)
        x_pres[3 * n : 4 * n] = q_dir

        rhs_free = (b_full - A_full @ x_pres)[free_mask]
        sol_free = spla.spsolve(A_full[free_mask][:, free_mask], rhs_free)

        x_sol = x_pres.copy()
        x_sol[free_mask] = sol_free

        u_cur = x_sol[0:n].reshape(sh)
        v_cur = x_sol[n : 2 * n].reshape(sh)
        w_cur = x_sol[2 * n : 3 * n].reshape(sh)
        q_cur = x_sol[3 * n : 4 * n].reshape(sh)

        bq_hist[step] = bq_node.reshape(sh).astype(np.float32)
        fw_hist[step] = fw_top.reshape(sh).astype(np.float32)
        qdir_hist[step] = q_dir.reshape(sh).astype(np.float32)

        _, _, tau_mp_next = particle_kinematics_g2p_3d(geom, u_cur, v_cur, w_cur, q_cur, g_mp)
        ru_mp, g_mp, dq_g_mp = update_liquefaction_particles_3d(
            geom, tcfg, ru_mp, tau_mp_next, vol, dt_over_T
        )

        u_hist[step + 1] = u_cur.astype(np.float32)
        v_hist[step + 1] = v_cur.astype(np.float32)
        w_hist[step + 1] = w_cur.astype(np.float32)
        q_hist[step + 1] = q_cur.astype(np.float32)
        g_hist[step + 1] = g_mp.astype(np.float32)
        ru_hist[step + 1] = ru_mp.astype(np.float32)

    return {
        "u_hist": u_hist,
        "v_hist": v_hist,
        "w_hist": w_hist,
        "q_hist": q_hist,
        "g_hist": g_hist,
        "ru_hist": ru_hist,
        "bq_hist": bq_hist,
        "fw_hist": fw_hist,
        "qdir_hist": qdir_hist,
        "times": times,
        "vol_mp": vol.astype(np.float32),
        "kr_mp": kr.astype(np.float32),
        "mean_log10k": float(info["mean_log10k"]),
        "cp_num": float(cp_num),
        "ce_num": float(ce_num),
        "disp_free": disp_free.reshape(sh),
        "flu_free": flu_free.reshape(sh),
        "active_node": info["active_node"].reshape(sh),
        "nodal_vol": info["nodal_vol"].reshape(sh).astype(np.float32),
        "period": period,
        "kx": kx,
        "ky": ky,
        "xc": float(case["xc"]),
        "zc": float(case["zc"]),
    }


class BatchedTimeMPMBiot3D(torch.nn.Module):
    """Differentiable GPU 3D Implicit Backward-Euler Two-Phase MPM Engine."""

    def __init__(self, geom: MPMGridGeometry3D, tcfg: TimeBiotMPM3DConfig, device: torch.device):
        super().__init__()
        self.tcfg = tcfg
        self.nx_n, self.ny_n, self.nz_n = geom.nx_n, geom.ny_n, geom.nz_n
        self.n_nodes = geom.n_nodes
        self.n_mp = geom.n_mp
        self.lam = tcfg.lam_star
        self.dx, self.dy, self.dz = geom.dx, geom.dy, geom.dz
        self.dt_over_T = 1.0 / tcfg.steps_per_wave

        self.register_buffer("conn", torch.as_tensor(geom.conn, dtype=torch.long, device=device))
        self.register_buffer("N", torch.as_tensor(geom.N, dtype=torch.float32, device=device))
        self.register_buffer("gx", torch.as_tensor(geom.dN_dx, dtype=torch.float32, device=device))
        self.register_buffer("gy", torch.as_tensor(geom.dN_dy, dtype=torch.float32, device=device))
        self.register_buffer("gz", torch.as_tensor(geom.dN_dz, dtype=torch.float32, device=device))
        self.register_buffer("N2", self.N ** 2)
        self.register_buffer("gx2", self.gx ** 2)
        self.register_buffer("gy2", self.gy ** 2)
        self.register_buffer("gz2", self.gz ** 2)
        self.register_buffer("mp_z", torch.as_tensor(geom.mp_z, dtype=torch.float32, device=device))
        self.register_buffer(
            "is_top",
            torch.as_tensor(geom.is_top_dirichlet_p.reshape(self.nz_n, self.ny_n, self.nx_n), dtype=torch.bool, device=device),
        )

        nx_lin = torch.linspace(-1.0, 1.0, self.nx_n, device=device)
        ny_lin = torch.linspace(-1.0, 1.0, self.ny_n, device=device)
        nz_lin = torch.linspace(0.0, 1.0, self.nz_n, device=device)
        ZZ, YY, XX = torch.meshgrid(nz_lin, ny_lin, nx_lin, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([XX, YY, ZZ], dim=0))

    def _p2g(self, mp_val: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        B = mp_val.shape[0]
        contrib = mp_val.unsqueeze(-1) * basis.unsqueeze(0)
        idx = self.conn.reshape(1, -1).expand(B, -1)
        out = torch.zeros((B, self.n_nodes), dtype=mp_val.dtype, device=mp_val.device)
        return out.scatter_add(1, idx, contrib.reshape(B, -1))

    def assemble_step_rhs_from_particles(
        self,
        u_n: torch.Tensor,
        v_n: torch.Tensor,
        w_n: torch.Tensor,
        q_n: torch.Tensor,
        g_mp_n: torch.Tensor,
        dq_g_mp_n: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """G2P -> P2G exact Backward-Euler fluid history + cyclic buildup RHS b_q^n."""
        B = u_n.shape[0]
        vol = case_batch["vol_mp"]
        cp = case_batch["cp_num"].unsqueeze(1)
        ce = case_batch["ce_num"].unsqueeze(1)

        u_c = u_n.reshape(B, self.n_nodes)[:, self.conn]
        v_c = v_n.reshape(B, self.n_nodes)[:, self.conn]
        w_c = w_n.reshape(B, self.n_nodes)[:, self.conn]
        q_c = q_n.reshape(B, self.n_nodes)[:, self.conn]

        ev_mp = (
            (u_c * self.gx.unsqueeze(0)).sum(dim=-1)
            + (v_c * self.gy.unsqueeze(0)).sum(dim=-1)
            + (w_c * self.gz.unsqueeze(0)).sum(dim=-1)
        )
        q_mp = (q_c * self.N.unsqueeze(0)).sum(dim=-1)
        rhs_mp = vol * (cp * (q_mp + dq_g_mp_n) + ce * ev_mp)
        return self._p2g(rhs_mp, self.N).view(B, self.nz_n, self.ny_n, self.nx_n)

    def advance_liquefaction_particles(
        self,
        u_next: torch.Tensor,
        v_next: torch.Tensor,
        w_next: torch.Tensor,
        ru_mp: torch.Tensor,
        g_mp: torch.Tensor,
        vol_mp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact G2P 3D J2 shear stress & cyclic liquefaction softening update on all material points."""
        B = u_next.shape[0]
        u_c = u_next.reshape(B, self.n_nodes)[:, self.conn]
        v_c = v_next.reshape(B, self.n_nodes)[:, self.conn]
        w_c = w_next.reshape(B, self.n_nodes)[:, self.conn]

        du_dx = (u_c * self.gx.unsqueeze(0)).sum(dim=-1)
        du_dy = (u_c * self.gy.unsqueeze(0)).sum(dim=-1)
        du_dz = (u_c * self.gz.unsqueeze(0)).sum(dim=-1)
        dv_dx = (v_c * self.gx.unsqueeze(0)).sum(dim=-1)
        dv_dy = (v_c * self.gy.unsqueeze(0)).sum(dim=-1)
        dv_dz = (v_c * self.gz.unsqueeze(0)).sum(dim=-1)
        dw_dx = (w_c * self.gx.unsqueeze(0)).sum(dim=-1)
        dw_dy = (w_c * self.gy.unsqueeze(0)).sum(dim=-1)
        dw_dz = (w_c * self.gz.unsqueeze(0)).sum(dim=-1)

        ev = du_dx + dv_dy + dw_dz
        third_ev = ev / 3.0
        exx = du_dx - third_ev
        eyy = dv_dy - third_ev
        ezz = dw_dz - third_ev
        gxy = du_dy + dv_dx
        gxz = du_dz + dw_dx
        gyz = dv_dz + dw_dy
        tau_mp = g_mp * (
            2.0 * (exx.square() + eyy.square() + ezz.square()) + gxy.square() + gxz.square() + gyz.square()
        ).clamp_min(0.0).sqrt()

        depth_w = torch.exp(-(self.tcfg.hs - self.mp_z) / (0.50 * self.tcfg.hs)).unsqueeze(0)
        tau2 = tau_mp.square()
        active = vol_mp > 0.0
        dru = torch.where(
            active,
            self.tcfg.liq_buildup_rate * self.dt_over_T * (tau2 / (0.045 + tau2))
            * (self.tcfg.max_damage_ru - ru_mp) * depth_w,
            torch.zeros_like(ru_mp),
        )
        ru_next = (ru_mp + dru).clamp(0.0, self.tcfg.max_damage_ru)
        g_next = 1.0 - self.tcfg.softening_alpha * ru_next
        dq_g = 1.35 * dru
        return ru_next, g_next, dq_g

    def precompute_step(
        self,
        case_batch: Dict[str, torch.Tensor],
        g_mp: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute exact softened 3D Jacobi diagonals & 12-channel nodal context features."""
        vol = case_batch["vol_mp"]
        kr = case_batch["kr_mp"]
        cp = case_batch["cp_num"]
        ce = case_batch["ce_num"]
        disp_free = case_batch["disp_free"]
        flu_free = case_batch["flu_free"]
        active_node = case_batch["active_node"]

        B = vol.shape[0]
        lam = self.lam
        vg = vol * g_mp
        sh = (B, self.nz_n, self.ny_n, self.nx_n)

        du = self._p2g(vg, (lam + 2.0) * self.gx2 + self.gy2 + self.gz2).view(sh)
        dv = self._p2g(vg, self.gx2 + (lam + 2.0) * self.gy2 + self.gz2).view(sh)
        dw = self._p2g(vg, self.gx2 + self.gy2 + (lam + 2.0) * self.gz2).view(sh)
        dp = (self._p2g(vol * kr, self.gx2 + self.gy2 + self.gz2) + cp.unsqueeze(1) * self._p2g(vol, self.N2)).view(sh)

        du = torch.where(disp_free, du.clamp_min(1e-12), torch.ones_like(du))
        dv = torch.where(disp_free, dv.clamp_min(1e-12), torch.ones_like(dv))
        dw = torch.where(disp_free, dw.clamp_min(1e-12), torch.ones_like(dw))
        dp = torch.where(flu_free, dp.clamp_min(1e-12), torch.ones_like(dp))

        nodal_vol = case_batch["nodal_vol"].clamp_min(1e-12)
        logk_mp = torch.log10(kr.clamp_min(1e-12))
        nodal_logk = self._p2g(vol * logk_mp, self.N).view(sh) / nodal_vol
        nodal_logk = torch.where(active_node, nodal_logk, torch.zeros_like(nodal_logk))

        nodal_g = self._p2g(vg, self.N).view(sh) / nodal_vol
        nodal_g = torch.where(active_node, nodal_g, torch.ones_like(nodal_g))

        v_frac = (case_batch["nodal_vol"] / (self.dx * self.dy * self.dz)).clamp(0.0, 1.0)
        coords = self.coord_grid.unsqueeze(0).expand(B, -1, -1, -1, -1)
        log_cp = (torch.log10(cp.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        log_ce = (torch.log10(ce.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1, 1).expand(B, 1, self.nz_n, self.ny_n, self.nx_n)
        log_dp = (torch.log10(dp.clamp_min(1e-10)) / 4.0).unsqueeze(1)
        log_du = (torch.log10(du.clamp_min(1e-10)) / 4.0).unsqueeze(1)

        # 12 channels: [logk, v_frac, nodal_g, disp_free, flu_free, x, y, z, log_cp, log_ce, log_dp, log_du]
        step_feats = torch.cat([
            (nodal_logk / 2.5).unsqueeze(1),
            v_frac.unsqueeze(1),
            nodal_g.unsqueeze(1),
            disp_free.float().unsqueeze(1),
            flu_free.float().unsqueeze(1),
            coords,
            log_cp,
            log_ce,
            log_dp,
            log_du,
        ], dim=1)

        return {"du": du, "dv": dv, "dw": dw, "dp": dp, "step_feats": step_feats, "nodal_g": nodal_g}

    def apply_operator(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        g_mp: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact matrix-free 3D Backward-Euler G2P -> P2G operator A^n(g_mp) * [u, v, w, q]."""
        B = u.shape[0]
        lam = self.lam
        vol = case_batch["vol_mp"]
        kr = case_batch["kr_mp"]
        cp = case_batch["cp_num"].unsqueeze(1)
        ce = case_batch["ce_num"].unsqueeze(1)

        u_c = u.reshape(B, self.n_nodes)[:, self.conn]
        v_c = v.reshape(B, self.n_nodes)[:, self.conn]
        w_c = w.reshape(B, self.n_nodes)[:, self.conn]
        q_c = q.reshape(B, self.n_nodes)[:, self.conn]

        N = self.N.unsqueeze(0)
        gx = self.gx.unsqueeze(0)
        gy = self.gy.unsqueeze(0)
        gz = self.gz.unsqueeze(0)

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
        sxx = g_mp * ((lam + 2.0) * du_dx + lam * (dv_dy + dw_dz)) - q_p
        syy = g_mp * ((lam + 2.0) * dv_dy + lam * (du_dx + dw_dz)) - q_p
        szz = g_mp * ((lam + 2.0) * dw_dz + lam * (du_dx + dv_dy)) - q_p
        sxy = g_mp * (du_dy + dv_dx)
        sxz = g_mp * (du_dz + dw_dx)
        syz = g_mp * (dv_dz + dw_dy)

        sh = (B, self.nz_n, self.ny_n, self.nx_n)
        au = (self._p2g(vol * sxx, self.gx) + self._p2g(vol * sxy, self.gy) + self._p2g(vol * sxz, self.gz)).view(sh)
        av = (self._p2g(vol * sxy, self.gx) + self._p2g(vol * syy, self.gy) + self._p2g(vol * syz, self.gz)).view(sh)
        aw = (self._p2g(vol * sxz, self.gx) + self._p2g(vol * syz, self.gy) + self._p2g(vol * szz, self.gz)).view(sh)
        aq = (
            self._p2g(vol * kr * dq_dx, self.gx)
            + self._p2g(vol * kr * dq_dy, self.gy)
            + self._p2g(vol * kr * dq_dz, self.gz)
            + self._p2g(vol * (cp * q_p + ce * ev), self.N)
        ).view(sh)
        return au, av, aw, aq

    def preconditioned_residual(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        fw_next: torch.Tensor,
        bq_n: torch.Tensor,
        g_mp: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Jacobi-preconditioned 3D Backward-Euler MPM residual on free DOFs."""
        au, av, aw, aq = self.apply_operator(u, v, w, q, g_mp, case_batch)
        ru = torch.where(case_batch["disp_free"], -au / pre["du"], torch.zeros_like(au))
        rv = torch.where(case_batch["disp_free"], -av / pre["dv"], torch.zeros_like(av))
        rw = torch.where(case_batch["disp_free"], (fw_next - aw) / pre["dw"], torch.zeros_like(aw))
        rq = torch.where(case_batch["flu_free"], (bq_n - aq) / pre["dp"], torch.zeros_like(aq))
        return ru, rv, rw, rq

    @torch.no_grad()
    def evaluate_pipe_wall_real_3d(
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
        """Evaluate 3D pipe-wall pore pressure q_w(y, theta), hydraulic uplift F_z, and spring uplift dz_pipe."""
        B = q.shape[0]
        device = q.device
        R = self.tcfg.pipe_radius
        R_sample = R + 0.35 * min(self.dx, self.dz)
        theta = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / n_theta), n_theta, device=device)
        ys = torch.linspace(-0.42 * self.tcfg.ly, 0.42 * self.tcfg.ly, n_y_sec, device=device)
        TH, YY = torch.meshgrid(theta, ys, indexing="xy")  # [n_y_sec, n_theta]
        cx = torch.cos(TH)
        sz = torch.sin(TH)

        xw = xc.view(B, 1, 1) + R_sample * cx.unsqueeze(0)
        yw = YY.unsqueeze(0).expand(B, -1, -1)
        zw = zc.view(B, 1, 1) + R_sample * sz.unsqueeze(0)

        gx_n = 2.0 * xw / self.tcfg.lx
        gy_n = 2.0 * yw / self.tcfg.ly
        gz_n = 2.0 * zw / self.tcfg.hs - 1.0
        grid = torch.stack([gx_n, gy_n, gz_n], dim=-1).unsqueeze(1)  # [B, 1, n_y_sec, n_theta, 3]

        qw = torch.nn.functional.grid_sample(
            q.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=True
        ).squeeze(1).squeeze(1)  # [B, n_y_sec, n_theta]

        dth = 2.0 * math.pi / n_theta
        ly_eff = 0.84 * self.tcfg.ly
        dy_w = ly_eff / max(n_y_sec - 1, 1)
        wy = torch.ones(n_y_sec, device=device) * dy_w
        wy[0] *= 0.5
        wy[-1] *= 0.5
        wy = wy.view(1, n_y_sec, 1)

        fx_p = -(qw * cx.unsqueeze(0) * wy).sum(dim=(1, 2)) * (R * dth)
        fz_p = -(qw * sz.unsqueeze(0) * wy).sum(dim=(1, 2)) * (R * dth)
        dz_pipe = fz_p / (self.tcfg.pipe_spring_k_star * ly_eff)
        return {"qw": qw, "fp": torch.stack([fx_p, fz_p], dim=-1), "dz_pipe": dz_pipe}
