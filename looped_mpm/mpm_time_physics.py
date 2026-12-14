"""2D Time-Domain Implicit Two-Phase u-p MPM Engine with Cyclic Liquefaction Softening.

Physics per time step t^n -> t^{n+1} = t^n + dt (Backward-Euler Implicit MPM):
  1. Mechanical equilibrium on active cut-cell material points with degraded tangent shear modulus
     G_p^n = G0 * g_p^n, where g_p^n = 1 - alpha_soft * r_u,p^n:
       div(sigma'^({n+1}) - p^{n+1} I) = 0,   mudline normal traction = -p_mud(x, t^{n+1}) e_z.
  2. Backward-Euler coupled fluid mass balance with cyclic pore-pressure buildup source dq_g,p^n:
       -div((K_p / gamma_w) grad p^{n+1}) + S (p^{n+1} - p^n)/dt + alpha (eps_v^{n+1} - eps_v^n)/dt
           = S * dp_g,p^n / dt.
  3. Post-convergence G2P particle update:
       - Interpolate converged nodal (u^{n+1}, w^{n+1}, q^{n+1}) to 17,577 material points;
       - Compute particle cyclic maximum shear stress tau_max,p^{n+1};
       - Accumulate liquefaction damage ratio r_u,p^{n+1} and degraded stiffness g_p^{n+1};
       - Evaluate circumferential pipe-wall pore pressure, effective tractions, net uplift force
         F_z,total(t^{n+1}), and spring-restrained pipe uplift displacement dz_pipe(t^{n+1}).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from looped_mpm.config import BiotMPMConfig, TimeBiotMPMConfig
from looped_mpm.mpm_physics import MPMGridGeometry, generate_seabed_case


def make_time_geometry(tcfg: TimeBiotMPMConfig) -> MPMGridGeometry:
    bcfg = BiotMPMConfig(
        lx=tcfg.lx,
        hs=tcfg.hs,
        water_depth=tcfg.water_depth,
        pipe_radius=tcfg.pipe_radius,
        nx_node=tcfg.nx_node,
        nz_node=tcfg.nz_node,
        n_sub=tcfg.n_sub,
        shear_modulus=tcfg.shear_modulus,
        poisson=tcfg.poisson,
        gamma_w=tcfg.gamma_w,
        storage=tcfg.storage,
    )
    return MPMGridGeometry(bcfg)


def mudline_wave_time(
    geom: MPMGridGeometry,
    kx: float,
    omega: float,
    period: float,
    t: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (fw_top [N_nodes], q_dirichlet [N_nodes]) at physical time t."""
    ramp = min(1.0, t / period)
    # Top Gauss-edge traction fw_top = -int q_mud(x, t) N_I(x) dx
    q_edge = ramp * np.sin(omega * t - kx * geom.top_edge_x)
    fw_top = np.zeros(geom.n_nodes, dtype=np.float64)
    np.add.at(
        fw_top,
        geom.top_edge_nodes,
        -(geom.top_edge_w * q_edge)[:, None] * geom.top_edge_N,
    )
    q_dir = np.zeros(geom.n_nodes, dtype=np.float64)
    top_mask = geom.is_top_dirichlet_p
    q_dir[top_mask] = ramp * np.sin(omega * t - kx * geom.node_xz[top_mask, 0])
    return fw_top, q_dir


def particle_kinematics_g2p(
    geom: MPMGridGeometry,
    u_node: np.ndarray,
    w_node: np.ndarray,
    q_node: np.ndarray,
    g_mp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """G2P evaluation of particle pore pressure q_mp, volumetric strain ev_mp, and shear stress tau_mp."""
    u_c = u_node.ravel()[geom.conn]
    w_c = w_node.ravel()[geom.conn]
    q_c = q_node.ravel()[geom.conn]

    du_dx = np.sum(u_c * geom.dN_dx, axis=1)
    du_dz = np.sum(u_c * geom.dN_dz, axis=1)
    dw_dx = np.sum(w_c * geom.dN_dx, axis=1)
    dw_dz = np.sum(w_c * geom.dN_dz, axis=1)
    q_mp = np.sum(q_c * geom.N, axis=1)

    ev_mp = du_dx + dw_dz
    tau_mp = g_mp * np.hypot(du_dx - dw_dz, du_dz + dw_dx)
    return q_mp, ev_mp, tau_mp


def update_liquefaction_particles(
    geom: MPMGridGeometry,
    tcfg: TimeBiotMPMConfig,
    ru_mp: np.ndarray,
    tau_mp: np.ndarray,
    vol_mp: np.ndarray,
    dt_over_T: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance cyclic liquefaction damage r_u, degraded stiffness g_mp, and buildup increment dq_g."""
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


def simulate_time_trajectory_exact(
    geom: MPMGridGeometry,
    tcfg: TimeBiotMPMConfig,
    case: Dict,
    n_steps: int,
) -> Dict[str, np.ndarray | float]:
    """Run exact multi-step Backward-Euler two-phase MPM simulation with cyclic liquefaction softening."""
    info = geom.case_masks_and_params(case)
    n = geom.n_nodes
    lam = tcfg.lam_star
    vol = info["vol_mp"]             # [P] float64
    kr = info["kr_mp"]               # [P] float64
    k_ref = 10.0 ** float(info["mean_log10k"])

    period = float(case["period"])
    omega = 2.0 * math.pi / period
    kx = float(case["kx"])
    dt = period / tcfg.steps_per_wave
    dt_over_T = 1.0 / tcfg.steps_per_wave

    cp_num = tcfg.gamma_w * tcfg.storage / (dt * k_ref)
    ce_num = tcfg.gamma_w / (dt * k_ref * tcfg.shear_modulus)

    disp_free = info["disp_free"]
    flu_free = info["flu_free"]
    free_mask = np.concatenate([disp_free, disp_free, flu_free])

    # Precompute geometric particle outer products on active particles
    active_mp = vol > 0.0
    conn_a = geom.conn[active_mp]
    N_a = geom.N[active_mp]
    gx_a = geom.dN_dx[active_mp]
    gz_a = geom.dN_dz[active_mp]
    v_a = vol[active_mp][:, None, None]
    kr_a = kr[active_mp][:, None, None]

    gx_gx = np.einsum("pi,pj->pij", gx_a, gx_a)
    gz_gz = np.einsum("pi,pj->pij", gz_a, gz_a)
    gx_gz = np.einsum("pi,pj->pij", gx_a, gx_a * 0 + gz_a)
    gz_gx = np.einsum("pi,pj->pij", gz_a, gx_a)
    gx_N = np.einsum("pi,pj->pij", gx_a, N_a)
    gz_N = np.einsum("pi,pj->pij", gz_a, N_a)
    N_gx = np.einsum("pi,pj->pij", N_a, gx_a)
    N_gz = np.einsum("pi,pj->pij", N_a, gz_a)
    N_N = np.einsum("pi,pj->pij", N_a, N_a)

    # Constant blocks independent of softening g_p^n
    K_uq = (-v_a * gx_N).ravel()
    K_wq = (-v_a * gz_N).ravel()
    K_qu = (ce_num * v_a * N_gx).ravel()
    K_qw = (ce_num * v_a * N_gz).ravel()
    K_qq = (v_a * (kr_a * (gx_gx + gz_gz) + cp_num * N_N)).ravel()

    K_uu_base = v_a * ((lam + 2.0) * gx_gx + gz_gz)
    K_uw_base = v_a * (lam * gx_gz + gz_gx)
    K_wu_base = v_a * (gx_gz + lam * gz_gx)
    K_ww_base = v_a * (gx_gx + (lam + 2.0) * gz_gz)

    rb = np.repeat(conn_a[:, :, None], 4, axis=2).ravel()
    cb = np.repeat(conn_a[:, None, :], 4, axis=1).ravel()
    rows_all = np.concatenate([
        rb, rb, rb,
        rb + n, rb + n, rb + n,
        rb + 2 * n, rb + 2 * n, rb + 2 * n,
    ])
    cols_all = np.concatenate([
        cb, cb + n, cb + 2 * n,
        cb, cb + n, cb + 2 * n,
        cb, cb + n, cb + 2 * n,
    ])

    # Time-marching state arrays
    u_cur = np.zeros((geom.nz_n, geom.nx_n), dtype=np.float64)
    w_cur = np.zeros((geom.nz_n, geom.nx_n), dtype=np.float64)
    q_cur = np.zeros((geom.nz_n, geom.nx_n), dtype=np.float64)

    ru_mp = np.zeros(geom.n_mp, dtype=np.float64)
    g_mp = np.ones(geom.n_mp, dtype=np.float64)
    dq_g_mp = np.zeros(geom.n_mp, dtype=np.float64)

    u_hist = np.zeros((n_steps + 1, geom.nz_n, geom.nx_n), dtype=np.float32)
    w_hist = np.zeros((n_steps + 1, geom.nz_n, geom.nx_n), dtype=np.float32)
    q_hist = np.zeros((n_steps + 1, geom.nz_n, geom.nx_n), dtype=np.float32)
    g_hist = np.ones((n_steps + 1, geom.n_mp), dtype=np.float32)
    ru_hist = np.zeros((n_steps + 1, geom.n_mp), dtype=np.float32)
    bq_hist = np.zeros((n_steps, geom.nz_n, geom.nx_n), dtype=np.float32)
    fw_hist = np.zeros((n_steps, geom.nz_n, geom.nx_n), dtype=np.float32)
    qdir_hist = np.zeros((n_steps, geom.nz_n, geom.nx_n), dtype=np.float32)
    times = np.zeros(n_steps + 1, dtype=np.float32)

    for step in range(n_steps):
        t_next = (step + 1) * dt
        times[step + 1] = t_next

        # Current particle history before solving step -> step+1
        q_mp_n, ev_mp_n, _ = particle_kinematics_g2p(geom, u_cur, w_cur, q_cur, g_mp)
        rhs_mp = vol * (cp_num * (q_mp_n + dq_g_mp) + ce_num * ev_mp_n)
        bq_node = np.zeros(n, dtype=np.float64)
        np.add.at(bq_node, geom.conn, rhs_mp[:, None] * geom.N)

        fw_top, q_dir = mudline_wave_time(geom, kx, omega, period, t_next)

        # Assemble degraded tangent matrix A^n(g_mp)
        ga = g_mp[active_mp][:, None, None]
        vals_all = np.concatenate([
            (ga * K_uu_base).ravel(), (ga * K_uw_base).ravel(), K_uq,
            (ga * K_wu_base).ravel(), (ga * K_ww_base).ravel(), K_wq,
            K_qu, K_qw, K_qq,
        ])
        A_full = sp.coo_matrix((vals_all, (rows_all, cols_all)), shape=(3 * n, 3 * n)).tocsr()

        b_full = np.zeros(3 * n, dtype=np.float64)
        b_full[n : 2 * n] = fw_top
        b_full[2 * n : 3 * n] = bq_node

        x_pres = np.zeros(3 * n, dtype=np.float64)
        x_pres[2 * n : 3 * n] = q_dir

        rhs_free = (b_full - A_full @ x_pres)[free_mask]
        sol_free = spla.spsolve(A_full[free_mask][:, free_mask], rhs_free)

        x_sol = x_pres.copy()
        x_sol[free_mask] = sol_free

        u_cur = x_sol[0:n].reshape(geom.nz_n, geom.nx_n)
        w_cur = x_sol[n : 2 * n].reshape(geom.nz_n, geom.nx_n)
        q_cur = x_sol[2 * n : 3 * n].reshape(geom.nz_n, geom.nx_n)

        # Save step RHS & boundary inputs used for step -> step+1
        bq_hist[step] = bq_node.reshape(geom.nz_n, geom.nx_n).astype(np.float32)
        fw_hist[step] = fw_top.reshape(geom.nz_n, geom.nx_n).astype(np.float32)
        qdir_hist[step] = q_dir.reshape(geom.nz_n, geom.nx_n).astype(np.float32)

        # Post-convergence G2P liquefaction update for next step
        _, _, tau_mp_next = particle_kinematics_g2p(geom, u_cur, w_cur, q_cur, g_mp)
        ru_mp, g_mp, dq_g_mp = update_liquefaction_particles(
            geom, tcfg, ru_mp, tau_mp_next, vol, dt_over_T
        )

        u_hist[step + 1] = u_cur.astype(np.float32)
        w_hist[step + 1] = w_cur.astype(np.float32)
        q_hist[step + 1] = q_cur.astype(np.float32)
        g_hist[step + 1] = g_mp.astype(np.float32)
        ru_hist[step + 1] = ru_mp.astype(np.float32)

    return {
        "times": times,
        "dt": float(dt),
        "period": period,
        "omega": float(omega),
        "kx": kx,
        "xc": float(case["xc"]),
        "zc": float(case["zc"]),
        "cp_num": float(cp_num),
        "ce_num": float(ce_num),
        "mean_log10k": float(info["mean_log10k"]),
        "vol_mp": vol.astype(np.float32),
        "kr_mp": kr.astype(np.float32),
        "nodal_vol": info["nodal_vol"].reshape(geom.nz_n, geom.nx_n).astype(np.float32),
        "active_node": info["active_node"].reshape(geom.nz_n, geom.nx_n),
        "disp_free": disp_free.reshape(geom.nz_n, geom.nx_n),
        "flu_free": flu_free.reshape(geom.nz_n, geom.nx_n),
        "u_hist": u_hist,
        "w_hist": w_hist,
        "q_hist": q_hist,
        "g_hist": g_hist,
        "ru_hist": ru_hist,
        "bq_hist": bq_hist,
        "fw_hist": fw_hist,
        "qdir_hist": qdir_hist,
    }


class BatchedTimeMPMBiot2D(torch.nn.Module):
    """Differentiable GPU Two-Phase Implicit MPM Operator for Real-Valued Time-Stepping & Liquefaction."""

    def __init__(self, geom: MPMGridGeometry, tcfg: TimeBiotMPMConfig, device: torch.device):
        super().__init__()
        self.tcfg = tcfg
        self.nx_n, self.nz_n = geom.nx_n, geom.nz_n
        self.n_nodes = geom.n_nodes
        self.n_mp = geom.n_mp
        self.lam = tcfg.lam_star
        self.dx, self.dz = geom.dx, geom.dz

        self.register_buffer("conn", torch.as_tensor(geom.conn, dtype=torch.long, device=device))
        self.register_buffer("N", torch.as_tensor(geom.N, dtype=torch.float32, device=device))
        self.register_buffer("gx", torch.as_tensor(geom.dN_dx, dtype=torch.float32, device=device))
        self.register_buffer("gz", torch.as_tensor(geom.dN_dz, dtype=torch.float32, device=device))
        self.register_buffer("N2", self.N ** 2)
        self.register_buffer("gx2", self.gx ** 2)
        self.register_buffer("gz2", self.gz ** 2)
        self.register_buffer("mp_z", torch.as_tensor(geom.mp_z, dtype=torch.float32, device=device))
        self.register_buffer("is_top", torch.as_tensor(geom.is_top_dirichlet_p.reshape(self.nz_n, self.nx_n), device=device))

        nx_lin = torch.linspace(-1.0, 1.0, self.nx_n, device=device)
        nz_lin = torch.linspace(0.0, 1.0, self.nz_n, device=device)
        ZZ, XX = torch.meshgrid(nz_lin, nx_lin, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([XX, ZZ], dim=0))

    def _p2g(self, mp_val: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        B = mp_val.shape[0]
        contrib = mp_val.unsqueeze(-1) * basis.unsqueeze(0)
        idx = self.conn.reshape(1, -1).expand(B, -1)
        out = torch.zeros((B, self.n_nodes), dtype=mp_val.dtype, device=mp_val.device)
        return out.scatter_add(1, idx, contrib.reshape(B, -1))

    def assemble_step_rhs_from_particles(
        self,
        u_n: torch.Tensor,
        w_n: torch.Tensor,
        q_n: torch.Tensor,
        g_mp_n: torch.Tensor,
        dq_g_mp_n: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Exact G2P -> P2G assembly of Backward-Euler fluid history + liquefaction source RHS b_q^n."""
        B = u_n.shape[0]
        u_c = u_n.reshape(B, self.n_nodes)[:, self.conn]
        w_c = w_n.reshape(B, self.n_nodes)[:, self.conn]
        q_c = q_n.reshape(B, self.n_nodes)[:, self.conn]

        du_dx = (u_c * self.gx.unsqueeze(0)).sum(dim=-1)
        dw_dz = (w_c * self.gz.unsqueeze(0)).sum(dim=-1)
        q_mp = (q_c * self.N.unsqueeze(0)).sum(dim=-1)
        ev_mp = du_dx + dw_dz

        cp = case_batch["cp_num"].unsqueeze(1)
        ce = case_batch["ce_num"].unsqueeze(1)
        rhs_mp = case_batch["vol_mp"] * (cp * (q_mp + dq_g_mp_n) + ce * ev_mp)
        return self._p2g(rhs_mp, self.N).view(B, self.nz_n, self.nx_n)

    def advance_liquefaction_particles(
        self,
        u_next: torch.Tensor,
        w_next: torch.Tensor,
        ru_mp_n: torch.Tensor,
        g_mp_n: torch.Tensor,
        vol_mp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable/batched GPU G2P cyclic liquefaction damage & modulus softening update."""
        B = u_next.shape[0]
        u_c = u_next.reshape(B, self.n_nodes)[:, self.conn]
        w_c = w_next.reshape(B, self.n_nodes)[:, self.conn]
        du_dx = (u_c * self.gx.unsqueeze(0)).sum(dim=-1)
        du_dz = (u_c * self.gz.unsqueeze(0)).sum(dim=-1)
        dw_dx = (w_c * self.gx.unsqueeze(0)).sum(dim=-1)
        dw_dz = (w_c * self.gz.unsqueeze(0)).sum(dim=-1)

        tau_mp = g_mp_n * torch.hypot(du_dx - dw_dz, du_dz + dw_dx)
        tau2 = tau_mp.square()
        dt_over_T = 1.0 / self.tcfg.steps_per_wave
        depth_w = torch.exp(-(self.tcfg.hs - self.mp_z) / (0.50 * self.tcfg.hs)).unsqueeze(0)

        dru = torch.where(
            vol_mp > 0.0,
            self.tcfg.liq_buildup_rate * dt_over_T * (tau2 / (0.045 + tau2))
            * (self.tcfg.max_damage_ru - ru_mp_n) * depth_w,
            torch.zeros_like(ru_mp_n),
        )
        ru_next = (ru_mp_n + dru).clamp(0.0, self.tcfg.max_damage_ru)
        g_next = 1.0 - self.tcfg.softening_alpha * ru_next
        dq_g_next = 1.35 * dru
        return ru_next, g_next, dq_g_next

    def precompute_step(
        self,
        case_batch: Dict[str, torch.Tensor],
        g_mp_n: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute step-dependent Jacobi diagonal scalings (accounting for softened g_mp^n) & MPM grid features."""
        vol = case_batch["vol_mp"]
        kr = case_batch["kr_mp"]
        cp = case_batch["cp_num"]
        ce = case_batch["ce_num"]
        disp_free = case_batch["disp_free"]
        flu_free = case_batch["flu_free"]
        B = vol.shape[0]
        lam = self.lam

        vg = vol * g_mp_n
        du = self._p2g(vg, (lam + 2.0) * self.gx2 + self.gz2).view(B, self.nz_n, self.nx_n)
        dw = self._p2g(vg, self.gx2 + (lam + 2.0) * self.gz2).view(B, self.nz_n, self.nx_n)
        dp = (
            self._p2g(vol * kr, self.gx2 + self.gz2)
            + cp.unsqueeze(1) * self._p2g(vol, self.N2)
        ).view(B, self.nz_n, self.nx_n)

        du = torch.where(disp_free, du.clamp_min(1e-12), torch.ones_like(du))
        dw = torch.where(disp_free, dw.clamp_min(1e-12), torch.ones_like(dw))
        dp = torch.where(flu_free, dp.clamp_min(1e-12), torch.ones_like(dp))

        nodal_vol = case_batch["nodal_vol"].clamp_min(1e-12)
        nodal_log_kr = (
            self._p2g(vol * torch.log10(kr.clamp_min(1e-12)), self.N).view(B, self.nz_n, self.nx_n) / nodal_vol
        )
        nodal_g = (
            self._p2g(vol * g_mp_n, self.N).view(B, self.nz_n, self.nx_n) / nodal_vol
        )
        nodal_log_kr = torch.where(case_batch["active_node"], nodal_log_kr, torch.zeros_like(nodal_log_kr))
        nodal_g = torch.where(case_batch["active_node"], nodal_g, torch.ones_like(nodal_g))

        vol_frac = (case_batch["nodal_vol"] / (self.dx * self.dz)).clamp(0.0, 1.5)
        log_dp = torch.where(flu_free, torch.log10(dp), torch.zeros_like(dp)) / 4.0
        coords = self.coord_grid.unsqueeze(0).expand(B, -1, -1, -1)
        log_cp = (torch.log10(cp.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1).expand(B, 1, self.nz_n, self.nx_n)
        log_ce = (torch.log10(ce.clamp_min(1e-8)) / 4.0).view(B, 1, 1, 1).expand(B, 1, self.nz_n, self.nx_n)

        # 10 channels including current degraded shear modulus map nodal_g!
        step_feats = torch.cat([
            nodal_log_kr.unsqueeze(1) / 2.0,
            log_dp.unsqueeze(1),
            nodal_g.unsqueeze(1),
            vol_frac.unsqueeze(1),
            disp_free.float().unsqueeze(1),
            flu_free.float().unsqueeze(1),
            coords,
            log_cp,
            log_ce,
        ], dim=1)

        return {"du": du, "dw": dw, "dp": dp, "step_feats": step_feats}

    def apply_operator(
        self,
        u: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        g_mp_n: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply implicit Backward-Euler MPM LHS A^n(u, w, q) via G2P -> softened stress/flux -> P2G."""
        B = u.shape[0]
        vol = case_batch["vol_mp"]
        kr = case_batch["kr_mp"]
        cp = case_batch["cp_num"].unsqueeze(1)
        ce = case_batch["ce_num"].unsqueeze(1)
        lam = self.lam

        u_c = u.reshape(B, self.n_nodes)[:, self.conn]
        w_c = w.reshape(B, self.n_nodes)[:, self.conn]
        q_c = q.reshape(B, self.n_nodes)[:, self.conn]

        du_dx = (u_c * self.gx.unsqueeze(0)).sum(dim=-1)
        du_dz = (u_c * self.gz.unsqueeze(0)).sum(dim=-1)
        dw_dx = (w_c * self.gx.unsqueeze(0)).sum(dim=-1)
        dw_dz = (w_c * self.gz.unsqueeze(0)).sum(dim=-1)
        q_mp = (q_c * self.N.unsqueeze(0)).sum(dim=-1)
        dq_dx = (q_c * self.gx.unsqueeze(0)).sum(dim=-1)
        dq_dz = (q_c * self.gz.unsqueeze(0)).sum(dim=-1)

        ev = du_dx + dw_dz
        sxx = g_mp_n * ((lam + 2.0) * du_dx + lam * dw_dz)
        szz = g_mp_n * (lam * du_dx + (lam + 2.0) * dw_dz)
        txz = g_mp_n * (du_dz + dw_dx)

        au = self._p2g(vol * (sxx - q_mp), self.gx) + self._p2g(vol * txz, self.gz)
        aw = self._p2g(vol * txz, self.gx) + self._p2g(vol * (szz - q_mp), self.gz)
        aq = (
            self._p2g(vol * kr * dq_dx, self.gx)
            + self._p2g(vol * kr * dq_dz, self.gz)
            + self._p2g(vol * (cp * q_mp + ce * ev), self.N)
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
        fw_top: torch.Tensor,
        bq_node: torch.Tensor,
        g_mp_n: torch.Tensor,
        case_batch: Dict[str, torch.Tensor],
        pre: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Jacobi-scaled implicit step residuals r_tilde = (b^n - A^n(X)) / D^n."""
        au, aw, aq = self.apply_operator(u, w, q, g_mp_n, case_batch)
        ru = torch.where(case_batch["disp_free"], -au / pre["du"], torch.zeros_like(au))
        rw = torch.where(case_batch["disp_free"], (fw_top - aw) / pre["dw"], torch.zeros_like(aw))
        rq = torch.where(case_batch["flu_free"], (bq_node - aq) / pre["dp"], torch.zeros_like(aq))
        return ru, rw, rq

    def evaluate_pipe_wall_real(
        self,
        u: torch.Tensor,
        w: torch.Tensor,
        q: torch.Tensor,
        nodal_g: torch.Tensor,
        xc: torch.Tensor,
        zc: torch.Tensor,
        n_angles: int = 128,
    ) -> Dict[str, torch.Tensor]:
        """Evaluate real-valued time-instantaneous pipe-wall pore pressure, uplift force F_z, and uplift dz_pipe."""
        B = q.shape[0]
        device = q.device
        R = self.tcfg.pipe_radius
        r_eval = R + 0.60 * min(self.dx, self.dz)
        theta = torch.linspace(0.0, 2.0 * math.pi, n_angles + 1, device=device)[:-1]
        cos_t = torch.cos(theta).unsqueeze(0)
        sin_t = torch.sin(theta).unsqueeze(0)

        xw = xc.unsqueeze(1) + r_eval * cos_t
        zw = zc.unsqueeze(1) + r_eval * sin_t
        gx_norm = (xw / (0.5 * self.tcfg.lx)).clamp(-1.0, 1.0)
        gz_norm = (2.0 * (zw / self.tcfg.hs) - 1.0).clamp(-1.0, 1.0)
        sample_grid = torch.stack([gx_norm, gz_norm], dim=-1).unsqueeze(2)

        du_dx = torch.gradient(u, spacing=self.dx, dim=-1)[0]
        du_dz = torch.gradient(u, spacing=self.dz, dim=-2)[0]
        dw_dx = torch.gradient(w, spacing=self.dx, dim=-1)[0]
        dw_dz = torch.gradient(w, spacing=self.dz, dim=-2)[0]

        lam = self.lam
        sxx = nodal_g * ((lam + 2.0) * du_dx + lam * dw_dz)
        szz = nodal_g * (lam * du_dx + (lam + 2.0) * dw_dz)
        txz = nodal_g * (du_dz + dw_dx)

        fields = torch.stack([q, sxx, szz, txz], dim=1)
        sampled = torch.nn.functional.grid_sample(
            fields, sample_grid, mode="bilinear", align_corners=True
        ).squeeze(-1)

        qw, sxx_w, szz_w, txz_w = sampled[:, 0], sampled[:, 1], sampled[:, 2], sampled[:, 3]
        dtheta = 2.0 * math.pi / n_angles

        fp_x = -R * (qw * cos_t).sum(dim=-1) * dtheta
        fp_z = -R * (qw * sin_t).sum(dim=-1) * dtheta
        fs_x = R * (sxx_w * cos_t + txz_w * sin_t).sum(dim=-1) * dtheta
        fs_z = R * (txz_w * cos_t + szz_w * sin_t).sum(dim=-1) * dtheta

        fp = torch.stack([fp_x, fp_z], dim=-1)
        fs = torch.stack([fs_x, fs_z], dim=-1)
        ftotal = fp + fs
        # Dimensionless spring-restrained vertical uplift displacement dz_pipe / (P0 R / G0), amplified as soil softens
        g_wall_mean = torch.nn.functional.grid_sample(
            nodal_g.unsqueeze(1), sample_grid, mode="bilinear", align_corners=True
        ).squeeze(-1).squeeze(1).mean(dim=-1).clamp_min(0.2)
        dz_pipe = ftotal[:, 1] / (self.tcfg.pipe_spring_k_star * g_wall_mean)

        return {"qw": qw, "fp": fp, "fs": fs, "ftotal": ftotal, "dz_pipe": dz_pipe}
